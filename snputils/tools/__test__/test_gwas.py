from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit

from snputils.phenotype.genobj import CovariateObject, PhenotypeObject
from snputils.snp.genobj import SNPObject
from snputils.tools.gwas import _extract_chunk_arrays, run_gwas


def _write_vcf(
    path: Path,
    sample_ids: Sequence[str],
    dosage: np.ndarray,
    chromosomes: Sequence[object],
    positions: Sequence[int],
    variant_ids: Sequence[str],
    refs: Sequence[str],
    alts: Sequence[str],
) -> None:
    gt_map = {0: "0|0", 1: "0|1", 2: "1|1"}
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("##fileformat=VCFv4.2\n")
        handle.write("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n")
        handle.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t")
        handle.write("\t".join(sample_ids))
        handle.write("\n")

        n_variants = int(dosage.shape[0])
        for vidx in range(n_variants):
            genotypes = [gt_map[int(g)] for g in dosage[vidx].tolist()]
            fields = [
                str(chromosomes[vidx]),
                str(int(positions[vidx])),
                str(variant_ids[vidx]),
                str(refs[vidx]),
                str(alts[vidx]),
                ".",
                "PASS",
                ".",
                "GT",
                *genotypes,
            ]
            handle.write("\t".join(fields))
            handle.write("\n")


def _write_binary_phe(path: Path, sample_ids: Sequence[str], y_binary: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("#FID IID toy\n")
        for sid, yi in zip(sample_ids, y_binary):
            status = 2 if int(yi) == 1 else 1
            handle.write(f"{sid} {sid} {status}\n")


def _write_quantitative_phe(path: Path, sample_ids: Sequence[str], y: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("#FID IID toy\n")
        for sid, yi in zip(sample_ids, y):
            handle.write(f"{sid} {sid} {float(yi):.12g}\n")


def _write_multi_phe(
    path: Path,
    sample_ids: Sequence[str],
    names: Sequence[str],
    columns: Sequence[np.ndarray],
) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("#FID IID " + " ".join(names) + "\n")
        for row_idx, sid in enumerate(sample_ids):
            values = []
            for column in columns:
                value = column[row_idx]
                if np.issubdtype(np.asarray(column).dtype, np.integer):
                    values.append(str(int(value)))
                else:
                    values.append(f"{float(value):.12g}")
            handle.write(f"{sid} {sid} {' '.join(values)}\n")


def _write_covar(path: Path, sample_ids: Sequence[str], names: Sequence[str], covar: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("#FID IID " + " ".join(names) + "\n")
        for sid, row in zip(sample_ids, covar):
            values = " ".join(f"{float(v):.12g}" for v in row.tolist())
            handle.write(f"{sid} {sid} {values}\n")


def _write_sample_list(path: Path, sample_ids: Sequence[str]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for sid in sample_ids:
            handle.write(f"{sid} {sid}\n")


def _write_variant_list(path: Path, selectors: Sequence[str]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for selector in selectors:
            handle.write(f"{selector}\n")


def _make_snpobj_from_dosage(
    sample_ids: Sequence[str],
    dosage: np.ndarray,
    chromosomes: Sequence[object],
    positions: Sequence[int],
    variant_ids: Sequence[str],
    refs: Sequence[str],
    alts: Sequence[str],
) -> SNPObject:
    haplotype_0 = (dosage == 2).astype(np.int8)
    haplotype_1 = (dosage >= 1).astype(np.int8)
    gt = np.stack([haplotype_0, haplotype_1], axis=2).astype(np.int8, copy=False)
    n_variants = int(dosage.shape[0])
    return SNPObject(
        genotypes=gt,
        samples=np.asarray(sample_ids, dtype=str),
        variants_ref=np.asarray(refs, dtype=str),
        variants_alt=np.asarray(alts, dtype=str),
        variants_chrom=np.asarray(chromosomes, dtype=str),
        variants_filter_pass=np.ones(n_variants, dtype=bool),
        variants_id=np.asarray(variant_ids, dtype=str),
        variants_pos=np.asarray(positions, dtype=np.int64),
    )


def _write_raw_gt_vcf(
    path: Path,
    sample_ids: Sequence[str],
    gt_rows: Sequence[Sequence[str]],
    chromosomes: Sequence[object],
    positions: Sequence[int],
    variant_ids: Sequence[str],
    refs: Sequence[str],
    alts: Sequence[str],
) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("##fileformat=VCFv4.2\n")
        handle.write("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n")
        handle.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t")
        handle.write("\t".join(sample_ids))
        handle.write("\n")
        for idx, gt_row in enumerate(gt_rows):
            fields = [
                str(chromosomes[idx]),
                str(int(positions[idx])),
                str(variant_ids[idx]),
                str(refs[idx]),
                str(alts[idx]),
                ".",
                "PASS",
                ".",
                "GT",
                *[str(gt) for gt in gt_row],
            ]
            handle.write("\t".join(fields))
            handle.write("\n")


def _reference_logistic_from_dosage(g: np.ndarray, y: np.ndarray) -> Optional[Tuple[float, float, float]]:
    if g.size == 0:
        return None
    if int(np.sum(y)) == 0 or int(np.sum(y)) == y.size:
        return None
    if np.all(g == g[0]):
        return None

    x_vals = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    n = np.array([(g == 0).sum(), (g == 1).sum(), (g == 2).sum()], dtype=np.float64)
    c = np.array(
        [y[g == 0].sum(), y[g == 1].sum(), y[g == 2].sum()],
        dtype=np.float64,
    )

    prevalence = np.clip(float(np.mean(y)), 1e-6, 1.0 - 1e-6)
    init = np.array([np.log(prevalence / (1.0 - prevalence)), 0.0], dtype=np.float64)

    def neg_loglik(beta: np.ndarray) -> float:
        eta = beta[0] + beta[1] * x_vals
        mu = np.clip(expit(eta), 1e-12, 1.0 - 1e-12)
        ll = np.sum(c * np.log(mu) + (n - c) * np.log(1.0 - mu))
        return float(-ll)

    def grad(beta: np.ndarray) -> np.ndarray:
        eta = beta[0] + beta[1] * x_vals
        mu = expit(eta)
        diff = c - n * mu
        return np.array([-np.sum(diff), -np.sum(diff * x_vals)], dtype=np.float64)

    res = minimize(
        neg_loglik,
        init,
        jac=grad,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 400},
    )
    if (not res.success) or (not np.all(np.isfinite(res.x))):
        return None

    beta0 = float(res.x[0])
    beta = float(res.x[1])
    mu = np.clip(expit(beta0 + beta * x_vals), 1e-12, 1.0 - 1e-12)
    w = n * mu * (1.0 - mu)
    i00 = float(np.sum(w))
    i01 = float(np.sum(w * x_vals))
    i11 = float(np.sum(w * x_vals * x_vals))
    det = i00 * i11 - i01 * i01
    if det <= 1e-12:
        return None
    se2 = float((i00 / det))
    if (not np.isfinite(se2)) or se2 <= 0.0:
        return None
    se = float(np.sqrt(se2))
    z = float(beta / se)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return beta, z, p


def _reference_linear_with_covariates(
    g: np.ndarray,
    y: np.ndarray,
    covar: np.ndarray,
) -> Optional[Tuple[float, float, float]]:
    if g.size < (covar.shape[1] + 3):
        return None
    if np.all(g == g[0]):
        return None

    x = np.column_stack([np.ones(g.size, dtype=np.float64), g.astype(np.float64, copy=False), covar])
    y_f = y.astype(np.float64, copy=False)
    try:
        beta_hat, _, rank, _ = np.linalg.lstsq(x, y_f, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < x.shape[1]:
        return None

    dof = g.size - x.shape[1]
    if dof <= 0:
        return None
    residuals = y_f - x @ beta_hat
    sse = float(np.sum(residuals * residuals))
    mse = sse / float(dof)
    try:
        xtx_inv = np.linalg.inv(x.T @ x)
    except np.linalg.LinAlgError:
        return None
    se2 = float(mse * xtx_inv[1, 1])
    if se2 <= 0.0 or not np.isfinite(se2):
        return None
    se = float(np.sqrt(se2))
    t_stat = float(beta_hat[1] / se)
    p = float(2.0 * stats.t.sf(np.abs(t_stat), df=dof))
    return float(beta_hat[1]), t_stat, p


def _build_synthetic_gwas(
    n_samples: int,
    n_variants: int,
    seed: int,
) -> Tuple[Sequence[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sample_ids = [f"s{i}" for i in range(n_samples)]

    maf = rng.uniform(0.08, 0.42, size=n_variants)
    dosage = np.empty((n_variants, n_samples), dtype=np.int8)
    for vidx in range(n_variants):
        while True:
            g = rng.binomial(2, maf[vidx], size=n_samples).astype(np.int8)
            if np.unique(g).size > 1:
                dosage[vidx] = g
                break

    chromosomes = np.array([(vidx % 2) + 1 for vidx in range(n_variants)], dtype=object)
    positions = np.arange(1, n_variants + 1, dtype=np.int64) * 10_000
    variant_ids = np.array([f"rs{vidx + 1}" for vidx in range(n_variants)], dtype=object)
    refs = np.array(["A" if vidx % 2 == 0 else "C" for vidx in range(n_variants)], dtype=object)
    alts = np.array(["G" if vidx % 2 == 0 else "T" for vidx in range(n_variants)], dtype=object)
    return sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts


def test_gwas_binary_matches_reference_logistic(tmp_path: Path):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=160,
        n_variants=40,
        seed=303,
    )
    rng = np.random.default_rng(304)

    linpred = (
        -0.35
        + 0.55 * dosage[2].astype(np.float64)
        - 0.45 * dosage[11].astype(np.float64)
        + 0.30 * dosage[19].astype(np.float64)
    )
    prob = expit(linpred)
    y_binary = rng.binomial(1, prob).astype(np.int8)
    assert int(np.sum(y_binary)) > 0
    assert int(np.sum(y_binary)) < y_binary.size

    vcf_path = tmp_path / "toy.vcf"
    phe_path = tmp_path / "toy.phe"
    _write_vcf(vcf_path, sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    _write_binary_phe(phe_path, sample_ids, y_binary)

    results = run_gwas(
        phe_path=phe_path,
        snp_path=vcf_path,
        results_path=tmp_path / "out",
        phe_id="toy",
        batch_size=7,
        memory=2048,
    ).copy()
    results = results[(results["ERRCODE"] == ".") & (results["TEST"] == "ADD")].copy()
    results["BETA"] = pd.to_numeric(results["BETA"], errors="coerce")
    results["Z_STAT"] = pd.to_numeric(results["Z_STAT"], errors="coerce")
    results["P"] = pd.to_numeric(results["P"], errors="coerce")
    results = results.dropna(subset=["BETA", "Z_STAT", "P"])

    reference_rows = []
    for vidx in range(dosage.shape[0]):
        ref = _reference_logistic_from_dosage(dosage[vidx], y_binary)
        if ref is None:
            continue
        beta, z_stat, p_val = ref
        reference_rows.append(
            {
                "ID": str(variant_ids[vidx]),
                "BETA_ref": beta,
                "Z_ref": z_stat,
                "P_ref": p_val,
            }
        )
    reference = pd.DataFrame(reference_rows)
    merged = results.merge(reference, on="ID", how="inner")

    assert not merged.empty
    np.testing.assert_allclose(merged["BETA"].to_numpy(), merged["BETA_ref"].to_numpy(), rtol=2e-3, atol=2e-4)
    np.testing.assert_allclose(merged["Z_STAT"].to_numpy(), merged["Z_ref"].to_numpy(), rtol=2e-3, atol=2e-4)
    np.testing.assert_allclose(merged["P"].to_numpy(), merged["P_ref"].to_numpy(), rtol=3e-2, atol=1e-8)


def test_gwas_quantitative_covariates_matches_reference(tmp_path: Path):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=150,
        n_variants=36,
        seed=404,
    )
    rng = np.random.default_rng(405)

    covar_names = ["PC1", "PC2", "AGE"]
    covar_matrix = rng.normal(size=(len(sample_ids), len(covar_names))).astype(np.float64)
    y = (
        0.65 * dosage[4].astype(np.float64)
        - 0.45 * dosage[13].astype(np.float64)
        + 0.55 * covar_matrix[:, 0]
        - 0.35 * covar_matrix[:, 1]
        + rng.normal(scale=0.9, size=len(sample_ids))
    )

    vcf_path = tmp_path / "toy_quant.vcf"
    phe_path = tmp_path / "toy_quant.phe"
    covar_path = tmp_path / "toy_quant.covar"
    _write_vcf(vcf_path, sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    _write_quantitative_phe(phe_path, sample_ids, y)
    _write_covar(covar_path, sample_ids, covar_names, covar_matrix)

    results = run_gwas(
        phe_path=phe_path,
        snp_path=vcf_path,
        results_path=tmp_path / "out_quant",
        phe_id="toy",
        batch_size=6,
        memory=2048,
        covar_path=covar_path,
        covar_col_nums="1-3",
        ci=0.95,
        adjust=True,
    ).copy()
    assert "L95" in results.columns
    assert "U95" in results.columns
    assert "BONF" in results.columns
    assert "FDR_BH" in results.columns

    results = results[results["ERRCODE"] == "."].copy()
    results["BETA"] = pd.to_numeric(results["BETA"], errors="coerce")
    results["T_STAT"] = pd.to_numeric(results["T_STAT"], errors="coerce")
    results["P"] = pd.to_numeric(results["P"], errors="coerce")
    results = results.dropna(subset=["BETA", "T_STAT", "P"])

    reference_rows = []
    for vidx in range(dosage.shape[0]):
        ref = _reference_linear_with_covariates(dosage[vidx], y, covar_matrix)
        if ref is None:
            continue
        beta, t_stat, p_val = ref
        reference_rows.append(
            {
                "ID": str(variant_ids[vidx]),
                "BETA_ref": beta,
                "T_ref": t_stat,
                "P_ref": p_val,
            }
        )
    reference = pd.DataFrame(reference_rows)
    merged = results.merge(reference, on="ID", how="inner")

    assert not merged.empty
    np.testing.assert_allclose(merged["BETA"].to_numpy(), merged["BETA_ref"].to_numpy(), rtol=2e-3, atol=2e-4)
    np.testing.assert_allclose(merged["T_STAT"].to_numpy(), merged["T_ref"].to_numpy(), rtol=2e-3, atol=2e-4)
    np.testing.assert_allclose(merged["P"].to_numpy(), merged["P_ref"].to_numpy(), rtol=3e-2, atol=1e-8)


@pytest.mark.parametrize("perturbation", [0.0, 1e-8], ids=["exact", "nearly-exact"])
def test_gwas_distinguishes_exact_fit_from_small_residuals(tmp_path: Path, perturbation: float):
    dosage = np.array([[0, 0, 1, 1, 2]], dtype=np.int8)
    samples = [f"s{i}" for i in range(dosage.shape[1])]
    y = 10.0 + 2.0 * dosage[0]
    y[-1] += perturbation
    snpobj = _make_snpobj_from_dosage(samples, dosage, ["1"], [100], ["v1"], ["A"], ["G"])

    observed = run_gwas(
        phe_path=PhenotypeObject(samples, y, phenotype_name="toy", quantitative=True),
        snp_path=snpobj,
        results_path=tmp_path / "linear_fit.tsv.gz",
        batch_size=1,
    ).iloc[0]

    if perturbation == 0.0:
        assert observed["ERRCODE"] == "DEGENERATE"
        assert np.isnan(observed["P"])
    else:
        assert observed["ERRCODE"] == "."
        assert 0.0 < observed["P"] < 1e-20
        assert observed["BETA"] == pytest.approx(2.0)


def test_logistic_gwas_with_many_covariates_respects_memory_budget(tmp_path: Path):
    rng = np.random.default_rng(118)
    n_samples = 3_000
    samples = [f"s{i}" for i in range(n_samples)]
    dosage = rng.integers(0, 3, size=(1, n_samples), dtype=np.int8)
    covar = rng.standard_normal((n_samples, 120))
    y = rng.binomial(1, expit(-0.3 + 0.35 * dosage[0] + 0.45 * covar[:, 0]))
    snpobj = _make_snpobj_from_dosage(samples, dosage, ["1"], [100], ["v1"], ["A"], ["G"])

    observed = run_gwas(
        phe_path=PhenotypeObject(samples, y, phenotype_name="toy", quantitative=False),
        snp_path=snpobj,
        results_path=tmp_path / "covar_memory.tsv.gz",
        covar=CovariateObject(samples, covar),
        batch_size=1,
        memory=64,
    )

    assert observed["TEST"].tolist() == ["ADD"]
    assert observed["ERRCODE"].tolist() == ["."]
    assert observed["OBS_CT"].tolist() == [n_samples]
    assert np.isfinite(observed["BETA"]).all()
    assert np.isfinite(observed["P"]).all()


@pytest.mark.parametrize("n_covar", [46, 4096], ids=["no-residual-df", "wide-design"])
def test_logistic_gwas_skips_covariate_pairs_with_too_few_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_covar: int,
):
    n_samples = 48
    samples = [f"s{i}" for i in range(n_samples)]
    dosage = (np.arange(n_samples, dtype=np.int8) % 3)[None, :]
    y = np.arange(n_samples) % 2
    covar = np.random.default_rng(119).standard_normal((n_samples, n_covar))
    snpobj = _make_snpobj_from_dosage(samples, dosage, ["1"], [100], ["v1"], ["A"], ["G"])

    triu_indices = np.triu_indices

    def check_triu_indices(n, *args, **kwargs):
        assert n != n_covar + 1, "Covariate pairs should only be built for a fit with residual degrees of freedom"
        return triu_indices(n, *args, **kwargs)

    monkeypatch.setattr(np, "triu_indices", check_triu_indices)
    observed = run_gwas(
        phe_path=PhenotypeObject(samples, y, phenotype_name="toy", quantitative=False),
        snp_path=snpobj,
        results_path=tmp_path / "insufficient_observations.tsv.gz",
        covar=CovariateObject(samples, covar),
        batch_size=1,
        memory=64,
    )

    assert observed["TEST"].tolist() == ["ADD"]
    assert observed["ERRCODE"].tolist() == ["NO_OBS"]
    assert observed["OBS_CT"].tolist() == [n_samples]
    assert observed["P"].isna().all()


def test_gwas_accepts_in_memory_covariate_object(tmp_path: Path):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=90,
        n_variants=16,
        seed=353,
    )
    rng = np.random.default_rng(354)
    covar_names = ["PC1", "PC2", "AGE"]
    covar_matrix = rng.normal(size=(len(sample_ids), len(covar_names))).astype(np.float64)
    y = (
        2.0
        + 0.50 * dosage[3].astype(np.float64)
        + 0.35 * covar_matrix[:, 0]
        - 0.20 * covar_matrix[:, 2]
        + rng.normal(0.0, 0.8, size=len(sample_ids))
    )
    snpobj = _make_snpobj_from_dosage(sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    phenotype = PhenotypeObject(sample_ids, y, phenotype_name="PHENO", quantitative=True)
    covariates = CovariateObject(sample_ids, covar_matrix, covariate_names=covar_names)

    covar_path = tmp_path / "toy.covar"
    _write_covar(covar_path, sample_ids, covar_names, covar_matrix)

    from_path = run_gwas(
        phe_path=phenotype,
        snp_path=snpobj,
        results_path=tmp_path / "path.tsv.gz",
        quantitative=True,
        covar_path=covar_path,
        covar_col_nums="1,3",
        covar_variance_standardize=True,
        return_results=True,
    ).sort_values("ID").reset_index(drop=True)
    from_object = run_gwas(
        phe_path=phenotype,
        snp_path=snpobj,
        results_path=tmp_path / "object.tsv.gz",
        quantitative=True,
        covar=covariates,
        covar_col_nums="1,3",
        covar_variance_standardize=True,
        return_results=True,
    ).sort_values("ID").reset_index(drop=True)

    numeric_cols = ["BETA", "SE", "T_STAT", "P"]
    np.testing.assert_allclose(
        from_object[numeric_cols].to_numpy(),
        from_path[numeric_cols].to_numpy(),
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )
    assert from_object["ERRCODE"].tolist() == from_path["ERRCODE"].tolist()


@pytest.mark.parametrize("ext", ["bed", "pgen"])
def test_gwas_bed_and_pgen_match_vcf_results(tmp_path: Path, ext: str):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=96,
        n_variants=28,
        seed=501,
    )
    rng = np.random.default_rng(502)
    linpred = -0.25 + 0.7 * dosage[5].astype(np.float64) - 0.5 * dosage[17].astype(np.float64)
    y_binary = rng.binomial(1, expit(linpred)).astype(np.int8)
    assert 0 < int(np.sum(y_binary)) < y_binary.size

    vcf_path = tmp_path / "toy.vcf"
    phe_path = tmp_path / "toy.phe"
    _write_vcf(vcf_path, sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    _write_binary_phe(phe_path, sample_ids, y_binary)

    snpobj = _make_snpobj_from_dosage(sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    if ext == "bed":
        snp_path = tmp_path / "toy.bed"
        snpobj.save_bed(snp_path)
    else:
        snp_path = tmp_path / "toy.pgen"
        snpobj.save_pgen(snp_path)

    baseline = run_gwas(
        phe_path=phe_path,
        snp_path=vcf_path,
        results_path=tmp_path / "out_vcf",
        phe_id="toy",
        batch_size=6,
        memory=2048,
    ).copy()
    alt_input = run_gwas(
        phe_path=phe_path,
        snp_path=snp_path,
        results_path=tmp_path / f"out_{ext}",
        phe_id="toy",
        batch_size=6,
        memory=2048,
    ).copy()

    key_cols = ["#CHROM", "POS", "END", "ID", "TEST", "ERRCODE"]
    num_cols = ["BETA", "OR", "LOG(OR)_SE", "Z_STAT", "P"]
    for col in ("POS", "END"):
        baseline[col] = pd.to_numeric(baseline[col], errors="coerce").astype(int)
        alt_input[col] = pd.to_numeric(alt_input[col], errors="coerce").astype(int)
    baseline["#CHROM"] = baseline["#CHROM"].astype(str)
    alt_input["#CHROM"] = alt_input["#CHROM"].astype(str)
    for col in num_cols:
        baseline[col] = pd.to_numeric(baseline[col], errors="coerce")
        alt_input[col] = pd.to_numeric(alt_input[col], errors="coerce")

    baseline = baseline.sort_values(key_cols).reset_index(drop=True)
    alt_input = alt_input.sort_values(key_cols).reset_index(drop=True)
    assert len(baseline) == len(alt_input)
    np.testing.assert_allclose(
        baseline[num_cols].to_numpy(),
        alt_input[num_cols].to_numpy(),
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )


@pytest.mark.parametrize("as_list", [False, True])
def test_gwas_accepts_in_memory_phenotype_and_snp_objects(tmp_path: Path, as_list):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=96,
        n_variants=28,
        seed=551,
    )
    rng = np.random.default_rng(552)
    linpred = -0.2 + 0.6 * dosage[4].astype(np.float64) - 0.45 * dosage[16].astype(np.float64)
    y_binary = rng.binomial(1, expit(linpred)).astype(np.int8)
    assert 0 < int(np.sum(y_binary)) < y_binary.size

    vcf_path = tmp_path / "toy.vcf"
    phe_path = tmp_path / "toy.phe"
    _write_vcf(vcf_path, sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    _write_binary_phe(phe_path, sample_ids, y_binary)

    baseline = run_gwas(
        phe_path=phe_path,
        snp_path=vcf_path,
        results_path=tmp_path / "out_path",
        phe_id="toy",
        batch_size=6,
        memory=2048,
    ).copy()

    phen = PhenotypeObject(sample_ids, y_binary, phenotype_name="toy")
    snpobj = _make_snpobj_from_dosage(sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    if as_list:
        snpobj.genotypes = snpobj.genotypes.tolist()
    in_memory = run_gwas(
        phe_path=phen,
        snp_path=snpobj,
        results_path=tmp_path / "out_memory",
        batch_size=6,
        memory=2048,
    ).copy()

    key_cols = ["#CHROM", "POS", "END", "ID", "TEST", "ERRCODE"]
    num_cols = ["BETA", "OR", "LOG(OR)_SE", "Z_STAT", "P"]
    for frame in (baseline, in_memory):
        for col in ("POS", "END"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(int)
        frame["#CHROM"] = frame["#CHROM"].astype(str)
        for col in num_cols:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

    baseline = baseline.sort_values(key_cols).reset_index(drop=True)
    in_memory = in_memory.sort_values(key_cols).reset_index(drop=True)
    assert len(baseline) == len(in_memory)
    np.testing.assert_allclose(
        baseline[num_cols].to_numpy(),
        in_memory[num_cols].to_numpy(),
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )


def test_gwas_keep_remove_filtering_matches_prefiltered_inputs(tmp_path: Path):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=110,
        n_variants=24,
        seed=610,
    )
    rng = np.random.default_rng(611)
    y_binary = rng.binomial(
        1,
        expit(-0.15 + 0.55 * dosage[3].astype(np.float64) - 0.35 * dosage[12].astype(np.float64)),
    ).astype(np.int8)
    assert 0 < int(np.sum(y_binary)) < y_binary.size

    covar = rng.normal(size=(len(sample_ids), 2)).astype(np.float64)
    covar_names = ["PC1", "PC2"]

    vcf_path = tmp_path / "toy.vcf"
    phe_path = tmp_path / "toy.phe"
    covar_path = tmp_path / "toy.covar"
    keep_path = tmp_path / "keep.txt"
    remove_path = tmp_path / "remove.txt"
    _write_vcf(vcf_path, sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    _write_binary_phe(phe_path, sample_ids, y_binary)
    _write_covar(covar_path, sample_ids, covar_names, covar)

    keep_ids = sample_ids[:84]
    remove_ids = sample_ids[26:36]
    expected_ids = set(keep_ids) - set(remove_ids)
    _write_sample_list(keep_path, keep_ids)
    _write_sample_list(remove_path, remove_ids)

    filtered = run_gwas(
        phe_path=phe_path,
        snp_path=vcf_path,
        results_path=tmp_path / "out_filtered",
        phe_id="toy",
        batch_size=8,
        memory=2048,
        covar_path=covar_path,
        keep_path=keep_path,
        remove_path=remove_path,
    ).copy()
    obs_ct_vals = pd.to_numeric(filtered["OBS_CT"], errors="coerce").dropna().unique().tolist()
    assert obs_ct_vals == [len(expected_ids)]

    id_to_y = {sid: int(val) for sid, val in zip(sample_ids, y_binary)}
    prefiltered_ids = [sid for sid in sample_ids if sid in expected_ids]
    prefiltered_y = np.asarray([id_to_y[sid] for sid in prefiltered_ids], dtype=np.int8)
    phe_pref_path = tmp_path / "pref.phe"
    _write_binary_phe(phe_pref_path, prefiltered_ids, prefiltered_y)

    reference = run_gwas(
        phe_path=phe_pref_path,
        snp_path=vcf_path,
        results_path=tmp_path / "out_reference",
        phe_id="toy",
        batch_size=8,
        memory=2048,
        covar_path=covar_path,
    ).copy()

    key_cols = ["#CHROM", "POS", "END", "ID", "TEST", "ERRCODE"]
    num_cols = ["BETA", "OR", "LOG(OR)_SE", "Z_STAT", "P"]
    for col in ("POS", "END"):
        filtered[col] = pd.to_numeric(filtered[col], errors="coerce").astype(int)
        reference[col] = pd.to_numeric(reference[col], errors="coerce").astype(int)
    filtered["#CHROM"] = filtered["#CHROM"].astype(str)
    reference["#CHROM"] = reference["#CHROM"].astype(str)
    for col in num_cols:
        filtered[col] = pd.to_numeric(filtered[col], errors="coerce")
        reference[col] = pd.to_numeric(reference[col], errors="coerce")

    filtered = filtered.sort_values(key_cols).reset_index(drop=True)
    reference = reference.sort_values(key_cols).reset_index(drop=True)
    assert len(filtered) == len(reference)
    np.testing.assert_allclose(
        filtered[num_cols].to_numpy(),
        reference[num_cols].to_numpy(),
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )


def test_gwas_selects_requested_phenotype_from_multi_phenotype_file(tmp_path: Path):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=96,
        n_variants=20,
        seed=640,
    )
    rng = np.random.default_rng(641)
    y1 = rng.binomial(
        1,
        expit(-0.25 + 0.70 * dosage[2].astype(np.float64) - 0.25 * dosage[9].astype(np.float64)),
    ).astype(np.int8)
    y2 = rng.binomial(
        1,
        expit(0.15 - 0.60 * dosage[5].astype(np.float64) + 0.45 * dosage[13].astype(np.float64)),
    ).astype(np.int8)

    vcf_path = tmp_path / "toy.vcf"
    phe_multi = tmp_path / "toy_multi.phe"
    phe_single = tmp_path / "toy_single.phe"
    _write_vcf(vcf_path, sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    _write_multi_phe(phe_multi, sample_ids, ["Y1", "Y2"], [y1, y2])
    _write_binary_phe(phe_single, sample_ids, y2)

    selected = run_gwas(
        phe_path=phe_multi,
        snp_path=vcf_path,
        results_path=tmp_path / "out_selected",
        phe_id="Y2",
        batch_size=6,
        memory=2048,
    ).copy()
    reference = run_gwas(
        phe_path=phe_single,
        snp_path=vcf_path,
        results_path=tmp_path / "out_reference",
        phe_id="toy",
        batch_size=6,
        memory=2048,
    ).copy()

    key_cols = ["#CHROM", "POS", "END", "ID", "TEST", "ERRCODE"]
    num_cols = ["BETA", "OR", "LOG(OR)_SE", "Z_STAT", "P"]
    for col in ("POS", "END"):
        selected[col] = pd.to_numeric(selected[col], errors="coerce").astype(int)
        reference[col] = pd.to_numeric(reference[col], errors="coerce").astype(int)
    selected["#CHROM"] = selected["#CHROM"].astype(str)
    reference["#CHROM"] = reference["#CHROM"].astype(str)
    for col in num_cols:
        selected[col] = pd.to_numeric(selected[col], errors="coerce")
        reference[col] = pd.to_numeric(reference[col], errors="coerce")

    selected = selected.sort_values(key_cols).reset_index(drop=True)
    reference = reference.sort_values(key_cols).reset_index(drop=True)
    assert len(selected) == len(reference)
    np.testing.assert_allclose(
        selected[num_cols].to_numpy(),
        reference[num_cols].to_numpy(),
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )


def test_gwas_errors_when_requested_phenotype_missing_from_multi_phenotype_file(tmp_path: Path):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=20,
        n_variants=8,
        seed=650,
    )
    y1 = np.array([0, 1] * 10, dtype=np.int8)
    y2 = np.array([1, 0] * 10, dtype=np.int8)

    vcf_path = tmp_path / "toy.vcf"
    phe_multi = tmp_path / "toy_multi.phe"
    _write_vcf(vcf_path, sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    _write_multi_phe(phe_multi, sample_ids, ["Y1", "Y2"], [y1, y2])

    with pytest.raises(ValueError, match="Phenotype column 'toy' not found"):
        run_gwas(
            phe_path=phe_multi,
            snp_path=vcf_path,
            results_path=tmp_path / "out",
            phe_id="toy",
            batch_size=4,
            memory=2048,
        )


def test_gwas_variant_exclusion_matches_prefiltered_variants(tmp_path: Path):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=102,
        n_variants=28,
        seed=660,
    )
    rng = np.random.default_rng(661)
    y_binary = rng.binomial(
        1,
        expit(-0.18 + 0.52 * dosage[4].astype(np.float64) - 0.31 * dosage[15].astype(np.float64)),
    ).astype(np.int8)

    vcf_path = tmp_path / "toy.vcf"
    phe_path = tmp_path / "toy.phe"
    exclude_path = tmp_path / "exclude.txt"
    _write_vcf(vcf_path, sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    _write_binary_phe(phe_path, sample_ids, y_binary)

    excluded_indices = [3, 11, 19]
    selectors = [
        str(variant_ids[excluded_indices[0]]),
        f"{chromosomes[excluded_indices[1]]}:{int(positions[excluded_indices[1]])}",
        str(int(positions[excluded_indices[2]])),
    ]
    _write_variant_list(exclude_path, selectors)

    filtered = run_gwas(
        phe_path=phe_path,
        snp_path=vcf_path,
        results_path=tmp_path / "out_filtered",
        phe_id="toy",
        batch_size=7,
        memory=2048,
        exclude_path=exclude_path,
    ).copy()

    keep_mask = np.ones(len(variant_ids), dtype=bool)
    keep_mask[excluded_indices] = False
    vcf_prefiltered = tmp_path / "toy_prefiltered.vcf"
    _write_vcf(
        vcf_prefiltered,
        sample_ids,
        dosage[keep_mask],
        np.asarray(chromosomes, dtype=object)[keep_mask],
        np.asarray(positions, dtype=np.int64)[keep_mask],
        np.asarray(variant_ids, dtype=object)[keep_mask],
        np.asarray(refs, dtype=object)[keep_mask],
        np.asarray(alts, dtype=object)[keep_mask],
    )

    reference = run_gwas(
        phe_path=phe_path,
        snp_path=vcf_prefiltered,
        results_path=tmp_path / "out_reference",
        phe_id="toy",
        batch_size=7,
        memory=2048,
    ).copy()

    key_cols = ["#CHROM", "POS", "END", "ID", "TEST", "ERRCODE"]
    num_cols = ["BETA", "OR", "LOG(OR)_SE", "Z_STAT", "P"]
    for col in ("POS", "END"):
        filtered[col] = pd.to_numeric(filtered[col], errors="coerce").astype(int)
        reference[col] = pd.to_numeric(reference[col], errors="coerce").astype(int)
    filtered["#CHROM"] = filtered["#CHROM"].astype(str)
    reference["#CHROM"] = reference["#CHROM"].astype(str)
    for col in num_cols:
        filtered[col] = pd.to_numeric(filtered[col], errors="coerce")
        reference[col] = pd.to_numeric(reference[col], errors="coerce")

    filtered = filtered.sort_values(key_cols).reset_index(drop=True)
    reference = reference.sort_values(key_cols).reset_index(drop=True)
    assert len(filtered) == len(reference)
    np.testing.assert_allclose(
        filtered[num_cols].to_numpy(),
        reference[num_cols].to_numpy(),
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )


def test_gwas_ci_columns_logistic_and_quantitative(tmp_path: Path):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=100,
        n_variants=30,
        seed=712,
    )
    rng = np.random.default_rng(713)

    y_binary = rng.binomial(
        1,
        expit(-0.2 + 0.6 * dosage[1].astype(np.float64) - 0.45 * dosage[7].astype(np.float64)),
    ).astype(np.int8)
    vcf_bin = tmp_path / "bin.vcf"
    phe_bin = tmp_path / "bin.phe"
    _write_vcf(vcf_bin, sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    _write_binary_phe(phe_bin, sample_ids, y_binary)

    logistic = run_gwas(
        phe_path=phe_bin,
        snp_path=vcf_bin,
        results_path=tmp_path / "out_bin",
        phe_id="toy",
        batch_size=5,
        memory=2048,
        ci=0.95,
    ).copy()
    assert "L95" in logistic.columns
    assert "U95" in logistic.columns
    logistic["BETA"] = pd.to_numeric(logistic["BETA"], errors="coerce")
    logistic["LOG(OR)_SE"] = pd.to_numeric(logistic["LOG(OR)_SE"], errors="coerce")
    logistic["L95"] = pd.to_numeric(logistic["L95"], errors="coerce")
    logistic["U95"] = pd.to_numeric(logistic["U95"], errors="coerce")
    mask = np.isfinite(logistic["BETA"]) & np.isfinite(logistic["LOG(OR)_SE"])
    z_crit = stats.norm.ppf(0.975)
    expected_l = np.exp(logistic.loc[mask, "BETA"] - z_crit * logistic.loc[mask, "LOG(OR)_SE"])
    expected_u = np.exp(logistic.loc[mask, "BETA"] + z_crit * logistic.loc[mask, "LOG(OR)_SE"])
    np.testing.assert_allclose(logistic.loc[mask, "L95"].to_numpy(), expected_l.to_numpy(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(logistic.loc[mask, "U95"].to_numpy(), expected_u.to_numpy(), rtol=1e-10, atol=1e-12)

    covar_names = ["PC1", "PC2", "AGE"]
    covar = rng.normal(size=(len(sample_ids), 3)).astype(np.float64)
    y_quant = (
        0.5 * dosage[4].astype(np.float64)
        - 0.4 * dosage[16].astype(np.float64)
        + 0.45 * covar[:, 0]
        - 0.3 * covar[:, 1]
        + rng.normal(scale=0.8, size=len(sample_ids))
    )
    phe_q = tmp_path / "quant.phe"
    covar_q = tmp_path / "quant.covar"
    _write_quantitative_phe(phe_q, sample_ids, y_quant)
    _write_covar(covar_q, sample_ids, covar_names, covar)

    linear = run_gwas(
        phe_path=phe_q,
        snp_path=vcf_bin,
        results_path=tmp_path / "out_quant",
        phe_id="toy",
        batch_size=5,
        memory=2048,
        covar_path=covar_q,
        ci=0.95,
    ).copy()
    assert "L95" in linear.columns
    assert "U95" in linear.columns
    linear["BETA"] = pd.to_numeric(linear["BETA"], errors="coerce")
    linear["SE"] = pd.to_numeric(linear["SE"], errors="coerce")
    linear["L95"] = pd.to_numeric(linear["L95"], errors="coerce")
    linear["U95"] = pd.to_numeric(linear["U95"], errors="coerce")
    mask = np.isfinite(linear["BETA"]) & np.isfinite(linear["SE"])
    obs_ct = int(pd.to_numeric(linear["OBS_CT"], errors="coerce").dropna().iloc[0])
    df = obs_ct - (2 + covar.shape[1])
    t_crit = stats.t.ppf(0.975, df=df)
    expected_l = linear.loc[mask, "BETA"] - t_crit * linear.loc[mask, "SE"]
    expected_u = linear.loc[mask, "BETA"] + t_crit * linear.loc[mask, "SE"]
    np.testing.assert_allclose(linear.loc[mask, "L95"].to_numpy(), expected_l.to_numpy(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(linear.loc[mask, "U95"].to_numpy(), expected_u.to_numpy(), rtol=1e-10, atol=1e-12)


def test_gwas_adjustment_columns_match_reference(tmp_path: Path):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=94,
        n_variants=22,
        seed=815,
    )
    rng = np.random.default_rng(816)
    y_binary = rng.binomial(
        1,
        expit(-0.22 + 0.62 * dosage[2].astype(np.float64) - 0.28 * dosage[14].astype(np.float64)),
    ).astype(np.int8)
    vcf_path = tmp_path / "toy.vcf"
    phe_path = tmp_path / "toy.phe"
    _write_vcf(vcf_path, sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    _write_binary_phe(phe_path, sample_ids, y_binary)

    adjusted = run_gwas(
        phe_path=phe_path,
        snp_path=vcf_path,
        results_path=tmp_path / "out",
        phe_id="toy",
        batch_size=7,
        memory=2048,
        adjust=True,
    ).copy()

    assert "BONF" in adjusted.columns
    assert "FDR_BH" in adjusted.columns
    p = pd.to_numeric(adjusted["P"], errors="coerce").to_numpy(dtype=float)
    bonf = pd.to_numeric(adjusted["BONF"], errors="coerce").to_numpy(dtype=float)
    fdr = pd.to_numeric(adjusted["FDR_BH"], errors="coerce").to_numpy(dtype=float)

    valid = np.isfinite(p) & (p >= 0.0) & (p <= 1.0)
    m = int(np.sum(valid))
    bonf_ref = np.full_like(p, np.nan, dtype=float)
    fdr_ref = np.full_like(p, np.nan, dtype=float)
    if m > 0:
        p_valid = p[valid]
        bonf_ref[valid] = np.minimum(p_valid * m, 1.0)
        order = np.argsort(p_valid, kind="mergesort")
        sorted_p = p_valid[order]
        ranks = np.arange(1, m + 1, dtype=float)
        bh = sorted_p * (m / ranks)
        bh = np.minimum.accumulate(bh[::-1])[::-1]
        bh = np.clip(bh, 0.0, 1.0)
        fdr_valid = np.empty(m, dtype=float)
        fdr_valid[order] = bh
        fdr_ref[valid] = fdr_valid

    np.testing.assert_allclose(bonf, bonf_ref, rtol=0.0, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(fdr, fdr_ref, rtol=0.0, atol=0.0, equal_nan=True)


def test_gwas_errors_on_missing_genotypes(tmp_path: Path):
    sample_ids = ["s0", "s1", "s2"]
    gt_rows = [
        ["0|0", "0|1", "./."],
        ["0|1", "1|1", "0|0"],
    ]
    chromosomes = [1, 1]
    positions = [100, 200]
    variant_ids = ["rs1", "rs2"]
    refs = ["A", "C"]
    alts = ["G", "T"]
    vcf_path = tmp_path / "missing.vcf"
    phe_path = tmp_path / "missing.phe"
    _write_raw_gt_vcf(vcf_path, sample_ids, gt_rows, chromosomes, positions, variant_ids, refs, alts)
    _write_binary_phe(phe_path, sample_ids, np.array([0, 1, 0], dtype=np.int8))

    with pytest.raises(ValueError, match="requires diploid dosages encoded as 0/1/2"):
        run_gwas(
            phe_path=phe_path,
            snp_path=vcf_path,
            results_path=tmp_path / "out",
            phe_id="toy",
            batch_size=4,
            memory=2048,
        )


@pytest.mark.parametrize(
    "genotypes",
    [
        np.array([[0.9, 1.0]]),
        np.array([[[1, -1], [0, 0]]], dtype=np.int8),
        np.array([[[0, 2], [0, 0]]], dtype=np.int8),
    ],
)
def test_gwas_rejects_invalid_calls_before_dosage_conversion(genotypes):
    with pytest.raises(ValueError, match="requires diploid dosages encoded as 0/1/2"):
        _extract_chunk_arrays({"genotypes": genotypes}, variant_offset=0)


def test_gwas_rejects_multiallelic_variant_metadata():
    chunk = {
        "genotypes": np.array([[0, 1]], dtype=np.int8),
        "variants_alt": np.array(["G,T"], dtype=object),
    }

    with pytest.raises(ValueError, match="only biallelic variants"):
        _extract_chunk_arrays(chunk, variant_offset=0)


def test_gwas_errors_when_no_sample_overlap(tmp_path: Path):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=8,
        n_variants=4,
        seed=910,
    )
    vcf_path = tmp_path / "toy.vcf"
    phe_path = tmp_path / "toy.phe"
    _write_vcf(vcf_path, sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    other_ids = [f"x{i}" for i in range(8)]
    _write_binary_phe(phe_path, other_ids, np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int8))

    with pytest.raises(ValueError, match="No overlapping samples between phenotype and SNP input"):
        run_gwas(
            phe_path=phe_path,
            snp_path=vcf_path,
            results_path=tmp_path / "out",
            phe_id="toy",
            batch_size=4,
            memory=2048,
        )


@pytest.mark.parametrize(
    "keep_ids, expected_error",
    [
        (["s2", "s3"], "No controls after SNP/PHE sample intersection"),
        (["s0", "s1"], "No cases after SNP/PHE sample intersection"),
    ],
)
def test_gwas_errors_for_case_control_collapse_after_filtering(
    tmp_path: Path, keep_ids: Sequence[str], expected_error: str
):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=4,
        n_variants=4,
        seed=915,
    )
    y_binary = np.array([0, 0, 1, 1], dtype=np.int8)
    vcf_path = tmp_path / "toy.vcf"
    phe_path = tmp_path / "toy.phe"
    keep_path = tmp_path / "keep.txt"
    _write_vcf(vcf_path, sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)
    _write_binary_phe(phe_path, sample_ids, y_binary)
    _write_sample_list(keep_path, keep_ids)

    with pytest.raises(ValueError, match=expected_error):
        run_gwas(
            phe_path=phe_path,
            snp_path=vcf_path,
            results_path=tmp_path / "out",
            phe_id="toy",
            batch_size=4,
            memory=2048,
            keep_path=keep_path,
        )


def test_gwas_alignment_is_invariant_to_phenotype_and_covar_order(tmp_path: Path):
    sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts = _build_synthetic_gwas(
        n_samples=90,
        n_variants=26,
        seed=1001,
    )
    rng = np.random.default_rng(1002)
    covar_names = ["PC1", "PC2", "AGE"]
    covar = rng.normal(size=(len(sample_ids), 3)).astype(np.float64)
    y_quant = (
        0.55 * dosage[3].astype(np.float64)
        - 0.35 * dosage[15].astype(np.float64)
        + 0.50 * covar[:, 0]
        - 0.25 * covar[:, 1]
        + rng.normal(scale=0.8, size=len(sample_ids))
    )

    vcf_path = tmp_path / "toy.vcf"
    _write_vcf(vcf_path, sample_ids, dosage, chromosomes, positions, variant_ids, refs, alts)

    phe_ordered = tmp_path / "ordered.phe"
    covar_ordered = tmp_path / "ordered.covar"
    _write_quantitative_phe(phe_ordered, sample_ids, y_quant)
    _write_covar(covar_ordered, sample_ids, covar_names, covar)

    perm = rng.permutation(len(sample_ids))
    shuffled_ids = [sample_ids[int(i)] for i in perm.tolist()]
    y_shuffled = y_quant[perm]
    covar_shuffled = covar[perm]
    phe_shuffled = tmp_path / "shuffled.phe"
    covar_shuffled_path = tmp_path / "shuffled.covar"
    _write_quantitative_phe(phe_shuffled, shuffled_ids, y_shuffled)
    _write_covar(covar_shuffled_path, shuffled_ids, covar_names, covar_shuffled)

    ordered = run_gwas(
        phe_path=phe_ordered,
        snp_path=vcf_path,
        results_path=tmp_path / "out_ordered",
        phe_id="toy",
        batch_size=6,
        memory=2048,
        covar_path=covar_ordered,
    ).copy()
    shuffled = run_gwas(
        phe_path=phe_shuffled,
        snp_path=vcf_path,
        results_path=tmp_path / "out_shuffled",
        phe_id="toy",
        batch_size=6,
        memory=2048,
        covar_path=covar_shuffled_path,
    ).copy()

    key_cols = ["#CHROM", "POS", "END", "ID", "TEST", "ERRCODE"]
    num_cols = ["BETA", "SE", "T_STAT", "P"]
    for col in ("POS", "END"):
        ordered[col] = pd.to_numeric(ordered[col], errors="coerce").astype(int)
        shuffled[col] = pd.to_numeric(shuffled[col], errors="coerce").astype(int)
    ordered["#CHROM"] = ordered["#CHROM"].astype(str)
    shuffled["#CHROM"] = shuffled["#CHROM"].astype(str)
    for col in num_cols:
        ordered[col] = pd.to_numeric(ordered[col], errors="coerce")
        shuffled[col] = pd.to_numeric(shuffled[col], errors="coerce")

    ordered = ordered.sort_values(key_cols).reset_index(drop=True)
    shuffled = shuffled.sort_values(key_cols).reset_index(drop=True)
    assert len(ordered) == len(shuffled)
    np.testing.assert_allclose(
        ordered[num_cols].to_numpy(),
        shuffled[num_cols].to_numpy(),
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )


def test_run_gwas_preserves_int64_chrom_dtype_and_large_mean_linear_precision(tmp_path: Path):
    rng = np.random.default_rng(7123)
    n_samples, n_variants = 120, 10
    sample_ids = [f"S{i:04d}" for i in range(n_samples)]
    dosage = rng.integers(0, 3, size=(n_variants, n_samples), dtype=np.uint8)
    y_large_mean = 1e8 + 0.5 * dosage[0].astype(np.float64) + rng.normal(0.0, 1.0, size=n_samples)

    snp_num = _make_snpobj_from_dosage(
        sample_ids=sample_ids,
        dosage=dosage,
        chromosomes=["chr1"] * 5 + ["22"] * 5,
        positions=list(range(100, 100 + 10 * n_variants, 10)),
        variant_ids=[f"rs{i}" for i in range(n_variants)],
        refs=["A"] * n_variants,
        alts=["G"] * n_variants,
    )
    phe_obj = PhenotypeObject(samples=sample_ids, values=y_large_mean, phenotype_name="quant", quantitative=True)
    res_num = run_gwas(
        phe_path=phe_obj,
        snp_path=snp_num,
        results_path=tmp_path / "num.tsv.gz",
        batch_size=4,
    )
    assert res_num["#CHROM"].dtype == np.int64
    # Direct centered OLS avoids catastrophic cancellation in sum(y^2) - n * ybar^2 at mean 1e8
    res_lin = stats.linregress(dosage[0].astype(np.float64), y_large_mean)
    np.testing.assert_allclose(float(res_num.loc[0, "BETA"]), float(res_lin.slope), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(float(res_num.loc[0, "SE"]), float(res_lin.stderr), rtol=1e-10, atol=1e-12)

    snp_mix = _make_snpobj_from_dosage(
        sample_ids=sample_ids,
        dosage=dosage,
        chromosomes=["1"] * 9 + ["X"],
        positions=list(range(100, 100 + 10 * n_variants, 10)),
        variant_ids=[f"rs{i}" for i in range(n_variants)],
        refs=["A"] * n_variants,
        alts=["G"] * n_variants,
    )
    res_mix = run_gwas(
        phe_path=phe_obj,
        snp_path=snp_mix,
        results_path=tmp_path / "mix.tsv.gz",
        batch_size=4,
    )
    assert res_mix["#CHROM"].dtype == object


def test_run_gwas_keeps_mixed_chromosome_labels_across_batch_sizes(tmp_path: Path):
    samples = ["a", "b", "c", "d", "e", "f"]
    phenotype = PhenotypeObject(
        samples=samples, values=np.arange(6, dtype=float), phenotype_name="quant", quantitative=True,
    )
    snpobj = SNPObject(
        genotypes=np.array([[0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]),
        samples=np.array(samples),
        variants_chrom=np.array([1.0, 1], dtype=object),
        variants_pos=np.array([25, 25]),
        variants_ref=np.array(["A", "A"]),
        variants_alt=np.array(["C", "G"]),
    )

    for batch_size in (1, 2):
        path = tmp_path / f"batch_{batch_size}.tsv"
        result = run_gwas(phenotype, snpobj, path, batch_size=batch_size)

        assert result["#CHROM"].tolist() == ["1.0", 1]
        assert result["ID"].tolist() == ["1.0:25", "1:25"]
        written = pd.read_csv(path, sep="\t", dtype={"#CHROM": str})
        assert written["#CHROM"].tolist() == ["1.0", "1"]
        assert written["ID"].tolist() == ["1.0:25", "1:25"]


def test_run_gwas_logistic_with_covariates_large_effect_and_firth_fallback(tmp_path: Path):
    rng = np.random.default_rng(9104)
    n_samples, n_variants = 240, 18
    sample_ids = [f"S{i:04d}" for i in range(n_samples)]
    covar = rng.normal(size=(n_samples, 3)).astype(np.float64)
    dosage = rng.integers(0, 3, size=(n_variants, n_samples), dtype=np.uint8)
    dosage[0, :] = 0  # monomorphic -> NO_VARIATION

    # Generate binary trait with strong effect on variant 1 so |delta0| > 0.5 exercises damped path
    linpred = -0.3 + 0.6 * covar[:, 0] - 0.4 * covar[:, 1] + 1.8 * dosage[1].astype(np.float64)
    y_bin = (rng.random(n_samples) < expit(linpred)).astype(np.int8)
    # Quasi-complete separation on variant 2 -> FIRTH fallback
    dosage[2, :] = 0
    dosage[2, np.flatnonzero(y_bin == 1)[:4]] = 1

    snpobj = _make_snpobj_from_dosage(
        sample_ids=sample_ids,
        dosage=dosage,
        chromosomes=["1"] * n_variants,
        positions=list(range(100, 100 + n_variants * 10, 10)),
        variant_ids=[f"rs{i}" for i in range(n_variants)],
        refs=["A"] * n_variants,
        alts=["G"] * n_variants,
    )
    phe_obj = PhenotypeObject(samples=sample_ids, values=y_bin, phenotype_name="bin", quantitative=False)
    cov_obj = CovariateObject(samples=sample_ids, covariate_names=["C1", "C2", "C3"], values=covar)

    out_tsv = tmp_path / "log_cov.tsv.gz"
    res = run_gwas(
        phe_path=phe_obj,
        snp_path=snpobj,
        results_path=out_tsv,
        covar=cov_obj,
        batch_size=7,
        ci=0.95,
        adjust=True,
    )
    from_disk = pd.read_csv(out_tsv, sep="\t")
    assert res.loc[0, "ERRCODE"] == "NO_VARIATION"
    assert np.isnan(float(res.loc[0, "BETA"]))
    assert res.loc[2, "TEST"] == "FIRTH"
    assert np.isfinite(float(res.loc[2, "BETA"]))

    # Check standard converged variants (including strong-effect variant 1) against BFGS MLE
    x_cov = np.column_stack([np.ones(n_samples), np.zeros(n_samples), covar])
    for vidx in [1, 3, 7, 12]:
        assert res.loc[vidx, "TEST"] == "ADD"
        x_v = x_cov.copy()
        x_v[:, 1] = dosage[vidx].astype(np.float64)
        y_f = y_bin.astype(np.float64)
        opt = minimize(
            lambda b: float(np.sum(np.logaddexp(0.0, x_v @ b) - y_f * (x_v @ b))),
            np.zeros(x_v.shape[1]),
            jac=lambda b: x_v.T @ (expit(x_v @ b) - y_f),
            hess=lambda b: x_v.T @ (x_v * (expit(x_v @ b) * expit(-x_v @ b))[:, None]),
            method="Newton-CG",
            options={"xtol": 1e-11, "maxiter": 200},
        )
        assert opt.success
        mu = expit(x_v @ opt.x)
        se_ref = float(np.sqrt(np.linalg.inv(x_v.T @ (x_v * (mu * (1.0 - mu))[:, None]))[1, 1]))
        np.testing.assert_allclose(float(res.loc[vidx, "BETA"]), float(opt.x[1]), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(float(res.loc[vidx, "LOG(OR)_SE"]), se_ref, rtol=1e-7, atol=1e-9)

    for col in ("BETA", "OR", "LOG(OR)_SE", "Z_STAT", "P", "BONF", "FDR_BH"):
        np.testing.assert_allclose(
            pd.to_numeric(res[col], errors="coerce").to_numpy(),
            pd.to_numeric(from_disk[col], errors="coerce").to_numpy(),
            rtol=1e-12,
            atol=1e-14,
            equal_nan=True,
        )


def test_run_gwas_logistic_covar_rare_imbalanced_and_batch_size_invariance(tmp_path: Path):
    rng = np.random.default_rng(7)
    n_samples, n_variants = 400, 90
    sample_ids = [f"S{i:04d}" for i in range(n_samples)]
    # Mix large-offset unstandardized covariates with strong high-leverage predictors on an imbalanced trait
    covar = np.column_stack(
        [
            1e4 + rng.standard_normal(n_samples),
            rng.standard_normal(n_samples),
            rng.standard_normal(n_samples),
        ]
    )
    linpred = -2.8 + 8.0 * covar[:, 1] - 5.0 * covar[:, 2]
    y_bin = (rng.random(n_samples) < expit(np.clip(linpred, -30.0, 30.0))).astype(np.int8)

    dosage = rng.binomial(2, rng.uniform(0.002, 0.025, size=(n_variants, 1)), size=(n_variants, n_samples)).astype(
        np.uint8
    )
    dosage[0, :] = 0  # monomorphic

    snpobj = _make_snpobj_from_dosage(
        sample_ids=sample_ids,
        dosage=dosage,
        chromosomes=["1"] * n_variants,
        positions=list(range(1000, 1000 + 10 * n_variants, 10)),
        variant_ids=[f"rs{i}" for i in range(n_variants)],
        refs=["A"] * n_variants,
        alts=["G"] * n_variants,
    )
    phe_obj = PhenotypeObject(samples=sample_ids, values=y_bin, phenotype_name="bin", quantitative=False)
    cov_obj = CovariateObject(samples=sample_ids, covariate_names=["OFFSET", "C1", "C2"], values=covar)

    res_full = run_gwas(
        phe_path=phe_obj,
        snp_path=snpobj,
        results_path=tmp_path / "bs_full.tsv.gz",
        covar=cov_obj,
        batch_size=256,
    )
    res_bs7 = run_gwas(
        phe_path=phe_obj,
        snp_path=snpobj,
        results_path=tmp_path / "bs_7.tsv.gz",
        covar=cov_obj,
        batch_size=7,
    )
    res_bs1 = run_gwas(
        phe_path=phe_obj,
        snp_path=snpobj,
        results_path=tmp_path / "bs_1.tsv.gz",
        covar=cov_obj,
        batch_size=1,
    )

    assert res_full["#CHROM"].dtype == np.int64
    add_rows = res_full[(res_full["TEST"] == "ADD") & (res_full["ERRCODE"] == ".")]
    assert len(add_rows) > 0
    assert (res_full["TEST"] == "FIRTH").sum() > 0
    # Standard logistic must never claim convergence with runaway |BETA| or singular SE
    assert np.all(np.abs(add_rows["BETA"].to_numpy(dtype=np.float64)) <= 15.0)
    assert np.all(add_rows["LOG(OR)_SE"].to_numpy(dtype=np.float64) <= 10.0)

    num_cols = ["BETA", "OR", "LOG(OR)_SE", "Z_STAT", "P"]
    for other in (res_bs7, res_bs1):
        assert other["#CHROM"].dtype == np.int64
        pd.testing.assert_series_equal(res_full["TEST"], other["TEST"], check_names=False)
        pd.testing.assert_series_equal(res_full["ERRCODE"], other["ERRCODE"], check_names=False)
        np.testing.assert_allclose(
            res_full[num_cols].to_numpy(dtype=np.float64),
            other[num_cols].to_numpy(dtype=np.float64),
            rtol=1e-10,
            atol=1e-12,
            equal_nan=True,
        )


@pytest.mark.parametrize("duplicate_variable", [False, True])
def test_quantitative_gwas_uses_effective_covariate_rank(tmp_path, duplicate_variable):
    g = np.resize([0, 1], 40)
    g[0] = 2
    y = -g + 0.1 * np.sin(np.arange(len(g)))
    y[0] = 15
    names = np.array([f"s{i}" for i in range(len(g))])
    batch = np.r_[np.ones(len(g)), 2]
    # The second batch disappears at the phenotype/genotype intersection.
    cov = batch[:, None]
    reference = stats.linregress(g, y)
    expected = [reference.slope, reference.stderr, reference.pvalue]
    df = len(g) - 2
    if duplicate_variable:
        age = np.arange(len(batch))
        cov = np.column_stack([batch, age, 2 * age + 10])
        design = np.column_stack([np.ones(len(g)), age[:-1], g])
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        df = len(g) - 3
        se = np.sqrt(np.sum((y - design @ beta) ** 2) / df * np.linalg.inv(design.T @ design)[-1, -1])
        expected = [beta[-1], se, 2 * stats.t.sf(abs(beta[-1] / se), df)]
    cov_obj = CovariateObject(samples=[*names, "extra"], values=cov,
                              covariate_names=[f"c{i}" for i in range(cov.shape[1])])
    row = run_gwas(PhenotypeObject(names, y, quantitative=True), SNPObject(samples=names, genotypes=g[None, :]),
                   covar=cov_obj, ci=0.95, results_path=tmp_path / "rank.tsv").iloc[0]
    assert row.ERRCODE == "."
    np.testing.assert_allclose([row.BETA, row.SE, row.P], expected, rtol=1e-10)
    margin = stats.t.ppf(0.975, df) * expected[1]
    np.testing.assert_allclose([row.L95, row.U95], [expected[0] - margin, expected[0] + margin])


@pytest.mark.parametrize("control, case", [(1, 2), (0, 1)])
def test_binary_gwas_excludes_missing_code_before_trait_inference(tmp_path, control, case):
    g = np.repeat([0, 1, 2], 100)
    y = np.repeat([control, case, control, case, control, case, -9], [80, 20, 50, 50, 10, 40, 50])
    names = np.array([f"s{i}" for i in range(len(y))])
    obj = SNPObject(samples=names, genotypes=g[None, :])
    path = tmp_path / "traits.phe"
    pd.DataFrame({"IID": names, "trait": y}).to_csv(path, sep="\t", index=False)
    row = run_gwas(path, obj, phe_id="trait", results_path=tmp_path / "binary.tsv").iloc[0]
    assert row.TEST == "ADD" and row.OBS_CT == 250
    assert row.OR == pytest.approx(4.0)
    forced = run_gwas(path, obj, phe_id="trait", quantitative=True, results_path=tmp_path / "linear.tsv").iloc[0]
    assert forced.TEST == "LINEAR" and forced.OBS_CT == 300
    assert forced.BETA == pytest.approx(stats.linregress(g, y).slope)


def test_quantitative_gwas_rejects_genotype_in_covariate_span(tmp_path):
    g = np.resize([0, 1, 2], 40)
    samples = np.array([f"s{i}" for i in range(len(g))])
    phe = PhenotypeObject(samples, np.sin(np.arange(len(g))), quantitative=True)
    cov = CovariateObject(samples=samples, values=np.column_stack([g, g]), covariate_names=["c1", "c2"])
    row = run_gwas(phe, SNPObject(genotypes=g[None, :], samples=samples), covar=cov,
                   results_path=tmp_path / "collinear.tsv").iloc[0]
    assert row.ERRCODE == "NO_VARIATION" and np.isnan(row.BETA) and np.isnan(row.P)


@pytest.mark.parametrize("phased", [False, True])
def test_gwas_validates_masks_after_sample_selection(tmp_path, phased):
    names = np.array(["a", "b", "c", "d", "e", "f"])
    g = np.array([[0, 1, 2, 0, 2, 1]], dtype=np.uint8)
    calls = np.stack([g > 0, g > 1], axis=2) if phased else g
    gt = np.ma.array(calls, mask=False)
    gt.mask[0, 2] = True
    obj = SNPObject(samples=names, genotypes=gt)
    y = np.array([0.1, 1, 2, 0.3, 1.8, 1.2])
    path = tmp_path / "masked.tsv"
    with pytest.raises(ValueError, match="no missing values"):
        run_gwas(PhenotypeObject(names, y), obj, results_path=path)
    use = names != "c"
    row = run_gwas(PhenotypeObject(names[use], y[use]), obj, results_path=path).iloc[0]
    assert row.OBS_CT == use.sum()
    assert row.BETA == pytest.approx(stats.linregress(g[0, use], y[use]).slope)


@pytest.mark.parametrize("source", ["gp", "mixed", "paired"])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_gwas_resolves_only_selected_probability_chunks(tmp_path, monkeypatch, source, batch_size):
    names = np.array(list("abcdefg"))
    keep = names != "c"
    y = np.array([0.1, 1, 2, 0.3, 1.8, 1.2])
    phe = PhenotypeObject(names[keep], y, quantitative=True)
    dosage = np.array([[0, 1, 2, 0, 2, 1, 2], [1, 2, 1, 0, 1, 2, 1], [2, 0, 1, 1, 0, 2, 0]])
    gp = np.eye(3)[dosage]
    gt = None
    if source != "gp":
        gt = dosage.copy()
        if source == "paired":
            gt = np.stack([gt > 0, gt > 1], axis=2).astype(np.int8)
            gt[0, 2] = [2, 0]  # Incompatible allele outside the selected samples.
        gt[:, 0] = -1
        gp[:, 1] = [1, 0, 0]  # Observed GT takes precedence.
    if source != "paired":
        gp[0, 2] = [0.5, np.nan, 0.5]
    obj = SNPObject(genotypes=gt, calldata_gp=gp, samples=names)
    resolve = SNPObject._with_probability_calls
    shapes = []

    def record_chunk(chunk, **kwargs):
        shapes.append(chunk.calldata_gp.shape[:2])
        return resolve(chunk, **kwargs)

    monkeypatch.setattr(SNPObject, "_with_probability_calls", record_chunk)
    results = run_gwas(phe, obj, tmp_path / "gwas.tsv", batch_size=batch_size)
    assert shapes == [(batch_size, len(y))] * (len(dosage) // batch_size)
    np.testing.assert_allclose(results.BETA, [stats.linregress(row[keep], y).slope for row in dosage])

    # The same invalid sample must still fail validation when selected.
    with pytest.raises(ValueError, match="biallelic|probability rows"):
        run_gwas(PhenotypeObject(names, np.arange(7.), quantitative=True), obj, tmp_path / "all.tsv")


@pytest.mark.parametrize("as_list", [False, True])
def test_gwas_uses_diploid_equivalent_haploid_dosage(tmp_path, as_list):
    names = ["a", "b", "c", "d", "e", "f"]
    obj = SNPObject(genotypes=np.array([[1, 1, 0, 2, 0, 1]]), samples=names,
                    calldata_ploidy=np.array([[1, 2, 1, 2, 2, 1]]))
    if as_list:
        obj.calldata_ploidy = obj.calldata_ploidy.tolist()
    y = [1.9, 0.7, 0.1, 2.2, -0.2]
    row = run_gwas(PhenotypeObject(names[:-1], y), obj, results_path=tmp_path / "x.tsv").iloc[0]
    assert row.BETA == pytest.approx(stats.linregress([2, 1, 0, 2, 0], y).slope)


@pytest.mark.parametrize("extension", ["bed", "pgen"])
def test_gwas_mixed_ploidy_matches_plink_exports(tmp_path, extension):
    from snputils.snp.io.read.vcf import VCFReader

    samples = [f"s{i}" for i in range(120)]
    calls = np.repeat(["1", "0/1", "1/1"], 40)
    source = tmp_path / "mixed.vcf"
    source.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
        + "\t".join(samples) + "\n"
        "X\t20000000\trsMixed\tA\tG\t.\tPASS\t.\tGT\t" + "\t".join(calls) + "\n"
    )
    values = np.repeat([10., 0., 2.], 40) + np.tile(np.linspace(-.5, .5, 40), 3)
    phenotype = PhenotypeObject(samples, values, quantitative=True)
    snp = VCFReader(source).read(genotype_mode="dosage")
    original = snp.genotypes.copy()
    exported = tmp_path / f"mixed.{extension}"
    getattr(snp, f"save_{extension}")(exported)
    np.testing.assert_array_equal(snp.genotypes, original)

    before = run_gwas(phenotype, source, results_path=tmp_path / "original.tsv")
    after = run_gwas(phenotype, exported, results_path=tmp_path / "exported.tsv")
    assert after.iloc[0]["A1"] == before.iloc[0]["A1"] == "G"
    assert after.iloc[0]["OBS_CT"] == before.iloc[0]["OBS_CT"] == 120
    np.testing.assert_allclose(after[["BETA", "SE", "P"]], before[["BETA", "SE", "P"]])


@pytest.mark.parametrize("extension", [None, "bed", "pgen"])
def test_gwas_rejects_ambiguous_matched_individual_ids(tmp_path, extension):
    snp = SNPObject(
        genotypes=np.array([[0, 1, 2, 1, 2]], dtype=np.int8),
        samples=["a", "b", "c", "d", "a"],
        sample_fid=["one", "one", "one", "one", "two"],
        variants_chrom=["1"], variants_pos=[3], variants_id=["v"],
        variants_ref=["A"], variants_alt=["G"],
    )
    source = snp
    if extension is not None:
        source = tmp_path / f"duplicates.{extension}"
        getattr(snp, f"save_{extension}")(source)

    phenotype = PhenotypeObject(["a", "b", "c", "d"], [1., 2., 5., 4.], quantitative=True)
    with pytest.raises(ValueError, match="sample ID 'a' matches multiple samples"):
        run_gwas(phenotype, source, results_path=tmp_path / "results.tsv")

    phenotype = PhenotypeObject(["b", "c", "d"], [2., 5., 4.], quantitative=True)
    result = run_gwas(phenotype, source, results_path=tmp_path / "results.tsv")
    assert result.iloc[0]["OBS_CT"] == 3


@pytest.mark.parametrize("phased", [False, True])
@pytest.mark.parametrize("quantitative", [False, True])
def test_gwas_bgen_ploidy_across_input_modes(tmp_path, phased, quantitative):
    from snputils import read_bgen
    from snputils.snp.io.write.bgen import BGENWriter

    # Include an unmatched sample and a diploid variant in a separate batch.
    samples = np.array([f"s{i}" for i in range(25)])
    calls = np.repeat([[0, 0], [1, -1], [0, 0], [1, 1]], [1, 8, 8, 8], axis=0)
    obj = SNPObject(
        samples=samples,
        genotypes=np.stack([np.arange(50).reshape(25, 2) // 3 % 2, calls]).astype(np.int8),
        calldata_ploidy=np.stack([np.full(25, 2), (calls >= 0).sum(axis=1)]),
        variants_chrom=np.array(["1", "X"]), variants_pos=np.array([100, 200]),
        variants_id=np.array(["v1", "v2"]), variants_ref=np.array(["A", "C"]),
        variants_alt=np.array(["G", "T"]),
    )
    path = tmp_path / "mixed.bgen"
    BGENWriter(obj, path).write(phased=phased)
    gp = read_bgen(path)
    y = np.concatenate([np.arange(8) < n for n in (1, 4, 5)]).astype(float)
    phe = PhenotypeObject(samples[:0:-1], y[::-1], quantitative=quantitative)
    if quantitative:
        ref = stats.linregress(np.repeat([2, 0, 2], 8), y)
        beta, p = ref.slope, ref.pvalue
    else:
        # Six cases and ten controls at dosage two, four of each at zero.
        beta = np.log(6 / 10) / 2
        se = np.sqrt(1 / 6 + 1 / 10 + 2 / 4) / 2
        p = 2 * stats.norm.sf(abs(beta / se))

    for source in (path, gp, gp.to_dosage(), read_bgen(path, genotype_mode="dosage")):
        result = run_gwas(phe, source, tmp_path / "out.tsv", batch_size=1)
        row = result.set_index("ID").loc["v2"]
        assert row.OBS_CT == 24 and row.A1 == "T" and row.ERRCODE == "."
        assert row.BETA == pytest.approx(beta)
        assert row.P == pytest.approx(p)
    assert gp.genotypes is None


@pytest.mark.parametrize("hidden", [0, 2])
def test_gwas_after_filtering_masked_genotypes(tmp_path, hidden):
    samples = np.array(list("abcdef"))
    gt = np.ma.array([[0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, hidden]], mask=False)
    gt.mask[1, -1] = True
    obj = SNPObject(samples=samples, genotypes=gt, variants_id=np.array(["complete", "partial"]))
    phe = PhenotypeObject(samples, [0.1, 1, 2, 0.3, 1.8, 1.2])
    with pytest.raises(ValueError, match="no missing values"):
        run_gwas(phe, obj.filter_variants(indexes=[1]), tmp_path / "partial.tsv")
    result = run_gwas(phe, obj.filter_complete_genotypes(), tmp_path / "complete.tsv")
    assert result.ID.tolist() == ["complete"]
    assert result.BETA.iloc[0] == pytest.approx(stats.linregress(gt.data[0], phe.values).slope)


@pytest.mark.parametrize("dtype", [bool, np.uint8, np.int8, float])
def test_gwas_accepts_masks_only_on_unused_haploid_alleles(dtype):
    gt = np.ma.array([[[1, 1], [0, 1], [0, 1]]], dtype=dtype, mask=False)
    gt.mask[0, :2, 1] = True
    chunk = {"genotypes": gt, "calldata_ploidy": np.array([[1, 1, 2]])}
    np.testing.assert_array_equal(_extract_chunk_arrays(chunk, 0)[0], [[2, 0, 1]])
    for i, j in [(0, 0), (2, 1)]:
        gt.mask[0, i, j] = True
        with pytest.raises(ValueError, match="no missing values"):
            _extract_chunk_arrays(chunk, 0)
        gt.mask[0, i, j] = False
