from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snputils.ancestry.genobj.local import LocalAncestryObject
from snputils.phenotype import CovariateObject, PhenotypeObject
from snputils.snp.genobj.snpobj import SNPObject
from snputils.snp.io.read.vcf import VCFReader
from snputils.snp.io.write.bcf import BCFWriter
from snputils.snp.io.write.bgen import BGENWriter
from snputils.snp.io.write.vcf import VCFWriter
from snputils.tools._association import (
    _fit_firth_logistic_with_covariates,
    _prepare_logistic_covar_state,
    _read_sample_list,
)
from snputils.tools.admixture_mapping import run_admixture_mapping
from snputils.tools.gwas import run_gwas


def test_read_sample_list_parses_headered_iid_tables(tmp_path: Path):
    keep_path = tmp_path / "keep.tsv"
    keep_path.write_text(
        "#IID\tREASON\n"
        "S01\tQC_PASS\n"
        "S03\tQC_PASS\n",
        encoding="utf-8",
    )
    assert _read_sample_list(keep_path) == {"S01", "S03"}

    fid_iid_header = tmp_path / "keep_fid.tsv"
    fid_iid_header.write_text(
        "FID\tIID\tCOHORT\n"
        "FAM1\tS02\tUKB\n",
        encoding="utf-8",
    )
    assert _read_sample_list(fid_iid_header) == {"S02"}


def test_linear_and_logistic_gwas_collinear_and_duplicate_covariates(tmp_path: Path):
    rng = np.random.default_rng(123)
    n_samples = 60
    samples = np.array([f"S{i:03d}" for i in range(n_samples)], dtype=object)

    g_indep = rng.integers(0, 3, size=n_samples).astype(np.int8)
    g_collinear = rng.integers(0, 3, size=n_samples).astype(np.int8)
    cov_base = 1e4 * g_collinear.astype(np.float64) + 5e3
    genotypes = np.vstack([g_indep, g_collinear])

    snpobj = SNPObject(
        genotypes=genotypes,
        samples=samples,
        variants_chrom=np.array(["1", "1"], dtype=object),
        variants_pos=np.array([1000, 2000], dtype=np.int64),
        variants_id=np.array(["rs_indep", "rs_collinear"], dtype=object),
        variants_ref=np.array(["A", "C"], dtype=object),
        variants_alt=np.array(["G", "T"], dtype=object),
    )

    # Duplicate + constant covariates
    cov_matrix = np.column_stack([cov_base, cov_base.copy(), np.ones(n_samples) * 5.0])
    covar = CovariateObject(samples.tolist(), cov_matrix, ["C1", "C1_DUP", "CONST"])

    y_quant = 0.8 * g_indep + 1e-4 * cov_base + rng.normal(scale=0.5, size=n_samples)
    phe_quant = PhenotypeObject(samples=samples.tolist(), values=y_quant, quantitative=True)

    res_lin = run_gwas(
        phe_path=phe_quant,
        snp_path=snpobj,
        results_path=tmp_path / "lin_out.tsv",
        covar=covar,
    )
    assert np.isfinite(res_lin.loc[0, "P"])
    assert res_lin.loc[0, "ERRCODE"] == "."
    assert res_lin.loc[1, "ERRCODE"] == "NO_VARIATION"
    assert np.isnan(res_lin.loc[1, "P"])

    logits = -0.3 + 1.1 * (g_indep - 1.0) + 0.5 * (cov_base / 1e4)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_bin = rng.binomial(1, probs).astype(float)
    if len(np.unique(y_bin)) < 2:
        y_bin[0], y_bin[1] = 0.0, 1.0
    phe_bin = PhenotypeObject(samples=samples.tolist(), values=y_bin, quantitative=False)

    res_log = run_gwas(
        phe_path=phe_bin,
        snp_path=snpobj,
        results_path=tmp_path / "log_out.tsv",
        covar=covar,
    )
    assert np.isfinite(res_log.loc[0, "P"])
    assert res_log.loc[0, "ERRCODE"] == "."
    assert res_log.loc[1, "ERRCODE"] == "NO_VARIATION"

    # Direct Firth solver check with duplicate/constant covariates and collinear genotype
    cov_state = _prepare_logistic_covar_state(y_bin.astype(np.int64), cov_matrix.astype(np.float64))
    assert cov_state is not None and cov_state.covar_full_rank
    firth_ok = _fit_firth_logistic_with_covariates(
        g_indep.astype(np.float64), y_bin.astype(np.float64), cov_matrix.astype(np.float64)
    )
    assert firth_ok is not None and np.isfinite(firth_ok.beta) and np.isfinite(firth_ok.se)
    firth_coll = _fit_firth_logistic_with_covariates(
        g_collinear.astype(np.float64), y_bin.astype(np.float64), cov_matrix.astype(np.float64)
    )
    assert firth_coll is None


def test_run_gwas_supports_vcf_chunks_bcf_bgen_and_calldata_gp(tmp_path: Path):
    rng = np.random.default_rng(77)
    n_samples = 24
    samples = np.array([f"ID{i:02d}" for i in range(n_samples)], dtype=object)
    alleles = rng.integers(0, 2, size=(4, n_samples, 2), dtype=np.int8)
    dosages = alleles.sum(axis=2)
    y = 0.7 * dosages[0] + rng.normal(scale=0.4, size=n_samples)
    phe = PhenotypeObject(samples=samples.tolist(), values=y, quantitative=True)

    base_snp = SNPObject(
        genotypes=alleles,
        samples=samples,
        variants_chrom=np.array(["1", "1", "1", "2"], dtype=object),
        variants_pos=np.array([100, 200, 300, 100], dtype=np.int64),
        variants_id=np.array(["v1", "v2", "v3", "v4"], dtype=object),
        variants_ref=np.array(["A", "C", "G", "T"], dtype=object),
        variants_alt=np.array(["G", "T", "A", "C"], dtype=object),
    )

    vcf_path = tmp_path / "cohort.vcf"
    bcf_path = tmp_path / "cohort.bcf"
    bgen_path = tmp_path / "cohort.bgen"
    VCFWriter(base_snp, vcf_path).write()
    BCFWriter(base_snp, bcf_path).write()
    BGENWriter(base_snp, bgen_path).write(phased=True)

    gp = np.zeros((4, n_samples, 3), dtype=np.float32)
    for d in (0, 1, 2):
        gp[:, :, d] = dosages == d
    gp_snp = SNPObject(
        calldata_gp=gp,
        samples=samples,
        variants_chrom=base_snp.variants_chrom,
        variants_pos=base_snp.variants_pos,
        variants_id=base_snp.variants_id,
        variants_ref=base_snp.variants_ref,
        variants_alt=base_snp.variants_alt,
    )

    ref_res = run_gwas(phe_path=phe, snp_path=base_snp, results_path=tmp_path / "ref.tsv")
    for label, source in [
        ("vcf_default", vcf_path),
        ("vcf_native", VCFReader(vcf_path)),
        ("bcf", bcf_path),
        ("bgen", bgen_path),
        ("gp", gp_snp),
    ]:
        res = run_gwas(
            phe_path=phe,
            snp_path=source,
            results_path=tmp_path / f"{label}.tsv",
            batch_size=2,
        )
        np.testing.assert_allclose(res["BETA"].to_numpy(), ref_res["BETA"].to_numpy(), rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(res["P"].to_numpy(), ref_res["P"].to_numpy(), rtol=1e-2, atol=1e-3)

    # 2-column CHROM POS exclude should exclude only chr1:100 without dropping chr2:100 or other chr1 SNPs
    exclude_file = tmp_path / "exclude.txt"
    exclude_file.write_text("chr1 100\n", encoding="utf-8")
    excluded = run_gwas(
        phe_path=phe,
        snp_path=base_snp,
        results_path=tmp_path / "excluded.tsv",
        exclude_path=exclude_file,
        batch_size=2,
    )
    assert excluded["ID"].tolist() == ["v2", "v3", "v4"]


def test_admixture_mapping_validates_duplicate_samples_and_hla_spanning_window(tmp_path: Path):
    phe = PhenotypeObject(samples=["101", "102", "103", "104"], values=[1.0, 2.0, 3.0, 4.0], quantitative=True)
    lai_dup = LocalAncestryObject(
        haplotypes=["101.0", "101.1", "101.0", "101.1"],
        lai=np.array([[0, 1, 1, 0]], dtype=np.int8),
        samples=["101", "101"],
        ancestry_map={"0": "AFR", "1": "EUR"},
        chromosomes=np.array(["6"], dtype=object),
        physical_pos=np.array([[100, 200]], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="matches multiple samples"):
        run_admixture_mapping(phe_path=phe, lai_source=lai_dup, results_path=tmp_path / "dup.tsv")

    # Integer sample IDs and a window spanning the entire HLA region [25_000_000, 35_000_000] on chr6
    lai_span = LocalAncestryObject(
        haplotypes=["101.0", "101.1", "102.0", "102.1", "103.0", "103.1", "104.0", "104.1"],
        lai=np.array(
            [
                [0, 0, 0, 1, 1, 1, 0, 1],
                [1, 0, 0, 0, 1, 1, 0, 1],
            ],
            dtype=np.int8,
        ),
        samples=[101, 102, 103, 104],
        ancestry_map={"0": "AFR", "1": "EUR"},
        chromosomes=np.array(["6", "6"], dtype=object),
        physical_pos=np.array([[1_000_000, 2_000_000], [25_000_000, 35_000_000]], dtype=np.int64),
    )
    kept = run_admixture_mapping(
        phe_path=phe,
        lai_source=lai_span,
        results_path=tmp_path / "hla_excl.tsv",
        keep_hla=False,
    )
    assert set(kept["POS"].unique().tolist()) == {1_000_000}


def test_gwas_3d_haploid_calldata_ploidy_matches_dosage(tmp_path: Path):
    import pandas as pd

    snp_3d = SNPObject(
        genotypes=np.array(
            [
                [[0, -1], [1, -1], [1, 1], [0, 1]],
                [[1, -1], [0, -1], [0, 1], [1, 1]],
                [[0, -1], [1, -1], [0, 0], [1, 1]],
            ],
            dtype=np.int8,
        ),
        calldata_ploidy=np.array([[1, 1, 2, 2]] * 3, dtype=np.uint8),
        samples=np.array(["M0", "M1", "F0", "F1"]),
        variants_chrom=np.array(["X", "X", "X"]),
        variants_pos=np.array([100, 200, 300]),
        variants_id=np.array(["rs1", "rs2", "rs3"]),
        variants_ref=np.array(["A", "C", "G"]),
        variants_alt=np.array(["G", "T", "A"]),
    )
    phe = PhenotypeObject(samples=["M0", "M1", "F0", "F1"], values=[0.1, 0.5, 0.9, 1.3], quantitative=True)
    pd.testing.assert_frame_equal(
        run_gwas(phe, snp_3d, results_path=tmp_path / "gwas_3d.tsv"),
        run_gwas(phe, snp_3d.to_dosage(), results_path=tmp_path / "gwas_2d.tsv"),
    )


def test_fwl_near_collinear_covariates_reorthonormalize_against_intercept():
    from snputils.tools._association import _fit_linear_batch_with_covariates, _prepare_fwl

    rng = np.random.default_rng(11)
    c1 = rng.normal(loc=1e4, scale=1.0, size=100)
    c2 = c1 + 1e-11 * rng.normal(size=100)
    y_resid, q = _prepare_fwl(rng.normal(size=100), np.column_stack([c1, c2]))
    assert np.max(np.abs(q.T @ q - np.eye(q.shape[1]))) < 1e-14
    beta, _, _, _, err = _fit_linear_batch_with_covariates(np.full((1, 100), 2.0), y_resid, q)
    assert err.tolist() == ["NO_VARIATION"]
    assert np.isnan(beta[0])
