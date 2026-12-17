from pathlib import Path
import struct

import numpy as np
import pytest

from snputils.ancestry.genobj.local import LocalAncestryObject
from snputils.snp.genobj.snpobj import SNPObject
from snputils.stats import allele_freq_stream, d_stat, export_qp, f2, f3, f4, fst
from snputils.stats.fstats import _weighted_jackknife_ratio_from_block_sums


def _read_pair_rds(path: Path, n_blocks: int) -> np.ndarray:
    data = path.read_bytes()
    length = struct.unpack(">i", data[18:22])[0]
    values = np.frombuffer(data[22 : 22 + 8 * length], dtype=">f8").astype(float)
    return values.reshape((n_blocks, 2), order="F")


def test_pseudohaploid_auto_detection_scans_past_leading_missing_prefix():
    # Sample 0 is missing in first 1005 SNPs and heterozygous thereafter;
    # Sample 1 is truly pseudohaploid (only 0 and 2 across all SNPs).
    n_snps = 1020
    gt = np.zeros((n_snps, 2), dtype=np.int8)
    gt[:1005, 0] = -1
    gt[1005:, 0] = 1
    gt[::2, 1] = 2

    snp = SNPObject(genotypes=gt, samples=np.array(["diploid_late", "pseudo"], dtype=object))
    freq_eager, counts_eager = snp.allele_freq(pseudohaploid=True, return_counts=True)
    freq_stream, counts_stream = allele_freq_stream(
        snp, pseudohaploid=True, chunk_size=250, return_counts=True
    )

    # First 1005 SNPs: only sample 1 called (count = 1); last 15 SNPs: sample 0 (2) + sample 1 (1) = 3
    assert np.all(counts_eager[:1005] == 1)
    assert np.all(counts_eager[1005:] == 3)
    np.testing.assert_array_equal(counts_stream, counts_eager)
    np.testing.assert_allclose(freq_stream, freq_eager)

    # Half-missing 3D [1, -1] calls are not diploid heterozygotes
    gt_3d = np.array(
        [
            [[1, -1], [0, 1]],
            [[1, 1], [0, 0]],
        ],
        dtype=np.int8,
    )
    snp_3d = SNPObject(genotypes=gt_3d)
    _, counts_3d = snp_3d.allele_freq(pseudohaploid=True, return_counts=True)
    np.testing.assert_array_equal(counts_3d, [3, 3])

    # Boundary at 1001st called site: frequencies must not change with chunk_size (e.g. 1000 vs 1001)
    gt_boundary = np.zeros((1005, 2), dtype=np.int8)
    gt_boundary[:1000, 0] = 2
    gt_boundary[1000, 0] = 1  # Heterozygote at 1001st called SNP of sample 0
    gt_boundary[1001:, 0] = 2
    gt_boundary[:5, 1] = -1   # Missing prefix on sample 1 forces multi-chunk scan
    snp_boundary = SNPObject(genotypes=gt_boundary, samples=np.array(["s0", "s1"], dtype=object))

    expected_freq, expected_counts = snp_boundary.allele_freq(pseudohaploid=True, return_counts=True)
    assert np.isclose(expected_freq[5], 0.5)
    assert expected_counts[5] == 2
    for csize in (1, 250, 1000, 1001, 1005):
        f_chunk, c_chunk = allele_freq_stream(
            snp_boundary, pseudohaploid=True, chunk_size=csize, return_counts=True
        )
        np.testing.assert_array_equal(c_chunk, expected_counts)
        np.testing.assert_allclose(f_chunk, expected_freq)


def test_fstats_weighted_unequal_blocks_and_f2_self_diagonal():
    # Unequal explicit blocks of sizes [1, 2, 7]
    blocks = np.array([0, 1, 1, 2, 2, 2, 2, 2, 2, 2])
    afs = np.array(
        [
            [0.10, 0.80, 0.20, 0.70],
            [0.25, 0.60, 0.35, 0.55],
            [0.30, 0.65, 0.40, 0.50],
            [0.45, 0.40, 0.30, 0.60],
            [0.50, 0.35, 0.25, 0.65],
            [0.55, 0.30, 0.20, 0.70],
            [0.60, 0.25, 0.15, 0.75],
            [0.65, 0.20, 0.10, 0.80],
            [0.70, 0.15, 0.15, 0.85],
            [0.75, 0.10, 0.20, 0.90],
        ],
        dtype=float,
    )
    counts = np.full_like(afs, 40.0)
    pops = ["A", "B", "C", "D"]
    data = (afs, counts, pops)

    # Verify f4 weighted SE matches Busing unequal-block formula
    per_snp_f4 = (afs[:, 0] - afs[:, 1]) * (afs[:, 2] - afs[:, 3])
    num_b = np.array([per_snp_f4[blocks == b].sum() for b in range(3)])
    len_b = np.array([1.0, 2.0, 7.0])
    expected_jk = _weighted_jackknife_ratio_from_block_sums(num_b, len_b, len_b)

    obs_f4 = f4(data, a=["A"], b=["B"], c=["C"], d=["D"], blocks=blocks).iloc[0]
    assert np.isclose(obs_f4.est, expected_jk.est, atol=1e-12)
    assert np.isclose(obs_f4.se, expected_jk.se, atol=1e-12)

    # Verify f2 include_self diagonal is zero even when apply_correction=True
    f2_all = f2(data, include_self=True, apply_correction=True, blocks=blocks)
    diag_rows = f2_all[f2_all["pop1"] == f2_all["pop2"]]
    assert len(diag_rows) == 4
    np.testing.assert_allclose(diag_rows["est"].to_numpy(), 0.0, atol=1e-15)
    np.testing.assert_allclose(diag_rows["se"].to_numpy(), 0.0, atol=1e-15)

    # Verify f3, d_stat, and tsallis fst run with unequal blocks and match weighted SE
    obs_f3 = f3(data, target=["A"], ref1=["B"], ref2=["C"], apply_correction=False, blocks=blocks).iloc[0]
    per_snp_f3 = (afs[:, 0] - afs[:, 1]) * (afs[:, 0] - afs[:, 2])
    exp_f3 = _weighted_jackknife_ratio_from_block_sums(
        np.array([per_snp_f3[blocks == b].sum() for b in range(3)]), len_b, len_b
    )
    assert np.isclose(obs_f3.se, exp_f3.se, atol=1e-12)

    obs_d = d_stat(data, a=["A"], b=["B"], c=["C"], d=["D"], blocks=blocks).iloc[0]
    assert np.isfinite(obs_d.est) and np.isfinite(obs_d.se)

    obs_fst = fst(data, pop1=["A"], pop2=["B"], method="tsallis", blocks=blocks).iloc[0]
    assert np.isfinite(obs_fst.est) and np.isfinite(obs_fst.se)


def test_fstats_respects_explicit_laiobj_without_mutating_snpobject():
    gt = np.tile([[[1, 1], [0, 0], [1, 0], [0, 1]]], (4, 1, 1)).astype(np.int8)
    samples = np.array(["s0", "s1", "s2", "s3"], dtype=object)
    snp = SNPObject(
        genotypes=gt,
        samples=samples,
        variants_chrom=np.repeat("1", 4),
        variants_pos=np.array([10, 20, 30, 40]),
    )
    lai1 = LocalAncestryObject(
        haplotypes=[f"{s}.{p}" for s in samples for p in (0, 1)],
        samples=samples.tolist(),
        lai=np.ones((1, 8), dtype=np.int8),
        chromosomes=np.array(["1"]),
        physical_pos=np.array([[1, 100]]),
    )
    lai2 = LocalAncestryObject(
        haplotypes=[f"{s}.{p}" for s in samples for p in (0, 1)],
        samples=samples.tolist(),
        lai=np.array([[1, 1, 0, 0, 1, 1, 1, 1]], dtype=np.int8),
        chromosomes=np.array(["1"]),
        physical_pos=np.array([[1, 100]]),
    )
    labels = ["A", "B", "C", "D"]
    r1 = f4(snp, ["A"], ["B"], ["C"], ["D"], sample_labels=labels, ancestry=1, laiobj=lai1, block_size=1)
    assert snp.calldata_lai is None
    r2 = f4(snp, ["A"], ["B"], ["C"], ["D"], sample_labels=labels, ancestry=1, laiobj=lai2, block_size=1)
    assert snp.calldata_lai is None
    assert np.isfinite(r1.est.iloc[0])
    assert np.isnan(r2.est.iloc[0])


def test_export_qp_excludes_zero_counts_and_orders_mixed_case_pairs(tmp_path: Path):
    afs = np.array(
        [
            [0.0, 0.50],
            [0.25, 0.75],
            [0.40, 0.60],
            [0.30, 0.70],
        ],
        dtype=float,
    )
    counts = np.array(
        [
            [0.0, 20.0],
            [20.0, 20.0],
            [20.0, 20.0],
            [20.0, 20.0],
        ],
        dtype=float,
    )
    res = export_qp(
        (afs, counts, ["B_pop", "a_pop"]),
        tmp_path,
        block_size_bp=100,
        chrom=["chr1", "1", "chr1", "1"],
        pos=[10, 20, 150, 170],
    )
    assert res.n_blocks == 2
    assert (tmp_path / "a_pop" / "B_pop_f2.rds").exists()
    assert not (tmp_path / "B_pop" / "a_pop_f2.rds").exists()

    f2_mat = _read_pair_rds(tmp_path / "a_pop" / "B_pop_f2.rds", 2)
    ap_mat = _read_pair_rds(tmp_path / "a_pop" / "B_pop_ap.rds", 2)
    # SNP 0 has count 0 in B_pop, so block 0 has 1/2 valid SNPs (fraction = 0.5)
    assert np.isclose(f2_mat[0, 1], 0.5)
    assert np.isclose(ap_mat[0, 1], 0.5)
    expected_ap_snp1 = (0.25 * 0.75 + 0.75 * 0.25) / 2.0
    assert np.isclose(ap_mat[0, 0], expected_ap_snp1)


def test_allele_freq_stream_stops_early_on_sorted_msp_windows(tmp_path: Path):
    from snputils.ancestry.io.local.read import MSPReader

    msp_path = tmp_path / "thousand_windows.msp"
    lines = [
        "#Subpopulation order/codes: AFR=0\tEUR=1",
        "#chm\tspos\tepos\tsgpos\tegpos\tn snps\tS0.0\tS0.1\tS1.0\tS1.1",
    ]
    for idx in range(1000):
        spos = idx * 100 + 1
        epos = (idx + 1) * 100
        a0 = idx % 2
        lines.append(f"1\t{spos}\t{epos}\t0.0\t0.1\t5\t{a0}\t1\t1\t0")
    msp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    class _CountingMSPReader:
        def __init__(self, path: Path):
            self._inner = MSPReader(path)
            self.windows_yielded = 0

        def iter_windows(self, **kwargs):
            for chunk in self._inner.iter_windows(**kwargs):
                self.windows_yielded += int(len(chunk["lai"]))
                yield chunk

    # Single SNP in the first of 1,000 sorted windows with lai_chunk_size=1
    one_snp = SNPObject(
        genotypes=np.array([[[1, 0], [1, 1]]], dtype=np.int8),
        samples=np.array(["S0", "S1"], dtype=object),
        variants_chrom=np.array(["1"], dtype=object),
        variants_pos=np.array([50], dtype=np.int64),
    )
    counting = _CountingMSPReader(msp_path)
    freq, counts = allele_freq_stream(
        one_snp,
        ancestry=1,
        laiobj=counting,
        lai_chunk_size=1,
        return_counts=True,
    )
    # Window 0 has LAI [0, 1, 1, 0]: S0.1 (allele 0) and S1.0 (allele 1) match ancestry 1
    np.testing.assert_array_equal(counts, [2])
    np.testing.assert_allclose(freq, [0.5])
    assert counting.windows_yielded <= 2


def test_weir_cockerham_3d_calldata_ploidy():
    from snputils.stats.fstats import fst

    snp_3d_auto = SNPObject(
        genotypes=np.array([[[0, 1], [1, 1], [0, 0], [0, 1]], [[1, 1], [0, 1], [0, 0], [0, 0]]], dtype=np.int8),
        calldata_ploidy=np.full((2, 4), 2, dtype=np.uint8),
        samples=np.array(["S0", "S1", "S2", "S3"]),
    )
    wc = fst(snp_3d_auto, ["A"], ["B"], sample_labels=["A", "A", "B", "B"], method="weir_cockerham", block_size=1)
    assert np.isfinite(wc["est"].iloc[0])

    snp_3d_hap = SNPObject(
        genotypes=np.array([[[1, -1], [1, 1], [0, -1], [0, 1]]], dtype=np.int8),
        calldata_ploidy=np.array([[1, 2, 1, 2]], dtype=np.uint8),
        samples=np.array(["S0", "S1", "S2", "S3"]),
    )
    with pytest.raises(ValueError, match="requires diploid genotypes"):
        fst(snp_3d_hap, ["A"], ["B"], sample_labels=["A", "A", "B", "B"], method="weir_cockerham", block_size=1)


def test_fstats_fast_path_degenerate_self_contrasts():
    from snputils.stats.fstats import d_stat, f4, f4_ratio

    rng = np.random.default_rng(1)
    snp_f4 = SNPObject(
        genotypes=np.hstack(
            [
                rng.binomial(2, 0.7, size=(200, 3)),
                rng.binomial(2, 0.4, size=(200, 5)),
                rng.binomial(2, 0.9, size=(200, 7)),
                rng.binomial(2, 0.05, size=(200, 11)),
            ]
        ).astype(np.int8),
        samples=np.array([f"S{i}" for i in range(26)]),
        variants_chrom=np.array(["1"] * 200),
        variants_pos=np.arange(1, 201) * 10000,
    )
    labels = np.array(["A"] * 3 + ["B"] * 5 + ["C"] * 7 + ["D"] * 11)
    for fn in (f4, d_stat):
        row = fn(snp_f4, ["A"], ["A"], ["C"], ["D"], sample_labels=labels, block_size=10).iloc[0]
        assert row["est"] == 0.0
        assert np.isnan(row["z"]) and np.isnan(row["p"])
    ratio_row = f4_ratio(
        snp_f4,
        num=[("A", "B", "C", "D")],
        den=[("A", "A", "C", "D")],
        sample_labels=labels,
        block_size=10,
    ).iloc[0]
    assert np.isnan(ratio_row["est"]) and np.isnan(ratio_row["z"]) and np.isnan(ratio_row["p"])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint32, np.int8, np.bool_, np.float32, np.float64])
def test_frequency_contrasts_are_independent_of_unrelated_missing_data(dtype):
    from snputils.stats import f4_ratio

    # The first four populations have contrasts -1, -1, +1, -1.
    af = np.array([[0, 1, 1, 0, 0], [0, 1, 1, 0, 1],
                   [1, 0, 1, 0, 0], [0, 1, 1, 0, 0]], dtype=dtype)
    counts = np.full(af.shape, 2, dtype=np.uint8)
    data = (af, counts, list("ABCDE"))
    for count in (2, 0):
        counts[0, -1] = count
        for stat in (f4, d_stat):
            row = stat(data, ["A"], ["B"], ["C"], ["D"], block_size=1).iloc[0]
            assert row.est == pytest.approx(-0.5)
            assert row.se == pytest.approx(0.5)
            assert row.n_snps == 4
        row = f4_ratio(data, [tuple("ABCD")], [tuple("ACBD")], block_size=1).iloc[0]
        assert row.est == pytest.approx(2 / 3)
        assert f3(data, ["A"], ["B"], ["C"], block_size=1).est.iloc[0] == pytest.approx(0.75)


@pytest.mark.parametrize("masked_field", ["frequency", "count"])
def test_masked_frequency_inputs_exclude_unobserved_loci(masked_field):
    af = np.ma.array([[0, 1, 1, 0], [1, 0, 1, 0]], dtype=np.uint8, mask=False)
    counts = np.ma.array(np.full(af.shape, 2), mask=False)
    (af if masked_field == "frequency" else counts).mask[1, 1] = True
    row = f4((af, counts, list("ABCD")), ["A"], ["B"], ["C"], ["D"]).iloc[0]
    assert row.n_snps == 1 and row.est == -1
