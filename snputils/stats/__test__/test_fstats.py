import numpy as np
import pandas as pd
import pytest

from snputils.snp.genobj.snpobj import SNPObject
from snputils.stats import f2, f3, f4, d_stat, f4_ratio, fst


def _toy_data():
    # Build simple AFs
    afs = np.array([
        [0.1, 0.1, 0.9, 0.9],
        [0.2, 0.2, 0.8, 0.8],
        [0.3, 0.32, 0.7, 0.7],
        [0.4, 0.48, 0.6, 0.6],
        [0.5, 0.5, 0.5, 0.5],
        [0.6, 0.55, 0.4, 0.35],
    ])
    counts = np.full_like(afs, 20)
    pops = ["A", "B", "C", "D"]
    return afs, counts, pops


def test_f2_uses_plink_fid_when_fid_differs_from_iid():
    gt = np.array(
        [
            [0, 0, 2, 2],
            [0, 0, 2, 2],
            [1, 1, 1, 1],
        ],
        dtype=np.int8,
    )
    samples = np.array(["i1", "i2", "i3", "i4"])
    fids = np.array(["A", "A", "B", "B"])
    obj = SNPObject(genotypes=gt, samples=samples, sample_fid=fids)
    explicit = f2(obj, pop1=["A"], pop2=["B"], sample_labels=["A", "A", "B", "B"], apply_correction=False, block_size=2)
    inferred = f2(obj, pop1=["A"], pop2=["B"], sample_labels=None, apply_correction=False, block_size=2)
    assert np.isclose(explicit.est.iloc[0], inferred.est.iloc[0], atol=1e-15)


def test_f2_ignores_fid_when_same_as_iid():
    gt = np.array([[0, 1], [1, 0]], dtype=np.int8)
    samples = np.array(["s0", "s1"])
    obj = SNPObject(genotypes=gt, samples=samples, sample_fid=samples.copy())
    res = f2(obj, apply_correction=False, block_size=1)
    assert res.shape[0] == 1
    assert {res.pop1.iloc[0], res.pop2.iloc[0]} == {"s0", "s1"}


def test_f2_basic():
    afs, counts, pops = _toy_data()
    res = f2((afs, counts, pops), block_size=2)
    # Symmetry on diagonal pairs
    ab = res[(res.pop1 == "A") & (res.pop2 == "B")].iloc[0]
    assert np.isfinite(ab.est)
    assert ab.n_blocks == 3
    assert ab.n_snps == 6


def test_f3_basic():
    afs, counts, pops = _toy_data()
    res = f3((afs, counts, pops), target=["A"], ref1=["B"], ref2=["C"], block_size=3)
    assert res.shape[0] == 1
    row = res.iloc[0]
    assert row.target == "A"
    assert np.isfinite(row.est)


def test_f4_and_d_basic():
    afs, counts, pops = _toy_data()
    quads = dict(a=["A"], b=["B"], c=["C"], d=["D"])
    res4 = f4((afs, counts, pops), **quads, block_size=2)
    resd = d_stat((afs, counts, pops), **quads, block_size=2)
    assert res4.shape[0] == 1
    assert resd.shape[0] == 1
    assert np.isfinite(res4.est.iloc[0])
    assert np.isfinite(resd.est.iloc[0])
    

def test_f4_ratio_basic():
    afs, counts, pops = _toy_data()
    num = [("A", "B", "C", "D")]
    den = [("A", "C", "B", "D")]
    res = f4_ratio((afs, counts, pops), num=num, den=den, block_size=2)
    assert res.shape[0] == 1
    assert np.isfinite(res.est.iloc[0])


def test_f4_identities_symmetry_and_signs():
    afs, counts, pops = _toy_data()
    base = f4((afs, counts, pops), a=["A"], b=["B"], c=["C"], d=["D"], block_size=2).est.iloc[0]
    swapped_pairs = f4((afs, counts, pops), a=["C"], b=["D"], c=["A"], d=["B"], block_size=2).est.iloc[0]
    swapped_ab = f4((afs, counts, pops), a=["B"], b=["A"], c=["C"], d=["D"], block_size=2).est.iloc[0]
    swapped_cd = f4((afs, counts, pops), a=["A"], b=["B"], c=["D"], d=["C"], block_size=2).est.iloc[0]

    assert np.isclose(base, swapped_pairs, atol=1e-12)
    assert np.isclose(base, -swapped_ab, atol=1e-12)
    assert np.isclose(base, -swapped_cd, atol=1e-12)


def test_f4_identity_additivity():
    afs, counts, pops = _toy_data()
    ab_cd = f4((afs, counts, pops), a=["A"], b=["B"], c=["C"], d=["D"], block_size=2).est.iloc[0]
    ac_bd = f4((afs, counts, pops), a=["A"], b=["C"], c=["B"], d=["D"], block_size=2).est.iloc[0]
    ad_cb = f4((afs, counts, pops), a=["A"], b=["D"], c=["C"], d=["B"], block_size=2).est.iloc[0]

    assert np.isclose(ab_cd, ac_bd + ad_cb, atol=1e-12)


def test_f2_equals_f4_self_definition():
    afs, counts, pops = _toy_data()
    f2_ab = f2((afs, counts, pops), pop1=["A"], pop2=["B"], apply_correction=True, block_size=2).est.iloc[0]
    f4_abab = f4((afs, counts, pops), a=["A"], b=["B"], c=["A"], d=["B"], block_size=2).est.iloc[0]
    assert np.isclose(f2_ab, f4_abab, atol=1e-12)


def test_f3_equals_f4_cross_definition():
    afs, counts, pops = _toy_data()
    f3_a_bc = f3((afs, counts, pops), target=["A"], ref1=["B"], ref2=["C"], apply_correction=True, block_size=2).est.iloc[0]
    f4_abac = f4((afs, counts, pops), a=["A"], b=["B"], c=["A"], d=["C"], block_size=2).est.iloc[0]
    assert np.isclose(f3_a_bc, f4_abac, atol=1e-12)


def test_f4_repeated_populations_apply_finite_sample_correction():
    afs = np.array([[0.25, 0.75]] * 4, dtype=float)
    counts = np.full_like(afs, 4.0)
    data = (afs, counts, ["A", "B"])

    f2_ab = f2(data, pop1=["A"], pop2=["B"], block_size=2).iloc[0]
    f4_abab = f4(data, a=["A"], b=["B"], c=["A"], d=["B"], block_size=2).iloc[0]

    assert np.isclose(f2_ab.est, 0.125, atol=1e-12)
    assert np.isclose(f4_abab.est, f2_ab.est, atol=1e-12)
    assert f4_abab.n_snps == f2_ab.n_snps


def test_f4_distinct_populations_remain_uncorrected():
    afs = np.array(
        [
            [0.25, 0.75, 0.20, 0.60],
            [0.40, 0.10, 0.80, 0.30],
        ]
    )
    counts = np.full_like(afs, 4.0)
    expected = np.mean((afs[:, 0] - afs[:, 1]) * (afs[:, 2] - afs[:, 3]))

    observed = f4(
        (afs, counts, ["A", "B", "C", "D"]),
        a=["A"],
        b=["B"],
        c=["C"],
        d=["D"],
        block_size=1,
    ).est.iloc[0]

    assert np.isclose(observed, expected, atol=1e-12)


def test_repeated_population_correction_handles_low_counts_and_f4_ratio():
    afs = np.array(
        [[0.25, 0.75], [0.20, 0.60], [0.40, np.nan], [0.80, 0.30]],
        dtype=float,
    )
    counts = np.full_like(afs, 4.0)
    counts[0, 0] = 1.0
    counts[2, 1] = 0.0
    data = (afs, counts, ["A", "B"])

    f2_ab = f2(data, pop1=["A"], pop2=["B"], block_size=1).iloc[0]
    f4_abab = f4(data, a=["A"], b=["B"], c=["A"], d=["B"], block_size=1).iloc[0]
    ratio = f4_ratio(
        data,
        num=[("A", "B", "A", "B")],
        den=[("B", "A", "B", "A")],
        block_size=1,
    ).iloc[0]

    assert np.isclose(f4_abab.est, f2_ab.est, atol=1e-12)
    assert f4_abab.n_snps == f2_ab.n_snps == 2
    assert np.isclose(ratio.est, 1.0, atol=1e-12)
    

def test_f3_corrected_equals_f4_minus_target_term():
    afs, counts, pops = _toy_data()
    t, a, b = "A", "B", "C"
    res_unc = f3((afs, counts, pops), target=[t], ref1=[a], ref2=[b],
                 apply_correction=False, block_size=2).est.iloc[0]
    res_cor = f3((afs, counts, pops), target=[t], ref1=[a], ref2=[b],
                 apply_correction=True, block_size=2).est.iloc[0]
    # All counts are 20 in _toy_data, so the mean correction is mean[p_t(1-p_t)/(20-1)]
    ti = pops.index(t)
    corr = np.mean(afs[:, ti] * (1 - afs[:, ti]) / (counts[:, ti] - 1))
    assert np.isclose(res_unc - corr, res_cor, atol=1e-12)


def test_f4_admixture_linearity():
    # Construct synthetic data with an admixed population Cmix = alpha*C1 + (1-alpha)*C2
    alpha = 0.3
    # 8 SNPs, 6 populations: A, B, C1, C2, Cmix, D
    A = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80])
    B = np.array([0.12, 0.18, 0.31, 0.39, 0.52, 0.58, 0.69, 0.79])
    C1 = np.array([0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65])
    C2 = np.array([0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25])
    D = np.array([0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20])
    Cmix = alpha * C1 + (1 - alpha) * C2
    afs = np.vstack([A, B, C1, C2, Cmix, D]).T  # shape (8, 6)
    counts = np.full_like(afs, 20)
    pops = ["A", "B", "C1", "C2", "Cmix", "D"]

    f4_cmix = f4((afs, counts, pops), a=["A"], b=["B"], c=["Cmix"], d=["D"], block_size=2).est.iloc[0]
    f4_c1 = f4((afs, counts, pops), a=["A"], b=["B"], c=["C1"], d=["D"], block_size=2).est.iloc[0]
    f4_c2 = f4((afs, counts, pops), a=["A"], b=["B"], c=["C2"], d=["D"], block_size=2).est.iloc[0]

    rhs = alpha * f4_c1 + (1 - alpha) * f4_c2
    assert np.isclose(f4_cmix, rhs, atol=1e-12)


def test_f4_as_sum_of_f2s():
    # Verify f4(A,B;C,D) = 1/2 [ f2(A,D) + f2(B,C) - f2(A,C) - f2(B,D) ]
    # Use uncorrected f2 to match algebraic identity on allele frequencies.
    afs, counts, pops = _toy_data()

    f4_ab_cd = f4((afs, counts, pops), a=["A"], b=["B"], c=["C"], d=["D"], block_size=2).est.iloc[0]

    f2_ad = f2((afs, counts, pops), pop1=["A"], pop2=["D"], apply_correction=False, block_size=2).est.iloc[0]
    f2_bc = f2((afs, counts, pops), pop1=["B"], pop2=["C"], apply_correction=False, block_size=2).est.iloc[0]
    f2_ac = f2((afs, counts, pops), pop1=["A"], pop2=["C"], apply_correction=False, block_size=2).est.iloc[0]
    f2_bd = f2((afs, counts, pops), pop1=["B"], pop2=["D"], apply_correction=False, block_size=2).est.iloc[0]

    rhs = 0.5 * (f2_ad + f2_bc - f2_ac - f2_bd)
    assert np.isclose(f4_ab_cd, rhs, atol=1e-12)


def test_f2_diagonal_behavior():
    afs, counts, pops = _toy_data()
    # Diagonal with no correction should be exactly zero
    res0 = f2((afs, counts, pops), pop1=["A"], pop2=["A"], apply_correction=False, block_size=2)
    assert np.isclose(res0.est.iloc[0], 0.0, atol=1e-15)
    # With correction, diagonal is not defined in the same sense; just ensure it is finite
    res1 = f2((afs, counts, pops), pop1=["A"], pop2=["A"], apply_correction=True, block_size=2)
    assert np.isfinite(res1.est.iloc[0])


def test_f2_correction_filters_n_le_1():
    afs, counts, pops = _toy_data()
    counts2 = counts.copy()
    counts2[0, 0] = 1  # SNP 0 pop A has n=1
    counts2[1, 1] = 1  # SNP 1 pop B has n=1
    r0 = f2((afs, counts2, pops), pop1=["A"], pop2=["B"], apply_correction=False, block_size=2).iloc[0]
    r1 = f2((afs, counts2, pops), pop1=["A"], pop2=["B"], apply_correction=True, block_size=2).iloc[0]
    assert r1.n_snps < r0.n_snps
    assert np.isfinite(r1.est)


def test_f3_correction_filters_target_n_le_1():
    afs, counts, pops = _toy_data()
    counts2 = counts.copy()
    counts2[0, pops.index("A")] = 1  # target A has n=1 at SNP 0
    r0 = f3((afs, counts2, pops), target=["A"], ref1=["B"], ref2=["C"], apply_correction=False, block_size=2).iloc[0]
    r1 = f3((afs, counts2, pops), target=["A"], ref1=["B"], ref2=["C"], apply_correction=True, block_size=2).iloc[0]
    assert r1.n_snps < r0.n_snps


def test_f4_trivial_zero_and_sign():
    afs, counts, pops = _toy_data()
    # If A==B or C==D, f4 should be 0
    z1 = f4((afs, counts, pops), a=["A"], b=["A"], c=["C"], d=["D"], block_size=2).est.iloc[0]
    z2 = f4((afs, counts, pops), a=["A"], b=["B"], c=["C"], d=["C"], block_size=2).est.iloc[0]
    assert np.isclose(z1, 0.0, atol=1e-15)
    assert np.isclose(z2, 0.0, atol=1e-15)
    # Swap within a pair flips the sign
    base = f4((afs, counts, pops), a=["A"], b=['B'], c=['C'], d=['D'], block_size=2).est.iloc[0]
    flip = f4((afs, counts, pops), a=["B"], b=['A'], c=['C'], d=['D'], block_size=2).est.iloc[0]
    assert np.isclose(base, -flip, atol=1e-15)


def test_f4_ratio_negative_denominator():
    afs, counts, pops = _toy_data()
    # Make denominator f4 likely negative by swapping references
    num = [("A", "B", "C", "D")]
    den = [("A", "B", "D", "C")]
    res = f4_ratio((afs, counts, pops), num=num, den=den, block_size=2).iloc[0]
    assert np.isfinite(res.est)
    # Denominator should be near -numerator in this toy, so ratio near -1
    assert res.est < 0


def test_empty_block_is_dropped():
    afs, counts, pops = _toy_data()
    # Make SNPs 0-1 invalid for A or B to wipe out block 0 when block_size=2
    counts2 = counts.copy()
    counts2[0:2, pops.index("A")] = 0
    res = f2((afs, counts2, pops), pop1=["A"], pop2=["B"], apply_correction=False, block_size=2).iloc[0]
    # Originally 3 blocks. Now first block is empty, so contributing blocks should be 2
    assert res.n_blocks == 2


def test_results_invariant_to_snp_order_with_labels():
    afs, counts, pops = _toy_data()
    n = afs.shape[0]
    labels = np.array([0,0,1,1,2,2])
    base = f4((afs, counts, pops), a=["A"], b=["B"], c=["C"], d=["D"], blocks=labels).est.iloc[0]
    perm = np.random.permutation(n)
    base2 = f4((afs[perm], counts[perm], pops), a=["A"], b=["B"], c=["C"], d=["D"], blocks=labels[perm]).est.iloc[0]
    assert np.isclose(base, base2, atol=1e-15)


def test_missing_afs_and_zero_counts_are_ignored():
    afs, counts, pops = _toy_data()
    afs2 = afs.copy().astype(float)
    afs2[3, pops.index("C")] = np.nan
    counts2 = counts.copy()
    counts2[4, pops.index("D")] = 0
    res = f4((afs2, counts2, pops), a=["A"], b=["B"], c=["C"], d=["D"], block_size=2).iloc[0]
    assert np.isfinite(res.est)
    # Should have fewer SNPs than the original 6
    assert res.n_snps < 6


def test_d_stat_zero_when_pairs_equal():
    afs, counts, pops = _toy_data()
    # If C==D, numerator is zero for every SNP
    res = d_stat((afs, counts, pops), a=["A"], b=["B"], c=["C"], d=["C"], block_size=2).iloc[0]
    assert np.isclose(res.est, 0.0, atol=1e-15)


def test_all_snps_invalid_returns_nan():
    afs, counts, pops = _toy_data()
    counts2 = counts.copy()
    counts2[:, :] = 0
    res = f4((afs, counts2, pops), a=["A"], b=["B"], c=["C"], d=["D"]).iloc[0]
    assert np.isnan(res.est) and np.isnan(res.se) and np.isnan(res.z) and np.isnan(res.p)
    assert res.n_blocks == 0 and res.n_snps == 0


def test_fst_hudson_basic():
    afs, counts, pops = _toy_data()
    res = fst((afs, counts, pops), pop1=["A"], pop2=["B"], method="hudson", block_size=2)
    assert res.shape[0] == 1
    row = res.iloc[0]
    assert row.method == "hudson"
    assert np.isfinite(row.est)
    assert row.n_blocks == 3
    assert row.n_snps == 6


def test_fst_weir_cockerham_basic():
    genotypes = np.array(
        [
            [1, 1, 0, 0, 1, 1, 2, 2],
            [2, 0, 0, 0, 0, 2, 2, 2],
        ],
        dtype=np.int8,
    )
    labels = np.array(["X"] * 4 + ["Y"] * 4)
    res = fst(
        SNPObject(genotypes=genotypes),
        pop1=["X"],
        pop2=["Y"],
        sample_labels=labels,
        method="weir_cockerham",
        block_size=1,
    )
    assert res.shape[0] == 1
    row = res.iloc[0]
    assert row.method == "weir_cockerham"
    assert np.isfinite(row.est)
    assert row.n_blocks == 2
    assert row.n_snps == 2


def test_fst_weir_cockerham_rejects_allele_frequency_summaries():
    afs, counts, pops = _toy_data()

    with pytest.raises(ValueError, match="observed heterozygosity"):
        fst((afs, counts, pops), pop1=["A"], pop2=["B"], method="weir_cockerham")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"pseudohaploid": True}, "pseudohaploid"),
        ({"ancestry": "0"}, "ancestry-specific"),
    ],
)
def test_fst_weir_cockerham_rejects_unsupported_call_types(kwargs, message):
    snpobj = SNPObject(genotypes=np.array([[0, 1, 1, 2]], dtype=np.int8))

    with pytest.raises(ValueError, match=message):
        fst(
            snpobj,
            pop1=["X"],
            pop2=["Y"],
            sample_labels=["X", "X", "Y", "Y"],
            method="weir_cockerham",
            **kwargs,
        )


@pytest.mark.parametrize(
    "snpobj",
    [
        SNPObject(
            genotypes=np.array([[0, 1, 1, 2]], dtype=np.int8),
            variants_alt=np.array(["G,T"]),
        ),
        SNPObject(
            genotypes=np.array([[[0, 0], [0, 2], [0, 1], [1, 1]]], dtype=np.int8),
        ),
    ],
)
def test_fst_weir_cockerham_rejects_multiallelic_calls(snpobj):
    with pytest.raises(ValueError, match="biallelic"):
        fst(
            snpobj,
            pop1=["X"],
            pop2=["Y"],
            sample_labels=["X", "X", "Y", "Y"],
            method="weir_cockerham",
        )


def test_fst_all_pairs_default():
    afs, counts, pops = _toy_data()
    res = fst((afs, counts, pops), method="hudson", block_size=2)
    # 4 pops → 6 unordered pairs
    assert res.shape[0] == 6
    assert set(res.method.unique()) == {"hudson"}


def test_fst_invalid_method_raises():
    afs, counts, pops = _toy_data()
    try:
        fst((afs, counts, pops), pop1=["A"], pop2=["B"], method="not-a-method")
        assert False, "expected ValueError"
    except ValueError:
        assert True


def test_fst_ignores_snp_with_too_small_n():
    afs, counts, pops = _toy_data()
    counts2 = counts.copy()
    counts2[0, pops.index("A")] = 1
    r_h = fst((afs, counts2, pops), pop1=["A"], pop2=["B"], method="hudson", block_size=2).iloc[0]
    assert r_h.n_snps < 6
    assert np.isfinite(r_h.est)


def test_fst_weir_cockerham_ignores_snp_with_too_few_called_individuals():
    genotypes = np.array(
        [
            [1, -1, -1, -1, 1, 1, 2, 2],
            [1, 1, 0, 0, 1, 1, 2, 2],
        ],
        dtype=np.int8,
    )
    labels = np.array(["X"] * 4 + ["Y"] * 4)

    row = fst(
        SNPObject(genotypes=genotypes),
        pop1=["X"],
        pop2=["Y"],
        sample_labels=labels,
        method="weir_cockerham",
        block_size=1,
    ).iloc[0]

    assert row.n_snps == 1
    assert np.isfinite(row.est)


def test_fst_blocks_with_labels_invariant():
    afs, counts, pops = _toy_data()
    n = afs.shape[0]
    labels = np.array([0,0,1,1,2,2])
    base = fst((afs, counts, pops), pop1=["A"], pop2=["B"], method="hudson", blocks=labels).est.iloc[0]
    perm = np.random.permutation(n)
    alt  = fst((afs[perm], counts[perm], pops), pop1=["A"], pop2=["B"], method="hudson", blocks=labels[perm]).est.iloc[0]
    assert np.isclose(base, alt, atol=1e-15)

@pytest.mark.parametrize(
    ("genotypes", "expected"),
    [
        ([1, 1, 0, 0, 1, 1, 2, 2], 1.0 / 3.0),
        ([2, 0, 0, 0, 0, 2, 2, 2], 0.2),
    ],
)
def test_fst_weir_cockerham_uses_observed_heterozygosity(genotypes, expected):
    labels = np.array(["X"] * 4 + ["Y"] * 4)
    snpobj = SNPObject(genotypes=np.asarray([genotypes], dtype=np.int8))

    estimate = fst(
        snpobj,
        pop1=["X"],
        pop2=["Y"],
        sample_labels=labels,
        method="weir_cockerham",
        block_size=1,
    ).est.iloc[0]

    assert np.isclose(estimate, expected, rtol=1e-12, atol=1e-12)


def test_fst_weir_cockerham_accepts_diploid_allele_calls():
    dosages = np.array([[1, 1, 0, 0, 1, 1, 2, 2]], dtype=np.int8)
    alleles = np.stack([dosages // 2, dosages - dosages // 2], axis=2)
    labels = np.array(["X"] * 4 + ["Y"] * 4)

    dosage_estimate = fst(
        SNPObject(genotypes=dosages),
        pop1=["X"],
        pop2=["Y"],
        sample_labels=labels,
        method="weir_cockerham",
    ).est.iloc[0]
    allele_estimate = fst(
        SNPObject(genotypes=alleles),
        pop1=["X"],
        pop2=["Y"],
        sample_labels=labels,
        method="weir_cockerham",
    ).est.iloc[0]

    assert np.isclose(allele_estimate, dosage_estimate, rtol=1e-12, atol=1e-12)


def test_fst_tsallis_basic():
    afs, counts, pops = _toy_data()
    res = fst((afs, counts, pops), pop1=["A"], pop2=["B"], method="tsallis", block_size=2)
    assert res.shape[0] == 1
    row = res.iloc[0]
    assert row.method == "tsallis"
    assert row.q == 2.0
    assert row.tsallis_weights == "equal"
    assert np.isfinite(row.est)
    assert row.n_blocks == 3
    assert row.n_snps == 6


def test_fst_tsallis_q2_equal_weights_matches_manual():
    afs = np.array([[0.10, 0.90],
                    [0.25, 0.75],
                    [0.40, 0.60]], dtype=float)
    counts = np.array([[40, 30],
                       [40, 30],
                       [40, 30]], dtype=float)
    pops = ["X", "Y"]

    p1, p2 = afs[:, 0], afs[:, 1]
    w1 = w2 = 0.5
    p_bar = w1 * p1 + w2 * p2
    h_total = 2.0 * p_bar * (1.0 - p_bar)
    h_within = w1 * 2.0 * p1 * (1.0 - p1) + w2 * 2.0 * p2 * (1.0 - p2)
    expected = np.sum(h_total - h_within) / np.sum(h_total)

    res = fst(
        (afs, counts, pops),
        pop1=["X"],
        pop2=["Y"],
        method="tsallis",
        q=2.0,
        tsallis_weights="equal",
        block_size=3,
    ).est.iloc[0]
    assert np.isclose(res, expected, rtol=1e-12, atol=1e-12)


def test_fst_tsallis_q2_sample_size_weights_matches_manual():
    afs = np.array([[0.10, 0.90],
                    [0.25, 0.75],
                    [0.40, 0.60]], dtype=float)
    counts = np.array([[40, 30],
                       [40, 30],
                       [40, 30]], dtype=float)
    pops = ["X", "Y"]

    p1, p2 = afs[:, 0], afs[:, 1]
    n1, n2 = counts[:, 0], counts[:, 1]
    n = n1 + n2
    w1, w2 = n1 / n, n2 / n
    p_bar = w1 * p1 + w2 * p2
    h_total = 2.0 * p_bar * (1.0 - p_bar)
    h_within = w1 * 2.0 * p1 * (1.0 - p1) + w2 * 2.0 * p2 * (1.0 - p2)
    expected = np.sum(h_total - h_within) / np.sum(h_total)

    res = fst(
        (afs, counts, pops),
        pop1=["X"],
        pop2=["Y"],
        method="tsallis",
        q=2.0,
        tsallis_weights="sample_size",
        block_size=3,
    ).est.iloc[0]
    assert np.isclose(res, expected, rtol=1e-12, atol=1e-12)


def test_fst_tsallis_identical_populations_zero():
    afs = np.array([[0.1, 0.1],
                    [0.3, 0.3],
                    [0.7, 0.7]], dtype=float)
    counts = np.full_like(afs, 40.0)
    pops = ["X", "Y"]

    est = fst(
        (afs, counts, pops),
        pop1=["X"],
        pop2=["Y"],
        method="tsallis",
        q=2.0,
        block_size=2,
    ).est.iloc[0]
    assert np.isclose(est, 0.0, atol=1e-12)


def test_fst_tsallis_invalid_q_raises():
    afs, counts, pops = _toy_data()
    for bad_q in [0.0, -1.0, float("nan")]:
        try:
            fst((afs, counts, pops), pop1=["A"], pop2=["B"], method="tsallis", q=bad_q)
            assert False, f"expected ValueError for q={bad_q}"
        except ValueError:
            assert True


def test_fst_tsallis_invalid_weights_raises():
    afs, counts, pops = _toy_data()
    try:
        fst((afs, counts, pops), pop1=["A"], pop2=["B"], method="tsallis", tsallis_weights="bad")
        assert False, "expected ValueError"
    except ValueError:
        assert True


def test_fst_tsallis_blocks_with_labels_invariant():
    afs, counts, pops = _toy_data()
    n = afs.shape[0]
    labels = np.array([0, 0, 1, 1, 2, 2])
    base = fst(
        (afs, counts, pops),
        pop1=["A"],
        pop2=["B"],
        method="tsallis",
        blocks=labels,
    ).est.iloc[0]
    perm = np.random.permutation(n)
    alt = fst(
        (afs[perm], counts[perm], pops),
        pop1=["A"],
        pop2=["B"],
        method="tsallis",
        blocks=labels[perm],
    ).est.iloc[0]
    assert np.isclose(base, alt, atol=1e-15)


def test_fst_hudson_identical_populations_expected_bias():
    # Two identical pops across SNPs; equal haplotype counts per pop (n=40)
    afs = np.array([[0.1, 0.1],
                    [0.3, 0.3],
                    [0.7, 0.7]], dtype=float)
    counts = np.full_like(afs, 40.0)  # haplotype counts, equal across SNPs
    pops = ["X", "Y"]

    est = fst((afs, counts, pops), pop1=["X"], pop2=["Y"], method="hudson", block_size=2).est.iloc[0]
    expected = -1.0 / (40.0 - 1.0)   # = -1/39
    assert np.isclose(est, expected, atol=1e-12)


def test_fst_weir_cockerham_distinguishes_genotypes_with_identical_frequencies():
    labels = np.array(["X", "X", "Y", "Y"])
    all_heterozygous = SNPObject(genotypes=np.array([[1, 1, 1, 1]], dtype=np.int8))
    balanced_homozygous = SNPObject(genotypes=np.array([[0, 2, 0, 2]], dtype=np.int8))

    heterozygous_estimate = fst(
        all_heterozygous,
        pop1=["X"],
        pop2=["Y"],
        sample_labels=labels,
        method="weir_cockerham",
    ).est.iloc[0]
    homozygous_estimate = fst(
        balanced_homozygous,
        pop1=["X"],
        pop2=["Y"],
        sample_labels=labels,
        method="weir_cockerham",
    ).est.iloc[0]

    assert np.isclose(heterozygous_estimate, 0.0, atol=1e-12)
    assert np.isclose(homozygous_estimate, -1.0, atol=1e-12)


def test_fst_hudson_matches_weighted_block_estimate():
    afs, counts, pops = _toy_data()
    # Use A and B from toy; all counts are 20 so masks align
    pop1 = ["A"]
    pop2 = ["B"]
    # Fst (Hudson)
    fst_row = fst((afs, counts, pops), pop1=pop1, pop2=pop2, method="hudson", block_size=2).iloc[0]
    # f2 sums: corrected (numerator) and uncorrected (part of denominator)
    f2_corr_row = f2((afs, counts, pops), pop1=pop1, pop2=pop2, apply_correction=True, block_size=2).iloc[0]
    f2_unc_row = f2((afs, counts, pops), pop1=pop1, pop2=pop2, apply_correction=False, block_size=2).iloc[0]
    num_sum = f2_corr_row.est * f2_corr_row.n_snps
    f2_unc_sum = f2_unc_row.est * f2_unc_row.n_snps
    # Within-pop expected heterozygosities (per-snp p(1-p) terms sum to 0.5*(2p(1-p)) per pop)
    i = pops.index(pop1[0])
    j = pops.index(pop2[0])
    p_i = afs[:, i]
    p_j = afs[:, j]
    within_sum = np.sum(p_i * (1.0 - p_i) + p_j * (1.0 - p_j))
    den_sum = f2_unc_sum + within_sum
    # Raw Hudson identity on the complete data:
    # num = corrected f2 sum, den = uncorrected f2 + within-pop het sum.
    raw_ratio = num_sum / den_sum

    block_ids = np.arange(afs.shape[0]) // 2
    n_blocks = int(block_ids.max()) + 1
    num_block = np.zeros(n_blocks, dtype=float)
    den_block = np.zeros(n_blocks, dtype=float)
    for b in range(n_blocks):
        idx = block_ids == b
        pi = p_i[idx]
        pj = p_j[idx]
        ni = counts[idx, i]
        nj = counts[idx, j]
        dxy = pi * (1.0 - pj) + pj * (1.0 - pi)
        num_snp = dxy - pi * (1.0 - pi) * (ni / (ni - 1.0)) - pj * (1.0 - pj) * (nj / (nj - 1.0))
        num_block[b] = float(np.sum(num_snp))
        den_block[b] = float(np.sum(dxy))

    block_lengths = np.bincount(block_ids, minlength=n_blocks).astype(float)
    block_estimates = num_block / den_block
    weight_sum = float(np.sum(block_lengths))
    total = float(np.average(block_estimates, weights=block_lengths))
    relative_lengths = block_lengths / weight_sum
    leave_one_out = (total - block_estimates * relative_lengths) / (1.0 - relative_lengths)
    h = weight_sum / block_lengths
    weighted_block_estimate = float(np.average(leave_one_out, weights=(1.0 - 1.0 / h)))

    assert np.isclose(raw_ratio, num_block.sum() / den_block.sum(), rtol=1e-12, atol=1e-12)
    assert not np.isclose(weighted_block_estimate, raw_ratio, rtol=1e-6, atol=1e-8)
    assert np.isclose(fst_row.est, weighted_block_estimate, rtol=1e-12, atol=1e-12)


def test_fst_hudson_weighted_blocks_with_missing_data():
    afs = np.array([
        [0.01, 0.02],
        [0.01, 0.02],
        [0.10, 0.90],
        [0.10, 0.90],
        [0.40, 0.60],
        [np.nan, 0.50],
    ])
    counts = np.full_like(afs, 100.0)
    counts[-1, 0] = 0.0

    p1 = afs[:-1, 0]
    p2 = afs[:-1, 1]
    n1 = counts[:-1, 0]
    n2 = counts[:-1, 1]
    dxy = p1 * (1.0 - p2) + p2 * (1.0 - p1)
    pi1 = 2.0 * p1 * (1.0 - p1) * n1 / (n1 - 1.0)
    pi2 = 2.0 * p2 * (1.0 - p2) * n2 / (n2 - 1.0)
    num_snp = dxy - 0.5 * (pi1 + pi2)
    num_block = np.array([num_snp[:2].sum(), num_snp[2:4].sum(), num_snp[4:].sum()])
    den_block = np.array([dxy[:2].sum(), dxy[2:4].sum(), dxy[4:].sum()])
    block_lengths = np.array([2.0, 2.0, 1.0])
    block_estimates = num_block / den_block
    total = float(np.average(block_estimates, weights=block_lengths))
    relative_lengths = block_lengths / block_lengths.sum()
    leave_one_out = (total - block_estimates * relative_lengths) / (1.0 - relative_lengths)
    h = block_lengths.sum() / block_lengths
    expected = float(np.average(leave_one_out, weights=(1.0 - 1.0 / h)))

    result = fst(
        (afs, counts, ["A", "B"]),
        pop1=["A"],
        pop2=["B"],
        method="hudson",
        block_size=2,
    )

    assert np.isclose(result.est.iloc[0], expected, rtol=1e-12, atol=1e-12)


def test_fst_and_f2_pseudohaploid():
    # A: 2 diploid samples
    # B: 2 pseudohaploid samples (no hets)
    gt = np.array([
        # S0(A) S1(A) S2(B) S3(B)
        [ 1.0,  0.0,  0.0,  2.0],
        [ 0.0,  1.0,  2.0,  0.0],
        [ 2.0,  1.0,  2.0,  2.0],
    ])
    samples = np.array(["s0", "s1", "s2", "s3"])
    labels = np.array(["A", "A", "B", "B"])
    obj = SNPObject(genotypes=gt, samples=samples)

    # 1. Fst
    res_fst_false = fst(obj, pop1=["A"], pop2=["B"], sample_labels=labels, method="hudson", pseudohaploid=False)
    res_fst_true = fst(obj, pop1=["A"], pop2=["B"], sample_labels=labels, method="hudson", pseudohaploid=True)
    
    # Frequencies are exactly the same (0.5, 0.5, 1.0) for pop B in both cases.
    # But counts differ: n=4 (False) vs n=2 (True).
    # Since pi_B uses n/(n-1), it will be larger for n=2.
    # Therefore, the numerator of Fst (d_xy - 0.5(pi_x + pi_y)) will be smaller.
    assert res_fst_false.est.iloc[0] != res_fst_true.est.iloc[0]
    assert res_fst_true.est.iloc[0] < res_fst_false.est.iloc[0]

    # 2. f2
    res_f2_false = f2(obj, pop1=["A"], pop2=["B"], sample_labels=labels, pseudohaploid=False)
    res_f2_true = f2(obj, pop1=["A"], pop2=["B"], sample_labels=labels, pseudohaploid=True)
    
    # Similarly, f2 uses p*(1-p)/(n-1) correction.
    # With n=2, correction is larger, so corrected f2 is smaller.
    assert res_f2_false.est.iloc[0] != res_f2_true.est.iloc[0]
    assert res_f2_true.est.iloc[0] < res_f2_false.est.iloc[0]


@pytest.mark.parametrize("order", [[0, 1, 2, 3, 4], [1, 0, 2, 3, 4]])
def test_ancestry_specific_f4_is_invariant_to_named_lai_order(order):
    from snputils.ancestry.genobj.local import LocalAncestryObject

    samples = np.array(["a0", "a1", "b", "c", "d"])
    gt = np.tile([[[1, 1], [0, 0], [1, 0], [1, 1], [0, 0]]], (8, 1, 1))
    gt[::2, 3, 1] = 0
    obj = SNPObject(samples=samples, genotypes=gt, variants_chrom=np.repeat("1", 8), variants_pos=np.arange(1, 9))
    lai = LocalAncestryObject(
        samples=samples[order], haplotypes=[f"{sid}.{h}" for sid in samples[order] for h in (0, 1)],
        lai=np.repeat(np.array([0, 1, 0, 0, 0])[order], 2)[None, :],
        chromosomes=np.array(["1"]), physical_pos=np.array([[1, 8]]),
    )
    row = f4(obj, ["A"], ["B"], ["C"], ["D"], sample_labels=["A", "A", "B", "C", "D"],
             ancestry=0, laiobj=lai, block_size=1).iloc[0]
    # A contributes its ALT homozygote at all eight SNPs.
    assert row.est == pytest.approx(.375)
    assert row.p == pytest.approx(2.067065818078214e-15, rel=1e-10, abs=0)


@pytest.mark.parametrize("block_size", [1, 2])
@pytest.mark.parametrize("with_missing", [False, True])
def test_f4_ratio_retains_numerator_when_local_denominator_is_zero(block_size, with_missing):
    af = np.tile([[0, .5, .5, 1, 0], [.75, 1, .5, 1, 0]], (4, 1))
    if with_missing:
        af = np.vstack([af, np.full(5, np.nan)])
    data = (af, np.full_like(af, 20), ["X", "A", "O", "C", "D"])
    row = f4_ratio(data, [("X", "O", "C", "D")], [("A", "O", "C", "D")], block_size=block_size).iloc[0]
    assert row.n_snps == 8
    assert row.est == pytest.approx(-0.125 / 0.25)
    num = (af[:8, 0] - af[:8, 2]).reshape(-1, block_size).sum(axis=1)
    den = (af[:8, 1] - af[:8, 2]).reshape(-1, block_size).sum(axis=1)
    loo = (num.sum() - num) / (den.sum() - den)
    assert row.se == pytest.approx(np.sqrt((len(loo) - 1) * np.var(loo)))


def test_f4_ratio_with_undefined_leave_one_out_retains_full_estimate():
    af = np.array([[0, .5, .5, 1, 0], [.75, 1, .5, 1, 0]])
    data = (af, np.full_like(af, 20), ["X", "A", "O", "C", "D"])
    row = f4_ratio(data, [("X", "O", "C", "D")], [("A", "O", "C", "D")], block_size=1).iloc[0]
    assert row.est == -.5 and row.n_blocks == 2 and row.n_snps == 2
    assert np.isnan(row.se) and np.isnan(row.p)


@pytest.mark.parametrize("incomplete", [False, True])
def test_f3_repeated_populations(incomplete):
    afs, counts, pops = _toy_data()
    if incomplete:
        counts[0, 0] = 1
        counts[1, 1] = 0
        afs[1, 1] = np.nan
    data = afs, counts, pops
    rows = f3(data, block_size=1).set_index(["target", "ref1", "ref2"])
    for triple in [("A", "A", "B"), ("A", "B", "A"), ("A", "A", "A")]:
        row = rows.loc[triple]
        assert row.est == row.se == 0
        assert np.isnan(row.p)
    expected = f2(data, ["A"], ["B"], block_size=1).iloc[0]
    row = rows.loc["A", "B", "B"]
    np.testing.assert_allclose([row.est, row.se, row.n_snps], [expected.est, expected.se, expected.n_snps])


@pytest.mark.parametrize("use_alleles", [False, True])
def test_f4_respects_masked_genotypes(use_alleles):
    gt = np.array([[0, 2, 2, 2, 0, 0, 0, 0, 0, 2, 2, v] for v in (0, 1, 2)], dtype=np.uint8)
    mask = np.broadcast_to([False, True, True, False, True, True] + [False] * 6, gt.shape)
    if use_alleles:
        gt = np.stack((gt > 0, gt > 1), axis=-1).astype(np.uint8)
        mask = np.broadcast_to(mask[..., None], gt.shape)
    args = dict(a=["A"], b=["B"], c=["C"], d=["D"],
                sample_labels=np.repeat(["A", "B", "C", "D"], 3), block_size=1)
    masked = SNPObject(genotypes=np.ma.array(gt, mask=mask))
    expected = f4(SNPObject(genotypes=np.where(mask, -1, gt.astype(np.int8))), **args)
    pd.testing.assert_frame_equal(f4(masked, **args), expected)
    assert expected["est"].item() == pytest.approx(5 / 6)
