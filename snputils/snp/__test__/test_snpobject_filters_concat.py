import numpy as np
import pandas as pd
import pytest

from snputils.ibd.genobj.ibdobj import IBDObject
from snputils.phenotype.genobj.phenobj import PhenotypeObject
from snputils.snp.genobj.snpobj import SNPObject


def _toy_snpobj() -> SNPObject:
    return SNPObject(
        genotypes=np.array(
            [
                [[0, 0], [0, 1], [1, 1]],
                [[0, 0], [-1, -1], [0, 0]],
                [[0, 0], [0, 0], [0, 0]],
                [[0, 0], [0, 1], [0, 0]],
                [[0, 0], [0, 1], [0, 0]],
            ],
            dtype=np.int8,
        ),
        samples=np.array(["s1", "s2", "s3"]),
        sample_fid=np.array(["A", "A", "B"]),
        variants_ref=np.array(["A", "C", "G", "AT", "T"], dtype=object),
        variants_alt=np.array(["G", "T", "A", "A", "C,G"], dtype=object),
        variants_chrom=np.array(["1", "1", "1", "1", "1"], dtype=object),
        variants_id=np.array(["v1", "v2", "v3", "v4", "v5"], dtype=object),
        variants_pos=np.array([10, 20, 30, 40, 50]),
    )


def test_variant_filters_cover_biallelic_complete_and_variable_genotypes():
    snpobj = _toy_snpobj()

    filtered = (
        snpobj
        .filter_biallelic_variants(snv_only=True)
        .filter_complete_genotypes()
        .filter_variable_genotypes()
    )

    assert filtered.variants_id.tolist() == ["v1"]
    assert filtered.genotypes.shape == (1, 3, 2)


def test_filter_variable_genotypes_compares_unordered_allele_pairs():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [[0, 2], [1, 1]],
                [[0, 1], [1, 0]],
            ],
            dtype=np.int8,
        ),
        variants_id=np.array(["different_genotypes", "phase_only"], dtype=object),
    )

    filtered = snpobj.filter_variable_genotypes()

    assert filtered.variants_id.tolist() == ["different_genotypes"]


def test_filter_variants_accepts_boolean_mask():
    snpobj = _toy_snpobj()

    filtered = snpobj.filter_variants(mask=[True, False, True, False, False])

    assert filtered.variants_id.tolist() == ["v1", "v3"]


def test_filter_variants_drops_unloaded_placeholder_info_column():
    """VCF reader uses length-0 arrays when INFO was not loaded; mask must still apply."""
    snpobj = SNPObject(
        genotypes=np.zeros((4, 1, 2), dtype=np.int8),
        samples=np.array(["s1"], dtype=object),
        variants_ref=np.array(["A", "C", "G", "T"], dtype=object),
        variants_alt=np.array(["G", "T", "A", "C"], dtype=object),
        variants_chrom=np.array(["1", "1", "1", "1"], dtype=object),
        variants_pos=np.array([1, 2, 3, 4], dtype=np.int32),
        variants_info=np.array([], dtype=object),
    )
    filtered = snpobj.filter_variants(mask=[True, False, True, False])
    assert filtered.n_snps == 2
    assert filtered.variants_info is None


def test_filter_samples_by_index_works_without_sample_ids():
    genotypes = np.array(
        [
            [[0, 0], [0, 1], [1, 1]],
            [[1, 0], [1, 1], [0, 0]],
        ],
        dtype=np.int8,
    )
    snpobj = SNPObject(genotypes=genotypes)

    filtered = snpobj.filter_samples(indexes=[0, 2])

    assert filtered.samples is None
    np.testing.assert_array_equal(filtered.genotypes, genotypes[:, [0, 2], :])


def _call_rate_snpobj() -> SNPObject:
    return SNPObject(
        genotypes=np.array(
            [
                [[0, 0], [0, 1], [1, 1]],
                [[0, -1], [-1, -1], [0, 0]],
                [[np.nan, 0], [1, 1], [0, 1]],
                [[-1, -1], [-1, -1], [-1, -1]],
            ]
        ),
        samples=np.array(["s1", "s2", "s3"]),
        sample_fid=np.array(["F1", "F2", "F3"]),
        variants_id=np.array(["v1", "v2", "v3", "v4"], dtype=object),
    )


def _manual_grm(dosages: np.ndarray, min_variants: int = 1) -> tuple[np.ndarray, np.ndarray]:
    dosages = np.asarray(dosages, dtype=float)
    called = np.isfinite(dosages)
    called_per_variant = called.sum(axis=1)
    allele_sum = np.where(called, dosages, 0.0).sum(axis=1)
    allele_freq = np.full(dosages.shape[0], np.nan, dtype=float)
    nonempty = called_per_variant > 0
    allele_freq[nonempty] = allele_sum[nonempty] / (2.0 * called_per_variant[nonempty])
    variance = 2.0 * allele_freq * (1.0 - allele_freq)
    informative = np.isfinite(variance) & (variance > 0)

    called = called[informative]
    allele_freq = allele_freq[informative]
    standardized = (
        dosages[informative] - (2.0 * allele_freq[:, None])
    ) / np.sqrt(2.0 * allele_freq[:, None] * (1.0 - allele_freq[:, None]))
    standardized[~called] = 0.0
    counts = called.astype(np.int64).T @ called.astype(np.int64)
    numerator = standardized.T @ standardized
    relatedness = np.full(numerator.shape, np.nan, dtype=float)
    valid = counts >= min_variants
    relatedness[valid] = numerator[valid] / counts[valid]
    return relatedness, counts


def _toy_ibdobj() -> IBDObject:
    return IBDObject(
        sample_id_1=np.array(["A", "A", "B", "A", "A"], dtype=object),
        haplotype_id_1=np.array([1, 1, 1, 1, 1], dtype=int),
        sample_id_2=np.array(["B", "B", "C", "C", "D"], dtype=object),
        haplotype_id_2=np.array([2, 2, 2, 2, 2], dtype=int),
        chrom=np.array(["1", "1", "1", "1", "1"], dtype=object),
        start=np.array([1, 101, 201, 301, 401], dtype=int),
        end=np.array([100, 200, 300, 400, 500], dtype=int),
        length_cm=np.array([20.0, 10.0, 5.0, 2.0, 100.0], dtype=float),
        segment_type=np.array(["IBD1", "IBD2", "IBD1", "IBD1", "IBD1"], dtype=object),
    )


def test_call_rate_from_3d_genotypes_treats_partial_missing_and_nan_as_missing():
    snpobj = _call_rate_snpobj()

    np.testing.assert_allclose(
        snpobj.variant_call_rate(),
        np.array([1.0, 1.0 / 3.0, 2.0 / 3.0, 0.0]),
    )
    np.testing.assert_allclose(
        snpobj.sample_call_rate(),
        np.array([0.25, 0.5, 0.75]),
    )

    call_rate_df = snpobj.variant_call_rate(as_dataframe=True)
    assert call_rate_df.columns.tolist() == ["variant_call_rate"]
    np.testing.assert_allclose(
        call_rate_df["variant_call_rate"],
        np.array([1.0, 1.0 / 3.0, 2.0 / 3.0, 0.0]),
    )


def test_call_rate_from_2d_dosages_treats_negative_and_nan_as_missing():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 1.0, np.nan],
                [2.0, -1.0, 0.0],
                [-1.0, np.nan, -1.0],
            ]
        )
    )

    np.testing.assert_allclose(
        snpobj.variant_call_rate(),
        np.array([2.0 / 3.0, 2.0 / 3.0, 0.0]),
    )
    np.testing.assert_allclose(
        snpobj.sample_call_rate(),
        np.array([2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
    )


def test_call_rate_from_integer_alleles_requires_both_calls():
    genotypes = np.array([[[0, 1], [-9, 1]], [[0, -1], [1, 1]], [[0, 0], [1, 0]]], dtype=np.int8)
    snpobj = SNPObject(genotypes=genotypes)

    np.testing.assert_array_equal(snpobj.variant_call_rate(), [0.5, 0.5, 1.0])
    np.testing.assert_array_equal(snpobj.sample_call_rate(), [2.0 / 3.0, 2.0 / 3.0])


def test_call_rate_filters_keep_entities_at_or_above_threshold():
    snpobj = _call_rate_snpobj()
    snpobj.sample_metadata = pd.DataFrame(
        {"sample": ["s1", "s2", "s3"], "population": ["A", "B", "C"]}
    )

    variants = snpobj.filter_variants_by_call_rate(min_call_rate=2.0 / 3.0)
    samples = snpobj.filter_samples_by_call_rate(min_call_rate=0.5)

    assert variants.variants_id.tolist() == ["v1", "v3"]
    assert samples.samples.tolist() == ["s2", "s3"]
    assert samples.sample_fid.tolist() == ["F2", "F3"]
    assert samples.sample_metadata["sample"].tolist() == ["s2", "s3"]


@pytest.mark.parametrize("method_name", ["filter_variants_by_call_rate", "filter_samples_by_call_rate"])
@pytest.mark.parametrize("min_call_rate", [-0.01, 1.01, "not-a-number"])
def test_call_rate_filters_validate_threshold(method_name, min_call_rate):
    snpobj = _toy_snpobj()

    with pytest.raises(ValueError, match="min_call_rate"):
        getattr(snpobj, method_name)(min_call_rate=min_call_rate)


def test_differential_missingness_aligns_phenotype_groups_and_filters_variants():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [-1.0, -1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, -1.0],
                [0.0, 0.0, -1.0, -1.0],
            ]
        ),
        samples=np.array(["s1", "s2", "s3", "s4"], dtype=object),
        variants_id=np.array(["complete", "case_missing", "balanced", "control_missing"], dtype=object),
    )
    phenotype = PhenotypeObject(
        samples=["s3", "s1", "s4", "s2"],
        values=[0, 1, 0, 1],
        phenotype_name="case_control",
        quantitative=False,
    )

    p_values = snpobj.differential_missingness(phenotype)
    report = snpobj.differential_missingness(phenotype, as_dataframe=True)
    filtered = snpobj.filter_differential_missingness(phenotype, min_p=0.5)

    np.testing.assert_allclose(p_values, np.array([1.0, 1.0 / 3.0, 1.0, 1.0 / 3.0]))
    assert report.columns.tolist() == [
        "differential_missingness_pvalue",
        "statistic",
        "test",
        "missing_count",
        "called_count",
        "n_samples",
        "missing_count_1",
        "called_count_1",
        "missing_rate_1",
        "missing_count_0",
        "called_count_0",
        "missing_rate_0",
    ]
    assert report["test"].tolist() == ["chi2", "fisher", "fisher", "fisher"]
    assert report["missing_count_1"].tolist() == [0, 2, 1, 0]
    assert report["missing_count_0"].tolist() == [0, 0, 1, 2]
    assert filtered.variants_id.tolist() == ["complete", "balanced"]


@pytest.mark.parametrize(("test", "n_tables"), [("auto", 2), ("fisher", 3)])
def test_differential_missingness_reuses_identical_fisher_tables(monkeypatch, test, n_tables):
    from scipy.stats import fisher_exact

    genotypes = np.zeros((6, 48), dtype=np.int8)
    genotypes[0, [0, 2]] = -1
    genotypes[1, 1] = -1
    genotypes[2, [4, 6]] = -1
    genotypes[3, :24] = -1
    genotypes[5] = -1
    groups = np.tile(["case", "control"], 24)
    snpobj = SNPObject(genotypes=genotypes)
    fisher_calls = 0

    def count_fisher_calls(table):
        nonlocal fisher_calls
        fisher_calls += 1
        return fisher_exact(table)

    monkeypatch.setattr("snputils.snp.genobj.snpobj.fisher_exact", count_fisher_calls)

    report = snpobj.differential_missingness(groups, test=test, as_dataframe=True)

    sparse_p = fisher_exact([[2, 0], [22, 24]])[1]
    np.testing.assert_allclose(report["differential_missingness_pvalue"], [sparse_p, 1, sparse_p, 1, 1, 1])
    assert report["missing_count_case"].tolist() == [2, 0, 2, 12, 0, 24]
    assert report["missing_count_control"].tolist() == [0, 1, 0, 12, 0, 24]
    expected_tests = ["fisher"] * 3 + ["chi2" if test == "auto" else "fisher"] * 3
    assert report["test"].tolist() == expected_tests
    assert fisher_calls == n_tables


def test_differential_missingness_supports_multigroup_chi_square():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, -1.0, 0.0, -1.0],
            ]
        ),
        samples=np.array(["s1", "s2", "s3", "s4", "s5", "s6"], dtype=object),
    )
    groups = pd.Series(
        ["batch_a", "batch_a", "batch_b", "batch_b", "batch_c", "batch_c"],
        index=["s1", "s2", "s3", "s4", "s5", "s6"],
    )

    report = snpobj.differential_missingness(groups, test="chi2", as_dataframe=True)

    assert report["test"].tolist() == ["chi2", "chi2"]
    assert report.loc[0, "differential_missingness_pvalue"] < 0.05
    assert report.loc[1, "differential_missingness_pvalue"] == pytest.approx(1.0)
    assert report["missing_count_batch_a"].tolist() == [2, 1]
    assert report["missing_count_batch_b"].tolist() == [0, 1]
    assert report["missing_count_batch_c"].tolist() == [0, 1]


def test_differential_missingness_supports_bgen_probability_missingness():
    gp = np.array(
        [
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            [
                [np.nan, np.nan, np.nan],
                [np.nan, np.nan, np.nan],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
        ],
        dtype=float,
    )
    snpobj = SNPObject(
        calldata_gp=gp,
        samples=np.array(["s1", "s2", "s3", "s4"], dtype=object),
    )

    np.testing.assert_allclose(
        snpobj.differential_missingness(["case", "case", "control", "control"]),
        np.array([1.0, 1.0 / 3.0]),
    )


def test_differential_missingness_uses_group_column_from_table():
    snpobj = SNPObject(
        genotypes=np.array([[-1.0, -1.0, 0.0, 0.0]]),
        samples=np.array(["s1", "s2", "s3", "s4"], dtype=object),
    )
    groups = pd.DataFrame(
        {
            "batch": ["case", "case", "control", "control"],
            "ignore": [0, 1, 0, 1],
        },
        index=["s1", "s2", "s3", "s4"],
    )

    np.testing.assert_allclose(
        snpobj.differential_missingness(groups, group_column="batch"),
        np.array([1.0 / 3.0]),
    )


def test_filter_differential_missingness_include_false_keeps_failing_variants():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [-1.0, -1.0, 0.0, 0.0],
            ]
        ),
        samples=np.array(["s1", "s2", "s3", "s4"], dtype=object),
        variants_id=np.array(["complete", "differential"], dtype=object),
    )

    filtered = snpobj.filter_differential_missingness(
        ["case", "case", "control", "control"],
        min_p=0.5,
        include=False,
    )

    assert filtered.variants_id.tolist() == ["differential"]


def test_differential_missingness_validates_inputs():
    snpobj = SNPObject(
        genotypes=np.zeros((1, 4), dtype=float),
        samples=np.array(["s1", "s2", "s3", "s4"], dtype=object),
    )

    with pytest.raises(ValueError, match="'test'"):
        snpobj.differential_missingness(["a", "a", "b", "b"], test="invalid")
    with pytest.raises(ValueError, match="Fisher"):
        snpobj.differential_missingness(["a", "b", "c", "c"], test="fisher")
    with pytest.raises(ValueError, match="length"):
        snpobj.differential_missingness(["a", "b", "c"])
    with pytest.raises(ValueError, match="missing labels"):
        snpobj.differential_missingness({"s1": "a", "s2": "a", "s3": "b"})
    with pytest.raises(ValueError, match="missing labels"):
        snpobj.differential_missingness(["a", "a", np.nan, "b"])
    with pytest.raises(ValueError, match="min_p"):
        snpobj.filter_differential_missingness(["a", "a", "b", "b"], min_p=1.1)
    with pytest.raises(ValueError, match="min_expected"):
        snpobj.differential_missingness(["a", "a", "b", "b"], min_expected=-1)


def test_relatedness_grm_from_dosages_matches_manual_standardization():
    dosages = np.array(
        [
            [0.0, 0.0, 2.0, 2.0],
            [0.0, 1.0, 1.0, 2.0],
            [2.0, 2.0, 0.0, 0.0],
            [0.0, 1.0, np.nan, 2.0],
        ]
    )
    snpobj = SNPObject(
        genotypes=dosages,
        samples=np.array(["s1", "s2", "s3", "s4"], dtype=object),
    )
    expected, _ = _manual_grm(dosages)

    relatedness = snpobj.relatedness(block_size=2)
    relatedness_df = snpobj.relatedness(block_size=2, as_dataframe=True)

    np.testing.assert_allclose(relatedness, expected, equal_nan=True)
    assert relatedness_df.index.tolist() == ["s1", "s2", "s3", "s4"]
    assert relatedness_df.columns.tolist() == ["s1", "s2", "s3", "s4"]
    np.testing.assert_allclose(relatedness_df.to_numpy(), expected, equal_nan=True)
    np.testing.assert_allclose(relatedness, relatedness.T, equal_nan=True)


def test_relatedness_kinship_scale_is_half_relationship():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 0.0, 2.0],
                [2.0, 2.0, 0.0],
                [0.0, 1.0, 2.0],
            ]
        )
    )

    relationship = snpobj.relatedness(scale="relationship")
    kinship = snpobj.relatedness(scale="kinship")

    np.testing.assert_allclose(kinship, relationship / 2.0, equal_nan=True)


def test_relatedness_respects_pairwise_missing_counts_and_min_variants():
    dosages = np.array(
        [
            [0.0, 0.0, 2.0],
            [0.0, np.nan, 2.0],
            [2.0, 2.0, 0.0],
        ]
    )
    snpobj = SNPObject(
        genotypes=dosages,
        samples=np.array(["dup1", "dup2", "other"], dtype=object),
    )
    expected, counts = _manual_grm(dosages)

    relatedness = snpobj.relatedness()
    min_count_relatedness = snpobj.relatedness(min_variants=3)
    pairs = snpobj.flag_related_pairs(threshold=0.4)

    np.testing.assert_allclose(relatedness, expected, equal_nan=True)
    assert counts[0, 1] == 2
    assert np.isnan(min_count_relatedness[0, 1])
    assert pairs["sample_1"].tolist() == ["dup1"]
    assert pairs["sample_2"].tolist() == ["dup2"]
    assert pairs["n_variants"].tolist() == [2]
    np.testing.assert_allclose(pairs["kinship"], np.array([0.5]))


def test_relatedness_from_bgen_probabilities_matches_dosage_grm():
    dosages = np.array(
        [
            [0.0, 1.0, 2.0],
            [2.0, 1.0, 0.0],
            [0.0, 0.0, 2.0],
        ]
    )
    one_hot = np.eye(3, dtype=np.float32)
    gp = one_hot[dosages.astype(int)]
    dosage_snpobj = SNPObject(genotypes=dosages)
    gp_snpobj = SNPObject(calldata_gp=gp)

    np.testing.assert_allclose(
        gp_snpobj.relatedness(),
        dosage_snpobj.relatedness(),
        equal_nan=True,
    )


def test_flag_related_pairs_returns_empty_dataframe_with_expected_columns():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 1.0, 2.0],
                [2.0, 1.0, 0.0],
            ]
        )
    )

    pairs = snpobj.flag_related_pairs(threshold=1.0)

    assert pairs.empty
    assert pairs.columns.tolist() == [
        "sample_index_1",
        "sample_index_2",
        "relationship",
        "kinship",
        "n_variants",
    ]
    assert pairs.dtypes.tolist() == [np.int64, np.int64, np.float64, np.float64, np.int64]


def test_flag_related_pairs_lists_upper_triangle_pairs_in_row_order():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 3, size=(200, 6)).astype(float)
    dosages = np.concatenate([base, base[:, [4, 0, 2]]], axis=1)
    dosages[rng.random(dosages.shape) < 0.05] = np.nan
    snpobj = SNPObject(
        genotypes=dosages,
        samples=np.array([f"s{i}" for i in range(9)], dtype=object),
    )
    kinship = snpobj.relatedness(scale="kinship")
    _, counts = _manual_grm(dosages)

    pairs = snpobj.flag_related_pairs(threshold=0.3, block_size=64)

    expected = [(i, j) for i in range(9) for j in range(i + 1, 9) if kinship[i, j] >= 0.3]
    assert expected == [(0, 7), (2, 8), (4, 6)]
    assert list(zip(pairs["sample_index_1"], pairs["sample_index_2"])) == expected
    assert pairs["sample_1"].tolist() == [f"s{i}" for i, _ in expected]
    assert pairs["sample_2"].tolist() == [f"s{j}" for _, j in expected]
    assert pairs["n_variants"].tolist() == [counts[i, j] for i, j in expected]
    np.testing.assert_allclose(pairs["kinship"], [kinship[i, j] for i, j in expected])


def test_prune_related_samples_removes_lower_call_rate_sample_and_preserves_metadata():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 0.0, 2.0],
                [0.0, np.nan, 2.0],
                [2.0, 2.0, 0.0],
            ]
        ),
        samples=np.array(["dup1", "dup2", "other"], dtype=object),
        sample_fid=np.array(["F1", "F2", "F3"], dtype=object),
    )
    snpobj.sample_metadata = pd.DataFrame(
        {"sample": ["dup1", "dup2", "other"], "batch": ["A", "B", "C"]}
    )

    filtered = snpobj.prune_related_samples(threshold=0.4)

    assert filtered.samples.tolist() == ["dup1", "other"]
    assert filtered.sample_fid.tolist() == ["F1", "F3"]
    assert filtered.sample_metadata["sample"].tolist() == ["dup1", "other"]


def test_prune_related_samples_tie_breaks_by_later_sample_index():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 0.0, 2.0],
                [2.0, 2.0, 0.0],
            ]
        ),
        samples=np.array(["first", "second", "other"], dtype=object),
    )

    filtered = snpobj.prune_related_samples(threshold=0.4)

    assert filtered.samples.tolist() == ["first", "other"]


def test_relatedness_methods_support_sample_subsets():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 0.0, 2.0, 2.0],
                [2.0, 2.0, 0.0, 0.0],
            ]
        ),
        samples=np.array(["s1", "s2", "s3", "s4"], dtype=object),
    )

    relatedness = snpobj.relatedness(samples=["s1", "s2", "s3"], as_dataframe=True)
    pairs = snpobj.flag_related_pairs(threshold=0.4, samples=np.array([True, True, True, False]))

    assert relatedness.index.tolist() == ["s1", "s2", "s3"]
    assert relatedness.columns.tolist() == ["s1", "s2", "s3"]
    assert pairs["sample_1"].tolist() == ["s1"]
    assert pairs["sample_2"].tolist() == ["s2"]


def test_relatedness_ibd_uses_weighted_segment_lengths_and_dataframe_labels():
    snpobj = SNPObject(samples=np.array(["A", "B", "C"], dtype=object))
    ibdobj = _toy_ibdobj()

    relatedness = snpobj.relatedness(
        method="ibd",
        ibdobj=ibdobj,
        genome_length_cm=100.0,
    )
    kinship_df = snpobj.relatedness(
        method="ibd",
        ibdobj=ibdobj,
        genome_length_cm=100.0,
        scale="kinship",
        as_dataframe=True,
    )

    expected = np.array(
        [
            [1.0, 0.2, 0.01],
            [0.2, 1.0, 0.025],
            [0.01, 0.025, 1.0],
        ]
    )
    np.testing.assert_allclose(relatedness, expected)
    assert kinship_df.index.tolist() == ["A", "B", "C"]
    assert kinship_df.columns.tolist() == ["A", "B", "C"]
    np.testing.assert_allclose(kinship_df.to_numpy(), expected / 2.0)


def test_relatedness_ibd_filters_segments_by_length_type_and_samples():
    snpobj = SNPObject(samples=np.array(["A", "B", "C"], dtype=object))
    ibdobj = _toy_ibdobj()

    only_ibd2 = snpobj.relatedness(
        method="ibd",
        ibdobj=ibdobj,
        genome_length_cm=100.0,
        segment_types=["IBD2"],
    )
    long_segments = snpobj.relatedness(
        method="ibd",
        ibdobj=ibdobj,
        genome_length_cm=100.0,
        min_segment_cm=6.0,
        samples=["A", "B"],
    )

    np.testing.assert_allclose(
        only_ibd2,
        np.array(
            [
                [1.0, 0.1, 0.0],
                [0.1, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
    )
    np.testing.assert_allclose(
        long_segments,
        np.array(
            [
                [1.0, 0.2],
                [0.2, 1.0],
            ]
        ),
    )


def test_flag_related_pairs_ibd_reports_segment_metrics():
    snpobj = SNPObject(samples=np.array(["A", "B", "C"], dtype=object))
    ibdobj = _toy_ibdobj()

    pairs = snpobj.flag_related_pairs(
        method="ibd",
        ibdobj=ibdobj,
        genome_length_cm=100.0,
        threshold=0.09,
    )

    assert pairs.columns.tolist() == [
        "sample_index_1",
        "sample_index_2",
        "sample_1",
        "sample_2",
        "relationship",
        "kinship",
        "n_segments",
        "ibd1_cm",
        "ibd2_cm",
        "weighted_ibd_cm",
    ]
    assert pairs["sample_1"].tolist() == ["A"]
    assert pairs["sample_2"].tolist() == ["B"]
    np.testing.assert_allclose(pairs["relationship"], np.array([0.2]))
    np.testing.assert_allclose(pairs["kinship"], np.array([0.1]))
    assert pairs["n_segments"].tolist() == [2]
    np.testing.assert_allclose(pairs["ibd1_cm"], np.array([20.0]))
    np.testing.assert_allclose(pairs["ibd2_cm"], np.array([10.0]))
    np.testing.assert_allclose(pairs["weighted_ibd_cm"], np.array([40.0]))


def test_prune_related_samples_ibd_does_not_require_genotypes_and_preserves_metadata():
    snpobj = SNPObject(
        samples=np.array(["A", "B", "C"], dtype=object),
        sample_fid=np.array(["F1", "F2", "F3"], dtype=object),
    )
    snpobj.sample_metadata = pd.DataFrame(
        {"sample": ["A", "B", "C"], "batch": ["x", "y", "z"]}
    )
    ibdobj = _toy_ibdobj()

    filtered = snpobj.prune_related_samples(
        method="ibd",
        ibdobj=ibdobj,
        genome_length_cm=100.0,
        threshold=0.09,
    )

    assert filtered.samples.tolist() == ["A", "C"]
    assert filtered.sample_fid.tolist() == ["F1", "F3"]
    assert filtered.sample_metadata["sample"].tolist() == ["A", "C"]


def test_relatedness_validates_parameters_and_sample_selector():
    snpobj = _toy_snpobj()

    with pytest.raises(ValueError, match="method"):
        snpobj.relatedness(method="king")
    with pytest.raises(ValueError, match="scale"):
        snpobj.relatedness(scale="invalid")
    with pytest.raises(ValueError, match="min_variants"):
        snpobj.relatedness(min_variants=0)
    with pytest.raises(ValueError, match="block_size"):
        snpobj.relatedness(block_size=0)
    with pytest.raises(ValueError, match="threshold"):
        snpobj.flag_related_pairs(threshold=-0.01)
    with pytest.raises(ValueError, match="threshold"):
        snpobj.prune_related_samples(threshold=np.nan)
    with pytest.raises(ValueError, match="not found"):
        snpobj.relatedness(samples=["missing"])


def test_relatedness_ibd_validates_required_inputs_and_filters():
    snpobj = SNPObject(samples=np.array(["A", "B"], dtype=object))
    ibdobj = _toy_ibdobj()
    no_segment_type = IBDObject(
        sample_id_1=np.array(["A"], dtype=object),
        haplotype_id_1=np.array([1], dtype=int),
        sample_id_2=np.array(["B"], dtype=object),
        haplotype_id_2=np.array([2], dtype=int),
        chrom=np.array(["1"], dtype=object),
        start=np.array([1], dtype=int),
        end=np.array([10], dtype=int),
        length_cm=np.array([1.0], dtype=float),
    )
    no_length = IBDObject(
        sample_id_1=np.array(["A"], dtype=object),
        haplotype_id_1=np.array([1], dtype=int),
        sample_id_2=np.array(["B"], dtype=object),
        haplotype_id_2=np.array([2], dtype=int),
        chrom=np.array(["1"], dtype=object),
        start=np.array([1], dtype=int),
        end=np.array([10], dtype=int),
    )

    with pytest.raises(ValueError, match="ibdobj"):
        snpobj.relatedness(method="ibd")
    with pytest.raises(ValueError, match="genome_length_cm"):
        snpobj.relatedness(method="ibd", ibdobj=ibdobj, genome_length_cm=0)
    with pytest.raises(ValueError, match="min_segment_cm"):
        snpobj.relatedness(method="ibd", ibdobj=ibdobj, min_segment_cm=-1)
    with pytest.raises(ValueError, match="segment_type"):
        snpobj.relatedness(method="ibd", ibdobj=no_segment_type, segment_types=["IBD1"])
    with pytest.raises(ValueError, match="length_cm"):
        snpobj.relatedness(method="ibd", ibdobj=no_length)
    with pytest.raises(ValueError, match="Sample names"):
        SNPObject(genotypes=np.zeros((1, 2))).relatedness(method="ibd", ibdobj=ibdobj)


def test_imputation_r2_extracts_common_info_keys_and_filters_variants():
    snpobj = SNPObject(
        genotypes=np.zeros((6, 1), dtype=float),
        variants_id=np.array(["v1", "v2", "v3", "v4", "v5", "v6"], dtype=object),
        variants_info=np.array(
            [
                "R2=0.95;AF=0.1",
                "DR2=0.71",
                "INFO=0.82",
                b"imp=0.4;AF=0.2",
                {"rsq": "0.77"},
                ".",
            ],
            dtype=object,
        ),
    )

    r2 = snpobj.imputation_r2(source="info")
    r2_df = snpobj.imputation_r2(source="info", as_dataframe=True)
    filtered = snpobj.filter_imputation_quality(min_r2=0.8, source="info")

    np.testing.assert_allclose(r2, np.array([0.95, 0.71, 0.82, 0.4, 0.77, np.nan]), equal_nan=True)
    assert r2_df.columns.tolist() == ["imputation_r2"]
    np.testing.assert_allclose(r2_df["imputation_r2"], r2, equal_nan=True)
    assert filtered.variants_id.tolist() == ["v1", "v3"]


def test_imputation_r2_honors_custom_info_key_order():
    snpobj = SNPObject(
        genotypes=np.zeros((2, 1), dtype=float),
        variants_info=np.array(["R2=0.1;CUSTOM=0.9", "CUSTOM=0.85"], dtype=object),
    )

    np.testing.assert_allclose(
        snpobj.imputation_r2(source="info", info_keys=["CUSTOM", "R2"]),
        np.array([0.9, 0.85]),
    )


def test_imputation_r2_from_unphased_genotype_probabilities():
    snpobj = SNPObject(
        calldata_gp=np.array(
            [
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                ],
                [
                    [0.25, 0.5, 0.25],
                    [0.25, 0.5, 0.25],
                    [0.25, 0.5, 0.25],
                    [0.25, 0.5, 0.25],
                ],
            ],
            dtype=np.float32,
        ),
        variants_id=np.array(["high_quality", "low_quality"], dtype=object),
    )

    np.testing.assert_allclose(snpobj.imputation_r2(source="gp"), np.array([1.0, 0.0]))
    filtered = snpobj.filter_imputation_quality(min_r2=0.8, source="gp")
    assert filtered.variants_id.tolist() == ["high_quality"]


def test_imputation_r2_from_phased_genotype_probabilities():
    snpobj = SNPObject(
        calldata_gp=np.array(
            [
                [
                    [1.0, 0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0, 1.0],
                ],
                [
                    [0.5, 0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5, 0.5],
                ],
            ],
            dtype=np.float32,
        )
    )

    np.testing.assert_allclose(snpobj.imputation_r2(source="gp"), np.array([1.0, 0.0]))


def test_imputation_r2_auto_prefers_info_and_fills_missing_from_gp():
    snpobj = SNPObject(
        calldata_gp=np.array(
            [
                [
                    [0.25, 0.5, 0.25],
                    [0.25, 0.5, 0.25],
                    [0.25, 0.5, 0.25],
                    [0.25, 0.5, 0.25],
                ],
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                ],
            ],
            dtype=np.float32,
        ),
        variants_info=np.array(["R2=0.9", "."], dtype=object),
    )

    np.testing.assert_allclose(snpobj.imputation_r2(source="auto"), np.array([0.9, 1.0]))
    np.testing.assert_allclose(snpobj.imputation_r2(source="gp"), np.array([0.0, 1.0]))


def test_imputation_r2_from_dosages_and_auto_fallback():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 0.0, 1.0, 1.0, 2.0, 2.0],
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
        variants_id=np.array(["spread", "flat", "monomorphic"], dtype=object),
    )

    expected = np.array([1.0, 0.0, np.nan])
    np.testing.assert_allclose(snpobj.imputation_r2(source="dosage"), expected, equal_nan=True)
    np.testing.assert_allclose(snpobj.imputation_r2(source="auto"), expected, equal_nan=True)
    assert snpobj.filter_imputation_quality(min_r2=0.8, source="dosage").variants_id.tolist() == ["spread"]


@pytest.mark.parametrize("min_r2", [-0.01, 1.01, "not-a-number"])
def test_filter_imputation_quality_validates_threshold(min_r2):
    snpobj = _toy_snpobj()

    with pytest.raises(ValueError, match="min_r2"):
        snpobj.filter_imputation_quality(min_r2=min_r2)


def test_imputation_r2_validates_source():
    snpobj = _toy_snpobj()

    with pytest.raises(ValueError, match="source"):
        snpobj.imputation_r2(source="unknown")


def test_hwe_pvalue_from_3d_hard_calls_ignores_missing_calls():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [[0, 0], [0, 0], [0, 1], [0, 1], [1, 1], [1, 1]],
                [[0, 0], [0, 0], [0, 0], [1, 1], [1, 1], [1, 1]],
                [[0, -1], [np.nan, 0], [0, 0], [0, 1], [1, 1], [-1, -1]],
                [[-1, -1], [-1, -1], [-1, -1], [-1, -1], [-1, -1], [-1, -1]],
            ]
        ),
        variants_id=np.array(["balanced", "excess_hom", "partial_missing", "all_missing"], dtype=object),
    )

    p_values = snpobj.hwe_pvalue()

    np.testing.assert_allclose(
        p_values,
        np.array([0.4805194805194805, 0.021645021645021644, 1.0, np.nan]),
        equal_nan=True,
    )
    hwe_df = snpobj.hwe_pvalue(as_dataframe=True)
    assert hwe_df.columns.tolist() == ["hwe_pvalue"]
    np.testing.assert_allclose(hwe_df["hwe_pvalue"], p_values, equal_nan=True)


def test_hwe_pvalue_and_filter_support_control_sample_subset():
    controls = np.array([f"ctrl{i}" for i in range(10)], dtype=object)
    cases = np.array([f"case{i}" for i in range(10)], dtype=object)
    samples = np.concatenate([controls, cases])
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2],
                [0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2],
            ],
            dtype=float,
        ),
        samples=samples,
        variants_id=np.array(["control_pass", "control_fail"], dtype=object),
    )
    control_mask = np.isin(samples, controls)

    p_by_name = snpobj.hwe_pvalue(samples=controls)
    p_by_mask = snpobj.hwe_pvalue(samples=control_mask)
    filtered = snpobj.filter_hwe(min_p=0.05, samples=controls)

    np.testing.assert_allclose(
        p_by_name,
        np.array([1.0, 0.0013639611162830976]),
    )
    np.testing.assert_allclose(p_by_mask, p_by_name)
    assert filtered.variants_id.tolist() == ["control_pass"]


def test_hwe_pvalue_supports_sample_indexes_and_deduplicates_them():
    snpobj = SNPObject(
        genotypes=np.array([[0, 0, 1, 1, 1, 1, 1, 1, 2, 2]], dtype=float),
        samples=np.array([f"s{i}" for i in range(10)], dtype=object),
    )

    p_by_index = snpobj.hwe_pvalue(samples=[0, 1, 2, 3, 4, 5, 6, 7, 8, -1, 0])

    np.testing.assert_allclose(p_by_index, np.array([1.0]))


def test_hwe_pvalue_rejects_fractional_dosages():
    snpobj = SNPObject(genotypes=np.array([[0.0, 0.5, 2.0]]))

    with pytest.raises(ValueError, match="hard-call dosages"):
        snpobj.hwe_pvalue()


def test_hwe_pvalue_rejects_non_biallelic_allele_calls():
    snpobj = SNPObject(genotypes=np.array([[[0, 0], [0, 2], [1, 1]]], dtype=np.int8))

    with pytest.raises(ValueError, match="0/1 alleles"):
        snpobj.hwe_pvalue()


@pytest.mark.parametrize("min_p", [-0.01, 1.01, "not-a-number"])
def test_filter_hwe_validates_threshold(min_p):
    snpobj = _toy_snpobj()

    with pytest.raises(ValueError, match="min_p"):
        snpobj.filter_hwe(min_p=min_p)


def test_hwe_pvalue_validates_sample_subset():
    snpobj = _toy_snpobj()

    with pytest.raises(ValueError, match="not found"):
        snpobj.hwe_pvalue(samples=["missing"])
    with pytest.raises(ValueError, match="Boolean 'samples' mask"):
        snpobj.hwe_pvalue(samples=[True, False])


def test_ld_prune_mask_greedily_removes_later_correlated_variants():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 0.0, 1.0, 1.0, 2.0, 2.0],
                [0.0, 0.0, 1.0, 1.0, 2.0, 2.0],
                [0.0, 1.0, 0.0, 2.0, 1.0, 2.0],
                [0.0, 1.0, 0.0, 2.0, 1.0, 2.0],
            ]
        ),
        variants_id=np.array(["v1", "v2", "v3", "v4"], dtype=object),
    )

    mask = snpobj.ld_prune_mask(window_size=2, step_size=1, r2_threshold=0.8)
    filtered = snpobj.filter_ld_pruned(window_size=2, step_size=1, r2_threshold=0.8)
    alias_filtered = snpobj.ld_prune(window_size=2, step_size=1, r2_threshold=0.8)

    np.testing.assert_array_equal(mask, np.array([True, False, True, False]))
    assert filtered.variants_id.tolist() == ["v1", "v3"]
    assert alias_filtered.variants_id.tolist() == ["v1", "v3"]


def test_ld_prune_uses_selected_samples_to_estimate_ld():
    controls = np.array([f"ctrl{i}" for i in range(4)], dtype=object)
    cases = np.array([f"case{i}" for i in range(4)], dtype=object)
    samples = np.concatenate([controls, cases])
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            ]
        ),
        samples=samples,
        variants_id=np.array(["v1", "v2"], dtype=object),
    )

    all_sample_mask = snpobj.ld_prune_mask(window_size=2, step_size=1, r2_threshold=0.8)
    control_mask = snpobj.ld_prune_mask(
        window_size=2,
        step_size=1,
        r2_threshold=0.8,
        samples=controls,
    )
    control_bool_mask = snpobj.ld_prune_mask(
        window_size=2,
        step_size=1,
        r2_threshold=0.8,
        samples=np.isin(samples, controls),
    )

    np.testing.assert_array_equal(all_sample_mask, np.array([True, True]))
    np.testing.assert_array_equal(control_mask, np.array([True, False]))
    np.testing.assert_array_equal(control_bool_mask, control_mask)


def test_ld_prune_supports_3d_calls_and_ignores_pairwise_missing_samples():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [[0, 0], [0, 1], [1, 1], [-1, -1]],
                [[0, 0], [0, 1], [1, 1], [0, -1]],
            ],
            dtype=np.int8,
        ),
        variants_id=np.array(["v1", "v2"], dtype=object),
    )

    pruned = snpobj.ld_prune_mask(window_size=2, step_size=1, r2_threshold=0.8, min_samples=3)
    insufficient_overlap = snpobj.ld_prune_mask(
        window_size=2,
        step_size=1,
        r2_threshold=0.8,
        min_samples=4,
    )

    np.testing.assert_array_equal(pruned, np.array([True, False]))
    np.testing.assert_array_equal(insufficient_overlap, np.array([True, True]))


def test_ld_prune_accepts_fractional_dosages():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 0.5, 1.5, 2.0],
                [0.0, 0.5, 1.5, 2.0],
            ]
        )
    )

    mask = snpobj.ld_prune_mask(window_size=2, step_size=1, r2_threshold=0.8)

    np.testing.assert_array_equal(mask, np.array([True, False]))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"window_size": 1}, "window_size"),
        ({"window_size": 2.5}, "window_size"),
        ({"step_size": 0}, "step_size"),
        ({"r2_threshold": -0.01}, "r2_threshold"),
        ({"r2_threshold": 1.01}, "r2_threshold"),
        ({"min_samples": 1}, "min_samples"),
    ],
)
def test_ld_prune_validates_parameters(kwargs, message):
    snpobj = _toy_snpobj()

    with pytest.raises(ValueError, match=message):
        snpobj.ld_prune_mask(**kwargs)


def test_ld_prune_rejects_invalid_genotype_encodings():
    dosage_snpobj = SNPObject(genotypes=np.array([[0.0, 1.0, 2.5], [0.0, 1.0, 2.0]]))
    allele_snpobj = SNPObject(genotypes=np.array([[[0, 0], [0, 2]], [[0, 0], [0, 1]]], dtype=np.int8))

    with pytest.raises(ValueError, match="between 0 and 2"):
        dosage_snpobj.ld_prune_mask(window_size=2, step_size=1)
    with pytest.raises(ValueError, match="0/1"):
        allele_snpobj.ld_prune_mask(window_size=2, step_size=1)


def test_sample_heterozygosity_and_inbreeding_from_2d_hard_calls():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 1.0, 2.0, 1.0],
                [0.0, 0.0, 2.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                [np.nan, 0.0, -1.0, 2.0],
            ]
        ),
        samples=np.array(["s1", "s2", "s3", "s4"], dtype=object),
    )

    heterozygosity = snpobj.sample_heterozygosity()
    inbreeding = snpobj.sample_inbreeding_coefficient()
    heterozygosity_df = snpobj.sample_heterozygosity(samples=["s2", "s4"], as_dataframe=True)

    np.testing.assert_allclose(heterozygosity, np.array([1.0 / 3.0, 0.5, 1.0 / 3.0, 0.75]))
    np.testing.assert_allclose(
        inbreeding,
        np.array([0.3191489361702128, -0.015873015873015817, 0.3191489361702128, -0.5238095238095237]),
    )
    assert heterozygosity_df.columns.tolist() == ["sample_index", "sample", "heterozygosity"]
    assert heterozygosity_df["sample"].tolist() == ["s2", "s4"]
    np.testing.assert_allclose(heterozygosity_df["heterozygosity"], np.array([0.5, 0.75]))


def test_sample_heterozygosity_from_3d_calls_treats_partial_missing_as_missing():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [[0, 0], [0, 1], [1, 1], [-1, -1]],
                [[0, 1], [0, -1], [1, 1], [np.nan, 0]],
            ]
        )
    )

    heterozygosity = snpobj.sample_heterozygosity()

    np.testing.assert_allclose(heterozygosity, np.array([0.5, 1.0, 0.0, np.nan]), equal_nan=True)


@pytest.mark.parametrize("dtype", [np.int8, np.uint64, np.bool_])
@pytest.mark.parametrize("samples", [None, [2, 0, 3]])
def test_phased_integer_dosage_qc_matches_float_path(dtype, samples):
    genotypes = np.array(
        [
            [[0, 0], [0, 1], [1, 0], [1, 1]],
            [[1, 1], [0, 0], [0, 1], [0, 0]],
            [[0, 1], [1, 1], [0, 0], [1, 0]],
        ],
        dtype=dtype,
    )
    if np.issubdtype(dtype, np.signedinteger):
        genotypes[1, 1] = [2, -1]
        genotypes[2, 3] = [-9, -9]
    genotypes = genotypes[:, ::-1, :]
    integer = SNPObject(genotypes=genotypes)
    floating = SNPObject(genotypes=genotypes.astype(float))

    np.testing.assert_array_equal(integer.sample_heterozygosity(samples), floating.sample_heterozygosity(samples))
    np.testing.assert_allclose(
        integer.sample_inbreeding_coefficient(samples),
        floating.sample_inbreeding_coefficient(samples),
        rtol=1e-12,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        integer.relatedness(samples=samples),
        floating.relatedness(samples=samples),
        rtol=1e-12,
        atol=1e-14,
    )


def test_flag_heterozygosity_outliers_returns_sample_qc_report():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0, 0, 0, 0, 0, 1],
                [0, 0, 0, 0, 0, 1],
                [0, 0, 0, 0, 0, 1],
                [0, 0, 0, 0, 0, 1],
                [0, 0, 0, 0, 0, 1],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=float,
        ),
        samples=np.array(["s1", "s2", "s3", "s4", "s5", "s6"], dtype=object),
    )

    report = snpobj.flag_heterozygosity_outliers(n_sd=2)

    assert report.columns.tolist() == [
        "sample_index",
        "sample",
        "called_genotypes",
        "observed_heterozygotes",
        "expected_heterozygotes",
        "heterozygosity",
        "inbreeding_coefficient",
        "heterozygosity_z",
        "heterozygosity_outlier",
    ]
    assert report["sample"].tolist() == ["s1", "s2", "s3", "s4", "s5", "s6"]
    np.testing.assert_allclose(report["heterozygosity"], np.array([0, 0, 0, 0, 0, 1], dtype=float))
    assert report["heterozygosity_outlier"].tolist() == [False, False, False, False, False, True]


def test_sample_inbreeding_is_nan_when_expected_heterozygosity_is_zero():
    snpobj = SNPObject(genotypes=np.array([[0, 0, 0], [2, 2, 2]], dtype=float))

    np.testing.assert_allclose(
        snpobj.sample_inbreeding_coefficient(),
        np.array([np.nan, np.nan, np.nan]),
        equal_nan=True,
    )


def test_sample_heterozygosity_rejects_invalid_hard_calls():
    dosage_snpobj = SNPObject(genotypes=np.array([[0.0, 0.5, 2.0]]))
    allele_snpobj = SNPObject(genotypes=np.array([[[0, 0], [0, 2], [1, 1]]], dtype=np.int8))

    with pytest.raises(ValueError, match="hard-call dosages"):
        dosage_snpobj.sample_heterozygosity()
    with pytest.raises(ValueError, match="0/1 alleles"):
        allele_snpobj.sample_heterozygosity()


@pytest.mark.parametrize("n_sd", [-1, np.nan, "not-a-number"])
def test_flag_heterozygosity_outliers_validates_n_sd(n_sd):
    snpobj = _toy_snpobj()

    with pytest.raises(ValueError, match="n_sd"):
        snpobj.flag_heterozygosity_outliers(n_sd=n_sd)


def test_filter_samples_reorders_sample_metadata():
    snpobj = _toy_snpobj()
    snpobj.sample_metadata = pd.DataFrame(
        {"sample": ["s1", "s2", "s3"], "population": ["A", "A", "B"]},
        index=[10, 11, 12],
    )

    filtered = snpobj.filter_samples(samples=["s3", "s1"], reorder=True)

    assert filtered.samples.tolist() == ["s3", "s1"]
    assert filtered.sample_metadata["sample"].tolist() == ["s3", "s1"]
    assert filtered.sample_metadata.index.tolist() == [0, 1]


def test_filter_samples_excludes_sample_metadata_rows():
    snpobj = _toy_snpobj()
    snpobj.sample_metadata = pd.DataFrame(
        {"sample": ["s1", "s2", "s3"], "population": ["A", "A", "B"]}
    )

    filtered = snpobj.filter_samples(samples=["s2"], include=False)

    assert filtered.samples.tolist() == ["s1", "s3"]
    assert filtered.sample_metadata["sample"].tolist() == ["s1", "s3"]


def test_filter_samples_rejects_misaligned_sample_metadata():
    snpobj = _toy_snpobj()
    snpobj.sample_metadata = pd.DataFrame({"sample": ["s1", "s2"]})

    with pytest.raises(ValueError, match="sample_metadata"):
        snpobj.filter_samples(indexes=[0])


def test_duplicate_sample_ids_report_and_filter_preserves_metadata():
    genotypes = np.arange(10, dtype=float).reshape(2, 5)
    snpobj = SNPObject(
        genotypes=genotypes,
        samples=np.array(["s1", "s2", "s1", "s3", "s2"], dtype=object),
        sample_fid=np.array(["F1a", "F2a", "F1b", "F3", "F2b"], dtype=object),
        sample_sex=np.array(["1", "2", "1", "2", "1"], dtype=object),
    )
    snpobj.sample_metadata = pd.DataFrame(
        {"sample": ["s1", "s2", "s1", "s3", "s2"], "row": [0, 1, 2, 3, 4]}
    )

    mask = snpobj.duplicate_sample_ids()
    report = snpobj.duplicate_sample_ids(as_dataframe=True)
    filtered_first = snpobj.filter_duplicate_samples()
    filtered_last = snpobj.filter_duplicate_samples(keep="last")
    filtered_all = snpobj.filter_duplicate_samples(keep=False)

    np.testing.assert_array_equal(mask, np.array([False, False, True, False, True]))
    assert report.columns.tolist() == ["sample_index", "sample", "is_duplicate", "duplicate_group"]
    assert report["duplicate_group"].tolist() == [0, 1, 0, -1, 1]
    assert filtered_first.samples.tolist() == ["s1", "s2", "s3"]
    assert filtered_first.sample_fid.tolist() == ["F1a", "F2a", "F3"]
    assert filtered_first.sample_sex.tolist() == ["1", "2", "2"]
    assert filtered_first.sample_metadata["row"].tolist() == [0, 1, 3]
    np.testing.assert_array_equal(filtered_first.genotypes, genotypes[:, [0, 1, 3]])
    assert filtered_last.samples.tolist() == ["s1", "s3", "s2"]
    np.testing.assert_array_equal(filtered_last.genotypes, genotypes[:, [2, 3, 4]])
    assert filtered_all.samples.tolist() == ["s3"]
    np.testing.assert_array_equal(filtered_all.genotypes, genotypes[:, [3]])


def test_duplicate_variant_ids_ignore_missing_ids_and_filter():
    snpobj = SNPObject(
        genotypes=np.zeros((7, 2), dtype=float),
        variants_id=np.array(["rs1", ".", "rs2", "rs1", "", "rs2", "."], dtype=object),
        variants_pos=np.arange(7),
    )

    mask = snpobj.duplicate_variant_ids()
    report = snpobj.duplicate_variant_ids(as_dataframe=True)
    filtered = snpobj.filter_duplicate_variants(by="id")
    all_missing_included = snpobj.duplicate_variant_ids(ignore_missing=False)

    np.testing.assert_array_equal(mask, np.array([False, False, False, True, False, True, False]))
    assert report["variant_id"].tolist() == ["rs1", ".", "rs2", "rs1", "", "rs2", "."]
    assert report["duplicate_group"].tolist() == [0, -1, 1, 0, -1, 1, -1]
    assert filtered.variants_id.tolist() == ["rs1", ".", "rs2", "", "."]
    np.testing.assert_array_equal(
        all_missing_included,
        np.array([False, False, False, True, False, True, True]),
    )


def test_duplicate_variant_coordinates_support_configurable_fields_and_filter():
    snpobj = SNPObject(
        genotypes=np.zeros((5, 2), dtype=float),
        variants_id=np.array(["v1", "v2", "v3", "v4", "v5"], dtype=object),
        variants_chrom=np.array(["1", "1", "1", "1", "2"], dtype=object),
        variants_pos=np.array([10, 10, 10, 20, 10], dtype=np.int32),
        variants_ref=np.array(["A", "A", "T", "A", "A"], dtype=object),
        variants_alt=np.array(["C", "C", "A", "C", "C"], dtype=object),
    )

    coordinate_mask = snpobj.duplicate_variant_coordinates()
    position_mask = snpobj.duplicate_variant_coordinates(fields=("chrom", "pos"))
    report = snpobj.duplicate_variant_coordinates(fields="chrom,pos", as_dataframe=True)
    filtered = snpobj.filter_duplicate_variants(by="coordinates")

    np.testing.assert_array_equal(coordinate_mask, np.array([False, True, False, False, False]))
    np.testing.assert_array_equal(position_mask, np.array([False, True, True, False, False]))
    assert report.columns.tolist() == ["variant_index", "chrom", "pos", "is_duplicate", "duplicate_group"]
    assert report["duplicate_group"].tolist() == [0, 0, 0, -1, -1]
    assert filtered.variants_id.tolist() == ["v1", "v3", "v4", "v5"]


def test_duplicate_qc_validates_inputs():
    with pytest.raises(ValueError, match="samples"):
        SNPObject(genotypes=np.zeros((1, 2))).duplicate_sample_ids()

    with pytest.raises(ValueError, match="variants_id"):
        SNPObject(genotypes=np.zeros((1, 2))).duplicate_variant_ids()

    snpobj = SNPObject(
        genotypes=np.zeros((2, 2)),
        variants_id=np.array(["v1", "v1"], dtype=object),
        variants_chrom=np.array(["1", "1"], dtype=object),
        variants_pos=np.array([1, 1], dtype=np.int32),
    )

    with pytest.raises(ValueError, match="keep"):
        snpobj.duplicate_variant_ids(keep="middle")
    with pytest.raises(ValueError, match="'by'"):
        snpobj.filter_duplicate_variants(by="unknown")
    with pytest.raises(ValueError, match="variants_ref"):
        snpobj.duplicate_variant_coordinates()
    with pytest.raises(ValueError, match="fields"):
        snpobj.duplicate_variant_coordinates(fields=("chrom", "quality"))


def test_filter_maf_from_3d_genotypes_ignores_missing_calls():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [[0, 0], [0, 1]],
                [[1, 1], [1, 1]],
                [[0, -1], [-1, -1]],
                [[-1, -1], [-1, -1]],
                [[0, 1], [1, 1]],
            ],
            dtype=np.int8,
        ),
        variants_id=np.array(["v1", "v2", "v3", "v4", "v5"], dtype=object),
    )

    filtered = snpobj.filter_maf(maf=0.25)

    assert filtered.variants_id.tolist() == ["v1", "v5"]


def test_allele_counts_maf_and_mac_from_3d_genotypes_ignore_missing_calls():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [[0, 0], [0, 1]],
                [[1, 1], [1, 1]],
                [[0, -1], [-1, -1]],
                [[-1, -1], [-1, -1]],
                [[0, 1], [1, 1]],
            ],
            dtype=np.int8,
        ),
        variants_id=np.array(["v1", "v2", "v3", "v4", "v5"], dtype=object),
    )

    alt_counts, called = snpobj.allele_counts(return_called=True)

    np.testing.assert_allclose(alt_counts, np.array([1.0, 4.0, 0.0, np.nan, 3.0]), equal_nan=True)
    np.testing.assert_array_equal(called, np.array([4, 4, 1, 0, 4]))
    np.testing.assert_allclose(snpobj.maf(), np.array([0.25, 0.0, 0.0, np.nan, 0.25]), equal_nan=True)
    np.testing.assert_allclose(snpobj.mac(), np.array([1.0, 0.0, 0.0, np.nan, 1.0]), equal_nan=True)


def test_filter_maf_from_2d_dosages_ignores_missing_calls():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 1.0, 2.0],
                [0.0, 0.0, 1.0],
                [2.0, -1.0, 2.0],
                [-1.0, -1.0, -1.0],
            ]
        ),
        variants_id=np.array(["v1", "v2", "v3", "v4"], dtype=object),
    )

    filtered = snpobj.filter_maf(maf=0.2)

    assert filtered.variants_id.tolist() == ["v1"]


def test_allele_counts_maf_and_mac_from_2d_dosages_ignore_missing_calls():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [0.0, 1.0, 2.0],
                [0.0, 0.0, 1.0],
                [2.0, -1.0, 2.0],
                [-1.0, -1.0, -1.0],
            ]
        ),
        variants_id=np.array(["v1", "v2", "v3", "v4"], dtype=object),
    )

    alt_counts, called = snpobj.allele_counts(return_called=True)

    np.testing.assert_allclose(alt_counts, np.array([3.0, 1.0, 4.0, np.nan]), equal_nan=True)
    np.testing.assert_array_equal(called, np.array([6, 6, 4, 0]))
    np.testing.assert_allclose(snpobj.maf(), np.array([0.5, 1.0 / 6.0, 0.0, np.nan]), equal_nan=True)
    np.testing.assert_allclose(snpobj.mac(), np.array([3.0, 1.0, 0.0, np.nan]), equal_nan=True)


def test_allele_count_stats_support_grouped_dataframe_output():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [[0, 0], [0, 1], [1, 1]],
                [[0, 1], [0, 0], [0, -1]],
            ],
            dtype=np.int8,
        )
    )
    labels = ["POP2", "POP1", "POP1"]

    counts = snpobj.allele_counts(sample_labels=labels, as_dataframe=True)
    maf = snpobj.maf(sample_labels=labels, as_dataframe=True)
    mac = snpobj.mac(sample_labels=labels, as_dataframe=True)

    assert counts.columns.tolist() == ["POP1", "POP2"]
    np.testing.assert_allclose(counts.to_numpy(), np.array([[3.0, 0.0], [0.0, 1.0]]))
    np.testing.assert_allclose(maf.to_numpy(), np.array([[0.25, 0.0], [0.0, 0.5]]))
    np.testing.assert_allclose(mac.to_numpy(), np.array([[1.0, 0.0], [0.0, 1.0]]))


@pytest.mark.parametrize("maf", [-0.01, 0.51, "not-a-number"])
def test_filter_maf_validates_threshold(maf):
    snpobj = _toy_snpobj()

    with pytest.raises(ValueError, match="maf"):
        snpobj.filter_maf(maf=maf)


def test_filter_mac_keeps_variants_at_or_above_threshold():
    snpobj = SNPObject(
        genotypes=np.array(
            [
                [[0, 0], [0, 1]],
                [[1, 1], [1, 1]],
                [[0, 1], [1, 1]],
                [[-1, -1], [-1, -1]],
            ],
            dtype=np.int8,
        ),
        variants_id=np.array(["v1", "v2", "v3", "v4"], dtype=object),
    )

    filtered = snpobj.filter_mac(mac=1)

    assert filtered.variants_id.tolist() == ["v1", "v3"]


@pytest.mark.parametrize("mac", [-1, "not-a-number"])
def test_filter_mac_validates_threshold(mac):
    snpobj = _toy_snpobj()

    with pytest.raises(ValueError, match="mac"):
        snpobj.filter_mac(mac=mac)


def test_to_dosage_preserves_one_missing_sentinel():
    genotypes = np.array(
        [
            [[0, 1], [0, -1], [-1, -1]],
            [[1, 1], [0, 0], [1, 0]],
        ],
        dtype=np.int8,
    )
    snpobj = SNPObject(genotypes=genotypes)

    expected = np.array([[1, -1, -1], [2, 0, 1]], dtype=np.int8)
    np.testing.assert_array_equal(snpobj.to_dosage().genotypes, expected)
    np.testing.assert_array_equal(snpobj.dosage(), expected.astype(np.float32))
    assert snpobj.is_dosage is False
    assert snpobj.to_dosage().is_dosage is True


def test_to_dosage_rejects_multiallelic_allele_indexes():
    snpobj = SNPObject(genotypes=np.array([[[1, 2]]], dtype=np.int8))

    with pytest.raises(ValueError, match="dosage.*biallelic"):
        snpobj.to_dosage()


def test_to_dosage_rejects_multiallelic_metadata_without_observed_alt2():
    snpobj = SNPObject(
        genotypes=np.array([[[0, 1]]], dtype=np.int8),
        variants_alt=np.array(["C,G"], dtype=object),
    )

    with pytest.raises(ValueError, match="dosage.*biallelic"):
        snpobj.to_dosage()


def test_concat_variants_preserves_sample_metadata_and_validates_order():
    left = _toy_snpobj().filter_variants(indexes=[0, 1])
    right = _toy_snpobj().filter_variants(indexes=[2, 3])

    concatenated = SNPObject.concat_variants([left, right])

    assert concatenated.variants_id.tolist() == ["v1", "v2", "v3", "v4"]
    assert concatenated.samples.tolist() == ["s1", "s2", "s3"]
    assert concatenated.sample_fid.tolist() == ["A", "A", "B"]

    wrong_order = right.filter_samples(samples=["s3", "s2", "s1"], reorder=True)
    with pytest.raises(ValueError, match="sample IDs differ"):
        left.concat(wrong_order)


def test_merge_inplace_preserves_sample_sex_when_left_has_no_fid():
    left = SNPObject(
        genotypes=np.zeros((2, 1, 2), dtype=np.int8),
        samples=np.array(["s1"], dtype=object),
        sample_sex=np.array(["1"], dtype=object),
    )
    right = SNPObject(
        genotypes=np.ones((2, 1, 2), dtype=np.int8),
        samples=np.array(["s2"], dtype=object),
        sample_sex=np.array(["2"], dtype=object),
    )

    merged = left.merge(right, inplace=True)

    assert merged is left
    assert left.samples.tolist() == ["s1", "s2"]
    assert left.sample_sex.tolist() == ["1", "2"]
    assert left.genotypes.shape == (2, 2, 2)


def test_merge_fills_missing_call_arrays_instead_of_discarding_data():
    left = SNPObject(
        genotypes=np.array([[[0, 1]], [[1, 1]]], dtype=np.int8),
        calldata_lai=np.array([[0, 1], [1, 0]], dtype=np.uint8),
        samples=np.array(["left"]),
        variants_id=np.array(["v1", "v2"]),
    )
    right_gp = np.array([[[0.2, 0.3, 0.5]], [[0.7, 0.2, 0.1]]], dtype=np.float32)
    right = SNPObject(
        calldata_gp=right_gp,
        samples=np.array(["right"]),
        variants_id=np.array(["v1", "v2"]),
    )

    merged = left.merge(right)

    np.testing.assert_array_equal(merged.genotypes[:, 0], left.genotypes[:, 0])
    np.testing.assert_array_equal(merged.genotypes[:, 1], -1)
    np.testing.assert_array_equal(merged.calldata_lai[:, :2], left.calldata_lai)
    np.testing.assert_array_equal(merged.calldata_lai[:, 2:], -1)
    assert np.issubdtype(merged.calldata_lai.dtype, np.signedinteger)
    assert np.isnan(merged.calldata_gp[:, 0]).all()
    np.testing.assert_allclose(merged.calldata_gp[:, 1], right_gp[:, 0])


@pytest.mark.parametrize(
    ("field", "right_value"),
    [
        ("variants_chrom", "2"),
        ("variants_pos", 20),
        ("variants_ref", "C"),
        ("variants_alt", "T"),
        ("variants_id", "v2"),
    ],
)
def test_merge_rejects_misaligned_variants(field, right_value):
    metadata = {
        "variants_chrom": np.array(["1"]),
        "variants_pos": np.array([10]),
        "variants_ref": np.array(["A"]),
        "variants_alt": np.array(["G"]),
        "variants_id": np.array(["v1"]),
    }
    left = SNPObject(
        genotypes=np.array([[0]], dtype=np.int8),
        samples=np.array(["left"]),
        **metadata,
    )
    right_metadata = {name: values.copy() for name, values in metadata.items()}
    right_metadata[field][0] = right_value
    right = SNPObject(
        genotypes=np.array([[2]], dtype=np.int8),
        samples=np.array(["right"]),
        **right_metadata,
    )

    with pytest.raises(ValueError, match=field):
        left.merge(right)


def test_merge_validates_and_combines_ancestry_maps():
    left = SNPObject(
        calldata_lai=np.array([[0, 1]], dtype=np.int8),
        samples=np.array(["left"]),
        variants_id=np.array(["v1"]),
        ancestry_map={"0": "AFR", "1": "EUR"},
    )
    compatible = SNPObject(
        calldata_lai=np.array([[1, 2]], dtype=np.int8),
        samples=np.array(["right"]),
        variants_id=np.array(["v1"]),
        ancestry_map={"1": "EUR", "2": "AMR"},
    )

    merged = left.merge(compatible)

    assert merged.ancestry_map == {"0": "AFR", "1": "EUR", "2": "AMR"}

    conflicting = compatible.copy()
    conflicting.ancestry_map = {"1": "EAS"}
    with pytest.raises(ValueError, match="ancestry code.*both"):
        left.merge(conflicting)


def test_concat_fills_missing_call_arrays_instead_of_discarding_data():
    left = SNPObject(
        genotypes=np.array([[0, 2]], dtype=np.int8),
        calldata_lai=np.array([[[0, 1], [1, 0]]], dtype=np.uint8),
        samples=np.array(["s1", "s2"]),
        variants_id=np.array(["v1"]),
    )
    right_gp = np.array([[[0.2, 0.3, 0.5], [0.7, 0.2, 0.1]]], dtype=np.float32)
    right = SNPObject(
        calldata_gp=right_gp,
        samples=np.array(["s1", "s2"]),
        variants_id=np.array(["v2"]),
    )

    concatenated = left.concat(right)

    np.testing.assert_array_equal(concatenated.genotypes[0], left.genotypes[0])
    np.testing.assert_array_equal(concatenated.genotypes[1], -1)
    np.testing.assert_array_equal(concatenated.calldata_lai[0], left.calldata_lai[0])
    np.testing.assert_array_equal(concatenated.calldata_lai[1], -1)
    assert np.issubdtype(concatenated.calldata_lai.dtype, np.signedinteger)
    assert np.isnan(concatenated.calldata_gp[0]).all()
    np.testing.assert_allclose(concatenated.calldata_gp[1], right_gp[0])


def test_concat_rejects_cross_representation_sample_count_mismatch_without_ids():
    left = SNPObject(genotypes=np.zeros((1, 2), dtype=np.int8))
    right = SNPObject(calldata_gp=np.zeros((1, 3, 3), dtype=np.float32))

    with pytest.raises(ValueError, match=r"sample count differs \(2 != 3\)"):
        left.concat(right)


def test_concat_rejects_internally_inconsistent_sample_dimensions():
    left = SNPObject(
        genotypes=np.zeros((1, 2), dtype=np.int8),
        calldata_gp=np.zeros((1, 3, 3), dtype=np.float32),
    )
    right = SNPObject(genotypes=np.zeros((1, 2), dtype=np.int8))

    with pytest.raises(ValueError, match=r"`self` has inconsistent sample dimensions"):
        left.concat(right)


def test_concat_preserves_right_only_ancestry_map_with_right_only_lai():
    left = SNPObject(genotypes=np.array([[0, 2]], dtype=np.int8))
    right = SNPObject(
        calldata_lai=np.array([[[0, 1], [1, 2]]], dtype=np.int8),
        ancestry_map={"0": "AFR", "1": "EUR", "2": "AMR"},
    )

    concatenated = left.concat(right)

    assert concatenated.ancestry_map == {"0": "AFR", "1": "EUR", "2": "AMR"}
    np.testing.assert_array_equal(
        concatenated.calldata_lai[0],
        np.full_like(right.calldata_lai[0], -1),
    )
    np.testing.assert_array_equal(concatenated.calldata_lai[1], right.calldata_lai[0])


def test_concat_merges_ancestry_maps_inplace_and_rejects_conflicts():
    left = SNPObject(
        calldata_lai=np.array([[[0, 1]]], dtype=np.int8),
        ancestry_map={"0": "AFR", "1": "EUR"},
    )
    compatible = SNPObject(
        calldata_lai=np.array([[[1, 2]]], dtype=np.int8),
        ancestry_map={"1": "EUR", "2": "AMR"},
    )

    result = left.concat(compatible, inplace=True)

    assert result is left
    assert left.ancestry_map == {"0": "AFR", "1": "EUR", "2": "AMR"}

    conflicting = SNPObject(
        calldata_lai=np.array([[[1, 2]]], dtype=np.int8),
        ancestry_map={"1": "EAS", "2": "AMR"},
    )
    with pytest.raises(ValueError, match=r"ancestry code.*maps to both"):
        left.concat(conflicting)


@pytest.mark.parametrize("ref, alt", [("A", "AT"), ("AT", "A")])
@pytest.mark.parametrize("inplace", [False, True])
def test_correct_flipped_variants_preserves_full_indel_alleles(tmp_path, ref, alt, inplace):
    from snputils import read_vcf

    path = tmp_path / "indel.vcf"
    path.write_text(
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\n"
        f"1\t10\trs1\t{ref}\t{alt}\t.\tPASS\t.\tGT\t1|1\n"
    )
    query = read_vcf(path)
    reference = SNPObject(variants_chrom=query.variants_chrom, variants_pos=query.variants_pos,
                          variants_ref=np.array([alt]), variants_alt=np.array([ref]))
    aligned = query.correct_flipped_variants(reference, inplace=inplace)
    if inplace:
        assert aligned is None
        aligned = query
    else:
        assert (query.variants_ref[0], query.variants_alt[0]) == (ref, alt)
    assert (aligned.variants_ref[0], aligned.variants_alt[0]) == (alt, ref)
    np.testing.assert_array_equal(aligned.genotypes, [[[0, 0]]])


def test_dosage_ploidy_stays_aligned_through_sample_and_variant_subsets():
    left = SNPObject(
        samples=np.array(["a", "b"]), variants_chrom=np.array(["X", "X"]),
        variants_pos=np.array([10, 20]), variants_ref=np.array(["A", "A"]),
        variants_alt=np.array(["G", "G"]), genotypes=np.array([[0.25, 1.75], [0.5, 1.25]]),
        calldata_ploidy=np.array([[1, 2], [2, 2]], dtype=np.uint8),
    )
    right = SNPObject(
        samples=np.array(["c"]), variants_chrom=left.variants_chrom, variants_pos=left.variants_pos,
        variants_ref=left.variants_ref, variants_alt=left.variants_alt, genotypes=np.array([[0.25], [0.75]]),
    )
    merged = left.merge(right)
    ordered = merged.filter_samples(indexes=[2, 0], reorder=True)
    first = ordered.filter_variants(indexes=[0])
    combined = ordered.filter_variants(indexes=[1]).concat(first)
    reference = SNPObject(
        variants_chrom=left.variants_chrom, variants_pos=left.variants_pos,
        variants_ref=left.variants_alt, variants_alt=left.variants_ref,
    )
    combined.correct_flipped_variants(reference, inplace=True)
    np.testing.assert_allclose(combined.genotypes, [[1.25, 1.5], [1.75, 0.75]])


def test_correct_flipped_variants_inverts_dosages_and_preserves_missing_values():
    query = SNPObject(
        genotypes=np.array([[0.0, 1.0, 2.0, -1.0, np.nan]]),
        variants_chrom=np.array(["1"]),
        variants_pos=np.array([10]),
        variants_ref=np.array(["A"]),
        variants_alt=np.array(["G"]),
    )
    reference = SNPObject(
        variants_chrom=np.array(["1"]),
        variants_pos=np.array([10]),
        variants_ref=np.array(["G"]),
        variants_alt=np.array(["A"]),
    )

    corrected = query.correct_flipped_variants(
        reference,
        check_complement=False,
        log_stats=False,
    )

    np.testing.assert_allclose(
        corrected.genotypes,
        np.array([[2.0, 1.0, 0.0, -1.0, np.nan]]),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        query.genotypes,
        np.array([[0.0, 1.0, 2.0, -1.0, np.nan]]),
        equal_nan=True,
    )


def test_correct_flipped_variants_inverts_called_alleles_inplace():
    query = SNPObject(
        genotypes=np.array([[[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, np.nan]]]),
        variants_chrom=np.array(["1"]),
        variants_pos=np.array([10]),
        variants_ref=np.array(["A"]),
        variants_alt=np.array(["G"]),
    )
    reference = SNPObject(
        variants_chrom=np.array(["1"]),
        variants_pos=np.array([10]),
        variants_ref=np.array(["G"]),
        variants_alt=np.array(["A"]),
    )

    result = query.correct_flipped_variants(
        reference,
        check_complement=False,
        log_stats=False,
        inplace=True,
    )

    assert result is None
    np.testing.assert_allclose(
        query.genotypes,
        np.array([[[1.0, 1.0], [1.0, 0.0], [0.0, 0.0], [-1.0, np.nan]]]),
        equal_nan=True,
    )


def test_correct_flipped_variants_leaves_partial_complements_unchanged():
    query = SNPObject(
        genotypes=np.array([[0, 1, 2]], dtype=np.int8),
        variants_chrom=np.array(["1"]),
        variants_pos=np.array([10]),
        variants_ref=np.array(["A"]),
        variants_alt=np.array(["C"]),
    )
    reference = SNPObject(
        variants_chrom=np.array(["1"]),
        variants_pos=np.array([10]),
        variants_ref=np.array(["G"]),
        variants_alt=np.array(["A"]),
    )

    corrected = query.correct_flipped_variants(reference, log_stats=False)

    assert corrected is query
    assert corrected.variants_ref.tolist() == ["A"]
    assert corrected.variants_alt.tolist() == ["C"]
    np.testing.assert_array_equal(corrected.genotypes, np.array([[0, 1, 2]], dtype=np.int8))


def test_correct_flipped_variants_applies_consistent_complemented_swap():
    query = SNPObject(
        genotypes=np.array([[0, 1, 2]], dtype=np.int8),
        variants_chrom=np.array(["1"]),
        variants_pos=np.array([10]),
        variants_ref=np.array(["A"]),
        variants_alt=np.array(["C"]),
    )
    reference = SNPObject(
        variants_chrom=np.array(["1"]),
        variants_pos=np.array([10]),
        variants_ref=np.array(["G"]),
        variants_alt=np.array(["T"]),
    )

    corrected = query.correct_flipped_variants(reference, log_stats=False)

    assert corrected.variants_ref.tolist() == ["G"]
    assert corrected.variants_alt.tolist() == ["T"]
    np.testing.assert_array_equal(corrected.genotypes, np.array([[2, 1, 0]], dtype=np.int8))


def test_correct_flipped_variants_leaves_strand_ambiguous_pairs_unchanged():
    query = SNPObject(
        genotypes=np.array([[0, 1, 2]], dtype=np.int8),
        variants_chrom=np.array(["1"]),
        variants_pos=np.array([10]),
        variants_ref=np.array(["A"]),
        variants_alt=np.array(["T"]),
    )
    reference = SNPObject(
        variants_chrom=np.array(["1"]),
        variants_pos=np.array([10]),
        variants_ref=np.array(["T"]),
        variants_alt=np.array(["A"]),
    )

    corrected = query.correct_flipped_variants(reference, log_stats=False)

    assert corrected is query
    assert corrected.variants_ref.tolist() == ["A"]
    assert corrected.variants_alt.tolist() == ["T"]
    np.testing.assert_array_equal(corrected.genotypes, np.array([[0, 1, 2]], dtype=np.int8))


def test_common_variant_intersection_rejects_duplicated_shared_ids():
    query = SNPObject(variants_id=np.array(["rs1", "rs1"], dtype=object))
    reference = SNPObject(variants_id=np.array(["rs1"], dtype=object))

    with pytest.raises(ValueError, match="duplicated shared identifiers.*rs1"):
        query.get_common_variants_intersection(reference, index_by="id")


def test_common_variant_intersection_returns_aligned_indices():
    query = SNPObject(variants_id=np.array(["rs2", "rs1", "rs3"], dtype=object))
    reference = SNPObject(variants_id=np.array(["rs1", "rs3", "rs2"], dtype=object))

    common, query_idx, reference_idx = query.get_common_variants_intersection(
        reference,
        index_by="id",
    )

    assert common == ["rs2", "rs1", "rs3"]
    np.testing.assert_array_equal(query_idx, np.array([0, 1, 2]))
    np.testing.assert_array_equal(reference_idx, np.array([2, 0, 1]))


@pytest.mark.parametrize("index_by", ["id", "pos+id"])
def test_common_variant_intersection_excludes_missing_ids(index_by):
    missing_ids = np.array([".", "", None, np.nan, "rs1"], dtype=object)
    metadata = {
        "variants_id": missing_ids,
        "variants_chrom": np.array(["1"] * 5, dtype=object),
        "variants_pos": np.arange(1, 6),
    }
    query = SNPObject(**metadata)
    reference = SNPObject(**metadata)

    common, query_idx, reference_idx = query.get_common_variants_intersection(
        reference,
        index_by=index_by,
    )

    expected_identifier = "rs1" if index_by == "id" else "1-5-rs1"
    assert common == [expected_identifier]
    np.testing.assert_array_equal(query_idx, np.array([4]))
    np.testing.assert_array_equal(reference_idx, np.array([4]))


def test_ld_prune_mask_ulp_threshold_boundary_and_gapped_windows():
    rng = np.random.default_rng(7701)
    for has_miss in (False, True):
        gt = rng.uniform(0.0, 2.0, size=(2, 131))
        if has_miss:
            gt[rng.random(gt.shape) < 0.08] = np.nan
        snp = SNPObject(genotypes=gt)
        dos = snp._ld_dosages()
        r2_exact = SNPObject._pairwise_r2_ignore_missing(dos[0], dos[1], min_samples=3)
        assert np.isfinite(r2_exact) and 0.0 < r2_exact < 1.0

        # Strict '>' comparison: r2 == threshold must KEEP variant 1; threshold - 1 ULP must PRUNE variant 1
        np.testing.assert_array_equal(
            snp.ld_prune_mask(window_size=2, step_size=1, r2_threshold=r2_exact, min_samples=3),
            np.array([True, True]),
        )
        np.testing.assert_array_equal(
            snp.ld_prune_mask(
                window_size=2,
                step_size=1,
                r2_threshold=float(np.nextafter(r2_exact, -np.inf)),
                min_samples=3,
            ),
            np.array([True, False]),
        )

    # Gapped windows (step_size > window_size): variants in gaps between windows are never pruned by earlier window
    gt_gap = np.zeros((10, 20), dtype=np.float64)
    base = np.array([0.0] * 10 + [2.0] * 10)
    for idx in range(10):
        gt_gap[idx] = base.copy()
    snp_gap = SNPObject(genotypes=gt_gap)
    mask_gap = snp_gap.ld_prune_mask(window_size=3, step_size=5, r2_threshold=0.5)
    np.testing.assert_array_equal(
        mask_gap,
        np.array([True, False, False, True, True, True, False, False, True, True]),
    )


def test_hwe_pvalue_vectorized_matches_scalar_exact_across_dtypes():
    rng = np.random.default_rng(8802)
    n_variants, n_samples = 60, 125
    gt3 = rng.integers(0, 2, size=(n_variants, n_samples, 2), dtype=np.int8)
    gt3[rng.random((n_variants, n_samples)) < 0.05] = -1
    gt3[0, :, :] = -1
    gt3[1, :, :] = 0
    gt3[2, :, 0] = 0
    gt3[2, :, 1] = 1
    gt3[3, :60, :] = 0
    gt3[3, 60:, :] = 1
    gt3[4, 0] = np.array([0, -1], dtype=np.int8)

    snp3 = SNPObject(genotypes=gt3)
    got3 = snp3.hwe_pvalue()

    dos_f = snp3._diploid_dosages()
    expected = np.empty(n_variants, dtype=np.float64)
    for v in range(n_variants):
        row = dos_f[v]
        expected[v] = SNPObject._hwe_exact_pvalue(
            int(np.sum(row == 1.0)),
            int(np.sum(row == 0.0)),
            int(np.sum(row == 2.0)),
        )

    assert np.isnan(got3[0]) and np.isnan(expected[0])
    assert np.min(expected[1:]) < 1e-30
    np.testing.assert_allclose(got3[1:], expected[1:], rtol=1e-12, atol=0.0)

    snp_f = SNPObject(genotypes=dos_f)
    dos_i8 = np.where(np.isnan(dos_f), -1, dos_f).astype(np.int8)
    snp_i8 = SNPObject(genotypes=dos_i8)
    np.testing.assert_allclose(snp_f.hwe_pvalue(), expected, rtol=1e-12, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(snp_i8.hwe_pvalue(), expected, rtol=1e-12, atol=0.0, equal_nan=True)


def test_filter_hwe_preserves_unrounded_phased_float_dosages():
    exact = np.repeat([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]], [16, 16, 32], axis=0)
    near_integer = exact.copy()
    near_integer[32:, 1] += 1e-6
    snpobj = SNPObject(
        genotypes=np.stack([near_integer, exact]),
        variants_id=np.array(["near_integer", "exact"]),
    )

    pvalues = snpobj.hwe_pvalue()
    assert pvalues[0] == pytest.approx(SNPObject._hwe_exact_pvalue(0, 16, 16), rel=1e-12, abs=0)
    assert pvalues[1] == pytest.approx(1.0)
    assert snpobj.filter_hwe().variants_id.tolist() == ["exact"]


def test_hwe_pvalue_deep_tails_do_not_floor_at_1e_minus_12():
    # Exact 100-digit Decimal reference values:
    # (0, 500, 500)   -> 1.3196690976572097e-301
    # (1000, 0, 0)    -> 5.3635552016991766e-300 (includes opposite-tail P(H=0))
    # (4000, 6000, 0) -> 8.541130372322913e-220 (skewed MAF=0.20 opposite-tail check)
    # (0, 1000, 1000) -> ~1.23e-602 (underflows float64 to 0.0, must NOT report ~3.8e-12)
    triples = [
        (0, 500, 500),
        (1000, 0, 0),
        (4000, 6000, 0),
        (0, 1000, 1000),
    ]
    hets = np.array([t[0] for t in triples], dtype=np.int64)
    hom_ref = np.array([t[1] for t in triples], dtype=np.int64)
    hom_alt = np.array([t[2] for t in triples], dtype=np.int64)

    batch_p = SNPObject._hwe_exact_pvalue_batch(hets, hom_ref, hom_alt)
    scalar_p = np.array([SNPObject._hwe_exact_pvalue(*t) for t in triples], dtype=np.float64)

    np.testing.assert_allclose(batch_p[:3], scalar_p[:3], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(
        batch_p[:3],
        np.array([1.3196690976572097e-301, 5.3635552016991766e-300, 8.541130372322913e-220]),
        rtol=1e-12,
        atol=0.0,
    )
    assert batch_p[3] == 0.0 and scalar_p[3] == 0.0

    # End-to-end filter_hwe stricter than 1e-12 must filter deep-tail variants out
    gt = np.zeros((2, 2000), dtype=np.int8)
    gt[0, :500] = 0
    gt[0, 500:1500] = 1
    gt[0, 1500:] = 2
    gt[1, :1000] = 0
    gt[1, 1000:] = 2
    snp = SNPObject(
        genotypes=gt,
        variants_id=np.array(["in_hwe", "extreme_hom"], dtype=object),
    )
    filtered = snp.filter_hwe(min_p=1e-100)
    assert filtered.variants_id.tolist() == ["in_hwe"]


def test_ld_prune_mask_float_dosage_missing_cancellation_matches_exact():
    rng = np.random.default_rng(42)
    n = 2000
    u = rng.standard_normal(1000)
    v = 0.5 * u + np.sqrt(0.75) * rng.standard_normal(1000)

    # Row 0 has tiny variance (~3e-6) on the non-missing overlap [0:1000], but 2.0 on [1000:2000]
    # where Row 1 is NaN, inducing ~10^11 cancellation in shifted one-pass overlap variance.
    x0 = np.empty(n, dtype=np.float64)
    x0[:1000] = 0.5 + (10.0 ** -5.5) * (u - u.min() + 0.1)
    x0[1000:] = 2.0
    x1 = np.empty(n, dtype=np.float64)
    x1[:1000] = 0.5 + 0.1 * (v - v.mean()) / v.std()
    x1[1000:] = np.nan

    snp = SNPObject(genotypes=np.vstack([x0, x1]))
    r2_exact = SNPObject._pairwise_r2_ignore_missing(x0, x1, min_samples=3)

    for delta in (0.0, 5e-6, 2e-5):
        np.testing.assert_array_equal(
            snp.ld_prune_mask(window_size=2, step_size=1, r2_threshold=r2_exact + delta),
            np.array([True, True]),
        )
    for delta in (float(np.nextafter(r2_exact, -np.inf)) - r2_exact, -5e-6):
        np.testing.assert_array_equal(
            snp.ld_prune_mask(window_size=2, step_size=1, r2_threshold=r2_exact + delta),
            np.array([True, False]),
        )


def test_ld_prune_mask_large_sample_count_bounds_tile_memory():
    import tracemalloc

    rng = np.random.default_rng(9104)
    n_variants, n_samples = 24, 200_000
    gt = rng.integers(0, 3, size=(n_variants, n_samples), dtype=np.int8)
    gt[3] = gt[0]
    gt[4, :150_000] = gt[1, :150_000]
    gt[5, ::17] = -1  # exercise missing-data sample-chunked path as well

    snp = SNPObject(genotypes=gt)

    tracemalloc.start()
    mask = snp.ld_prune_mask(window_size=12, step_size=4, r2_threshold=0.3)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Must stay bounded well below 192 MiB (was ~4 GB before sample-axis chunking)
    assert peak_bytes < 192 * 1024 * 1024, f"Peak memory too high: {peak_bytes / (1024**2):.1f} MiB"

    # Cross-check against subset / exact pairwise logic on first window
    assert mask[0] and not mask[3]
    assert mask[1] and not mask[4]


@pytest.mark.parametrize("allele", ["REF", 0])
@pytest.mark.parametrize("phased", [True, False])
def test_dosage_counts_requested_reference_and_preserves_missing(allele, phased):
    gt = np.array([[[0, 0], [0, 1], [1, 1], [-1, 0]]]) if phased else np.array([[0, 1, 2, -1]])
    obj = SNPObject(genotypes=gt)
    np.testing.assert_array_equal(obj.dosage(allele), [[2, 1, 0, -1]])
    np.testing.assert_array_equal(obj.dosage(), [[0, 1, 2, -1]])
    with pytest.raises(ValueError, match="allele"):
        obj.dosage("C")


@pytest.mark.parametrize("phased", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_masked_genotypes_match_explicit_missing_in_qc(phased, inplace):
    dosage = np.array([[0, 1, 2, 0], [0, 0, 2, 0], [1, 0, 1, 2]], dtype=np.uint8)
    calls = np.stack([dosage > 0, dosage > 1], axis=2) if phased else dosage
    masked = np.ma.array(calls, mask=False)
    masked.mask[1, 2] = True
    if phased:
        masked.mask[2, 3, 1] = True
    else:
        masked.mask[2, 3] = True
    ids = np.array(["complete", "constant", "partial"])
    obj = SNPObject(genotypes=masked, variants_id=ids)
    expected = SNPObject(genotypes=masked.astype(np.int8).filled(-1), variants_id=ids)

    for method in ("variant_call_rate", "sample_call_rate", "allele_freq", "dosage",
                   "hwe_pvalue", "sample_heterozygosity"):
        np.testing.assert_allclose(getattr(obj, method)(), getattr(expected, method)())
    assert obj.filter_variable_genotypes().variants_id.tolist() == ["complete", "partial"]
    assert obj.filter_complete_genotypes().variants_id.tolist() == ["complete"]

    selected = obj.filter_variants(indexes=[0, 2], inplace=inplace)
    if inplace:
        selected = obj
    np.testing.assert_array_equal(np.ma.getmaskarray(selected.genotypes), masked.mask[[0, 2]])
    np.testing.assert_allclose(selected.variant_call_rate(), [1, 0.75])
    assert selected.filter_complete_genotypes().variants_id.tolist() == ["complete"]


def test_masked_genotypes_survive_sample_and_variant_concatenation():
    left = SNPObject(genotypes=np.ma.array([[0, 1]], mask=[[False, True]]))
    right = SNPObject(genotypes=np.array([[1, 2]]))
    np.testing.assert_allclose(left.merge(right).sample_call_rate(), [1, 0, 1, 1])
    np.testing.assert_allclose(right.concat(left).variant_call_rate(), [1, 0.5])


@pytest.mark.parametrize("operation", ["merge", "concat"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_combined_dosages_preserve_each_input(operation, reverse, inplace):
    samples = np.array(["a", "b", "c"])
    calls = SNPObject(
        genotypes=np.array([[0.25, 1, np.nan], [1, 0, 2]]),
        calldata_ploidy=np.array([[2, 1, 2], [1, 2, 2]], dtype=np.uint8),
        samples=samples,
    )
    probabilities = SNPObject(
        calldata_gp=np.array([
            [[0, 0, 1], [0, 1, 0], [np.nan, np.nan, np.nan]],
            [[0, 1, np.nan], [0.5, 0.5, 0], [1, 0, 0]],
        ]),
        samples=np.array(["d", "e", "f"]) if operation == "merge" else samples,
    ).to_dosage()
    inputs = (probabilities, calls) if reverse else (calls, probabilities)
    axis = 1 if operation == "merge" else 0
    expected = {
        allele: np.concatenate([obj.dosage(allele) for obj in inputs], axis=axis)
        for allele in ("ALT", "REF")
    }
    ploidy = np.concatenate([obj.calldata_ploidy for obj in inputs], axis=axis)
    combined = getattr(inputs[0], operation)(inputs[1], inplace=inplace)
    for allele in expected:
        np.testing.assert_allclose(combined.dosage(allele), expected[allele])
    before = combined.allele_freq(return_counts=True)
    converted = combined.to_dosage()
    np.testing.assert_allclose(converted.genotypes, expected["ALT"])
    np.testing.assert_array_equal(converted.calldata_ploidy, ploidy)
    np.testing.assert_allclose(converted.allele_freq(return_counts=True), before)
    np.testing.assert_allclose(converted.to_dosage().genotypes, expected["ALT"])


def test_dosage_falls_back_only_for_absent_probabilities():
    calls = SNPObject(
        genotypes=np.array([[[0, 1], [1, -1], [0, -1], [1, 1]]]),
        calldata_ploidy=np.array([[2, 1, 2, 2]]),
        samples=np.array(["a", "b", "c", "d"]),
    )
    gp = SNPObject(
        calldata_gp=np.array([[[0.75, 0.25, 0], [0, 1, np.nan]]]),
        samples=np.array(["e", "f"]),
    )
    combined = calls.merge(gp)
    combined.genotypes[0, 4] = [1, 1]
    expected = [[1, 1, np.nan, 2, 0.25, 1]]
    np.testing.assert_allclose(combined.dosage(), expected)
    np.testing.assert_allclose(combined.dosage("REF"), [[1, 0, np.nan, 0, 1.75, 0]])
    combined.to_dosage(inplace=True)
    np.testing.assert_allclose(combined.genotypes, expected)
    np.testing.assert_array_equal(combined.calldata_ploidy, [[2, 1, 2, 2, 2, 1]])
    assert np.isnan(combined.calldata_gp[0, :4]).all()


def test_merge_bgen_dosages_preserves_cohort_counts(tmp_path):
    from snputils import read_bgen

    metadata = dict(variants_chrom=np.array(["1"]), variants_pos=np.array([100]),
                    variants_ref=np.array(["A"]), variants_alt=np.array(["G"]))
    left = SNPObject(samples=np.array(["a", "b"]), genotypes=np.array([[0, 0]]), **metadata)
    right = SNPObject(samples=np.array(["c", "d"]), genotypes=np.array([[2, 2]]), **metadata)
    path = tmp_path / "right.bgen"
    right.save_bgen(path)
    for obj in (read_bgen(path), read_bgen(path).to_dosage(), read_bgen(path, genotype_mode="dosage")):
        merged = left.merge(obj).to_dosage()
        np.testing.assert_array_equal(merged.genotypes, [[0, 0, 2, 2]])
        freq, counts = merged.allele_freq(return_counts=True)
        np.testing.assert_allclose(freq, [0.5])
        np.testing.assert_array_equal(counts, [8])


def test_merged_relatedness_uses_ploidy_from_each_source():
    left = SNPObject(genotypes=np.array([[0, 1], [1, 2]]))
    right = SNPObject(calldata_gp=np.array([
        [[0, 1, np.nan], [1, 0, 0]],
        [[0, 1, 0], [0, 1, np.nan]],
    ]))
    expected = SNPObject(genotypes=np.array([[0, 1, 2, 0], [1, 2, 1, 2]]))
    np.testing.assert_allclose(left.merge(right).relatedness(), expected.relatedness())


@pytest.mark.parametrize("padding", [-1, -9, np.nan, "masked"])
@pytest.mark.parametrize("inplace", [False, True])
def test_variable_haploid_filter_matches_dosage(padding, inplace):
    gt = np.array([[[0, -1], [1, -1], [0, -1]],
                   [[1, -1], [1, -9], [1, -1]],
                   [[0, -1], [-1, -1], [1, -1]],
                   [[1, -1], [0, 0], [0, 0]],
                   [[0, -1], [0, 0], [0, 0]]], dtype=float)
    ploidy = np.array([[1, 1, 1]] * 3 + [[1, 2, 2], [2, 2, 2]])
    if padding == "masked":
        gt = np.ma.array(gt, mask=False)
        gt.mask[:4, 0, 1] = True
    else:
        gt[:4, 0, 1] = padding
    obj = SNPObject(genotypes=gt, calldata_ploidy=ploidy, variants_id=np.array(list("abcde")))
    dosage = obj.to_dosage()
    for source in (obj, dosage):
        result = source.filter_variable_genotypes(inplace=inplace)
        filtered = source if inplace else result
        assert filtered.variants_id.tolist() == ["a", "c", "d"]
        np.testing.assert_array_equal(filtered.calldata_ploidy, ploidy[[0, 2, 3]])


@pytest.mark.parametrize("axis", ["merge", "concat"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("paired", [False, True])
def test_mixed_calls_and_probabilities_use_both_inputs_in_qc(axis, reverse, paired):
    from snputils.stats import allele_freq_stream, f2

    gt = np.array([[0, 0, 0, 0], [0, 1, 2, 0], [1, 1, 1, 1]])
    ids = np.array(list("abcd"))
    calls = SNPObject(samples=ids, variants_id=np.array(list("xyz")),
                      genotypes=np.stack([gt // 2, gt - gt // 2], axis=2) if paired else gt)
    np.testing.assert_array_equal(calls.dosage(), gt)
    gp = np.array([[[0, 0, 1]] * 4,
                   [[0, 1, np.nan], [np.nan] * 3, [0, 1, 0], [1, 0, 0]],
                   [[.25, .50, .25]] * 4])
    probs = SNPObject(samples=np.array(list("efgh")) if axis == "merge" else ids,
                      variants_id=calls.variants_id if axis == "merge" else np.array(list("uvw")),
                      calldata_gp=gp)
    a, b = (probs, calls) if reverse else (calls, probs)
    combined = getattr(a, axis)(b)
    original = combined.genotypes.copy()
    reference = getattr(a.to_dosage(), axis)(b.to_dosage())
    labels = ["A", "A", "B", "B"] * (2 if axis == "merge" else 1)
    for freq in (lambda obj: obj.allele_freq(return_counts=True),
                 lambda obj: allele_freq_stream(obj, chunk_size=1, return_counts=True)):
        np.testing.assert_allclose(freq(combined), freq(reference))
    np.testing.assert_allclose(combined.sample_call_rate(), reference.sample_call_rate())
    np.testing.assert_allclose(combined.variant_call_rate(), reference.variant_call_rate())
    for name in ("filter_complete_genotypes", "filter_variable_genotypes", "filter_variants_by_call_rate"):
        np.testing.assert_array_equal(getattr(combined, name)().variants_id, getattr(reference, name)().variants_id)
    pd.testing.assert_frame_equal(f2(combined, ["A"], ["B"], sample_labels=labels, block_size=1),
                                  f2(reference, ["A"], ["B"], sample_labels=labels, block_size=1))
    np.testing.assert_array_equal(combined.genotypes, original)


def test_gwas_after_mixed_merge_uses_all_called_samples(tmp_path):
    from snputils import run_gwas
    from scipy.stats import linregress

    gt = np.tile([0, 0, 1, 2], 4)
    y = np.arange(16, dtype=float) + 2 * gt
    ids = np.array([f"s{i}" for i in range(16)])
    calls = SNPObject(genotypes=gt[None, :8], samples=ids[:8])
    probs = SNPObject(calldata_gp=np.eye(3)[gt[None, 8:]], samples=ids[8:])
    phe = PhenotypeObject(ids, y, quantitative=True)
    for obj in (calls.merge(probs), probs.merge(calls)):
        result = run_gwas(phe, obj, tmp_path / "out.tsv").iloc[0]
        assert result.OBS_CT == len(ids)
        assert result.BETA == pytest.approx(linregress(gt, y).slope)


def test_probability_fallback_respects_explicit_masks_and_observed_hard_calls():
    gt = np.ma.array([[0, 0, -1, -1]], mask=[[False, True, False, False]])
    gp = np.ma.array(np.eye(3)[[[2, 2, 2, 2]]], mask=False)
    gp.mask[0, 3] = True
    obj = SNPObject(genotypes=gt, calldata_gp=gp)
    np.testing.assert_allclose(obj.allele_freq(return_counts=True), [[.5], [4]])
    np.testing.assert_array_equal(obj.sample_call_rate(), [1, 0, 1, 0])


@pytest.mark.parametrize("seed", [5, 17, 83])
def test_random_mixed_merge_matches_independent_allele_counts(seed):
    rng = np.random.default_rng(seed)
    ploidy = rng.integers(1, 3, size=(13, 19), dtype=np.uint8)
    gt = rng.binomial(ploidy, 0.4)
    missing = rng.random(gt.shape) < 0.15
    gp = np.eye(3)[gt]
    gp[ploidy == 1, 2] = np.nan
    gp[missing] = np.nan
    pairs = np.stack([gt > 0, gt == 2], axis=2).astype(np.int8)
    pairs[ploidy == 1, 1] = -1
    pairs[missing] = -1
    expected_count = np.where(missing, 0, ploidy).sum(axis=1)
    expected_freq = np.where(missing, 0, gt).sum(axis=1) / expected_count
    split = rng.integers(1, gt.shape[1])
    for calls in (pairs, np.where(missing, -1, gt)):
        left = SNPObject(genotypes=calls[:, :split], calldata_ploidy=ploidy[:, :split])
        right = SNPObject(calldata_gp=gp[:, split:])
        for merged in (left.merge(right), right.merge(left)):
            np.testing.assert_allclose(merged.allele_freq(return_counts=True), [expected_freq, expected_count])
            np.testing.assert_allclose(merged.variant_call_rate(), (~missing).mean(axis=1))


def test_mixed_merge_keeps_partial_allele_counts_separate_from_genotype_call_rates():
    from snputils.stats import allele_freq_stream

    calls = SNPObject(genotypes=np.array([[[1, -1], [1, 1]], [[np.nan, 0], [0, 1]]]))
    probs = SNPObject(calldata_gp=np.array([[[1., 0., 0.]], [[0., 0., 1.]]]))
    for obj in (calls.merge(probs), probs.merge(calls)):
        expected = [[.6, .6], [5, 5]]
        np.testing.assert_allclose(obj.allele_freq(return_counts=True), expected)
        np.testing.assert_allclose(allele_freq_stream(obj, return_counts=True, chunk_size=1), expected)
        np.testing.assert_allclose(obj.variant_call_rate(), [2 / 3, 2 / 3])


@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("before", [np.nan, -1])
def test_rename_missings_preserves_masks_and_handles_nan(inplace, before):
    gt = np.ma.array([[2, before, 0, 1]], mask=[[True, False, False, False]])
    obj = SNPObject(genotypes=gt.copy())
    result = obj.rename_missings(before=before, after=-9, inplace=inplace)
    observed = (obj if inplace else result).genotypes
    np.testing.assert_array_equal(observed.mask, gt.mask)
    np.testing.assert_array_equal(observed.data, [[2, -9, 0, 1]])
    if not inplace:
        np.testing.assert_array_equal(obj.genotypes.data, gt.data)


@pytest.mark.parametrize("inplace", [True, False])
def test_shuffle_and_flip_keep_hidden_values_with_their_variants(monkeypatch, inplace):
    gt = np.ma.array([[0, 0], [1, 1], [2, 2]], mask=[[True, False]] * 3)
    obj = SNPObject(genotypes=gt.copy(), variants_chrom=np.repeat("1", 3), variants_pos=np.arange(1, 4),
                    variants_ref=np.repeat("A", 3), variants_alt=np.repeat("C", 3),
                    variants_qual=np.ma.array([5, 6, 7], mask=[False, True, False]))
    ref = obj.copy()
    ref.variants_ref, ref.variants_alt = ref.variants_alt, ref.variants_ref
    result = obj.correct_flipped_variants(ref, inplace=inplace)
    flipped = obj if inplace else result
    np.testing.assert_array_equal(flipped.genotypes.data, [[0, 2], [1, 1], [2, 0]])
    np.testing.assert_array_equal(flipped.genotypes.mask, gt.mask)
    monkeypatch.setattr(np.random, "permutation", lambda n: np.array([1, 2, 0]))
    result = flipped.shuffle_variants(inplace=inplace)
    shuffled = flipped if inplace else result
    np.testing.assert_array_equal(shuffled.variants_pos, [2, 3, 1])
    np.testing.assert_array_equal(shuffled.variants_qual.mask, [True, False, False])
    np.testing.assert_array_equal(shuffled.variants_qual.data, [6, 7, 5])


@pytest.mark.parametrize("padding", [-1, -9, np.nan, "masked"])
def test_variable_genotypes_compare_haploids_on_diploid_scale(padding):
    gt = np.array([[[1, -1], [0, 1]], [[1, -1], [1, 1]], [[0, -1], [0, 0]], [[0, -1], [1, 0]]], dtype=float)
    if padding == "masked":
        gt = np.ma.array(gt, mask=False)
        gt.mask[:, 0, 1] = True
    else:
        gt[:, 0, 1] = padding
    obj = SNPObject(genotypes=gt, calldata_ploidy=np.tile([1, 2], (4, 1)), variants_id=np.array(list("abcd")))
    dosage = obj.to_dosage()
    for source in (obj, dosage):
        filtered = source.filter_variable_genotypes()
        np.testing.assert_array_equal(filtered.variants_id, ["a", "d"])
        np.testing.assert_allclose(filtered.dosage(), [[1, 1], [0, 1]])
    np.testing.assert_allclose(obj.dosage(), [[1, 1], [1, 2], [0, 0], [0, 1]])


def test_probability_exclusions_apply_before_selecting_call_source(tmp_path):
    from snputils import PCA, run_gwas
    from snputils.stats import allele_freq_stream, f2, fst

    gt = np.array([[2, 0, 0, 1, 2, 0], [0, 2, 0, 1, 2, 1], [0, 1, 2, 1, 2, 0]])
    mask = np.zeros_like(gt, dtype=bool)
    mask[0, 0] = mask[1, 1] = True
    gp = np.ma.array(np.eye(3)[gt], mask=False)
    gp.mask[..., 1] = mask
    gp[0, 1] = np.nan  # Absent GP, valid GT.
    gp[2, 2] = [0.75, 0.25, 0]  # Both sources present and intentionally different.
    ids = np.array(list("abcdef"))
    obj = SNPObject(samples=ids, genotypes=gt, calldata_gp=gp)
    hard = SNPObject(samples=ids, genotypes=np.where(mask, -1, gt))
    expected = np.where(mask, np.nan, gt)
    expected[2, 2] = 0.25
    dosage = SNPObject(samples=ids, genotypes=expected)
    np.testing.assert_allclose(obj.dosage(), expected)
    np.testing.assert_allclose(obj.to_dosage().allele_freq(), dosage.allele_freq())
    np.testing.assert_allclose(obj.relatedness(), dosage.relatedness())
    np.testing.assert_allclose(obj._ld_dosages(), expected)
    np.testing.assert_array_equal(obj.ld_prune_mask(window_size=3), dosage.ld_prune_mask(window_size=3))
    for method in ("allele_freq", "maf", "mac", "sample_call_rate", "variant_call_rate", "hwe_pvalue"):
        np.testing.assert_allclose(getattr(obj, method)(), getattr(hard, method)())
    np.testing.assert_allclose(allele_freq_stream(obj, chunk_size=1), hard.allele_freq())
    np.testing.assert_array_equal(obj.filter_complete_genotypes().genotypes, gt[2:])
    labels = ["A"] * 3 + ["B"] * 3
    for stat, opts in [(f2, {}), (fst, {}), (fst, {"method": "weir_cockerham"})]:
        kwargs = dict(sample_labels=labels, block_size=1, **opts)
        pd.testing.assert_frame_equal(stat(obj, ["A"], ["B"], **kwargs), stat(hard, ["A"], ["B"], **kwargs))
    with pytest.raises(ValueError, match="missing"):
        PCA(n_components=1).fit(obj)
    with pytest.raises(ValueError, match="no missing values"):
        run_gwas(PhenotypeObject(ids, np.arange(6.), quantitative=True), obj, tmp_path / "out.tsv")
    obj.to_dosage(inplace=True)
    np.testing.assert_array_equal(obj.genotypes.mask, mask)
    np.testing.assert_allclose(obj.dosage(), expected)


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("with_gt", [False, True])
def test_probability_mask_preserved_on_dosage_conversion(inplace, with_gt):
    gp = np.ma.array([[[0., 1., 0.], [np.nan] * 3, [1., 0., 0.]]], mask=False)
    gp.mask[0, 0, 1] = True
    obj = SNPObject(genotypes=np.array([[2, 1, 2]]) if with_gt else None, calldata_gp=gp)
    converted = obj.to_dosage(inplace=inplace)
    result = obj if inplace else converted
    np.testing.assert_array_equal(np.ma.getmaskarray(result.genotypes), [[True, False, False]])
    np.testing.assert_allclose(result.genotypes.filled(np.nan), [[np.nan, 1 if with_gt else np.nan, 0]])


@pytest.mark.parametrize("dtype", [object, str])
def test_numeric_object_probabilities_fill_missing_calls_only(dtype):
    gp = np.array([[[0., 1., 0.], [1., 0., 0.], [np.nan] * 3]], dtype=dtype)
    obj = SNPObject(genotypes=np.array([[-1, 2, -1]]), calldata_gp=gp)
    np.testing.assert_allclose(obj.allele_freq(), [0.75])
    np.testing.assert_array_equal(obj.sample_call_rate(), [1, 1, 0])


@pytest.mark.parametrize("width", [2, 3, 4])
def test_zero_ploidy_padding_does_not_hide_explicit_exclusions(width):
    gp = np.ma.array(np.full((1, 4, width), np.nan), mask=False)
    gp[0, :3, 0] = 1.
    gp[0, 1, -1] = 0.
    gp.mask[0, :, 1] = True
    gp.mask[0, 2, 0] = True
    obj = SNPObject(genotypes=np.array([[0, 1, 1, 1]]), calldata_gp=gp)
    # Only the first call has a mask confined to trailing padding.
    np.testing.assert_allclose(obj.dosage(), [[0., np.nan, np.nan, np.nan]])
    np.testing.assert_array_equal(np.ma.getmaskarray(obj.to_dosage().genotypes), [[False, True, True, True]])


@pytest.mark.parametrize("with_gt", [True, False])
def test_only_trailing_masked_nan_probabilities_are_padding(with_gt):
    gp = np.ma.array([[[0.2, 0.8, np.nan, 0.7], [0.2, 0.8, np.nan, np.nan]]], mask=False)
    gp.mask[..., 2] = True
    obj = SNPObject(calldata_gp=gp, genotypes=np.array([[2, 1]]) if with_gt else None)
    np.testing.assert_allclose(obj.dosage(), [[np.nan, 0.8]])
    np.testing.assert_array_equal(obj.sample_call_rate(), [0, 1])
    gp.mask[0, 0, 2] = False
    with pytest.raises(ValueError, match="BGEN probability rows"):
        obj.dosage()


@pytest.mark.parametrize("operation", ["merge", "concat"])
@pytest.mark.parametrize("reverse", [True, False])
def test_mixed_signed_and_uint64_calls_keep_integer_precision(operation, reverse):
    unsigned = SNPObject(genotypes=np.array([[2**53 + 1]], dtype=np.uint64))
    signed = SNPObject(genotypes=np.array([[-1]], dtype=np.int8))
    left, right = (signed, unsigned) if reverse else (unsigned, signed)
    combined = getattr(left, operation)(right)
    assert combined.genotypes.dtype == np.int64
    assert combined.genotypes.ravel().tolist() == ([-1, 2**53 + 1] if reverse else [2**53 + 1, -1])


@pytest.mark.parametrize("operation", ["merge", "concat"])
@pytest.mark.parametrize("reverse", [True, False])
def test_unsigned_padding_preserves_integer_calls_and_ploidy(operation, reverse):
    gt = np.ma.array([[1, 2**64 - 1]], mask=[[False, True]], dtype=np.uint64)
    hard = SNPObject(genotypes=gt, calldata_ploidy=np.array([[1, 2]], dtype=np.uint8))
    probs = SNPObject(calldata_gp=np.array([[[1., 0., 0.], [0., 0., 1.]]]))
    left, right = (probs, hard) if reverse else (hard, probs)
    combined = getattr(left, operation)(right)
    assert combined.genotypes.dtype == np.int64
    assert combined.calldata_ploidy.dtype == np.uint8
    axis = 1 if operation == "merge" else 0
    order = slice(None, None, -1 if reverse else 1)
    expected = np.concatenate([[[1, 2]], [[2, 2]]][order], axis=axis)
    np.testing.assert_array_equal(combined.calldata_ploidy, expected)
    expected = np.concatenate([[[1, np.nan]], [[0, 2]]][order], axis=axis)
    np.testing.assert_allclose(combined.dosage(), expected)
    hard.genotypes.mask[0, 1] = False
    with pytest.raises(ValueError, match="out of range"):
        getattr(left, operation)(right)


@pytest.mark.parametrize("operation", ["merge", "concat"])
def test_masked_probabilities_survive_real_merge_and_concat_padding(operation):
    obj = SNPObject(genotypes=np.array([[2, 1]]))
    gp = np.ma.array([[[1., 0., 0.], [1., 0., 0.]]], mask=False)
    gp.mask[0, 0] = True
    mixed = SNPObject(genotypes=np.array([[2, 1]]), calldata_gp=gp)
    combined = getattr(obj, operation)(mixed)
    axis = 1 if operation == "merge" else 0
    np.testing.assert_allclose(combined.dosage(), np.concatenate([[[2, 1]], [[np.nan, 0]]], axis=axis))
    np.testing.assert_array_equal(combined._called_genotype_mask(),
                                  np.concatenate([[[True, True]], [[False, True]]], axis=axis))


@pytest.mark.parametrize("other_gp", [[1, 0, 0], [np.nan] * 3])
@pytest.mark.parametrize("masked_source", ["gt", "gp"])
def test_masked_haploid_keeps_ploidy_independent_of_neighboring_fallback(other_gp, masked_source):
    gt = np.ma.array([[1, 1]], mask=False)
    gp = np.ma.array([[[1, 0, np.nan], other_gp]], mask=False)
    if masked_source == "gt":
        gt.mask[0, 0] = True
    else:
        gp.mask[0, 0] = True
    obj = SNPObject(genotypes=gt, calldata_gp=gp, calldata_ploidy=np.array([[1, 2]]))
    result = obj.to_dosage()
    np.testing.assert_array_equal(result.calldata_ploidy, [[1, 2]])
    np.testing.assert_array_equal(result.genotypes.mask, [[True, False]])
    assert np.isnan(result.dosage()[0, 0])
