import json
from importlib import resources

import numpy as np
import pandas as pd
import pytest

import snputils as su
from snputils.snp._sex_check import _predict_zigo
from snputils.snp.genobj import SNPObject


def _mixed_chromosome_snpobject() -> SNPObject:
    x_genotypes = np.array(
        [
            [0, 0, -1],
            [0, 0, -1],
            [0, 1, -1],
            [2, 1, -1],
            [2, 2, -1],
            [2, 2, -1],
        ],
        dtype=np.int8,
    )
    genotypes = np.vstack(
        [
            np.array([[1, 0, 0]], dtype=np.int8),
            x_genotypes,
            np.array([[1, 0, 0]], dtype=np.int8),
        ]
    )
    return SNPObject(
        genotypes=genotypes,
        samples=np.array(["male_sample", "female_sample", "no_x_calls"]),
        sample_fid=np.array(["F1", "F2", "F3"]),
        sample_sex=np.array(["1", "F", "male"]),
        variants_chrom=np.array(["1", "X", "chrX", "23", "X", "chrX", "23", "2"]),
    )


def test_sex_check_selects_x_and_compares_reported_sex() -> None:
    results = su.sex_check(_mixed_chromosome_snpobject(), low_information_threshold=7)

    assert results["family_id"].tolist() == ["F1", "F2", "F3"]
    assert results["sample"].tolist() == ["male_sample", "female_sample", "no_x_calls"]
    assert results["reported_sex"].tolist() == ["male", "female", "male"]
    assert results["inferred_sex"].tolist()[:2] == ["male", "female"]
    assert pd.isna(results.loc[2, "inferred_sex"])
    assert results["status"].tolist() == ["match", "match", "unknown"]
    assert results["qc_status"].tolist() == ["low_information", "low_information", "no_data"]
    assert results["n_called"].tolist() == [6, 6, 0]
    np.testing.assert_allclose(
        results.loc[0, ["genotype_0_frequency", "genotype_1_frequency", "genotype_2_frequency"]].to_numpy(dtype=float),
        [1.0, 0.0, 0.0],
    )
    np.testing.assert_allclose(
        results.loc[1, ["genotype_0_frequency", "genotype_1_frequency", "genotype_2_frequency"]].to_numpy(dtype=float),
        [2 / 3, 1 / 3, 0.0],
    )
    assert results.loc[0, "p_male"] > 0.99
    assert results.loc[1, "p_female"] > 0.99
    assert np.isnan(results.loc[2, "p_male"])
    assert np.isnan(results.loc[2, "p_female"])


def test_sex_check_reports_mismatch_and_not_compared_statuses() -> None:
    results = su.sex_check(
        _mixed_chromosome_snpobject(),
        reported_sex={"male_sample": "female"},
    )

    assert results["status"].tolist() == ["mismatch", "not_compared", "unknown"]


def test_sex_check_polarizes_each_site_only_in_multi_sample_inputs() -> None:
    genotypes = np.array(
        [
            [2, 2, 2, 0],
            [1, 1, 1, 0],
            [1, 2, 2, 2],
        ],
        dtype=np.int8,
    ).T
    snpobj = SNPObject(
        genotypes=genotypes,
        samples=["s0", "s1", "s2"],
        variants_chrom=["X"] * 4,
    )

    results = su.sex_check(snpobj, low_information_threshold=0)
    observed = results[
        ["genotype_0_frequency", "genotype_1_frequency", "genotype_2_frequency"]
    ].to_numpy()
    np.testing.assert_allclose(
        observed,
        [
            [1.0, 0.0, 0.0],
            [0.25, 0.75, 0.0],
            [0.5, 0.25, 0.25],
        ],
    )
    assert results["qc_status"].tolist() == ["pass", "pass", "pass"]
    single = su.sex_check(SNPObject(genotypes=genotypes[:, :1]), assume_x=True)
    assert single.loc[0, "genotype_2_frequency"] == 0.75


def test_sex_check_supports_haploid_3d_calls_and_ignores_invalid_alleles() -> None:
    genotypes = np.array(
        [
            [[0, -1], [0, 0], [2, 0]],
            [[1, -1], [0, 1], [-1, -1]],
            [[1, -1], [1, 1], [-1, -1]],
            [[0, -1], [0, 1], [-1, -1]],
        ],
        dtype=np.int8,
    )
    snpobj = SNPObject(
        genotypes=genotypes,
        samples=["haploid", "diploid", "invalid"],
        variants_chrom=["X"] * 4,
    )

    results = su.sex_check(
        snpobj,
        reported_sex={"haploid": "M", "diploid": 2},
        low_information_threshold=4,
    )

    assert results["n_called"].tolist() == [4, 4, 0]
    np.testing.assert_allclose(
        results.loc[0, ["genotype_0_frequency", "genotype_1_frequency", "genotype_2_frequency"]].to_numpy(dtype=float),
        [1.0, 0.0, 0.0],
    )
    np.testing.assert_allclose(
        results.loc[1, ["genotype_0_frequency", "genotype_1_frequency", "genotype_2_frequency"]].to_numpy(dtype=float),
        [0.5, 0.5, 0.0],
    )
    assert results["inferred_sex"].tolist()[:2] == ["male", "female"]
    assert results["status"].tolist() == ["match", "match", "unknown"]


def test_sex_check_model_matches_zigo_regression_points() -> None:
    features = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.5, 0.0, 0.5],
            [0.9, 0.1, 0.0],
            [0.34, 0.33, 0.33],
            [0.0, 0.0, 1.0],
            [0.0, 0.1, 0.9],
            [0.19, 0.09, 0.72],
            [0.489999, 0.000001, 0.51],
        ]
    )
    p_male, p_female = _predict_zigo(features)

    np.testing.assert_allclose(
        p_male,
        [1.0, 1.0, 0.00014853446405104179, 0.00040365551192702496, 1.0,
         0.546231320928746, 0.3069228303192567, 0.999999],
        rtol=1e-8,
        atol=1e-10,
    )
    np.testing.assert_allclose(p_female, 1.0 - p_male)


def test_sex_check_counts_actual_alleles_for_mixed_ploidy_dosages() -> None:
    snpobj = SNPObject(
        genotypes=np.array([[0, 2], [1, 0], [2, 1], [np.nan, 0.5]]),
        calldata_ploidy=np.array([[1, 2], [1, 2], [1, 2], [2, 2]]),
    )
    report = su.sex_check(snpobj, assume_x=True)
    # At the first site, the diploid ALT outweighs the haploid REF.
    np.testing.assert_equal(report["n_called"].to_numpy(), [2, 3])
    np.testing.assert_allclose(report["genotype_2_frequency"], [1, 0])
    np.testing.assert_allclose(report["genotype_1_frequency"], [0, 1 / 3])


def test_assume_x_still_selects_nonpar_snps() -> None:
    snpobj = SNPObject(
        genotypes=np.array([[1], [0], [2], [1], [1], [1], [1]]),
        variants_pos=[2_781_479, 2_781_480, 154_931_043, 154_931_044, 3_000_000, 3_000_000, 3_000_000],
        variants_ref=["A", "c", "G", "A", "AT", "A", "N"],
        variants_alt=["T", "g", "C", "T", "T", "G,T", "A"],
    )
    report = su.sex_check(snpobj, assume_x=True)
    assert report.loc[0, "n_called"] == 2
    assert report.loc[0, "genotype_2_frequency"] == 0.5
    snpobj.variants_pos = np.ones(7, dtype=int)
    with pytest.raises(ValueError, match="non-PAR"):
        su.sex_check(snpobj, assume_x=True)


def test_sex_check_requires_x_metadata_unless_explicitly_overridden() -> None:
    snpobj = SNPObject(genotypes=np.array([[0], [2]], dtype=np.int8), samples=["s1"])

    with pytest.raises(ValueError, match="chromosome metadata"):
        su.sex_check(snpobj)

    results = su.sex_check(snpobj, assume_x=True, low_information_threshold=0)
    assert results.loc[0, "inferred_sex"] == "male"
    assert results.loc[0, "n_called"] == 2


def test_sex_check_rejects_missing_hard_calls_and_invalid_threshold() -> None:
    probabilities = SNPObject(
        genotypes=None,
        calldata_gp=np.ones((2, 1, 3), dtype=np.float32) / 3,
        samples=["s1"],
        variants_chrom=["X", "X"],
    )
    with pytest.raises(ValueError, match="hard-call genotypes"):
        su.sex_check(probabilities)

    snpobj = _mixed_chromosome_snpobject()
    with pytest.raises(ValueError, match="non-negative integer"):
        su.sex_check(snpobj, low_information_threshold=-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        su.sex_check(snpobj, low_information_threshold=1.5)


def test_zigo_model_is_available_as_package_data() -> None:
    model = resources.files("snputils.snp").joinpath("models", "zigo_ratio.json")
    assert model.is_file()
    assert json.loads(model.read_text(encoding="utf-8"))["type"] == "ratio"


def test_sex_check_excludes_masked_genotypes():
    obj = _mixed_chromosome_snpobject()
    expected = su.sex_check(obj)
    mask = obj.genotypes < 0
    obj.genotypes = np.ma.array(np.where(mask, 1, obj.genotypes), mask=mask)
    pd.testing.assert_frame_equal(su.sex_check(obj), expected)


@pytest.mark.parametrize("paired", [False, True])
def test_sex_check_excludes_probability_masks_before_counting_x_calls(paired):
    obj = _mixed_chromosome_snpobject()
    expected = su.sex_check(obj)
    missing = obj.genotypes < 0
    calls = np.where(missing, 1, obj.genotypes)
    obj.genotypes = np.stack([calls > 0, calls == 2], axis=2) if paired else calls
    gp = np.ma.array(np.eye(3)[calls], mask=False)
    gp.mask[..., 1] = missing
    gp[1, 0] = np.nan
    obj.calldata_gp = gp
    pd.testing.assert_frame_equal(su.sex_check(obj), expected)
