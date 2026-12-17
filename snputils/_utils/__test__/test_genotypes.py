import numpy as np
import pytest

from snputils._utils.genotypes import sum_diploid_alleles, sum_diploid_genotypes, validate_biallelic_hard_calls


def test_biallelic_validation_checks_only_observed_alleles():
    gt = np.ma.array([0, 1, 2], mask=[False, False, True], dtype=np.uint64)
    validate_biallelic_hard_calls(gt)
    gt.mask[2] = False
    with pytest.raises(ValueError, match="biallelic"):
        validate_biallelic_hard_calls(gt)


def test_sum_diploid_alleles_missing_as_haploid_none_preserves_missing_behavior():
    first = np.array([0, 0, 1, 1, 1, -1], dtype=np.int8)
    second = np.array([0, -1, 0, -1, 1, -1], dtype=np.int8)

    observed = sum_diploid_alleles(first, second, missing_as_haploid=None)

    np.testing.assert_array_equal(observed, np.array([0, -1, 1, -1, 2, -1], dtype=np.int8))


def test_sum_diploid_alleles_missing_as_haploid_true_treats_one_missing_as_haploid():
    first = np.array([0, -1, 1, -1, -1], dtype=np.int8)
    second = np.array([-1, 0, -1, 1, -1], dtype=np.int8)

    observed = sum_diploid_alleles(first, second, missing_as_haploid=True)

    np.testing.assert_array_equal(observed, np.array([0, 0, 2, 2, -1], dtype=np.int8))


def test_sum_diploid_genotypes_missing_as_haploid_row_mask():
    genotypes = np.array(
        [
            [[0, -1], [1, -1], [-1, -1]],
            [[0, -1], [1, -1], [-1, -1]],
        ],
        dtype=np.int8,
    )

    observed = sum_diploid_genotypes(genotypes, missing_as_haploid=np.array([True, False]))

    np.testing.assert_array_equal(
        observed,
        np.array(
            [
                [0, 2, -1],
                [-1, -1, -1],
            ],
            dtype=np.int8,
        ),
    )


def test_masked_alleles_are_missing_in_diploid_sums():
    gt = np.ma.array([[[1, 0], [0, 1], [1, 1]]], dtype=np.uint8, mask=False)
    gt.mask[0, 1, 0] = True
    gt.mask[0, 2] = True
    np.testing.assert_array_equal(sum_diploid_genotypes(gt), [[1, -1, -1]])
    np.testing.assert_array_equal(sum_diploid_genotypes(gt, missing_as_haploid=True), [[1, 2, -1]])
