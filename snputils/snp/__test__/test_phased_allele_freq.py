import numpy as np
import pytest

from snputils.snp.genobj.snpobj import SNPObject


def test_phased_frequencies_handle_strided_calls_and_interleaved_populations():
    calls = np.array(
        [
            [[1, -9], [0, 1], [1, 0], [-9, -9]],
            [[0, 0], [-9, -9], [0, -1], [1, 1]],
        ],
        dtype=np.int16,
    )[:, :, ::-1]
    calls.setflags(write=False)
    frequencies, counts = SNPObject(genotypes=calls).allele_freq(
        sample_labels=["B", "A", "B", "C"], return_counts=True, as_dataframe=True
    )

    assert frequencies.columns.tolist() == counts.columns.tolist() == ["A", "B", "C"]
    np.testing.assert_array_equal(frequencies, [[0.5, 2 / 3, np.nan], [np.nan, 0, 1]])
    np.testing.assert_array_equal(counts, [[2, 3, 0], [0, 3, 2]])


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_phased_cohort_counts_exceed_16_bits(dtype):
    calls = np.ones((1, 32_769, 2), dtype=dtype)
    calls[0, 0, 0] = 0
    frequencies, counts = SNPObject(genotypes=calls).allele_freq(return_counts=True)

    assert counts.dtype == np.int64
    assert frequencies.dtype == np.float64
    np.testing.assert_array_equal(counts, [65_538])
    np.testing.assert_array_equal(frequencies, [65_537 / 65_538])


def test_phased_pseudohaploid_window_preserves_partial_calls():
    calls = np.array(
        [
            [[1, 1], [1, 0]],
            [[1, -9], [0, 0]],
            [[-9, -9], [1, 1]],
        ],
        dtype=np.int8,
    )
    frequencies, counts = SNPObject(genotypes=calls).allele_freq(
        pseudohaploid=1, return_counts=True
    )

    # The first sample contributes one allele whenever called.
    np.testing.assert_array_equal(counts, [3, 3, 2])
    np.testing.assert_array_equal(frequencies, [2 / 3, 1 / 3, 1])


def test_phased_invalid_allele_is_checked_before_narrowing():
    calls = np.array([[[0, 1], [257, 0]]], dtype=np.uint16)

    with pytest.raises(ValueError, match="biallelic"):
        SNPObject(genotypes=calls).allele_freq()
