import numpy as np
import pytest

from snputils.snp.genobj.snpobj import SNPObject


@pytest.mark.parametrize(
    "n_variants,n_samples,grouped,flat_lai",
    [(1, 1, False, False), (19, 7, True, True), (129, 17, True, False)],
)
def test_ancestry_counts_match_haplotype_reference(n_variants, n_samples, grouped, flat_lai):
    rng = np.random.default_rng(112)
    shape = (n_variants, n_samples, 2)
    gt = rng.choice(np.array([-9, -1, 0, 1], dtype=np.int16), size=shape)[:, ::-1, :]
    lai = rng.integers(0, 3, size=shape, dtype=np.uint8)[:, ::-1, :]
    lai[0] = 0
    gt.setflags(write=False)
    if flat_lai:
        lai = lai.reshape(n_variants, 2 * n_samples)
    lai.setflags(write=False)
    labels = np.arange(n_samples) % 3 if grouped else np.zeros(n_samples, dtype=int)
    local_calls = lai.reshape(shape)
    expected_counts = np.zeros((n_variants, labels.max() + 1), dtype=np.int64)
    expected_alt = np.zeros_like(expected_counts)
    for (variant, sample, haplotype), allele in np.ndenumerate(gt):
        if allele >= 0 and local_calls[variant, sample, haplotype] == 1:
            expected_counts[variant, labels[sample]] += 1
            expected_alt[variant, labels[sample]] += int(allele)
    expected_freq = np.full(expected_counts.shape, np.nan)
    np.divide(expected_alt, expected_counts, out=expected_freq, where=expected_counts > 0)

    freq, counts = SNPObject(genotypes=gt, calldata_lai=lai).allele_freq(
        sample_labels=labels if grouped else None, ancestry="1", return_counts=True
    )
    assert counts.dtype == np.int64
    assert freq.dtype == np.float64
    np.testing.assert_array_equal(counts, expected_counts if grouped else expected_counts[:, 0])
    np.testing.assert_array_equal(freq, expected_freq if grouped else expected_freq[:, 0])


@pytest.mark.parametrize(
    "lai,selector,expected_count,expected_frequency",
    [
        (np.array([1, 0], dtype=np.uint8), "01", 0, np.nan),
        (np.array([1, 0], dtype=np.int8), "+1", 0, np.nan),
        (np.array([255, 0], dtype=np.uint8), -1, 0, np.nan),
        (np.array([-1, 0], dtype=np.int8), 255, 0, np.nan),
        (np.array([2**64 - 1, 2**64 - 2], dtype=np.uint64), str(2**64 - 1), 1, 1.0),
        (np.array([-2**63, -2**63 + 1], dtype=np.int64), -2**63, 1, 1.0),
        (np.array(["01", "1"]), 1, 1, 0.0),
        (np.array(["AFR", "EUR"]), "AFR", 1, 1.0),
        (np.array([1, "1"], dtype=object), "1", 2, 0.5),
        (np.array([1.0, 0.0]), 1, 0, np.nan),
    ],
)
def test_ancestry_labels_match_their_text_representation(lai, selector, expected_count, expected_frequency):
    gt = np.array([[[1, 0]]], dtype=np.uint8)
    obj = SNPObject(genotypes=gt, calldata_lai=lai.reshape(1, 1, 2))
    freq, counts = obj.allele_freq(ancestry=selector, return_counts=True)
    np.testing.assert_array_equal(counts, [expected_count])
    np.testing.assert_array_equal(freq, [expected_frequency])


def test_ancestry_pseudohaploid_detection_uses_selected_haplotypes():
    gt = np.array([[[1, 1], [0, 1]], [[1, 1], [0, 0]], [[0, np.nan], [1, 0]]])
    lai = np.array([[[1, 0], [1, 0]], [[1, 1], [1, 1]], [[1, 1], [1, 0]]])
    # In the first variant only sample 0 has a selected alternate allele.
    # Sample 1 is classified as pseudohaploid, so its second variant contributes one reference.
    from snputils.stats import allele_freq_stream

    obj = SNPObject(genotypes=gt, calldata_lai=lai)
    for freq, counts in (obj.allele_freq(ancestry=1, pseudohaploid=1, return_counts=True),
                         allele_freq_stream(obj, ancestry=1, pseudohaploid=1, return_counts=True, chunk_size=1)):
        np.testing.assert_array_equal(counts, [2, 3, 2])
        np.testing.assert_array_equal(freq, [0.5, 2 / 3, 0.5])


def test_ancestry_frequency_with_more_than_65535_matching_haplotypes():
    gt = np.ones((1, 32_770, 2), dtype=np.int8)
    lai = np.ones_like(gt)
    lai[0, 0, 0] = 0
    gt[0, 1] = [0, -1]
    freq, counts = SNPObject(genotypes=gt, calldata_lai=lai).allele_freq(ancestry=1, return_counts=True)
    np.testing.assert_array_equal(counts, [65_538])
    np.testing.assert_array_equal(freq, [65_537 / 65_538])


def test_invalid_allele_is_rejected_even_when_its_ancestry_is_excluded():
    gt = np.array([[[0, 257]]], dtype=np.uint16)
    lai = np.array([[[1, 0]]], dtype=np.int8)
    with pytest.raises(ValueError, match="biallelic"):
        SNPObject(genotypes=gt, calldata_lai=lai).allele_freq(ancestry=1)


@pytest.mark.parametrize("selector", ["01", "+1", "AFR", 256, -129])
def test_integer_ancestry_mask_skips_string_cast_for_unmatchable_selector(selector):
    from snputils._utils.allele_freq import _ancestry_mask

    class NoStringCastArray(np.ndarray):
        def astype(self, dtype, *args, **kwargs):
            if np.dtype(dtype).kind in "US":
                raise AssertionError("Unmatchable integer selector should not cast LAI to strings.")
            return super().astype(dtype, *args, **kwargs)

    lai = np.array([[[0, 1], [2, 3]]], dtype=np.int8).view(NoStringCastArray)
    mask = _ancestry_mask(lai, selector)
    assert mask.dtype == np.bool_
    assert mask.shape == lai.shape
    assert not mask.any()
