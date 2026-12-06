from types import SimpleNamespace

import numpy as np
import pytest

from snputils.ibd.genobj.ibdobj import IBDObject


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [3, 1, 2, 0]])
def test_interleaved_chromosomes_and_overlapping_windows(order):
    # Nonmonotonic ends and shuffled starts are valid input to the original method.
    windows = np.array([[1, 25], [6, 20], [7, 13], [20, 30]])
    lai = SimpleNamespace(
        chromosomes=np.array(["22", "X", "22", "22"])[order],
        physical_pos=windows[order],
        centimorgan_pos=(windows * 0.01)[order],
        haplotypes=["A.0", "A.1", "B.0", "B.1"],
        lai=np.array([["1", "0", "1", "0"], ["1"] * 4, ["0"] * 4, ["1"] * 4])[order],
    )
    ibd = IBDObject(sample_id_1=["A", "A"], haplotype_id_1=[1, -1],
                    sample_id_2=["B", "B"], haplotype_id_2=[-1, 2],
                    chrom=["22", "X"], start=[9, 10], end=[22, 15])
    restricted = ibd.restrict_to_ancestry(laiobj=lai, ancestry=1)
    segments = [(9, 22), (20, 22)] if order[0] == 0 else [(20, 22), (9, 22)]
    assert list(zip(restricted.start, restricted.end)) == [*segments, (10, 15)]
    # All windows intersecting a clipped output contribute to cM, including non-target rows.
    first_cm = 14 * .24/25 + 5 * .06/7 + 3 * .1/11
    last_cm = 3 * .24/25 + 3 * .1/11
    lengths = [first_cm, last_cm] if order[0] == 0 else [last_cm, first_cm]
    np.testing.assert_allclose(restricted.length_cm, [*lengths, 6 * .14/15], rtol=1e-14)
    np.testing.assert_array_equal(restricted.chrom, ["22", "22", "X"])


@pytest.mark.parametrize(("dtype", "target", "retained"), [
    ("uint8", "1", True), ("uint8", "01", False), ("int16", "+1", False),
    ("uint8", -255, False), ("uint8", "257", False), ("int8", "1.0", False),
    ("U2", "01", True), (object, "01", True),
])
def test_ancestry_code_string_semantics(dtype, target, retained):
    calls = np.full((1, 4), "01" if dtype in ("U2", object) else 1, dtype=dtype)
    lai = SimpleNamespace(lai=calls, chromosomes=np.array([1]), haplotypes=["A.0", "A.1", "B.0", "B.1"],
                          physical_pos=np.array([[1, 20]]))
    ibd = IBDObject(sample_id_1=["A"], sample_id_2=["B"], haplotype_id_1=[1],
                    haplotype_id_2=[2], chrom=[1], start=[3], end=[8])
    assert ibd.restrict_to_ancestry(laiobj=lai, ancestry=target).n_segments == int(retained)


@pytest.mark.parametrize("order", [[0, 1], [1, 0]], ids=["sorted", "unsorted"])
def test_strict_rejects_segment_spanning_masked_window(order):
    calls = np.ma.array(np.ones((2, 4), dtype=np.int8), mask=False)
    calls.mask[1] = True
    lai = SimpleNamespace(
        lai=calls[order],
        chromosomes=np.array([1, 1]),
        haplotypes=["A.0", "A.1", "B.0", "B.1"],
        physical_pos=np.array([[1, 10], [11, 20]])[order],
    )
    ibd = IBDObject(sample_id_1=["A", "A"], sample_id_2=["B", "B"],
                    haplotype_id_1=[1, 1], haplotype_id_2=[2, 2],
                    chrom=[1, 1], start=[2, 2], end=[19, 10])

    restricted = ibd.restrict_to_ancestry(laiobj=lai, ancestry=1, method="strict")
    assert list(zip(restricted.start, restricted.end)) == [(2, 10)]


@pytest.mark.parametrize("method", ["strict", "clip"])
@pytest.mark.parametrize("second_masked", [False, True], ids=["known-match", "both-masked"])
def test_unknown_haplotype_with_masked_ancestry(method, second_masked):
    calls = np.ma.array([[1, 1, 0, 1]], mask=[[True, second_masked, False, False]])
    lai = SimpleNamespace(
        lai=calls, chromosomes=np.array([1]), physical_pos=np.array([[1, 20]]),
        haplotypes=["A.0", "A.1", "B.0", "B.1"],
    )
    ibd = IBDObject(sample_id_1=["A"], haplotype_id_1=[-1], sample_id_2=["B"],
                    haplotype_id_2=[2], chrom=[1], start=[2], end=[19])
    restricted = ibd.restrict_to_ancestry(
        laiobj=lai, ancestry=1, method=method, require_both_haplotypes=False,
    )
    assert list(zip(restricted.start, restricted.end)) == ([] if second_masked else [(2, 19)])
