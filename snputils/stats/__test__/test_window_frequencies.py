import numpy as np
import pytest

from snputils import LocalAncestryObject, SNPObject, ancestry_allele_freq_stream


def windows():
    return LocalAncestryObject(
        samples=["a", "b", "c"],
        haplotypes=["a.0", "a.1", "b.0", "b.1", "c.0", "c.1"],
        lai=np.array([[2, 1, 1, 2, 0, 2], [0, 2, 0, 1, 1, 0], [1, 1, 2, 2, 0, 0]]),
        chromosomes=np.array(["1", "1", "2"]),
        physical_pos=np.array([[2, 5], [7, 12], [1, 9]]),
    )


def variants():
    rng = np.random.default_rng(905)
    gt = rng.choice([-1.0, np.nan, 0, 1], (9, 2, 2))
    return SNPObject(
        genotypes=gt, samples=np.array(["c", "a"]),
        variants_chrom=np.array(["1", "1", "1", "1", "1", "1", "2", "3", "1"]),
        variants_pos=np.array([1, 2, 5, 6, 7, 7, 9, 1, 12]),
    )


@pytest.mark.parametrize("chunk_size", [1, 3, 1024])
def test_window_frequencies_boundaries_and_reordered_samples(chunk_size):
    snp, lai = variants(), windows()
    expected_counts = np.zeros((9, 4), dtype=np.int64)
    expected_alt = np.zeros_like(expected_counts)
    codes = [2, 0, 1, 3]
    for i, w in enumerate([None, 0, 0, None, 1, 1, 2, None, 1]):
        if w is None:
            continue
        for sample, source in enumerate([2, 0]):
            for phase in (0, 1):
                allele = snp.genotypes[i, sample, phase]
                if allele >= 0:
                    col = codes.index(lai.lai[w, 2 * source + phase])
                    expected_counts[i, col] += 1
                    expected_alt[i, col] += int(allele)
    expected = np.full(expected_alt.shape, np.nan)
    np.divide(expected_alt, expected_counts, out=expected, where=expected_counts > 0)
    actual, counts = ancestry_allele_freq_stream(
        snp, lai, ancestries=codes, chunk_size=chunk_size, return_counts=True
    )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(counts, expected_counts)
    assert actual.dtype == np.float64 and counts.dtype == np.int64
    assert snp.calldata_lai is None


@pytest.mark.parametrize("dtype", [np.int8, str])
def test_missing_ancestry_is_never_counted_as_a_requested_ancestry(dtype):
    lai = LocalAncestryObject(
        samples=["a"],
        haplotypes=["a.0", "a.1"],
        lai=np.array([[-1, -1], [-1, 1]], dtype=dtype),
        chromosomes=np.array(["1", "1"]),
        physical_pos=np.array([[10, 19], [20, 29]]),
    )
    snp = SNPObject(
        genotypes=np.array([[[1, 0]], [[0, 1]]], dtype=np.int8),
        samples=["a"],
        variants_chrom=np.array(["1", "1"]),
        variants_pos=np.array([10, 20]),
    )

    freq, counts = ancestry_allele_freq_stream(snp, lai, ancestries=[-1, 1], return_counts=True)

    np.testing.assert_array_equal(counts, [[0, 0], [0, 1]])
    np.testing.assert_array_equal(freq, [[np.nan, np.nan], [np.nan, 1.0]])


def test_consumes_reader_once_and_checks_samples_across_chunks():
    from snputils.stats.streaming import _iter_snpobject_chunks

    snp, lai = variants(), windows()
    expected = ancestry_allele_freq_stream(snp, lai, ancestries=[0])
    class Reader:
        calls = 0

        def iter_read(self, *, chunk_size, genotype_mode):
            assert self.calls == 0 and genotype_mode == "phased"
            self.calls += 1
            yield from _iter_snpobject_chunks(snp, chunk_size)

    reader = Reader()
    actual = ancestry_allele_freq_stream(reader, lai, ancestries=[0], genotype_mode="phased")
    np.testing.assert_array_equal(actual, expected)
    assert reader.calls == 1

    chunks = list(_iter_snpobject_chunks(snp, chunk_size=5))
    chunks[-1].samples = chunks[-1].samples[::-1]
    with pytest.raises(ValueError, match="across chunks"):
        ancestry_allele_freq_stream(iter(chunks), lai, ancestries=[0])


def test_pgen_requires_phase_for_selected_heterozygotes_by_default(tmp_path):
    import pgenlib
    from snputils import PGENReader, allele_freq_stream

    prefix = tmp_path / "mixed_phase"
    with pgenlib.PgenWriter(bytes(prefix.with_suffix(".pgen")), sample_ct=2, variant_ct=1,
                            hardcall_phase_present=True) as writer:
        writer.append_partially_phased(
            np.array([1, 0, 0, 1], dtype=np.int32), np.array([True, False]),
        )
    prefix.with_suffix(".psam").write_text("#IID\na\nb\n")
    prefix.with_suffix(".pvar").write_text("#CHROM\tPOS\tID\tREF\tALT\n1\t3\tv1\tA\tG\n")
    reader = PGENReader(prefix)

    with pytest.raises(ValueError, match="unphased heterozygous"):
        ancestry_allele_freq_stream(reader, windows(), ancestries=[2, 1])
    with pytest.raises(ValueError, match="unphased heterozygous"):
        allele_freq_stream(reader, laiobj=windows(), ancestry=2)

    single_freq, single_counts = allele_freq_stream(
        reader, laiobj=windows(), ancestry=2, sample_ids=["a"], return_counts=True,
    )
    np.testing.assert_array_equal(single_freq, [1.0])
    np.testing.assert_array_equal(single_counts, [1])

    freq, counts = ancestry_allele_freq_stream(
        reader, windows(), ancestries=[2, 1], sample_ids=["a"], return_counts=True,
    )
    np.testing.assert_array_equal(freq, [[1.0, 0.0]])
    np.testing.assert_array_equal(counts, [[1, 1]])


def test_invalid_alleles_checked_outside_windows_and_sample_mismatch():
    snp, lai = variants(), windows()
    snp.genotypes[0, 0, 0] = 2
    with pytest.raises(ValueError, match="biallelic"):
        ancestry_allele_freq_stream(snp, lai, ancestries=[0])
    snp.genotypes[0, 0, 0] = 0
    snp.samples = ["missing", "a"]
    with pytest.raises(ValueError, match="Missing ancestry for sample"):
        ancestry_allele_freq_stream(snp, lai, ancestries=[0])


@pytest.mark.parametrize("source", ["object", "iterator"])
@pytest.mark.parametrize("samples", [np.ma.array(["c", "a"], mask=[True, False]), [None, "a"]])
def test_missing_genotype_sample_identifiers_are_rejected(source, samples):
    snp = variants()
    snp.samples = samples
    data = snp if source == "object" else iter([snp])
    with pytest.raises(ValueError, match="nonmissing sample identifiers"):
        ancestry_allele_freq_stream(data, windows(), ancestries=[0])


@pytest.mark.parametrize("axis", ["sample", "haplotype"])
def test_missing_ancestry_identifiers_are_rejected(axis):
    lai = windows()
    if axis == "sample":
        lai.samples = np.ma.array(lai.samples, mask=[False, False, True])
        lai.haplotypes = None
    else:
        lai.haplotypes = np.ma.array(lai.haplotypes, mask=[False] * 5 + [True])
    with pytest.raises(ValueError, match=f"nonmissing LAI {axis} identifiers"):
        ancestry_allele_freq_stream(variants(), lai, ancestries=[0])


@pytest.mark.parametrize("source", ["object", "iterator"])
def test_masked_chromosome_and_position_are_uncovered(source):
    snp = SNPObject(
        genotypes=np.ones((3, 1, 2), dtype=np.int8), samples=["a"],
        variants_chrom=np.ma.array(["1", "1", "1"], mask=[False, True, False]),
        variants_pos=np.ma.array([5, 5, 5], mask=[True, False, False]),
    )
    data = snp if source == "object" else iter([snp])
    with pytest.warns(UserWarning, match="Skipping SNPs"):
        freq, counts = ancestry_allele_freq_stream(data, windows(), ancestries=[2], return_counts=True)
    np.testing.assert_array_equal(counts[:, 0], [0, 0, 1])
    np.testing.assert_array_equal(freq[:, 0], [np.nan, np.nan, 1.])


def test_interleaved_and_reversed_haplotype_columns():
    lai = LocalAncestryObject(
        haplotypes=["b.1", "a.x.1", "b.0", "a.x.0"], lai=np.array([[3, 1, 2, 0]]),
        chromosomes=np.array(["1"]), physical_pos=np.array([[1, 5]]),
    )
    snp = SNPObject(
        genotypes=np.array([[[1, 0], [0, -1]]]), samples=["a.x", "b"],
        variants_chrom=np.array(["1"]), variants_pos=np.array([2]),
    )
    freq, counts = ancestry_allele_freq_stream(snp, lai, ancestries=[0, 1, 2, 3], return_counts=True)
    np.testing.assert_array_equal(freq, [[1, 0, 0, np.nan]])
    np.testing.assert_array_equal(counts, [[1, 1, 1, 0]])
    lai.haplotypes = ["b.1", "a.x.1", "a.x.1", "a.x.0"]
    with pytest.raises(ValueError, match="must be unique"):
        ancestry_allele_freq_stream(snp, lai, ancestries=[0])


@pytest.mark.parametrize("kwargs", [{"samples": ["a"]}, {"region": "8:8-12"}, {"sample_labels": ["g"]}])
def test_reader_options_rejected_for_nondisk_inputs(kwargs):
    for data in [variants(), iter([variants()])]:
        with pytest.raises(TypeError):
            ancestry_allele_freq_stream(data, windows(), ancestries=[0], **kwargs)


@pytest.mark.parametrize("source", ["object", "iterator"])
@pytest.mark.parametrize("masked_field", ["genotypes", "ancestry"])
def test_masked_haplotypes_excluded_from_counts_and_frequency(source, masked_field):
    # First variant has only a called REF. The second has no usable calls.
    mask = np.array([[True, False], [True, True]])
    gt = np.array([[[1, 0]], [[1, 1]]], dtype=np.uint8)
    labels = np.full((2, 2), "A")
    if masked_field == "genotypes":
        gt = np.ma.array(gt, mask=mask[:, None, :])
    else:
        labels = np.ma.array(labels, mask=mask)

    snp = SNPObject(genotypes=gt, samples=["a"], variants_chrom=np.array(["1", "1"]),
                    variants_pos=np.array([1, 2]))
    lai = LocalAncestryObject(haplotypes=["a.0", "a.1"], lai=labels,
                              chromosomes=np.array(["1", "1"]), physical_pos=np.array([[1, 1], [2, 2]]))
    data = snp if source == "object" else iter([snp])
    freq, counts = ancestry_allele_freq_stream(data, lai, ancestries=["A"], chunk_size=1, return_counts=True)
    np.testing.assert_array_equal(counts[:, 0], [1, 0])
    np.testing.assert_array_equal(freq[:, 0], [0., np.nan])


@pytest.mark.parametrize(("genotype_chrom", "msp_chrom"), [("chr1", "1"), ("1", "chr1"), ("CHR01", "1")])
def test_msp_chromosome_aliases_match_across_streaming_apis(tmp_path, genotype_chrom, msp_chrom):
    from snputils import allele_freq_stream

    path = tmp_path / "ancestry.msp"
    path.write_text(
        "#Subpopulation order/codes: A=0\n"
        "#chm\tspos\tepos\tsgpos\tegpos\tn snps\ts.0\ts.1\n"
        f"{msp_chrom}\t1\t10\t0\t1\t1\t0\t0\n"
    )
    snp = SNPObject(genotypes=np.array([[[0, 1]], [[1, 1]]]), samples=["s"],
                    variants_chrom=np.array([genotype_chrom, "chr2"]), variants_pos=np.array([5, 5]))
    ref_freq, ref_counts = allele_freq_stream(snp, laiobj=path, ancestry=0, return_counts=True)
    freq, counts = ancestry_allele_freq_stream(snp, path, ancestries=[0], chunk_size=1, return_counts=True)
    np.testing.assert_array_equal(counts[:, 0], [2, 0])
    np.testing.assert_array_equal(freq[:, 0], [0.5, np.nan])
    np.testing.assert_array_equal(counts[:, 0], ref_counts)
    np.testing.assert_array_equal(freq[:, 0], ref_freq)


def test_windows_with_mixed_aliases_share_one_coordinate_index():
    lai = LocalAncestryObject(
        haplotypes=["s.0", "s.1"], lai=np.array([[1, 1], [0, 0]]),
        chromosomes=np.array(["chr1", "1"]), physical_pos=np.array([[11, 20], [1, 10]]),
    )
    snp = SNPObject(genotypes=np.array([[[0, 1]], [[1, 1]]]), samples=["s"],
                    variants_chrom=np.array(["1", "chr1"]), variants_pos=np.array([5, 15]))
    freq, counts = ancestry_allele_freq_stream(snp, lai, ancestries=[0, 1], return_counts=True)
    np.testing.assert_array_equal(counts, [[2, 0], [0, 2]])
    np.testing.assert_array_equal(freq, [[0.5, np.nan], [np.nan, 1.]])


@pytest.mark.parametrize("chunk_size", [1, 32])
def test_nested_windows_restore_outer_ancestry(chunk_size):
    # Two windows share a start. The last one wins until its inclusive end.
    intervals = np.array([[1, 100], [10, 40], [10, 20], [110, 120]])
    codes = np.arange(len(intervals))
    lai = LocalAncestryObject(
        haplotypes=["s.0", "s.1"], lai=np.repeat(codes[:, None], 2, axis=1),
        chromosomes=np.repeat("1", len(intervals)), physical_pos=intervals,
    )
    positions = np.array([41, 0, 10, 20, 21, 30, 40, 100, 101, 110, 121, 1])
    assigned = np.array([0, -1, 2, 2, 1, 1, 1, 0, -1, 3, -1, 0])
    chromosomes = np.repeat("1", len(positions))
    converted = lai.convert_to_snp_level(variants_chrom=chromosomes, variants_pos=positions)
    np.testing.assert_array_equal(converted.calldata_lai[:, 0, :], np.repeat(assigned[:, None], 2, axis=1))

    snp = SNPObject(samples=["s"], genotypes=np.tile([[[0, 1]]], (len(positions), 1, 1)),
                    variants_chrom=chromosomes, variants_pos=positions)
    freq, counts = ancestry_allele_freq_stream(snp, lai, ancestries=codes, chunk_size=chunk_size, return_counts=True)
    covered = assigned[:, None] == codes
    np.testing.assert_array_equal(counts, np.where(covered, 2, 0))
    np.testing.assert_array_equal(freq, np.where(covered, 0.5, np.nan))


def test_unsorted_single_chromosome_windows_follow_latest_start_and_tie_order():
    # Out-of-order starts on one chromosome spelling, plus an equal-start tie.
    intervals = np.array([[20, 100], [1, 120], [20, 50]])
    codes = np.array([0, 1, 2])
    lai = LocalAncestryObject(
        haplotypes=["s.0", "s.1"], lai=np.repeat(codes[:, None], 2, axis=1),
        chromosomes=np.repeat("1", len(intervals)), physical_pos=intervals,
    )
    positions = np.array([5, 25, 60, 110, 125])
    expected = np.array([1, 2, 0, 1, -1])
    chromosomes = np.repeat("1", len(positions))
    converted = lai.convert_to_snp_level(variants_chrom=chromosomes, variants_pos=positions)
    np.testing.assert_array_equal(converted.calldata_lai[:, 0, :], np.repeat(expected[:, None], 2, axis=1))

    snp = SNPObject(samples=["s"], genotypes=np.tile([[[0, 1]]], (len(positions), 1, 1)),
                    variants_chrom=chromosomes, variants_pos=positions)
    freq, counts = ancestry_allele_freq_stream(snp, lai, ancestries=codes, chunk_size=2, return_counts=True)
    covered = expected[:, None] == codes
    np.testing.assert_array_equal(counts, np.where(covered, 2, 0))
    np.testing.assert_array_equal(freq, np.where(covered, 0.5, np.nan))


@pytest.mark.parametrize(
    "physical_pos",
    [
        np.array([[1.0, 100.0], [10.0, np.nan]]),
        np.ma.array([[1, 100], [10, 50]], mask=[[False, False], [False, True]]),
    ],
    ids=["nan_end", "masked_end"],
)
def test_missing_window_ends_are_excluded_without_hiding_enclosing_window(physical_pos):
    lai = LocalAncestryObject(
        haplotypes=["s.0", "s.1"], lai=np.array([[0, 0], [1, 1]]),
        chromosomes=np.array(["1", "1"]), physical_pos=physical_pos,
    )
    positions = np.array([5, 25, 101])
    chromosomes = np.repeat("1", len(positions))
    converted = lai.convert_to_snp_level(variants_chrom=chromosomes, variants_pos=positions)
    np.testing.assert_array_equal(converted.calldata_lai[:, 0, :], [[0, 0], [0, 0], [-1, -1]])

    snp = SNPObject(samples=["s"], genotypes=np.tile([[[0, 1]]], (len(positions), 1, 1)),
                    variants_chrom=chromosomes, variants_pos=positions)
    freq, counts = ancestry_allele_freq_stream(snp, lai, ancestries=[0, 1], chunk_size=1, return_counts=True)
    np.testing.assert_array_equal(counts, [[2, 0], [2, 0], [0, 0]])
    np.testing.assert_array_equal(freq, [[0.5, np.nan], [0.5, np.nan], [np.nan, np.nan]])


@pytest.mark.parametrize(
    ("snp_chroms", "lai_chroms"),
    [
        (np.array([b"chr1", b"2"], dtype="S"), np.array(["1", "chr2"])),
        (np.array(["1", "chr2"]), np.array([b"chr1", b"2"], dtype="S")),
    ],
    ids=["bytes_snp_text_lai", "text_snp_bytes_lai"],
)
def test_byte_chromosome_labels_match_text_windows(snp_chroms, lai_chroms):
    lai = LocalAncestryObject(
        haplotypes=["s.0", "s.1"], lai=np.array([[0, 0], [1, 1]]),
        chromosomes=lai_chroms, physical_pos=np.array([[1, 10], [1, 10]]),
    )
    positions = np.array([5, 5])
    converted = lai.convert_to_snp_level(variants_chrom=snp_chroms, variants_pos=positions)
    np.testing.assert_array_equal(converted.calldata_lai[:, 0, :], [[0, 0], [1, 1]])

    snp = SNPObject(samples=["s"], genotypes=np.array([[[0, 1]], [[1, 1]]]),
                    variants_chrom=snp_chroms, variants_pos=positions)
    freq, counts = ancestry_allele_freq_stream(snp, lai, ancestries=[0, 1], return_counts=True)
    np.testing.assert_array_equal(counts, [[2, 0], [0, 2]])
    np.testing.assert_array_equal(freq, [[0.5, np.nan], [np.nan, 1.0]])


@pytest.mark.parametrize(
    "physical_pos",
    [
        np.array([[1.0, 3.0], [2.0, np.nan]]),
        np.ma.array([[1, 3], [2, 5]], mask=[[False, False], [False, True]]),
    ],
    ids=["nan_end", "masked_end"],
)
def test_convert_to_snp_level_generated_coordinates_skip_missing_window_ends(physical_pos):
    lai = LocalAncestryObject(
        haplotypes=["s.0", "s.1"], lai=np.array([[0, 1], [1, 0]]),
        chromosomes=np.array(["1", "1"]), physical_pos=physical_pos,
    )
    converted = lai.convert_to_snp_level()
    np.testing.assert_array_equal(converted.variants_pos, [1, 2, 3])
    np.testing.assert_array_equal(converted.variants_chrom, ["1", "1", "1"])
    np.testing.assert_array_equal(converted.calldata_lai, np.tile([[[0, 1]]], (3, 1, 1)))


@pytest.mark.parametrize("window_chunk_size", [1, 2, 1024])
def test_streamed_windows_match_materialized_windows(window_chunk_size, tmp_path):
    from snputils import allele_freq_stream
    from snputils.ancestry.io.local.read import LAIReader

    path = tmp_path / "windows.msp.tsv"
    path.write_text(
        "#Subpopulation order/codes: A=0\tB=1\n"
        "#chm\tspos\tepos\tsgpos\tegpos\tn snps\ta.0\ta.1\n"
        "2\t1\t100\t0\t0\t1\t0\t1\n"
        "2\t10\t20\t0\t0\t1\t1\t0\n"
        "2\t10\t15\t0\t0\t1\t0\t1\n"
        "4\t1\t10\t0\t0\t1\t1\t0\n"
    )
    snp = SNPObject(
        genotypes=np.tile([[[0, 1]]], (7, 1, 1)), samples=["a"],
        variants_chrom=np.array(["1", "2", "2", "2", "2", "3", "4"]),
        variants_pos=np.array([5, 7, 12, 18, 30, 5, 7]),
    )
    observed = allele_freq_stream(
        snp, laiobj=path, ancestry=0, return_counts=True, chunk_size=2, lai_chunk_size=window_chunk_size,
    )
    expected = allele_freq_stream(snp, laiobj=LAIReader(path).read(), ancestry=0, return_counts=True)
    np.testing.assert_array_equal(observed[0], [np.nan, 0., 0., 1., 0., np.nan, 1.])
    np.testing.assert_array_equal(observed[0], expected[0])
    np.testing.assert_array_equal(observed[1], expected[1])
