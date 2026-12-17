import hashlib

import numpy as np
import pandas as pd
import pytest

from snputils import PCA, SNPObject
from snputils.snp.genobj.snpobj import _is_missing_variant_id

streaming_pca = pytest.importorskip("snputils.processing.streaming_pca")
StreamingPCA = streaming_pca.StreamingPCA


class Reader:
    def __init__(self, genotypes):
        self.genotypes = genotypes
        self.ids = np.array([f"v{i}" for i in range(len(genotypes))])
        self.samples = np.array([f"s{i}" for i in range(genotypes.shape[1])])

    def iter_read(self, chunk_size):
        for i in range(0, len(self.ids), chunk_size):
            sl = slice(i, i + chunk_size)
            yield SNPObject(
                genotypes=self.genotypes[sl], variants_id=self.ids[sl], samples=self.samples,
                variants_ref=np.repeat("A", len(self.genotypes[sl])),
                variants_alt=np.repeat("G", len(self.genotypes[sl])),
            )


@pytest.mark.parametrize(("dosage", "average"), [(True, True), (False, True), (False, False)])
def test_streaming_fit_and_projection(dosage, average):
    rng = np.random.default_rng(21)
    train = rng.integers(0, 2, (61, 14, 2), dtype=np.int8)
    test = rng.integers(0, 2, (61, 7, 2), dtype=np.int8)
    if dosage:
        train, test = train.sum(2), test.sum(2)
    a, b = Reader(train), Reader(test)
    model = StreamingPCA(n_components=4, average_haplotypes=average)
    scores = model.fit_transform(a, chunk_size=7)
    dense = PCA(n_components=4, average_haplotypes=average)
    expected = dense.fit_transform(next(a.iter_read(61)))
    signs = np.sign(np.sum(scores * expected, axis=0))
    np.testing.assert_allclose(scores * signs, expected, atol=1e-9)
    np.testing.assert_allclose(model.mean_, dense.mean_, atol=1e-12)
    np.testing.assert_allclose(model.explained_variance_, dense.pca.explained_variance_, atol=1e-10)
    np.testing.assert_allclose(model.transform(b, chunk_size=5) * signs, dense.transform(next(b.iter_read(61))), atol=1e-9)
    np.testing.assert_allclose(model.transform(a, chunk_size=31), scores, atol=1e-9)
    b.ids[[4, 7]] = b.ids[[7, 4]]
    with pytest.raises(ValueError, match="variants"):
        model.transform(b)


def test_streaming_pca_requires_consistent_passes_and_preserves_old_fit():
    class ChangingReader(Reader):
        passes = 0

        def iter_read(self, chunk_size):
            self.passes += 1
            if self.passes == 2:
                self.genotypes[0, 0] = int(self.genotypes[0, 0].sum() == 0)
            yield from super().iter_read(chunk_size)

    data = np.random.default_rng(8).integers(0, 2, (40, 8, 2), dtype=np.int8)
    model = StreamingPCA(2)
    reader = Reader(data)
    good = model.fit_transform(reader)
    with pytest.raises(ValueError, match="changed"):
        model.fit_transform(ChangingReader(data.copy()), chunk_size=13)
    np.testing.assert_allclose(model.transform(reader), good, atol=1e-9)
    with pytest.raises(ValueError, match="rank"):
        model.fit_transform(Reader(np.zeros_like(data)))


def test_fit_from_vcf_reader(tmp_path):
    from snputils import VCFReader
    rng = np.random.default_rng(99)
    genotypes = rng.integers(0, 2, (30, 8, 2))
    path = tmp_path / "pca.vcf"
    with path.open("w") as f:
        print("##fileformat=VCFv4.2", file=f)
        print('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">', file=f)
        print("#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT",
              *[f"s{i}" for i in range(8)], sep="\t", file=f)
        for i, row in enumerate(genotypes):
            print("1", i+1, f"v{i}", "A", "T", ".", "PASS", ".", "GT",
                  *[f"{a}|{b}" for a,b in row], sep="\t", file=f)
    reader = VCFReader(path)
    exact = PCA(n_components=3).fit_transform(reader.read(genotype_mode="phased"))
    stream = StreamingPCA(3)
    got = stream.fit_transform(reader, chunk_size=7, genotype_mode="phased")
    np.testing.assert_allclose(got * np.sign((got * exact).sum(0)), exact, atol=1e-8)
    np.testing.assert_allclose(stream.transform(reader, chunk_size=6, genotype_mode="phased"), got, atol=1e-8)
    without_alleles = dict(fields=["GT", "IID", "ID", "#CHROM", "POS"], genotype_mode="phased")
    omitted_model = StreamingPCA(3)
    omitted = omitted_model.fit_transform(reader, chunk_size=7, **without_alleles)
    np.testing.assert_allclose(omitted, got, atol=1e-8)
    with pytest.raises(ValueError, match="Refit.*REF and ALT"):
        omitted_model.transform(reader)
    with pytest.raises(ValueError, match="Projection requires.*REF and ALT"):
        stream.transform(reader, **without_alleles)


def test_each_variant_requires_identity():
    class MissingLocusReader(Reader):
        def iter_read(self, chunk_size):
            for chunk in super().iter_read(chunk_size):
                chunk.variants_id[:] = "."
                chunk.variants_chrom = np.full(len(chunk.genotypes), "22")
                chunk.variants_pos = np.full(len(chunk.genotypes), None)
                yield chunk

    data = np.random.default_rng(8).integers(0, 2, (40, 8, 2), dtype=np.int8)
    with pytest.raises(ValueError, match="complete genomic locus"):
        StreamingPCA(2).fit_transform(MissingLocusReader(data))


def test_haplotype_projection_preserves_ploidy():
    data = np.random.default_rng(82).integers(0, 2, (40, 8, 3), dtype=np.int8)
    model = StreamingPCA(2, average_haplotypes=False)
    reader = Reader(data)
    scores = model.fit_transform(reader)
    assert scores.shape == (24, 2)
    np.testing.assert_array_equal(model.samples_, np.repeat(reader.samples, 3))
    np.testing.assert_allclose(model.transform(reader), scores, atol=1e-10)
    with pytest.raises(ValueError, match="genotype mode"):
        model.transform(Reader(data[:, :, :2]))


@pytest.fixture
def mixed_phase_pgen(tmp_path):
    import pgenlib
    from snputils import PGENReader

    prefix = tmp_path / "mixed_phase"
    with pgenlib.PgenWriter(
        bytes(prefix.with_suffix(".pgen")), sample_ct=2, variant_ct=1, hardcall_phase_present=True,
    ) as writer:
        writer.append_partially_phased(
            np.array([1, 0, 0, 1], dtype=np.int32), np.array([True, False]),
        )
    prefix.with_suffix(".psam").write_text("#IID\ns1\ns2\n")
    prefix.with_suffix(".pvar").write_text("#CHROM\tPOS\tID\tREF\tALT\n1\t100\tv1\tA\tG\n")
    return PGENReader(prefix)


def test_haplotype_pca_checks_pgen_phase_when_fitting(mixed_phase_pgen):
    model = StreamingPCA(1, average_haplotypes=False)
    with pytest.raises(ValueError, match="unphased heterozygous"):
        model.fit_transform(mixed_phase_pgen)
    scores = model.fit_transform(mixed_phase_pgen, assume_uniform_phase=True)
    assert scores.shape == (4, 1)


def test_haplotype_pca_checks_pgen_phase_when_projecting(mixed_phase_pgen):
    model = StreamingPCA(1, average_haplotypes=False)
    scores = model.fit_transform(mixed_phase_pgen, sample_ids=["s1"])
    np.testing.assert_allclose(model.transform(mixed_phase_pgen, sample_ids=["s1"]), scores)
    with pytest.raises(ValueError, match="unphased heterozygous"):
        model.transform(mixed_phase_pgen)


def test_masked_calls_or_identifiers_cannot_enter_streaming_pca():
    rng = np.random.default_rng(42)
    data = rng.integers(0, 2, (40, 8, 2), dtype=np.int8)
    masked = np.ma.array(data, mask=False)
    masked.mask[0, 1, 0] = True
    with pytest.raises(ValueError, match="missing genotype"):
        StreamingPCA(2).fit_transform(Reader(masked))
    reader = Reader(data)
    reader.ids = np.ma.array(reader.ids, mask=False)
    reader.ids.mask[0] = True
    with pytest.raises(ValueError, match="complete genomic locus"):
        StreamingPCA(2).fit_transform(reader)


@pytest.mark.parametrize("chunk_size", [3, 12])
def test_duplicate_variant_id_without_locus_rejected_at_fit(chunk_size):
    data = np.random.default_rng(29).integers(0, 2, (12, 8, 2), dtype=np.int8)
    reader = Reader(data)
    reader.ids[8] = reader.ids[1]
    with pytest.raises(ValueError, match="Duplicate variant identity"):
        StreamingPCA(2).fit_transform(reader, chunk_size=chunk_size)


def test_shared_id_and_locus_distinguished_by_alleles():
    class AlleleReader(Reader):
        def iter_read(self, chunk_size):
            offset = 0
            for chunk in super().iter_read(chunk_size):
                end = offset + len(chunk.genotypes)
                chunk.variants_chrom = np.repeat("22", end - offset)
                chunk.variants_pos = np.ones(end - offset, dtype=int)
                chunk.variants_ref = np.repeat("A", end - offset)
                chunk.variants_alt = self.alt[offset:end]
                yield chunk
                offset = end

    data = np.random.default_rng(19).integers(0, 2, (12, 8, 2), dtype=np.int8)
    reader = AlleleReader(data)
    reader.ids[8] = reader.ids[1]
    reader.alt = np.repeat("C", len(data))
    reader.alt[8] = "T"
    model = StreamingPCA(2)
    scores = model.fit_transform(reader, chunk_size=3)
    np.testing.assert_allclose(model.transform(reader, chunk_size=5), scores, atol=1e-9)
    reader.genotypes[[1, 8]] = reader.genotypes[[8, 1]]
    reader.alt[[1, 8]] = reader.alt[[8, 1]]
    with pytest.raises(ValueError, match="identity and order"):
        model.transform(reader, chunk_size=2)


class FamilyReader(Reader):
    def __init__(self):
        super().__init__(np.random.default_rng(30).integers(0, 3, (12, 5)))
        self.samples[:2] = "x"
        self.families = np.array(["A", "B", "C", "D", "E"])
        self.swap = False

    def iter_read(self, chunk_size):
        for block, chunk in enumerate(super().iter_read(chunk_size)):
            if self.families is not None:
                chunk.sample_fid = self.families.copy()
            if self.swap and block == 1:
                order = [1, 0, 2, 3, 4]
                chunk.genotypes = chunk.genotypes[:, order]
                chunk.sample_fid = chunk.sample_fid[order]
            yield chunk


def test_plink_family_order_during_fit_and_projection():
    reader = FamilyReader()
    model = StreamingPCA(2)
    scores = model.fit_transform(reader, chunk_size=3)
    np.testing.assert_allclose(model.transform(reader, chunk_size=4), scores, atol=1e-10)
    reader.swap = True
    with pytest.raises(ValueError, match="Sample order"):
        model.fit_transform(reader, chunk_size=3)
    with pytest.raises(ValueError, match="Sample order"):
        model.transform(reader, chunk_size=3)


@pytest.mark.parametrize("families", [None, ["A", "A", "B", "B", "B"]])
def test_streaming_rejects_ambiguous_sample_identity(families):
    reader = FamilyReader()
    reader.families = families
    with pytest.raises(ValueError, match="unique"):
        StreamingPCA(1).fit_transform(reader, chunk_size=4)


def test_constant_fractional_dosage_has_zero_rank_and_zero_loading():
    data = np.full((9, 7), 0.1)
    model = StreamingPCA(1)
    with pytest.raises(ValueError, match="rank"):
        model.fit_transform(Reader(data), chunk_size=3)
    data[0] = np.arange(7) / 6
    scores = model.fit_transform(Reader(data), chunk_size=3)
    np.testing.assert_array_equal(model.components_[0, 1:], 0.)
    held = data.copy()
    held[1:] = 1
    np.testing.assert_allclose(model.transform(Reader(held)), scores, atol=1e-12)


def test_complete_masked_array_matches_plain_scores():
    data = np.random.default_rng(73).integers(0, 3, (7, 4))
    masked = Reader(np.ma.array(data, mask=False))
    model = StreamingPCA(2)
    expected = model.fit_transform(Reader(data))
    actual = model.fit_transform(masked)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(model.transform(masked), expected, atol=1e-12)


@pytest.mark.parametrize("fit_bytes", [False, True])
def test_variant_bytes_and_text_use_same_identity(fit_bytes):
    reader = Reader(np.random.default_rng(15).integers(0, 3, (9, 7)))
    text = reader.ids
    reader.ids = text.astype("S") if fit_bytes else text
    model = StreamingPCA(2)
    scores = model.fit_transform(reader)
    reader.ids = text if fit_bytes else text.astype("S")
    np.testing.assert_allclose(model.transform(reader), scores, atol=1e-12)
    reader.ids = np.array([repr(bytes(x)) for x in text.astype("S")])
    with pytest.raises(ValueError, match="identity and order"):
        model.transform(reader)


def test_family_order_changes_between_passes():
    class ChangingFamilies(FamilyReader):
        def iter_read(self, chunk_size):
            yield from super().iter_read(chunk_size)
            self.families[[0, 1]] = self.families[[1, 0]]

    with pytest.raises(ValueError, match="changed between fitting passes"):
        StreamingPCA(2).fit_transform(ChangingFamilies(), chunk_size=3)


@pytest.mark.parametrize("stale_version", [None, 1], ids=["missing", "old"])
def test_older_digest_version_requires_refit(stale_version):
    reader = Reader(np.random.default_rng(15).integers(0, 3, (9, 7)))
    model = StreamingPCA(2)
    model.fit_transform(reader)
    if stale_version is None:
        del model._digest_version
    else:
        model._digest_version = stale_version
    with pytest.raises(ValueError, match="Refit"):
        model.transform(reader)


class _ColumnReader:
    def __init__(self, genotypes, samples, **columns):
        self.genotypes = genotypes
        self.samples = samples
        self.columns = columns

    def iter_read(self, chunk_size):
        n = len(self.genotypes)
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            kwargs = {k: (None if v is None else v[start:stop]) for k, v in self.columns.items()}
            yield SNPObject(genotypes=self.genotypes[start:stop], samples=self.samples, **kwargs)


@pytest.mark.parametrize("missing_alt", ["omitted", "dot", "masked"])
def test_projection_requires_alleles_on_every_fitted_and_projected_variant(missing_alt):
    data = np.array([[0, 1, 2, 0], [2, 0, 0, 1]], dtype=np.int8)
    samples = np.array(["a", "b", "c", "d"])
    columns = dict(variants_id=np.array(["v0", "v1"]), variants_ref=np.array(["A", "C"]))
    complete = _ColumnReader(data, samples, **columns, variants_alt=np.array(["G", "T"]))
    alt = {
        "omitted": None,
        "dot": np.array(["G", "."]),
        "masked": np.ma.array(["G", "T"], mask=[False, True]),
    }[missing_alt]
    incomplete = _ColumnReader(2 - data, samples, **columns, variants_alt=alt)

    model = StreamingPCA(1)
    model.fit_transform(incomplete, chunk_size=1)
    with pytest.raises(ValueError, match="Refit.*REF and ALT"):
        model.transform(_ColumnReader(data, samples, **columns, variants_alt=alt))

    model.fit_transform(complete)
    with pytest.raises(ValueError, match="Projection requires.*REF and ALT"):
        model.transform(incomplete, chunk_size=1)


@pytest.mark.parametrize("field", ["variants_ref", "variants_alt"])
def test_pandas_nullable_alleles_require_nonmissing_values_for_projection(field):
    data = np.array([[0, 1, 2, 0], [2, 0, 0, 1]], dtype=np.int8)
    samples = np.array(["a", "b", "c", "d"])
    columns = dict(
        variants_id=np.array(["v0", "v1"]),
        variants_ref=pd.array(["A", "C"], dtype="string"),
        variants_alt=pd.array(["G", "T"], dtype="string"),
    )
    missing_column = columns[field].copy()
    missing_column[1] = pd.NA
    incomplete = _ColumnReader(data, samples, **{**columns, field: missing_column})
    complete = _ColumnReader(data, samples, **columns)
    model = StreamingPCA(1)

    model.fit_transform(incomplete, chunk_size=1)
    with pytest.raises(ValueError, match="Refit.*REF and ALT"):
        model.transform(incomplete)

    scores = model.fit_transform(complete)
    np.testing.assert_allclose(model.transform(complete, chunk_size=1), scores)
    with pytest.raises(ValueError, match="Projection requires.*REF and ALT"):
        model.transform(incomplete, chunk_size=1)


def _reference_digest(chunks):
    fields = ("variants_id", "variants_chrom", "variants_pos", "variants_ref", "variants_alt")
    hashes = [hashlib.sha256() for _ in fields]
    row_fps = bytearray()
    present = None
    for chunk in chunks:
        cols = [getattr(chunk, f) for f in fields]
        if present is None:
            present = tuple(c is not None for c in cols)
        for i in range(len(chunk.genotypes)):
            row = []
            for h, col in zip(hashes, cols):
                if col is None:
                    continue
                val = col[i]
                if val is np.ma.masked:
                    encoded = b"\x01"
                else:
                    if isinstance(val, bytes):
                        val = val.decode("utf-8")
                    if _is_missing_variant_id(val):
                        encoded = b"\x01"
                    else:
                        raw = (val if isinstance(val, str) else str(val)).encode("utf-8")
                        raw = raw.replace(b"\x02", b"\x02\x02").replace(b"\x00", b"\x02\x00").replace(b"\x01", b"\x02\x01")
                        encoded = b"\x00" + raw
                h.update(encoded)
                row.append(encoded)
            row_fps.extend(hashlib.blake2b(b"".join(row), digest_size=16).digest())
    return (present, tuple(h.digest() for h in hashes)), bytes(row_fps)


def test_batched_digest_matches_reference_across_chunk_sizes_and_edge_cases():
    rng = np.random.default_rng(101)
    n = 24
    samples = np.array([f"s{i}" for i in range(6)])
    g = rng.integers(0, 3, (n, 6), dtype=np.int8)

    clean_text = dict(
        variants_id=np.array([f"rs{i}" for i in range(n)]),
        variants_chrom=np.repeat("chr1", n),
        variants_pos=np.arange(1, n + 1, dtype=np.int32),
        variants_ref=np.repeat("A", n),
        variants_alt=np.repeat("G", n),
    )
    clean_bytes = dict(
        variants_id=np.array([f"rs{i}".encode() for i in range(n)], dtype="S"),
        variants_chrom=np.repeat(b"chr1", n),
        variants_pos=np.array([str(i).encode() for i in range(1, n + 1)], dtype="S"),
        variants_ref=np.repeat(b"A", n),
        variants_alt=np.repeat(b"G", n),
    )
    mixed_obj = dict(
        variants_id=np.array([f"rs{i}".encode() if i % 2 else f"rs{i}" for i in range(n)], dtype=object),
        variants_chrom=np.array([b"chr1" if i % 3 == 0 else "chr1" for i in range(n)], dtype=object),
        variants_pos=np.array([str(i) if i % 2 else i for i in range(1, n + 1)], dtype=object),
        variants_ref=np.array([b"A" if i % 2 else "A" for i in range(n)], dtype=object),
        variants_alt=np.array([b"G" if i % 3 else "G" for i in range(n)], dtype=object),
    )
    all_dots = dict(
        variants_id=np.repeat(".", n),
        variants_chrom=np.repeat("22", n),
        variants_pos=np.arange(100, 100 + n, dtype=np.int64),
        variants_ref=np.array(["A", "C"] * (n // 2), dtype=object),
        variants_alt=np.array(["G", "T"] * (n // 2), dtype=object),
    )
    tricky_ids = np.array(
        [
            "a\x00b", "a", "a\x01", "a", "\x02\x00", "\x00", "a\x02", "a",
            "\x02\x02", "\x02", "rs_clean_1", "rs_clean_2", ".", "", "   ", " . ",
            "\u00a0", "café", "a\u00a0b", "v\t1", "v\n1", "b'v0'", 'b"v0"', None,
        ],
        dtype=object,
    )
    tricky = dict(
        variants_id=tricky_ids,
        variants_chrom=np.array(
            ["c", "b\x00c", "b", "\x01b", "x", "x", "b", "\x02b"] + ["1"] * (n - 8),
            dtype=object,
        ),
        variants_pos=np.arange(1, n + 1, dtype=np.int32),
        variants_ref=np.ma.array(["A"] * n, mask=[i == 12 for i in range(n)]),
        variants_alt=np.array(["G\x00T" if i == 0 else ("C\x02" if i == 5 else "G") for i in range(n)], dtype=object),
    )
    masked_id = dict(
        variants_id=np.ma.array([f"rs{i}" for i in range(n)], mask=[i == 11 for i in range(n)]),
        variants_chrom=np.repeat("1", n),
        variants_pos=np.arange(1, n + 1, dtype=np.int32),
        variants_ref=None,
        variants_alt=None,
    )

    ref_by_name = {}
    for name, cols in [
        ("clean_text", clean_text),
        ("clean_bytes", clean_bytes),
        ("mixed_obj", mixed_obj),
        ("all_dots", all_dots),
        ("tricky", tricky),
        ("masked_id", masked_id),
    ]:
        reader = _ColumnReader(g, samples, **cols)
        ref_digest, ref_fps = _reference_digest(list(reader.iter_read(n)))
        ref_by_name[name] = (ref_digest, ref_fps)
        for chunk_size in (1, 2, 3, 7, n):
            fast = streaming_pca._VariantDigest(check_unique=True)
            fast_proj = streaming_pca._VariantDigest(check_unique=False)
            for chunk in reader.iter_read(chunk_size):
                fast.update(chunk)
                fast_proj.update(chunk)
            assert fast.digest() == ref_digest
            assert fast_proj.digest() == ref_digest
            assert bytes(fast._fingerprints) == ref_fps
            fast.verify_unique()

    assert ref_by_name["clean_text"] == ref_by_name["clean_bytes"] == ref_by_name["mixed_obj"]


@pytest.mark.parametrize(
    ("ids", "chroms"),
    [
        (["a\x00b", "a"], ["c", "b\x00c"]),
        (["a\x01", "a"], ["b", "\x01b"]),
        (["\x02\x00", "\x00"], ["x", "x"]),
        (["a\x02", "a"], ["b", "\x02b"]),
    ],
)
def test_control_byte_boundary_values_remain_distinct(ids, chroms):
    g = np.array([[0, 1, 2, 0], [2, 1, 0, 2]], dtype=np.int8)
    samples = np.array(["s0", "s1", "s2", "s3"])
    reader = _ColumnReader(
        g, samples,
        variants_id=np.array(ids, dtype=object),
        variants_chrom=np.array(chroms, dtype=object),
        variants_pos=np.array([1, 1], dtype=np.int32),
    )
    digest = streaming_pca._VariantDigest(check_unique=True)
    for chunk in reader.iter_read(1):
        digest.update(chunk)
    digest.verify_unique()


@pytest.mark.parametrize(
    "columns",
    [
        dict(
            variants_id=np.array(["v0", "v1", ".", "v0"]),
            variants_chrom=np.array(["1", "1", "1", "1"]),
            variants_pos=np.array([10, 20, 30, 10], dtype=np.int32),
            variants_ref=np.array(["A", "A", "A", "A"]),
            variants_alt=np.array(["G", "G", "G", "G"]),
        ),
        dict(
            variants_id=np.array(["v0", "v1", b"v0", "v3"], dtype=object),
            variants_chrom=np.array(["1", "1", b"1", "1"], dtype=object),
            variants_pos=np.array([10, 20, "10", 40], dtype=object),
        ),
        dict(
            variants_id=np.array([".", ".", ".", "."]),
            variants_chrom=np.array(["1", "1", "1", "1"]),
            variants_pos=np.array([10, 20, 30, 10], dtype=np.int32),
            variants_ref=np.array(["A", "A", "A", "A"]),
            variants_alt=np.array(["G", "G", "G", "G"]),
        ),
        dict(
            variants_id=np.array(["a\x00b", "v1", "a\x00b", "v3"], dtype=object),
            variants_chrom=np.array(["1", "1", "1", "1"]),
            variants_pos=np.array([10, 20, 10, 40], dtype=np.int32),
        ),
    ],
    ids=["fast_and_fallback", "bytes_and_text", "all_dot_ids", "literal_nul"],
)
@pytest.mark.parametrize("chunk_size", [1, 2, 4])
def test_cross_chunk_duplicates_rejected_across_fast_and_fallback_blocks(columns, chunk_size):
    rng = np.random.default_rng(77)
    g = rng.integers(0, 3, (4, 5), dtype=np.int8)
    samples = np.array([f"s{i}" for i in range(5)])
    with pytest.raises(ValueError, match="Duplicate variant identity"):
        StreamingPCA(2).fit_transform(_ColumnReader(g, samples, **columns), chunk_size=chunk_size)


@pytest.mark.parametrize(
    "columns",
    [
        dict(variants_id=np.repeat(".", 6), variants_chrom=np.repeat("1", 6), variants_pos=None),
        dict(
            variants_id=np.repeat(".", 6),
            variants_chrom=np.repeat("1", 6),
            variants_pos=np.array([1, 2, None, 4, 5, 6], dtype=object),
        ),
        dict(
            variants_id=np.repeat(".", 6),
            variants_chrom=np.ma.array(["1"] * 6, mask=[False, True, False, False, False, False]),
            variants_pos=np.arange(1, 7),
        ),
    ],
    ids=["missing_pos_column", "none_pos_entry", "masked_chrom_entry"],
)
def test_all_dot_ids_still_require_complete_genomic_locus(columns):
    rng = np.random.default_rng(88)
    g = rng.integers(0, 3, (6, 5), dtype=np.int8)
    samples = np.array([f"s{i}" for i in range(5)])
    with pytest.raises(ValueError, match="complete genomic locus"):
        StreamingPCA(2).fit_transform(_ColumnReader(g, samples, **columns), chunk_size=2)


def test_projection_matches_across_chunk_sizes_mixed_bytes_and_rejects_swapped_alleles():
    rng = np.random.default_rng(55)
    n = 30
    train_g = rng.integers(0, 2, (n, 10, 2), dtype=np.int8)
    test_g = rng.integers(0, 2, (n, 5, 2), dtype=np.int8)
    train_s = np.array([f"tr{i}" for i in range(10)])
    test_s = np.array([f"te{i}" for i in range(5)])

    text_cols = dict(
        variants_id=np.array([f"rs{i}" for i in range(n)]),
        variants_chrom=np.repeat("1", n),
        variants_pos=np.arange(1, n + 1, dtype=np.int32),
        variants_ref=np.repeat("A", n),
        variants_alt=np.repeat("G", n),
    )
    bytes_cols = dict(
        variants_id=np.array([f"rs{i}".encode() for i in range(n)], dtype="S"),
        variants_chrom=np.repeat(b"1", n),
        variants_pos=np.array([str(i).encode() for i in range(1, n + 1)], dtype="S"),
        variants_ref=np.repeat(b"A", n),
        variants_alt=np.repeat(b"G", n),
    )

    model = StreamingPCA(n_components=3)
    train_reader = _ColumnReader(train_g, train_s, **text_cols)
    scores = model.fit_transform(train_reader, chunk_size=7)
    dense = PCA(n_components=3)
    expected_train = dense.fit_transform(next(train_reader.iter_read(n)))
    signs = np.sign(np.sum(scores * expected_train, axis=0))
    np.testing.assert_allclose(scores * signs, expected_train, atol=1e-9)

    bytes_test_reader = _ColumnReader(test_g, test_s, **bytes_cols)
    expected_test = dense.transform(next(bytes_test_reader.iter_read(n)))
    for cs in (1, 4, 13, n):
        got = model.transform(bytes_test_reader, chunk_size=cs)
        np.testing.assert_allclose(got * signs, expected_test, atol=1e-9)

    swapped = {k: v.copy() for k, v in text_cols.items()}
    swapped["variants_ref"][5], swapped["variants_alt"][5] = swapped["variants_alt"][5], swapped["variants_ref"][5]
    with pytest.raises(ValueError, match="identity and order"):
        model.transform(_ColumnReader(test_g, test_s, **swapped), chunk_size=6)


@pytest.mark.parametrize("chunk_kind", ["snpobject_init", "snpobject_setter", "custom"])
def test_masked_sample_and_family_ids_across_snpobject_and_custom_readers(chunk_kind):
    from types import SimpleNamespace

    rng = np.random.default_rng(64)
    genotypes = rng.integers(0, 3, (12, 5), dtype=np.int8)
    vids = np.array([f"v{i}" for i in range(12)])

    def make_reader(samples, sample_fid=None):
        class _R:
            def iter_read(self, chunk_size):
                for start in range(0, len(genotypes), chunk_size):
                    sl = slice(start, start + chunk_size)
                    alleles = dict(variants_ref=np.repeat("A", len(genotypes[sl])),
                                   variants_alt=np.repeat("G", len(genotypes[sl])))
                    if chunk_kind == "snpobject_init":
                        yield SNPObject(
                            genotypes=genotypes[sl], variants_id=vids[sl],
                            samples=samples, sample_fid=sample_fid, **alleles,
                        )
                    elif chunk_kind == "snpobject_setter":
                        obj = SNPObject(genotypes=genotypes[sl], variants_id=vids[sl],
                                        samples=np.array([f"tmp{i}" for i in range(5)]), **alleles)
                        obj.samples = samples
                        obj.sample_fid = sample_fid
                        yield obj
                    else:
                        yield SimpleNamespace(
                            genotypes=genotypes[sl], variants_id=vids[sl],
                            variants_chrom=None, variants_pos=None,
                            samples=samples, sample_fid=sample_fid, **alleles,
                        )
        return _R()

    # Masked individual ID is always rejected.
    masked_samples = np.ma.array(["s0", "s1", "s2", "s3", "s4"], mask=[True, False, False, False, False])
    with pytest.raises(ValueError, match="nonmissing sample IDs"):
        StreamingPCA(2).fit_transform(make_reader(masked_samples), chunk_size=4)

    # Masked family ID is treated as missing (None): allowed when individual IDs are unique.
    unique_samples = np.array(["s0", "s1", "s2", "s3", "s4"])
    masked_fid = np.ma.array(["F0", "F1", "F2", "F3", "F4"], mask=[True, False, False, False, False])
    plain_fid = np.array([None, "F1", "F2", "F3", "F4"], dtype=object)
    model_masked = StreamingPCA(2)
    scores_masked = model_masked.fit_transform(make_reader(unique_samples, masked_fid), chunk_size=4)
    model_plain = StreamingPCA(2)
    scores_plain = model_plain.fit_transform(make_reader(unique_samples, plain_fid), chunk_size=4)
    np.testing.assert_allclose(scores_masked, scores_plain, atol=1e-12)
    np.testing.assert_allclose(model_masked.transform(make_reader(unique_samples, masked_fid), chunk_size=3),
                               scores_masked, atol=1e-12)
    assert model_masked.sample_fid_[0] is None

    # Masked family ID on a repeated individual ID is rejected under the existing repeated-ID rule.
    repeated_samples = np.array(["x", "x", "s2", "s3", "s4"])
    with pytest.raises(ValueError, match="Repeated individual IDs"):
        StreamingPCA(2).fit_transform(make_reader(repeated_samples, masked_fid), chunk_size=4)

    # Two masked family IDs on the same repeated individual ID collide as (None, "x").
    both_masked_fid = np.ma.array(["F0", "F1", "F2", "F3", "F4"], mask=[True, True, False, False, False])
    with pytest.raises(ValueError, match="unique"):
        StreamingPCA(2).fit_transform(make_reader(repeated_samples, both_masked_fid), chunk_size=4)


def test_filter_samples_preserves_masks_for_streaming_pca_identity_checks():
    rng = np.random.default_rng(71)
    genotypes = rng.integers(0, 3, (12, 3), dtype=np.int8)
    vids = np.array([f"v{i}" for i in range(12)])

    def _iter_reader(obj):
        class _R:
            def iter_read(self, chunk_size):
                for start in range(0, obj.n_snps, chunk_size):
                    sl = slice(start, start + chunk_size)
                    yield SNPObject(
                        genotypes=obj.genotypes[sl], variants_id=obj.variants_id[sl],
                        samples=obj.samples, sample_fid=obj.sample_fid,
                    )
        return _R()

    # Repeated individual IDs ["i", "i", "j"] with masked first family ID.
    masked_fid = np.ma.array(["F0", "F1", "F2"], mask=[True, False, False])
    snp = SNPObject(
        genotypes=genotypes, variants_id=vids,
        samples=np.array(["i", "i", "j"]), sample_fid=masked_fid,
    )
    with pytest.raises(ValueError, match="Repeated individual IDs"):
        StreamingPCA(1).fit_transform(_iter_reader(snp), chunk_size=4)

    for reorder in (False, True):
        filtered = snp.filter_samples(indexes=[0, 1, 2], reorder=reorder)
        assert np.ma.is_masked(filtered.sample_fid)
        with pytest.raises(ValueError, match="Repeated individual IDs"):
            StreamingPCA(1).fit_transform(_iter_reader(filtered), chunk_size=4)

    # Masked individual ID also remains masked through filter_samples.
    masked_samples = np.ma.array(["i", "j", "k"], mask=[True, False, False])
    snp_masked_id = SNPObject(genotypes=genotypes, variants_id=vids, samples=masked_samples)
    filtered_id = snp_masked_id.filter_samples(indexes=[0, 1, 2])
    assert np.ma.is_masked(filtered_id.samples)
    with pytest.raises(ValueError, match="nonmissing sample IDs"):
        StreamingPCA(1).fit_transform(_iter_reader(filtered_id), chunk_size=4)


def test_object_array_containing_masked_constant_in_samples_is_rejected():
    rng = np.random.default_rng(72)
    genotypes = rng.integers(0, 3, (8, 3), dtype=np.int8)
    vids = np.array([f"v{i}" for i in range(8)])
    obj_samples = np.array([np.ma.masked, "i", "j"], dtype=object)

    class _ObjReader:
        def iter_read(self, chunk_size):
            for start in range(0, len(genotypes), chunk_size):
                sl = slice(start, start + chunk_size)
                yield SNPObject(genotypes=genotypes[sl], variants_id=vids[sl], samples=obj_samples)

    with pytest.raises(ValueError, match="nonmissing sample IDs"):
        StreamingPCA(1).fit_transform(_ObjReader(), chunk_size=4)


@pytest.mark.parametrize("paired", [False, True])
def test_streaming_pca_preserves_scale_across_mixed_blocks(paired):
    dosage = np.random.default_rng(56).integers(0, 3, (10, 5))
    raw = np.stack([dosage // 2, dosage - dosage // 2], axis=2) if paired else dosage

    class MixedReader(Reader):
        def iter_read(self, chunk_size):
            for i, chunk in enumerate(super().iter_read(chunk_size)):
                if i % 2:
                    chunk.calldata_gp = np.eye(3)[dosage[i * chunk_size:(i + 1) * chunk_size]]
                    chunk.genotypes = chunk.genotypes.copy()
                    chunk.genotypes[:, 0] = -1
                yield chunk

    reader = MixedReader(raw)
    model = StreamingPCA(2)
    scores = model.fit_transform(reader, chunk_size=3)
    np.testing.assert_allclose(model.transform(Reader(raw), chunk_size=4), scores, atol=1e-10)
