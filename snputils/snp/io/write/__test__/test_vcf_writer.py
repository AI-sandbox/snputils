import gzip
import shutil
import subprocess

import numpy as np
import pytest

from snputils.snp.genobj.snpobj import SNPObject
from snputils.snp.io.read.vcf import VCFReader
from snputils.snp.io.write.vcf import VCFWriter


def test_vcf_writer_roundtrips_sampleless_annotation_only_vcf(tmp_path):
    path = tmp_path / "annotations_only.vcf"
    snpobj = SNPObject(
        genotypes=np.empty((2, 0, 2), dtype=np.int8),
        samples=np.array([], dtype=object),
        variants_ref=np.array(["A", "C"], dtype=object),
        variants_alt=np.array(["G", "T"], dtype=object),
        variants_chrom=np.array(["1", "1"], dtype=object),
        variants_id=np.array(["rs1", "rs2"], dtype=object),
        variants_pos=np.array([100, 200]),
        variants_qual=np.array([np.nan, 50.0], dtype=np.float32),
        variants_filter_pass=np.array([True, False]),
        variants_info=np.array(["ANN=missense_variant", "AF=0.125"], dtype=object),
    )

    VCFWriter(snpobj, path).write(rename_missing_values=False)

    lines = path.read_text().splitlines()
    assert lines[0] == "##fileformat=VCFv4.1"
    assert lines[1] == "##contig=<ID=1>"
    assert lines[2] == "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"
    assert lines[3] == "1\t100\trs1\tA\tG\t.\tPASS\tANN=missense_variant"
    assert lines[4] == "1\t200\trs2\tC\tT\t50.0\t.\tAF=0.125"

    observed = VCFReader(path).read(fields="*")

    assert observed.genotypes.shape == (2, 0, 2)
    np.testing.assert_array_equal(observed.samples, np.array([], dtype=object))
    np.testing.assert_array_equal(observed.variants_chrom.astype(str), snpobj.variants_chrom.astype(str))
    np.testing.assert_array_equal(observed.variants_pos, snpobj.variants_pos)
    np.testing.assert_array_equal(observed.variants_id.astype(str), snpobj.variants_id.astype(str))
    np.testing.assert_array_equal(observed.variants_ref.astype(str), snpobj.variants_ref.astype(str))
    np.testing.assert_array_equal(observed.variants_alt.astype(str), snpobj.variants_alt.astype(str))
    np.testing.assert_allclose(observed.variants_qual, np.array([np.nan, 50.0], dtype=np.float32), equal_nan=True)
    np.testing.assert_array_equal(observed.variants_filter_pass, np.array([True, False]))
    np.testing.assert_array_equal(observed.variants_info.astype(str), snpobj.variants_info.astype(str))


@pytest.mark.parametrize("suffix", [".vcf", ".vcf.gz"])
@pytest.mark.parametrize("sample_count", [0, 2])
def test_vcf_writer_preserves_output_across_prefix_blocks(tmp_path, monkeypatch, suffix, sample_count):
    snpobj = SNPObject(
        genotypes=np.tile([[[0, 1], [-1, 1]]], (5, 1, 1)).astype(np.int8)[:, :sample_count],
        samples=np.array(["S1", "S2"])[:sample_count],
        variants_chrom=np.array(["1", "1", "1", "2", "2"]),
        variants_pos=np.array([100, 200, 300, 100, 200]),
        variants_id=np.array(["v1", "v2", "v3", "v4", "v5"]),
        variants_ref=np.array(["A", "C", "G", "T", "A"]),
        variants_alt=np.array(["G", "A", "A,T", "C", "<DEL>"]),
        variants_qual=np.array([np.nan, 5, 10, 15, 20]),
        variants_filter_pass=np.array([True, False, True, True, False]),
        variants_info=np.array(["NOTE=café", ".", "AF=0.125", ".", "END=250"]),
    )
    single_block = tmp_path / f"single_block{suffix}"
    multiple_blocks = tmp_path / f"multiple_blocks{suffix}"
    VCFWriter(snpobj, single_block, phased=True).write()

    monkeypatch.setattr("snputils.snp.io.write.vcf._PREFIX_BLOCK_ROWS", 2)
    VCFWriter(snpobj, multiple_blocks, phased=True).write()

    assert multiple_blocks.read_bytes() == single_block.read_bytes()
    if suffix == ".vcf.gz":
        contents = gzip.decompress(multiple_blocks.read_bytes()).decode("utf-8")
    else:
        contents = multiple_blocks.read_text(encoding="utf-8")
    assert "##INFO=<ID=END," in contents
    third_record = [line for line in contents.splitlines() if not line.startswith("#")][2]
    expected = "1\t300\tv3\tG\tA,T\t10.0\tPASS\tAF=0.125"
    if sample_count:
        expected += "\tGT\t0|1\t.|1"
    assert third_record == expected


def test_vcf_writer_roundtrips_missing_genotypes(tmp_path):
    path = tmp_path / "missing.vcf"
    genotypes = np.array([[[0, 1], [-1, -1]], [[1, -1], [1, 1]]], dtype=np.int8)
    snpobj = SNPObject(
        genotypes=genotypes.copy(),
        samples=np.array(["S1", "S2"], dtype=object),
        variants_ref=np.array(["A", "C"], dtype=object),
        variants_alt=np.array(["G", "T"], dtype=object),
        variants_chrom=np.array(["1", "1"], dtype=object),
        variants_id=np.array(["rs1", "rs2"], dtype=object),
        variants_pos=np.array([100, 200]),
    )

    VCFWriter(snpobj, path, phased=True).write()

    lines = path.read_text().splitlines()
    assert lines[-2] == "1\t100\trs1\tA\tG\t.\tPASS\t.\tGT\t0|1\t.|."
    assert lines[-1] == "1\t200\trs2\tC\tT\t.\tPASS\t.\tGT\t1|.\t1|1"
    np.testing.assert_array_equal(snpobj.genotypes, genotypes)

    observed = VCFReader(path).read(genotype_mode="phased")

    np.testing.assert_array_equal(observed.genotypes, genotypes)


def _single_sample_snpobj(alleles):
    return SNPObject(
        genotypes=np.array([[alleles]]),
        samples=np.array(["S1"]),
        variants_ref=np.array(["A"]),
        variants_alt=np.array(["G"]),
        variants_chrom=np.array(["1"]),
        variants_id=np.array(["rs1"]),
        variants_pos=np.array([100]),
    )


def test_compressed_vcf_save_supports_indexed_region_queries(tmp_path):
    source = _single_sample_snpobj([0, 1])
    # One long record crosses a BGZF block boundary.
    source.variants_info = np.array(["NOTE=" + "A" * 70000])
    path = tmp_path / "cohort.filtered.vcf.gz"
    source.save(path)
    data = path.read_bytes()
    assert data[12:16] == b"BC\x02\x00"
    next_block = int.from_bytes(data[16:18], "little") + 1
    assert data[next_block + 12:next_block + 16] == b"BC\x02\x00"
    with gzip.open(path, "rt") as handle:
        record = next(line for line in handle if not line.startswith("#"))
    assert record.rstrip().endswith(source.variants_info[0] + "\tGT\t0/1")
    if shutil.which("tabix"):
        subprocess.run(["tabix", "-p", "vcf", path], check=True)
        indexed = subprocess.check_output(["tabix", path, "1:100-100"], text=True)
        assert indexed == record


@pytest.mark.parametrize("suffix", [".vcf", ".vcf.gz", ""])
def test_vcf_writer_preserves_dotted_prefix(tmp_path, suffix):
    extension = suffix or ".vcf"
    original = tmp_path / f"study{extension}"
    _single_sample_snpobj([0, 0]).save_vcf(original)
    original_bytes = original.read_bytes()

    writer = VCFWriter(_single_sample_snpobj([1, 1]), tmp_path / f"study.filtered{suffix}")
    writer.write()
    writer.write(chrom_partition=True)

    assert original.read_bytes() == original_bytes
    for prefix in ("study.filtered", "study.filtered_1"):
        observed = VCFReader(tmp_path / f"{prefix}{extension}").read(genotype_mode="dosage")
        np.testing.assert_array_equal(observed.genotypes, [[2]])


@pytest.mark.parametrize("dtype", ["S1", object])
def test_vcf_writer_writes_byte_string_alleles(tmp_path, dtype):
    path = tmp_path / "bytes.vcf"
    alleles = np.array([b"0", b"1"], dtype=dtype)
    snpobj = _single_sample_snpobj(alleles)

    VCFWriter(snpobj, path).write()

    assert path.read_text().splitlines()[-1].split("\t")[-1] == "0/1"
    np.testing.assert_array_equal(snpobj.genotypes, alleles.reshape(1, 1, 2))


@pytest.mark.parametrize("dtype", [bool, object])
def test_vcf_writer_writes_boolean_alleles_as_indexes(tmp_path, dtype):
    path = tmp_path / "boolean.vcf"
    alleles = np.array([False, np.bool_(True)], dtype=dtype)
    snpobj = _single_sample_snpobj(alleles)

    VCFWriter(snpobj, path).write(after=0)

    assert path.read_text().splitlines()[-1].split("\t")[-1] == "0/1"
    assert snpobj.genotypes.dtype == alleles.dtype
    np.testing.assert_array_equal(snpobj.genotypes, alleles.reshape(1, 1, 2))


@pytest.mark.parametrize("after", ["oops", 0.5, -1, np.nan, np.inf])
def test_vcf_writer_rejects_invalid_missing_replacement(tmp_path, after):
    path = tmp_path / "invalid.vcf"
    snpobj = _single_sample_snpobj([0, -1])

    with pytest.raises(ValueError, match="after"):
        VCFWriter(snpobj, path).write(after=after)

    assert not path.exists()
    np.testing.assert_array_equal(snpobj.genotypes, [[[0, -1]]])


@pytest.mark.parametrize(
    ("allele", "options"),
    [(-2, {}), (-9, {"rename_missing_values": False}), (-9, {"before": -2})],
)
def test_vcf_writer_rejects_unmatched_negative_alleles(tmp_path, allele, options):
    snpobj = _single_sample_snpobj([0, allele])
    with pytest.raises(ValueError, match="nonnegative integer allele indexes"):
        VCFWriter(snpobj, tmp_path / "invalid.vcf").write(**options)


@pytest.mark.parametrize(
    ("alleles", "before", "after", "expected"),
    [
        (["1", "."], ".", "0", "1/0"),
        ([b"1", b"."], ".", "0", "1/0"),
        (np.array([1, b"."], dtype=object), ".", "0", "1/0"),
        (["1", "NA"], "NA", ".", "1/."),
        ([1, -9], -9, 0.0, "1/0"),
        ([-1, -9], -1, 0, "0/0"),
        ([1.0, np.nan], np.nan, ".", "1/."),
        (np.array([99, 1], dtype=np.uint64), 99, ".", "./1"),
        (np.array([1, np.iinfo(np.uint64).max], dtype=np.uint64), np.iinfo(np.uint64).max, ".", "1/."),
    ],
)
def test_vcf_writer_encodes_custom_missing_marker(tmp_path, alleles, before, after, expected):
    path = tmp_path / "custom.vcf"
    snpobj = _single_sample_snpobj(alleles)
    original = snpobj.genotypes.copy()

    VCFWriter(snpobj, path).write(before=before, after=after)

    assert path.read_text().splitlines()[-1].split("\t")[-1] == expected
    np.testing.assert_array_equal(snpobj.genotypes, original)


@pytest.mark.parametrize("rename", [False, True])
@pytest.mark.parametrize("gt", [
    np.array([[1]], dtype=np.uint64),
    np.array([[[1, 9]]], dtype=np.uint64),
    np.array([[[1., -1.]]]),
    np.array([[[1., np.nan]]]),
    np.ma.array([[[b"1", b"\xff"]]], mask=[[[False, True]]]),
    np.ma.array([[[1, b"\xff"]]], dtype=object, mask=[[[False, True]]]),
])
def test_vcf_haploid_padding_is_independent_of_missing_renaming(tmp_path, gt, rename):
    obj = _single_sample_snpobj([1, 0])
    obj.genotypes = gt.copy()
    obj.calldata_ploidy = np.array([[1]])
    path = tmp_path / "haploid.vcf"
    VCFWriter(obj, path).write(rename_missing_values=rename, before=9 if gt.dtype.kind == "u" else -1)
    assert path.read_text().splitlines()[-1].split("\t")[-1] == "1"
    np.testing.assert_array_equal(np.ma.getdata(obj.genotypes), np.ma.getdata(gt))
    np.testing.assert_array_equal(np.ma.getmaskarray(obj.genotypes), np.ma.getmaskarray(gt))


@pytest.mark.parametrize("second", [0., 1., np.inf, -np.inf])
def test_vcf_haploid_rejects_non_padding_second_allele(tmp_path, second):
    obj = _single_sample_snpobj([1., second])
    obj.calldata_ploidy = np.array([[1]])
    with pytest.raises(ValueError, match="ploidy|allele indexes"):
        VCFWriter(obj, tmp_path / "invalid.vcf").write(rename_missing_values=False)


def test_vcf_haploid_rejects_uint64_overflow(tmp_path):
    obj = _single_sample_snpobj(np.uint64(2**63))
    obj.calldata_ploidy = np.array([[1]])
    with pytest.raises(ValueError, match="out of range"):
        VCFWriter(obj, tmp_path / "overflow.vcf").write()


def test_vcf_writer_rejects_uint64_allele_overflow_when_replacing_missing(tmp_path):
    path = tmp_path / "overflow.vcf"
    snpobj = _single_sample_snpobj(np.array([99, np.iinfo(np.uint64).max], dtype=np.uint64))

    with pytest.raises(ValueError, match="out of range"):
        VCFWriter(snpobj, path).write(before=99)

    assert not path.exists()


@pytest.mark.parametrize(
    ("alleles", "options"),
    [
        ([0, -1], {"after": 2}),
        ([0, 2], {}),
        (["0", "2"], {"rename_missing_values": False}),
    ],
)
def test_vcf_writer_rejects_undefined_allele(tmp_path, alleles, options):
    path = tmp_path / "invalid.vcf"
    snpobj = _single_sample_snpobj(alleles)
    path.write_text("previous output\n")

    with pytest.raises(ValueError, match=r"allele index 2.*1:100.*ALT=G"):
        VCFWriter(snpobj, path).write(**options)

    assert path.read_text() == "previous output\n"


def test_vcf_writer_checks_only_alleles_emitted_at_each_record(tmp_path):
    path = tmp_path / "mixed.vcf"
    snpobj = SNPObject(
        genotypes=np.array([[[0, -1]], [[0, 1]], [[0, 0]]], dtype=np.int8),
        samples=np.array(["S1"]),
        variants_ref=np.array(["A", "A", "A"]),
        variants_alt=np.array(["G,T", "G", "."]),
        variants_chrom=np.array(["1", "1", "2"]),
        variants_id=np.array(["v1", "v2", "v3"]),
        variants_pos=np.array([100, 200, 300]),
    )

    VCFWriter(snpobj, path).write(after=2)

    records = [line.split("\t") for line in path.read_text().splitlines() if not line.startswith("#")]
    assert [(record[4], record[-1]) for record in records] == [("G,T", "0/2"), ("G", "0/1"), (".", "0/0")]

    snpobj.genotypes[2, 0, 1] = 1
    with pytest.raises(ValueError, match=r"allele index 1.*2:300.*ALT=\."):
        VCFWriter(snpobj, path).write(after=2, chrom_partition=True)
    assert not (tmp_path / "mixed_1.vcf").exists()
    assert not (tmp_path / "mixed_2.vcf").exists()


@pytest.mark.parametrize("phased", [True, False])
def test_vcf_writer_parallel_bgzf_multidigit_big_endian_and_float32_metadata(tmp_path, phased):
    import errno
    import gzip
    from pathlib import Path
    from snputils.snp.io.write import _vcf

    rng = np.random.default_rng(2026)
    n_variants, n_samples = 180, 220
    gt = rng.integers(0, 2, size=(n_variants, n_samples, 2), dtype=np.int16)
    gt[rng.random((n_variants, n_samples)) < 0.04] = -1
    alt_12 = ",".join(["G", "T", "C", "AA", "AC", "AG", "AT", "CA", "CC", "CG", "CT", "GA"])
    gt[5, :4] = np.array([[0, 12], [-1, 10], [11, -1], [-1, -1]], dtype=np.int16)

    alts = np.array(["G", "T", "C", "A"], dtype=object)[rng.integers(0, 4, size=n_variants)]
    alts[5] = alt_12
    snpobj = SNPObject(
        genotypes=gt,
        samples=np.array([f"S{i:04d}" for i in range(n_samples)], dtype=object),
        variants_chrom=np.array(["1"] * 90 + ["2"] * 90, dtype=object),
        variants_pos=np.arange(100, 100 + n_variants * 10, 10, dtype=np.int64),
        variants_id=np.array([f"rs{i}" for i in range(n_variants)], dtype=object),
        variants_ref=np.full(n_variants, "A", dtype=object),
        variants_alt=alts,
    )
    snpobj_be = SNPObject(
        genotypes=gt.astype(">i2"),
        samples=snpobj.samples,
        variants_chrom=snpobj.variants_chrom,
        variants_pos=snpobj.variants_pos,
        variants_id=snpobj.variants_id,
        variants_ref=snpobj.variants_ref,
        variants_alt=snpobj.variants_alt,
    )

    vcf_native = tmp_path / "native.vcf"
    vcf_be = tmp_path / "big_endian.vcf"
    gz_1 = tmp_path / "native_1.vcf.gz"
    gz_4 = tmp_path / "native_4.vcf.gz"
    VCFWriter(snpobj, vcf_native, phased=phased, n_jobs=1).write()
    VCFWriter(snpobj_be, vcf_be, phased=phased, n_jobs=1).write()
    VCFWriter(snpobj, gz_1, phased=phased, n_jobs=1).write()
    VCFWriter(snpobj_be, gz_4, phased=phased, n_jobs=4).write()

    raw_bytes = vcf_native.read_bytes()
    assert len(raw_bytes) > 140_000
    assert vcf_be.read_bytes() == raw_bytes
    assert gz_1.read_bytes() == gz_4.read_bytes()
    assert gzip.decompress(gz_4.read_bytes()) == raw_bytes
    sep = "|" if phased else "/"
    data_lines = [x for x in raw_bytes.decode("utf-8").splitlines() if not x.startswith("#")]
    assert data_lines[5].split("\t")[9:13] == [f"0{sep}12", f".{sep}10", f"11{sep}.", f".{sep}."]

    # Direct C big-endian buffer & float32 metadata formatting check
    gt_direct_be = np.ascontiguousarray(np.array([[[0, 2], [-1, 1]]], dtype=">i4"))
    pref = b"1\t100\trs1\tA\tG,T\t.\tPASS\t.\tGT\t"
    _vcf.write_vcf_records(
        str(tmp_path / "direct_be.vcf"),
        b"##fileformat=VCFv4.1\n",
        pref,
        np.array([0, len(pref)], dtype=np.int64),
        gt_direct_be,
        1 if phased else 0,
        0,
        1,
    )
    assert (tmp_path / "direct_be.vcf").read_text().splitlines()[-1].endswith(f"0{sep}2\t.{sep}1")

    snp_f32 = SNPObject(
        genotypes=np.array([[[0, 1]]], dtype=">i2"),
        samples=np.array(["S1"]),
        variants_chrom=np.array([1.1], dtype=np.float32),
        variants_pos=np.array([10.5], dtype=np.float32),
        variants_id=np.array([2.2], dtype=np.float32),
        variants_ref=np.array([3.3], dtype=np.float32),
        variants_alt=np.array([4.4], dtype=np.float32),
    )
    f32_path = tmp_path / "f32_meta.vcf"
    VCFWriter(snp_f32, f32_path, phased=phased).write()
    assert f32_path.read_text().splitlines()[-1].split("\t")[:5] == ["1.1", "10.5", "2.2", "3.3", "4.4"]

    if Path("/dev/full").exists():
        big_pref = b"1\t100\trs1\tA\tG\t.\tPASS\t.\tGT\t" * 180
        with pytest.raises(OSError) as exc_info:
            _vcf.write_vcf_records(
                "/dev/full",
                b"##fileformat=VCFv4.1\n",
                big_pref,
                np.arange(0, 181 * 26, 26, dtype=np.int64),
                gt,
                1 if phased else 0,
                1,
                4,
            )
        assert exc_info.value.errno == errno.ENOSPC


@pytest.mark.parametrize("inplace", [True, False])
def test_flip_reorients_info_and_calls_in_exported_vcf(tmp_path, inplace):
    info = np.array(["AC=1;AN=4;AF=0.25;DP=11;ANN=G|missense", "AC=0;AN=4;AF=0"])
    obj = SNPObject(
        samples=np.array(["s0", "s1"]), variants_id=np.array(["v0", "v1"]), variants_pos=np.array([1, 2]),
        variants_chrom=np.array(["1", "1"]), variants_ref=np.array(["A", "A"]), variants_alt=np.array(["G", "G"]),
        variants_info=info, genotypes=np.array([[[0, 0], [0, 1]], [[0, 0], [0, 0]]]),
    )
    ref = SNPObject(variants_chrom=obj.variants_chrom, variants_pos=obj.variants_pos,
                    variants_ref=np.array(["G", "A"]), variants_alt=np.array(["A", "G"]))
    with pytest.warns(UserWarning, match="ANN"):
        result = obj.correct_flipped_variants(ref, inplace=inplace)
    if not inplace:
        np.testing.assert_array_equal(obj.variants_info, info)
    path = tmp_path / "aligned.vcf"
    (obj if inplace else result).save_vcf(path)
    flipped, unchanged = [line.split("\t") for line in path.read_text().splitlines() if not line.startswith("#")]
    assert flipped[3:5] == ["G", "A"]
    assert flipped[7] == "AC=3;AN=4;AF=0.75;DP=11"
    assert flipped[9:] == ["1/1", "1/0"]
    assert unchanged[7] == info[1]
