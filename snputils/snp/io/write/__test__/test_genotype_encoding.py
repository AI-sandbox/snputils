import numpy as np
import pytest

from snputils.snp.genobj.snpobj import SNPObject
from snputils.snp.io.write._genotype_encoding import (
    phased_to_flat_alleles,
    phased_to_hardcalls,
)
from snputils.snp.io.write.bgen import BGENWriter
from snputils.snp.io.write.vcf import VCFWriter


@pytest.mark.parametrize("value", [0.1, 0.9, 1.5])
def test_dosage_hardcalls_reject_fractional_values(value):
    with pytest.raises(ValueError, match="hard calls encoded as 0, 1, 2"):
        phased_to_hardcalls(
            np.array([[value]]),
            rename_missing_values=True,
            before=-1,
            after=".",
        )


def test_phased_alleles_reject_fractional_values_before_casting():
    with pytest.raises(ValueError, match="nonnegative integer allele indexes"):
        phased_to_flat_alleles(
            np.array([[[0.0, 0.9]]]),
            rename_missing_values=True,
            before=-1,
            after=".",
        )


def test_hardcall_conversion_preserves_nan_as_missing():
    observed = phased_to_hardcalls(
        np.array([[0.0, 1.0, 2.0, np.nan]]),
        rename_missing_values=True,
        before=-1,
        after=".",
    )

    np.testing.assert_array_equal(observed, np.array([[0, 1, 2, -9]], dtype=np.int8))


def test_integer_hardcall_conversion_preserves_missing_alleles_before_narrowing():
    alleles = np.array([[[1, 0], [-256, 1], [1, -257], [1, 1]]], dtype=np.int16)
    original = alleles.copy()

    observed = phased_to_hardcalls(alleles, rename_missing_values=True, before=-9, after=-7)

    assert observed.dtype == np.int8
    np.testing.assert_array_equal(observed, [[1, -7, -7, 2]])
    np.testing.assert_array_equal(alleles, original)


def test_flat_phased_alleles_keep_multiallelic_integer_indexes():
    observed = phased_to_flat_alleles(
        np.array([[[0, 2], [1, -1]]]),
        rename_missing_values=True,
        before=-1,
        after=".",
    )

    np.testing.assert_array_equal(observed, np.array([[0, 2, 1, -9]], dtype=np.int32))


def test_bgen_hardcalls_reject_fractional_values(tmp_path):
    snpobj = SNPObject(genotypes=np.array([[0.9]]))

    with pytest.raises(ValueError, match="hard calls encoded as 0, 1, 2"):
        BGENWriter(snpobj, tmp_path / "fractional.bgen")._probabilities(phased=False)


def test_vcf_hardcalls_reject_fractional_values(tmp_path):
    snpobj = SNPObject(
        genotypes=np.array([[[0.0, 0.9]]]),
        samples=np.array(["sample"]),
        variants_chrom=np.array(["1"]),
        variants_pos=np.array([10]),
        variants_id=np.array(["rs1"]),
        variants_ref=np.array(["A"]),
        variants_alt=np.array(["G"]),
    )

    with pytest.raises(ValueError, match="nonnegative integer allele indexes"):
        VCFWriter(snpobj, tmp_path / "fractional.vcf").write()


def _export_object():
    return SNPObject(
        samples=np.array(["a", "b", "c", "d"]),
        variants_chrom=np.array(["1"]), variants_pos=np.array([10]), variants_id=np.array(["rs1"]),
        variants_ref=np.array(["A"]), variants_alt=np.array(["G"]),
    )


@pytest.mark.parametrize("ext,dtype,paired", [
    (ext, dtype, paired)
    for ext in ("bed", "pgen", "bgen", "bcf", "vcf")
    for dtype in (np.uint8, np.uint64, np.int8, np.float32, np.bool_)
    for paired in (True, False)
    if paired or (ext != "vcf" and dtype != np.bool_)
])
def test_masked_hardcalls_roundtrip_as_missing(tmp_path, ext, dtype, paired):
    from snputils import read_snp

    obj = _export_object()
    raw = np.array([[[0, 0], [0, 1], [1, 1], [0, 0]]])
    calls = np.ma.array((raw if paired else raw.sum(axis=2)).astype(dtype), mask=False)
    calls.mask[0, 2:] = True
    obj.genotypes = calls
    original = calls.copy()
    path = tmp_path / f"masked.{ext}"
    obj.save(path)
    loaded = read_snp(path, genotype_mode="dosage")
    np.testing.assert_array_equal(loaded.genotypes[0, :2], [0, 1])
    np.testing.assert_array_equal(loaded.sample_call_rate(), [1, 1, 0, 0])
    np.testing.assert_allclose(loaded.allele_freq(return_counts=True), [[0.25], [4]])
    np.testing.assert_array_equal(calls.mask, original.mask)
    np.testing.assert_array_equal(calls.data, original.data)


@pytest.mark.parametrize("ext", ["bcf", "bgen"])
def test_masked_probability_calls_roundtrip_as_missing(tmp_path, ext):
    from snputils import read_snp

    obj = _export_object()
    gp = np.ma.array(np.eye(3)[[0, 1, 2, 1]][None], mask=False)
    gp.mask[0, 2:] = True
    obj.calldata_gp = gp
    path = tmp_path / f"masked.{ext}"
    obj.save(path)
    loaded = read_snp(path, fields=["GP"])
    np.testing.assert_allclose(loaded.dosage(), [[0, 1, np.nan, np.nan]])
    np.testing.assert_allclose(obj.dosage(), loaded.dosage())


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_masked_probability_is_missing_after_harmonization(dtype):
    obj = _export_object()
    gp = np.ma.array(np.eye(3, dtype=dtype)[[0, 1, 2, 1]][None], mask=False)
    gp.mask[0, 2, 2] = True
    obj.calldata_gp = gp
    ref = _export_object()
    ref.variants_ref, ref.variants_alt = ref.variants_alt, ref.variants_ref
    aligned = obj.correct_flipped_variants(ref)
    np.testing.assert_allclose(aligned.dosage(), [[2, 1, np.nan, 1]])
    np.testing.assert_allclose(obj.dosage(), [[0, 1, np.nan, 1]])


@pytest.mark.parametrize("ext", ["bed", "pgen", "vcf"])
@pytest.mark.parametrize("options", [{"before": np.nan}, {"before": -9}, {"rename_missing_values": False}])
@pytest.mark.parametrize("hidden", [np.nan, 0, 1])
def test_masked_alleles_are_independent_of_missing_marker(tmp_path, ext, options, hidden):
    from snputils import read_snp
    from snputils.snp.io.write.bed import BEDWriter
    from snputils.snp.io.write.pgen import PGENWriter

    obj = _export_object()
    gt = np.ma.array([[[hidden, 1], [1, hidden], [0, 1], [1, 1]]], mask=False)
    gt.mask[0, 0, 0] = gt.mask[0, 1, 1] = True
    obj.genotypes = gt
    original = gt.copy()
    path = tmp_path / f"partial.{ext}"
    writer = {"bed": BEDWriter, "pgen": PGENWriter, "vcf": VCFWriter}[ext]
    writer(obj, path).write(**options)
    if ext == "vcf":
        fields = path.read_text().splitlines()[-1].replace("|", "/").split("\t")
        assert fields[-4:] == ["./1", "1/.", "0/1", "1/1"]
    else:
        loaded = read_snp(path, genotype_mode="dosage")
        np.testing.assert_array_equal(loaded.genotypes, [[-9, -9, 1, 2]])
    np.testing.assert_array_equal(gt.mask, original.mask)
    np.testing.assert_array_equal(gt.data, original.data)


@pytest.mark.parametrize("seed", [11, 43, 107])
@pytest.mark.parametrize("dtype", [np.float32, np.int8, np.uint8])
def test_random_masked_exports_match_explicit_missing_calls(tmp_path, seed, dtype):
    from snputils import read_snp

    rng = np.random.default_rng(seed)
    n, m = 17, 23
    pairs = rng.integers(0, 2, (n, m, 2)).astype(dtype)
    mask = rng.random(pairs.shape) < 0.18
    expected = pairs.sum(axis=2).astype(float)
    expected[mask.any(axis=2)] = np.nan
    for phased in (False, True):
        calls = np.ma.array(pairs, mask=mask) if phased else np.ma.array(
            pairs.sum(axis=2).astype(dtype), mask=mask.any(axis=2))
        obj = SNPObject(
            genotypes=calls, samples=np.array([f"s{i}" for i in range(m)]),
            variants_id=np.array([f"v{i}" for i in range(n)]), variants_pos=np.arange(1, n + 1),
            variants_ref=np.repeat("A", n), variants_alt=np.repeat("C", n), variants_chrom=np.repeat("1", n),
        )
        for ext in ("bed", "pgen", "bgen", "bcf", "vcf"):
            if ext == "vcf" and not phased:
                continue
            path = tmp_path / f"random_{phased}.{ext}"
            obj.save(path)
            loaded = read_snp(path, genotype_mode="dosage")
            observed = loaded.genotypes.astype(float)
            observed[observed < 0] = np.nan
            np.testing.assert_allclose(observed, expected, err_msg=ext)
            np.testing.assert_array_equal(loaded.samples, obj.samples)
            np.testing.assert_array_equal(loaded.variants_id, obj.variants_id)


@pytest.mark.parametrize("ext", ["bcf", "bed", "pgen"])
@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("dtype", [np.int64, np.float64, str])
def test_custom_missing_and_negative_markers_roundtrip(tmp_path, ext, paired, dtype):
    from snputils import read_snp
    from snputils.snp.io.write.bcf import BCFWriter
    from snputils.snp.io.write.bed import BEDWriter
    from snputils.snp.io.write.pgen import PGENWriter

    obj = _export_object()
    obj.genotypes = np.array([[[0, 1], [9, 9], [-9, -9], [1, 1]]] if paired else [[1, 9, -9, 2]], dtype=dtype)
    path = tmp_path / f"markers.{ext}"
    writer = {"bed": BEDWriter, "pgen": PGENWriter, "bcf": BCFWriter}[ext]
    writer(obj, path).write(before=9)
    loaded = read_snp(path, genotype_mode="dosage")
    np.testing.assert_array_equal(loaded.sample_call_rate(), [1, 0, 0, 1])
    np.testing.assert_array_equal(loaded.genotypes[0, [0, 3]], [1, 2])


@pytest.mark.parametrize("dtype", ["S1", "U1", object])
def test_bed_masked_haploid_padding_with_text_marker(tmp_path, dtype):
    from snputils import read_snp
    from snputils.snp.io.write.bed import BEDWriter

    obj = _export_object()
    gt = np.ma.array([[["1", "0"], ["0", "."], [".", "."], ["0", "1"]]], dtype=dtype, mask=False)
    gt.mask[0, 0, 1] = True
    obj.genotypes = gt
    obj.calldata_ploidy = np.array([[1, 1, 1, 2]])
    path = tmp_path / "haploid.bed"
    BEDWriter(obj, path).write(before=".")
    np.testing.assert_array_equal(read_snp(path, genotype_mode="dosage").genotypes, [[2, 0, -9, 1]])


@pytest.mark.parametrize("gt,kind", [(np.array([[-1]]), "diploid dosage"), (np.array([[[-1, 1]]]), "allele")])
def test_disabled_plink_renaming_requires_native_missing(gt, kind):
    with pytest.raises(ValueError, match=f"Unexpected {kind}"):
        phased_to_hardcalls(gt, rename_missing_values=False, before=-1, after=-9)


@pytest.mark.parametrize("ext", ["bed", "pgen"])
@pytest.mark.parametrize("dtype", [np.int32, float, str])
def test_disabled_plink_renaming_allows_only_unused_haploid_padding(tmp_path, ext, dtype):
    from snputils import read_snp
    from snputils.snp.io.write.bed import BEDWriter
    from snputils.snp.io.write.pgen import PGENWriter

    obj = _export_object()
    calls = np.array([[[1, -1], [0, -1], [-9, -1], [0, 1]]], dtype=dtype)
    obj.genotypes = calls.copy()
    obj.calldata_ploidy = np.array([[1, 1, 1, 2]])
    path = tmp_path / f"haploid.{ext}"
    writer = BEDWriter if ext == "bed" else PGENWriter
    writer(obj, path).write(rename_missing_values=False)
    loaded = read_snp(path, genotype_mode="dosage")
    np.testing.assert_array_equal(loaded.genotypes[0, [0, 1, 3]], [2, 0, 1])
    np.testing.assert_array_equal(loaded.sample_call_rate(), [1, 1, 0, 1])
    np.testing.assert_array_equal(obj.genotypes, calls)

    for sample, allele in [(0, 0), (3, 1)]:
        obj.genotypes = calls.copy()
        obj.genotypes[0, sample, allele] = -1
        with pytest.raises(ValueError, match="Unexpected allele"):
            writer(obj, tmp_path / f"bad{sample}.{ext}").write(rename_missing_values=False)


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("dtype", [np.int64, np.uint64, float, str, object])
def test_bcf_rejects_values_before_narrowing(tmp_path, paired, dtype):
    obj = _export_object()
    raw = np.array([[65536, 65537, 65538, 0]], dtype=dtype)
    obj.genotypes = np.stack([raw, raw], axis=2) if paired else raw
    path = tmp_path / "overflow.bcf"
    with pytest.raises(ValueError, match="dosages|int16"):
        obj.save(path)
    assert not path.exists()


def test_bcf_unmasked_boolean_calls(tmp_path):
    from snputils import read_snp

    obj = _export_object()
    obj.genotypes = np.array([[[0, 0], [0, 1], [1, 0], [1, 1]]], dtype=bool)
    path = tmp_path / "bool.bcf"
    obj.save(path)
    np.testing.assert_array_equal(read_snp(path, genotype_mode="dosage").genotypes, [[0, 1, 1, 2]])


def test_vcf_checks_only_observed_uint64_values(tmp_path):
    obj = _export_object()
    gt = np.ma.zeros((1, 4, 2), dtype=np.uint64)
    gt[0, 0, 0] = np.iinfo(np.uint64).max
    obj.genotypes = gt
    gt[0, 1, 1] = np.ma.masked
    with pytest.raises(ValueError, match="out of range"):
        obj.save(tmp_path / "overflow.vcf")
    gt[0, 0, 0] = np.ma.masked
    path = tmp_path / "masked.vcf"
    obj.save(path)
    assert path.read_text().splitlines()[-1].replace("|", "/").split()[-4:] == ["./0", "0/.", "0/0", "0/0"]


@pytest.mark.parametrize("masked", ["gt", "gp", "partial_gp", "masked_nan"])
@pytest.mark.parametrize("ext", ["bgen", "bcf"])
@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_masked_calls_stay_excluded_across_qc_dosage_and_export(tmp_path, ext, paired, dtype, masked):
    from snputils import read_snp

    obj = _export_object()
    raw = np.array([[[0, 0], [1, 1], [0, 1], [-1, -1]]])
    gt = np.ma.array(raw if paired else raw.sum(axis=2), mask=False)
    gp = np.ma.array(np.eye(3, dtype=dtype)[[[2, 1, 0, 1]]], mask=False)
    gp[0, 0] = [0.75, 0.25, 0]
    if masked == "gt":
        gt.mask[0, 1] = True
    elif masked == "partial_gp":
        gp.mask[0, 1, 1] = True
    else:
        if masked == "masked_nan":
            gp.data[0, 1] = np.nan
        gp.mask[0, 1] = True
    original = gp.copy()
    obj.genotypes = gt
    obj.calldata_gp = gp
    np.testing.assert_array_equal(obj.sample_call_rate(), [1, 0, 1, 1])
    np.testing.assert_allclose(obj.allele_freq(return_counts=True), [[2 / 6], [6]])
    result = obj.differential_missingness(["a", "a", "b", "b"], as_dataframe=True)
    assert result.loc[0, "called_count"] == 3
    assert result.loc[0, "missing_count_a"] == 1
    expected = [[0.25, np.nan, 0, 1]]
    np.testing.assert_allclose(obj._diploid_dosages(), expected)
    np.testing.assert_allclose(obj.dosage("REF"), [[1.75, np.nan, 2, 1]])
    np.testing.assert_allclose(obj.variant_call_rate(), [0.75])
    for source in (obj, obj.to_dosage()):
        np.testing.assert_allclose(source.dosage(), expected)
        np.testing.assert_array_equal(source.sample_call_rate(), [1, 0, 1, 1])
        path = tmp_path / f"mixed.{ext}"
        if ext == "bcf" and source is not obj:
            # BCF GT cannot store a fractional dosage.
            continue
        source.save(path)
        loaded = read_snp(path, fields=["GP"])
        np.testing.assert_allclose(loaded.dosage(), expected, atol=1 / 255)
    np.testing.assert_array_equal(gp.data, original.data)
    np.testing.assert_array_equal(gp.mask, original.mask)
    np.testing.assert_array_equal(gt.data, raw if paired else raw.sum(axis=2))
    assert gt.mask.sum() == (2 if paired else 1) * (masked == "gt")


@pytest.mark.parametrize("method", ["allele_freq", "dosage", "sample_call_rate"])
def test_empty_probability_axis_fails_clearly(method):
    obj = SNPObject(genotypes=np.array([[0, 1]]), calldata_gp=np.empty((1, 2, 0)))
    with pytest.raises(ValueError, match="at least one probability"):
        getattr(obj, method)()


@pytest.mark.parametrize("ext", ["bcf", "bed", "pgen", "vcf"])
@pytest.mark.parametrize("masked", [False, True])
def test_wide_unsigned_missing_marker_is_resolved_before_casting(tmp_path, ext, masked):
    from snputils import read_snp
    from snputils.snp.io.write.bcf import BCFWriter
    from snputils.snp.io.write.bed import BEDWriter
    from snputils.snp.io.write.pgen import PGENWriter

    obj = _export_object()
    marker = np.iinfo(np.uint64).max
    raw = np.array([[[0, 1], [marker, marker], [1, 1], [0, 0]]], dtype=np.uint64)
    gt = np.ma.array(raw.copy(), mask=False) if masked else raw.copy()
    if masked:
        gt.mask[0, 2] = True
    obj.genotypes = gt
    path = tmp_path / f"unsigned.{ext}"
    writer = {"bed": BEDWriter, "pgen": PGENWriter, "bcf": BCFWriter, "vcf": VCFWriter}[ext]
    writer(obj, path).write(before=marker)
    loaded = read_snp(path, genotype_mode="dosage")
    np.testing.assert_array_equal(loaded.sample_call_rate(), [1, 0, int(not masked), 1])
    np.testing.assert_array_equal(np.asarray(gt), raw)
    if masked:
        assert gt.mask.sum() == 2


@pytest.mark.parametrize("ext", ["vcf", "bcf", "bed", "pgen"])
def test_probability_mask_excludes_hard_calls_on_export(tmp_path, ext):
    from snputils import read_snp

    obj = _export_object()
    obj.genotypes = np.array([[[1, 1], [0, 1], [0, 0], [1, 1]]], dtype=np.uint8)
    gp = np.ma.array(np.eye(3)[[[1, 0, 2, 2]]], mask=False)
    gp.mask[0, 0, 2] = True
    gp[0, 1] = np.nan
    obj.calldata_gp = gp
    path = tmp_path / f"excluded.{ext}"
    obj.save(path)
    loaded = read_snp(path, fields=["GT"], genotype_mode="dosage")
    np.testing.assert_array_equal(loaded.sample_call_rate(), [0, 1, 1, 1])
    np.testing.assert_array_equal(loaded.genotypes[0, 1:], [1, 0, 2])
    assert not np.ma.isMaskedArray(obj.genotypes)


@pytest.mark.parametrize("phased", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_probability_mask_is_distinct_from_padding_across_flips_and_export(tmp_path, phased, inplace):
    from snputils import read_bgen

    obj = _export_object()
    obj.genotypes = np.array([[2, 0, 0, 1]])
    gp = np.ma.array(np.full((1, 4, 4 if phased else 3), np.nan), mask=False)
    gp[0, 0] = gp[0, 2] = [1, 0, 1, 0] if phased else [1, 0, 0]
    gp.mask[0, 0, 1] = True
    gp.mask[0, 3] = True
    obj.calldata_gp = gp
    expected = [[np.nan, 0, 0, np.nan]]
    np.testing.assert_allclose(obj.dosage(), expected)
    ref = _export_object()
    ref.variants_ref, ref.variants_alt = ref.variants_alt, ref.variants_ref
    flipped = obj.correct_flipped_variants(ref, inplace=inplace)
    source = obj if inplace else flipped
    for data, dosage in [(source, [[np.nan, 2, 2, np.nan]]), (source.correct_flipped_variants(_export_object()), expected)]:
        np.testing.assert_allclose(data.dosage(), dosage)
        path = tmp_path / "mixed.bgen"
        BGENWriter(data, path).write(phased=phased)
        np.testing.assert_allclose(read_bgen(path).dosage(), dosage)
