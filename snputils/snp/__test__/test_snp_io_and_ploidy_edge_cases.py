from pathlib import Path

import numpy as np
import pygrgl as pyg
import pytest

from snputils.ancestry.genobj.local import LocalAncestryObject
from snputils.snp import sex_check
from snputils.snp.genobj.grgobj import GRGObject
from snputils.snp.genobj.snpobj import SNPObject
from snputils.snp.io.read import BCFReader, BEDReader, BGENReader, PGENReader, _pgenlib
from snputils.snp.io.read.vcf import VCFReader, VCFReaderPolars
from snputils.snp.io.write import BCFWriter, BEDWriter, BGENWriter, PGENWriter, VCFWriter
from snputils.stats import allele_freq_stream


def test_readers_preserve_requested_sample_order_and_numpy_indices(tmp_path: Path):
    samples = np.array(["S0", "S1", "S2", "S3"], dtype=object)
    gt = np.array(
        [
            [[0, 0], [0, 1], [1, 1], [1, 0]],
            [[1, 1], [0, 0], [0, 1], [0, 0]],
        ],
        dtype=np.int8,
    )
    base = SNPObject(
        genotypes=gt,
        samples=samples,
        variants_chrom=np.array(["1", "1"], dtype=object),
        variants_pos=np.array([100, 200], dtype=np.int64),
        variants_id=np.array(["rs1", "rs2"], dtype=object),
        variants_ref=np.array(["A", "C"], dtype=object),
        variants_alt=np.array(["G", "T"], dtype=object),
    )

    vcf_path = tmp_path / "order.vcf"
    bed_path = tmp_path / "order"
    pgen_path = tmp_path / "order_pgen"
    bgen_path = tmp_path / "order.bgen"
    VCFWriter(base, vcf_path).write()
    BEDWriter(base, str(bed_path)).write()
    PGENWriter(base, str(pgen_path)).write()
    BGENWriter(base, bgen_path).write(phased=True)

    requested = ["S2", "S0"]
    expected_dosage = np.array([[2, 0], [1, 2]], dtype=np.int8)

    for obj in [
        VCFReader(vcf_path).read(samples=requested, genotype_mode="dosage"),
        VCFReaderPolars(vcf_path).read(samples=requested, genotype_mode="dosage"),
        BEDReader(bed_path).read(sample_ids=requested, genotype_mode="dosage"),
        PGENReader(pgen_path).read(sample_ids=requested, genotype_mode="dosage"),
        BGENReader(bgen_path).read(sample_ids=requested, genotype_mode="dosage"),
    ]:
        assert obj.samples.tolist() == requested
        np.testing.assert_allclose(obj.genotypes, expected_dosage, atol=1 / 255)

    np_idx_obj = VCFReader(vcf_path).read(samples=np.array([2, 0], dtype=np.int64), genotype_mode="dosage")
    assert np_idx_obj.samples.tolist() == requested
    np.testing.assert_array_equal(np_idx_obj.genotypes, expected_dosage)

    with pytest.raises(ValueError, match="not found"):
        BEDReader(bed_path).read(sample_ids=["UNKNOWN"])
    with pytest.raises(ValueError, match="not found"):
        VCFReader(vcf_path).read(samples=["UNKNOWN"])


def test_bgen_sample_file_uses_id2_and_overrides_embedded_ids(tmp_path: Path):
    base = SNPObject(
        genotypes=np.array([[[0, 1], [1, 1], [0, 0], [1, 0]]], dtype=np.int8),
        samples=np.array(["EMBED_0", "EMBED_1", "EMBED_2", "EMBED_3"], dtype=object),
        variants_chrom=np.array(["1"], dtype=object),
        variants_pos=np.array([100], dtype=np.int64),
        variants_id=np.array(["rs1"], dtype=object),
        variants_ref=np.array(["A"], dtype=object),
        variants_alt=np.array(["G"], dtype=object),
    )
    bgen_path = tmp_path / "with_embedded.bgen"
    BGENWriter(base, bgen_path).write(phased=True)

    # Oxford sample-v1 header layout (ID_1 ID_2 missing sex)
    sample_v1 = tmp_path / "oxford_v1.sample"
    sample_v1.write_text(
        "ID_1 ID_2 missing sex\n"
        "0 0 0 D\n"
        "0 HG00096 0 1\n"
        "0 HG00097 0 2\n"
        "0 HG00099 0 2\n"
        "0 HG00100 0 2\n",
        encoding="utf-8",
    )
    loaded_v1 = BGENReader(bgen_path).read(sample_path=sample_v1)
    assert loaded_v1.samples.tolist() == ["HG00096", "HG00097", "HG00099", "HG00100"]

    # Oxford sample-v2 / PLINK 2 sample-v2 header layout (ID missing sex)
    sample_v2 = tmp_path / "oxford_v2.sample"
    sample_v2.write_text(
        "ID missing sex\n"
        "0 0 D\n"
        "HG00096 0 1\n"
        "HG00097 0 2\n"
        "HG00099 0 2\n"
        "HG00100 0 2\n",
        encoding="utf-8",
    )
    loaded_v2 = BGENReader(bgen_path).read(sample_path=sample_v2)
    assert loaded_v2.samples.tolist() == ["HG00096", "HG00097", "HG00099", "HG00100"]


def test_pgenlib_widens_multiallelic_phased_alleles_above_127(monkeypatch):
    class _WideFakePgenReader:
        def __init__(self, alleles: np.ndarray):
            self._alleles = alleles

        def read_alleles_range(self, start: int, stop: int, out: np.ndarray) -> None:
            out[:] = self._alleles[start:stop]

    alleles = np.array([[0, 1, 130, 200], [2, 3, 127, 128]], dtype=np.int32)
    variant_idxs = np.array([0, 1], dtype=np.uint32)

    out_full = _pgenlib.read_phased_alleles(_WideFakePgenReader(alleles), variant_idxs, 2, 2)
    assert out_full.dtype == np.int16
    np.testing.assert_array_equal(out_full, alleles.reshape(2, 2, 2))

    monkeypatch.setattr(_pgenlib, "PHASED_ALLELE_FULL_READ_BYTES", 1)
    out_chunked = _pgenlib.read_phased_alleles(_WideFakePgenReader(alleles), variant_idxs, 2, 2)
    assert out_chunked.dtype == np.int16
    np.testing.assert_array_equal(out_chunked, alleles.reshape(2, 2, 2))

    narrow = np.empty((2, 2, 2), dtype=np.int8)
    with pytest.raises(OverflowError):
        _pgenlib.read_phased_alleles_into(_WideFakePgenReader(alleles), variant_idxs, narrow)


def test_chrx_numeric_23_and_phased_haploid_roundtrips(tmp_path: Path):
    vcf_path = tmp_path / "chr23.vcf"
    vcf_path.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tM1\tF1\n"
        "23\t3000000\trsX1\tA\tG\t.\tPASS\t.\tGT\t1\t0|1\n"
        "23\t3000100\trsX2\tC\tT\t.\tPASS\t.\tGT\t0\t1|1\n"
        "23\t3000200\trsX3\tG\tA\t.\tPASS\t.\tGT\t1\t0|1\n",
        encoding="utf-8",
    )

    dosage_vcf = VCFReader(vcf_path).read(genotype_mode="dosage")
    np.testing.assert_array_equal(dosage_vcf.genotypes, [[1, 1], [0, 2], [1, 1]])
    np.testing.assert_array_equal(dosage_vcf.calldata_ploidy, [[1, 2], [1, 2], [1, 2]])

    phased_vcf = VCFReader(vcf_path).read(genotype_mode="phased")
    np.testing.assert_allclose(phased_vcf.dosage("ALT"), [[1.0, 1.0], [0.0, 2.0], [1.0, 1.0]])
    np.testing.assert_allclose(phased_vcf.dosage("REF"), [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(phased_vcf.sample_call_rate(), [1.0, 1.0])

    converted = phased_vcf.to_dosage()
    np.testing.assert_array_equal(converted.calldata_ploidy, [[1, 2], [1, 2], [1, 2]])
    sex_df = sex_check(converted, low_information_threshold=0)
    assert sex_df.set_index("sample")["inferred_sex"].to_dict() == {"M1": "male", "F1": "female"}

    bed_prefix = tmp_path / "chr23_bed"
    BEDWriter(phased_vcf, str(bed_prefix)).write()
    bed_loaded = BEDReader(bed_prefix).read(genotype_mode="dosage")
    np.testing.assert_array_equal(bed_loaded.genotypes, [[2, 1], [0, 2], [2, 1]])

    pgen_prefix = tmp_path / "chr23_pgen"
    PGENWriter(phased_vcf, str(pgen_prefix)).write()
    pgen_loaded = PGENReader(pgen_prefix).read(genotype_mode="dosage")
    np.testing.assert_array_equal(pgen_loaded.genotypes, [[2, 1], [0, 2], [2, 1]])

    bgen_path = tmp_path / "chr23.bgen"
    BGENWriter(phased_vcf, bgen_path).write(phased=False)
    bgen_loaded = BGENReader(bgen_path).read(genotype_mode="dosage")
    np.testing.assert_allclose(bgen_loaded.genotypes, [[1.0, 1.0], [0.0, 2.0], [1.0, 1.0]])
    np.testing.assert_array_equal(bgen_loaded.calldata_ploidy, [[1, 2], [1, 2], [1, 2]])


@pytest.mark.parametrize("reader_cls", [VCFReader, VCFReaderPolars])
def test_chrx_phased_distinguishes_haploid_call_from_partial_missing_diploid_through_exports(
    tmp_path: Path, reader_cls
):
    vcf_path = tmp_path / "chrx_partial.vcf"
    vcf_path.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tHAP_1\tPARTIAL_1\tDIP_HET\n"
        "X\t3000500\trsX_mix\tA\tG\t.\tPASS\t.\tGT\t1\t1|.\t0|1\n",
        encoding="utf-8",
    )

    phased = reader_cls(vcf_path).read(genotype_mode="phased")
    np.testing.assert_array_equal(phased.genotypes, [[[1, -1], [1, -1], [0, 1]]])
    np.testing.assert_array_equal(phased.calldata_ploidy, [[1, 2, 2]])
    np.testing.assert_allclose(phased.dosage("ALT"), [[1.0, -1.0, 1.0]])
    np.testing.assert_allclose(phased.dosage("REF"), [[0.0, -1.0, 1.0]])
    np.testing.assert_allclose(phased.sample_call_rate(), [1.0, 0.0, 1.0])

    tag = reader_cls.__name__.lower()
    bed_prefix = tmp_path / f"chrx_mix_bed_{tag}"
    BEDWriter(phased, str(bed_prefix)).write()
    bed_obs = BEDReader(bed_prefix).read(genotype_mode="dosage")
    np.testing.assert_array_equal(bed_obs.genotypes, [[2, -1, 1]])

    pgen_prefix = tmp_path / f"chrx_mix_pgen_{tag}"
    PGENWriter(phased, str(pgen_prefix)).write()
    pgen_obs = PGENReader(pgen_prefix).read(genotype_mode="dosage")
    assert pgen_obs.genotypes[0, 0] == 2
    assert pgen_obs.genotypes[0, 1] < 0
    assert pgen_obs.genotypes[0, 2] == 1

    for phased_flag in (False, True):
        bgen_out = tmp_path / f"chrx_mix_{tag}_{int(phased_flag)}.bgen"
        BGENWriter(phased, bgen_out).write(phased=phased_flag)
        bgen_obs = BGENReader(bgen_out).read(genotype_mode="dosage")
        assert np.isclose(bgen_obs.genotypes[0, 0], 1.0)
        assert np.isnan(bgen_obs.genotypes[0, 1])
        assert np.isclose(bgen_obs.genotypes[0, 2], 1.0)
        np.testing.assert_array_equal(bgen_obs.calldata_ploidy, [[1, 2, 2]])

    bcf_out = tmp_path / f"chrx_mix_{tag}.bcf"
    BCFWriter(phased, bcf_out, phased=True).write()
    bcf_phased = BCFReader(bcf_out).read(genotype_mode="phased")
    np.testing.assert_array_equal(bcf_phased.genotypes, [[[1, -1], [1, -1], [0, 1]]])
    np.testing.assert_array_equal(bcf_phased.calldata_ploidy, [[1, 2, 2]])


def test_snpobject_2d_lai_filter_concat_shuffle_and_window_conversion(tmp_path: Path):
    snp_2d_lai = SNPObject(
        genotypes=np.zeros((2, 3, 2), dtype=np.int8),
        samples=np.array(["S0", "S1", "S2"], dtype=object),
        variants_chrom=np.array(["chr1", "chr1"], dtype=object),
        variants_pos=np.array([100, 200], dtype=np.int64),
        calldata_lai=np.array([[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]], dtype=np.int16),
    )
    sub = snp_2d_lai.filter_samples(samples=["S0", "S2"], reorder=False)
    assert sub.samples.tolist() == ["S0", "S2"]
    np.testing.assert_array_equal(sub.calldata_lai, [[0, 1, 4, 5], [5, 4, 1, 0]])

    # Window conversion with chr1 vs 1, unnamed samples, and MaskedArray LAI
    masked_lai = np.ma.array(
        [[0, 1], [0, 1]],
        mask=[[True, False], [False, False]],
    )
    unnamed = SNPObject(
        variants_chrom=np.array(["chr1", "chr1"], dtype=object),
        variants_pos=np.array([100, 200], dtype=np.int64),
        calldata_lai=masked_lai,
    )
    win = unnamed.convert_to_window_level(
        physical_pos=np.array([[50, 250]], dtype=np.int64),
        chromosomes=np.array(["1"], dtype=object),
    )
    np.testing.assert_array_equal(win.lai, [[0, 1]])
    assert win.haplotypes == ["sample_0.0", "sample_0.1"]

    # VCFReader empty placeholder arrays survive concat and shuffle_variants
    vcf_path = tmp_path / "minimal.vcf"
    vcf_path.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\n"
        "1\t10\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\n"
        "1\t20\t.\tC\tT\t.\tPASS\t.\tGT\t1|1\n",
        encoding="utf-8",
    )
    v_read = VCFReader(vcf_path).read(fields=["#CHROM", "POS"], genotype_mode="phased")
    merged = v_read.concat(v_read)
    assert merged.n_snps == 4
    assert merged.variants_info is None
    shuffled = v_read.shuffle_variants()
    assert shuffled.n_snps == 2


def test_allele_freq_does_not_mutate_calldata_lai_and_nan_lai_converts_to_missing():
    gt = np.array([[[1, 0], [0, 1]], [[1, 1], [0, 0]]], dtype=np.int8)
    snp = SNPObject(
        genotypes=gt,
        samples=np.array(["S0", "S1"], dtype=object),
        variants_chrom=np.array(["1", "1"], dtype=object),
        variants_pos=np.array([10, 20], dtype=np.int64),
    )
    lai_a = LocalAncestryObject(
        haplotypes=["S0.0", "S0.1", "S1.0", "S1.1"],
        samples=["S0", "S1"],
        lai=np.array([[1.0, 0.0, 0.0, np.nan]], dtype=float),
        chromosomes=np.array(["1"], dtype=object),
        physical_pos=np.array([[1, 100]], dtype=np.int64),
    )
    lai_b = LocalAncestryObject(
        haplotypes=["S0.0", "S0.1", "S1.0", "S1.1"],
        samples=["S0", "S1"],
        lai=np.array([[0.0, 1.0, 0.0, 0.0]], dtype=float),
        chromosomes=np.array(["1"], dtype=object),
        physical_pos=np.array([[1, 100]], dtype=np.int64),
    )

    # NaN must not convert to ancestry 0
    freq_a0, counts_a0 = snp.allele_freq(ancestry=0, laiobj=lai_a, return_counts=True)
    assert snp.calldata_lai is None
    np.testing.assert_array_equal(counts_a0, [2, 2])
    np.testing.assert_allclose(freq_a0, [0.0, 0.5])

    # Passing a second laiobj uses lai_b rather than cached calldata_lai
    freq_a1 = snp.allele_freq(ancestry=1, laiobj=lai_a)
    freq_b1 = snp.allele_freq(ancestry=1, laiobj=lai_b)
    np.testing.assert_allclose(freq_a1, [1.0, 1.0])
    np.testing.assert_allclose(freq_b1, [0.0, 1.0])

    stream_b1 = allele_freq_stream(snp, ancestry=1, laiobj=lai_b, chunk_size=1)
    assert snp.calldata_lai is None
    np.testing.assert_allclose(stream_b1, freq_b1)


def test_grg_haploid_ploidy_and_missing_data_handling():
    # Haploid GRG (ploidy=1) records calldata_ploidy=1 in dosage mode
    haploid_grg = pyg.MutableGRG(4, 1, True)
    root = haploid_grg.make_node()
    for s in range(4):
        haploid_grg.connect(root, s)
    haploid_grg.add_mutation(pyg.Mutation(100.0, "G", "A", 0.0), 0)
    haploid_snp = GRGObject(genotypes=haploid_grg).to_snpobject(genotype_mode="dosage", chrom="X")
    assert haploid_snp.genotypes.shape == (1, 4)
    np.testing.assert_array_equal(haploid_snp.calldata_ploidy, [[1, 1, 1, 1]])
    np.testing.assert_allclose(haploid_snp.allele_freq(), [0.25])

    # Diploid GRG with a missingness node
    miss_grg = pyg.MutableGRG(4, 2, True)
    mut_node = miss_grg.make_node()
    miss_node = miss_grg.make_node()
    miss_grg.connect(mut_node, 0)
    miss_grg.connect(miss_node, 2)
    miss_grg.connect(miss_node, 3)
    miss_grg.add_mutation(pyg.Mutation(200.0, "T", "C", 0.0), mut_node, miss_node)

    grg_obj = GRGObject(genotypes=miss_grg)
    np.testing.assert_allclose(grg_obj.allele_freq(), [0.5])

    phased_snp = grg_obj.to_snpobject(genotype_mode="phased")
    np.testing.assert_array_equal(phased_snp.genotypes, [[[1, 0], [-1, -1]]])
    dosage_snp = grg_obj.to_snpobject(genotype_mode="dosage")
    np.testing.assert_array_equal(dosage_snp.genotypes, [[1, -1]])


def test_bcf_phased_multithreaded_and_vcf_writer_preserve_haploid_ploidy(tmp_path: Path, monkeypatch):
    from snputils.snp.io.read import pgen as pgen_mod

    for chrom in ("X", "1"):
        phased = SNPObject(
            genotypes=np.array([[[1, -1], [0, 1]], [[0, -1], [1, 1]]], dtype=np.int8),
            calldata_ploidy=np.array([[1, 2], [1, 2]], dtype=np.uint8),
            samples=np.array(["M1", "F1"], dtype=object),
            variants_chrom=np.array([chrom, chrom], dtype=object),
            variants_pos=np.array([100, 200], dtype=np.int64),
            variants_id=np.array(["rs1", "rs2"], dtype=object),
            variants_ref=np.array(["A", "C"], dtype=object),
            variants_alt=np.array(["G", "T"], dtype=object),
        )
        bcf_path = tmp_path / f"hap_{chrom}.bcf"
        BCFWriter(phased, bcf_path, phased=True).write()
        for kwargs in (
            {"genotype_mode": "phased"},
            {"fields": ["GT"], "genotype_mode": "phased", "threads": 1},
            {"fields": ["GT"], "genotype_mode": "phased", "threads": 2},
        ):
            loaded = BCFReader(bcf_path).read(**kwargs)
            np.testing.assert_array_equal(loaded.genotypes, phased.genotypes)
            np.testing.assert_array_equal(loaded.calldata_ploidy, [[1, 2], [1, 2]])
            np.testing.assert_allclose(loaded.sample_call_rate(), [1.0, 1.0])

        for suffix in (".vcf", ".vcf.gz"):
            vcf_path = tmp_path / f"hap_{chrom}{suffix}"
            VCFWriter(phased, vcf_path, phased=True).write()
            reloaded = VCFReader(vcf_path).read(genotype_mode="phased")
            np.testing.assert_array_equal(reloaded.genotypes, phased.genotypes)
            np.testing.assert_array_equal(reloaded.calldata_ploidy, [[1, 2], [1, 2]])

    bad_ploidy = SNPObject(
        genotypes=np.array([[[1, 0]]], dtype=np.int8),
        calldata_ploidy=np.array([[1]], dtype=np.uint8),
        samples=np.array(["M1"], dtype=object),
        variants_chrom=np.array(["X"], dtype=object),
        variants_pos=np.array([100], dtype=np.int64),
        variants_id=np.array(["rs1"], dtype=object),
        variants_ref=np.array(["A"], dtype=object),
        variants_alt=np.array(["G"], dtype=object),
    )
    with pytest.raises(ValueError, match="incompatible with its recorded ploidy"):
        VCFWriter(bad_ploidy, tmp_path / "bad.vcf").write()

    # PGENReader non-diploid single-allele haploid tuple stores copy-count 1 with ploidy 1
    pgen_prefix = tmp_path / "pgen_chrx"
    base_pgen = SNPObject(
        genotypes=np.array([[[0, 1], [0, 1]]], dtype=np.int8),
        samples=np.array(["M1", "F1"], dtype=object),
        variants_chrom=np.array(["X"], dtype=object),
        variants_pos=np.array([100], dtype=np.int64),
        variants_id=np.array(["rs1"], dtype=object),
        variants_ref=np.array(["A"], dtype=object),
        variants_alt=np.array(["G"], dtype=object),
    )
    PGENWriter(base_pgen, str(pgen_prefix)).write()
    monkeypatch.setattr(
        pgen_mod,
        "read_phased_alleles",
        lambda *args, **kwargs: np.array([[[1, -9], [0, 1]]], dtype=np.int8),
    )
    pgen_obs = PGENReader(pgen_prefix).read(genotype_mode="dosage")
    np.testing.assert_array_equal(pgen_obs.genotypes, [[1, 1]])
    np.testing.assert_array_equal(pgen_obs.calldata_ploidy, [[1, 2]])
    np.testing.assert_allclose(pgen_obs.allele_freq(), [2 / 3])


def test_snpobject_qc_methods_respect_calldata_ploidy_across_3d_and_2d():
    phased = SNPObject(
        genotypes=np.array(
            [
                [[0, -1], [1, -1], [1, 1], [0, 1]],
                [[1, -1], [0, -1], [0, 1], [1, 1]],
                [[0, -1], [1, -1], [0, 0], [1, 1]],
                [[1, -1], [1, -1], [0, 1], [0, 1]],
                [[0, -1], [0, -1], [1, 1], [0, 0]],
            ],
            dtype=np.int8,
        ),
        calldata_ploidy=np.array([[1, 1, 2, 2]] * 5, dtype=np.uint8),
        samples=np.array(["M0", "M1", "F0", "F1"]),
    )
    dosage = phased.to_dosage()

    assert phased.filter_complete_genotypes(inplace=False).n_snps == 5
    assert dosage.filter_complete_genotypes(inplace=False).n_snps == 5
    np.testing.assert_allclose(
        phased.sample_heterozygosity(),
        dosage.sample_heterozygosity(),
        equal_nan=True,
    )
    assert np.all(np.isnan(dosage.sample_heterozygosity()[:2]))
    np.testing.assert_allclose(phased.hwe_pvalue(), dosage.hwe_pvalue(), equal_nan=True)
    np.testing.assert_array_equal(
        phased.ld_prune_mask(window_size=3, step_size=1),
        dosage.ld_prune_mask(window_size=3, step_size=1),
    )
    np.testing.assert_allclose(phased.relatedness(), dosage.relatedness(), equal_nan=True)
