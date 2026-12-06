import numpy as np
import pandas as pd
import pytest

from snputils.snp.genobj.snpobj import SNPObject
from snputils.snp.io.read.bed import BEDReader
from snputils.snp.io.write import bed as bed_writer
from snputils.snp.io.write.bed import BEDWriter


def _dosage_snpobj(genotypes: np.ndarray) -> SNPObject:
    n_snps, n_samples = genotypes.shape
    return SNPObject(
        genotypes=genotypes,
        samples=np.array([f"s{i}" for i in range(n_samples)]),
        variants_ref=np.array(["A"] * n_snps, dtype=object),
        variants_alt=np.array(["G"] * n_snps, dtype=object),
        variants_chrom=np.array(["1"] * n_snps, dtype=object),
        variants_id=np.array([f"v{i}" for i in range(n_snps)], dtype=object),
        variants_pos=np.arange(1, n_snps + 1),
    )


def test_bed_writer_packs_partial_bytes_and_missing_calls(tmp_path):
    snpobj = _dosage_snpobj(np.array([[0, 1, 2, -1, 0], [2, -1, 1, 0, 1]], dtype=np.int8))

    BEDWriter(snpobj, tmp_path / "partial").write()

    bed_bytes = (tmp_path / "partial.bed").read_bytes()
    assert bed_bytes == bytes([0x6C, 0x1B, 0x01, 0x4B, 0x03, 0xE4, 0x02])
    observed = BEDReader(tmp_path / "partial.bed").read(genotype_mode="dosage")
    np.testing.assert_array_equal(observed.genotypes, np.where(snpobj.genotypes < 0, -9, snpobj.genotypes))


def test_bed_writer_output_does_not_depend_on_block_size(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    genotypes = rng.integers(-1, 3, size=(37, 11)).astype(np.int8)
    snpobj = _dosage_snpobj(genotypes)

    BEDWriter(snpobj, tmp_path / "one_block").write()
    monkeypatch.setattr(bed_writer, "_BED_BLOCK_BYTES", 13)
    BEDWriter(snpobj, tmp_path / "many_blocks").write()

    assert (tmp_path / "many_blocks.bed").read_bytes() == (tmp_path / "one_block.bed").read_bytes()


def test_bed_writer_rejects_invalid_hardcalls_before_opening_bed_file(tmp_path, monkeypatch):
    genotypes = np.zeros((10, 5), dtype=np.int8)
    genotypes[8, 3] = -1
    snpobj = _dosage_snpobj(genotypes)
    monkeypatch.setattr(bed_writer, "_BED_BLOCK_BYTES", 13)
    bed_path = tmp_path / "invalid.bed"

    with pytest.raises(ValueError, match="Unexpected diploid dosage -1"):
        BEDWriter(snpobj, bed_path).write(rename_missing_values=False)

    assert not bed_path.exists()


@pytest.mark.parametrize("filename", ["toy", "toy.filtered", "toy.filtered.bed"])
def test_bed_writer_roundtrips_summed_genotypes_and_plink_sample_metadata(tmp_path, filename):
    bed_path = tmp_path / ("toy.bed" if filename == "toy" else "toy.filtered.bed")
    snpobj = SNPObject(
        genotypes=np.array([[0, 1, 2], [1, 0, 2]], dtype=np.int8),
        samples=np.array(["s1", "s2", "s3"]),
        sample_fid=np.array(["P1", "P1", "P2"]),
        sample_sex=np.array(["M", "F", "unknown"]),
        variants_ref=np.array(["A", "C"], dtype=object),
        variants_alt=np.array(["G", "T"], dtype=object),
        variants_chrom=np.array(["1", "1"], dtype=object),
        variants_cm=np.array([0.125, 1.5]),
        variants_id=np.array(["v1", "v2"], dtype=object),
        variants_pos=np.array([10, 20]),
    )

    BEDWriter(snpobj, tmp_path / filename).write(
        rename_missing_values=False,
        sample_phenotype=["case", "control", "case"],
    )

    observed = BEDReader(bed_path).read(genotype_mode="dosage")
    np.testing.assert_array_equal(observed.genotypes, snpobj.genotypes)
    np.testing.assert_array_equal(observed.samples, snpobj.samples)
    np.testing.assert_array_equal(observed.sample_fid, snpobj.sample_fid)
    np.testing.assert_array_equal(observed.sample_sex, np.array(["1", "2", "0"]))
    np.testing.assert_allclose(observed.variants_cm, snpobj.variants_cm)

    bed_bytes = bed_path.read_bytes()
    assert bed_bytes == bytes([0x6C, 0x1B, 0x01, 0x0B, 0x0E])
    assert len(bed_bytes) == 3 + snpobj.n_snps * ((len(snpobj.samples) + 3) // 4)

    fam = pd.read_csv(
        bed_path.with_suffix(".fam"),
        sep="\t",
        header=None,
        names=["fid", "iid", "father", "mother", "sex", "phenotype"],
        dtype=str,
    )
    assert fam["fid"].tolist() == ["P1", "P1", "P2"]
    assert fam["sex"].tolist() == ["1", "2", "0"]
    assert fam["phenotype"].tolist() == ["case", "control", "case"]

    bim = pd.read_csv(
        bed_path.with_suffix(".bim"),
        sep="\t",
        header=None,
        names=["chrom", "id", "cm", "pos", "alt", "ref"],
    )
    assert bim["cm"].tolist() == [0.125, 1.5]
