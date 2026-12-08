from pathlib import Path

import numpy as np
import pandas as pd

from snputils.ancestry.genobj.local import LocalAncestryObject
from snputils.ancestry.io.local.read import FLAREReader, MSPReader
from snputils.ancestry.io.local.write import (
    AdmixtureMappingPGENWriter,
    AdmixtureMappingVCFWriter,
    MSPWriter,
)
from snputils.ancestry.io.local.write.msp_to_bed import msp_files_to_bed
from snputils.ibd.genobj.ibdobj import IBDObject
from snputils.snp.io.read import PGENReader, VCFReader


def test_msp_and_flare_readers_preserve_negative_missing_calls_and_headerless_msp_writer(tmp_path: Path):
    msp_path = tmp_path / "with_missing.msp"
    msp_path.write_text(
        "#Subpopulation order/codes: AFR=0\tEUR=1\n"
        "#chm\tspos\tepos\tsgpos\tegpos\tn snps\tS1.0\tS1.1\tS2.0\tS2.1\n"
        "1\t1\t100\t0.0\t0.1\t5\t0\t-1\t1\t0\n"
        "1\t101\t200\t0.1\t0.2\t5\t1\t1\t-1\t-1\n",
        encoding="utf-8",
    )
    msp_obj = MSPReader(msp_path).read()
    assert np.issubdtype(msp_obj.lai.dtype, np.signedinteger)
    np.testing.assert_array_equal(msp_obj.lai, [[0, -1, 1, 0], [1, 1, -1, -1]])
    assert msp_obj.n_ancestries == 2

    chunks = list(MSPReader(msp_path).iter_windows(chunk_size=1))
    np.testing.assert_array_equal(np.vstack([c["lai"] for c in chunks]), msp_obj.lai)

    # MSPWriter without ancestry_map still writes the #chm header so MSPReader can roundtrip it
    no_map_obj = LocalAncestryObject(
        haplotypes=["S1.0", "S1.1"],
        lai=np.array([[0, 1], [1, 0]], dtype=np.int8),
        samples=["S1"],
        ancestry_map=None,
        chromosomes=np.array(["1", "1"], dtype=object),
        physical_pos=np.array([[1, 50], [51, 100]], dtype=np.int64),
        centimorgan_pos=np.array([[0.0, 0.1], [0.1, 0.2]], dtype=float),
        window_sizes=np.array([5, 5], dtype=int),
    )
    no_map_path = tmp_path / "no_map.msp"
    MSPWriter(no_map_obj, no_map_path).write()
    reloaded = MSPReader(no_map_path).read()
    np.testing.assert_array_equal(reloaded.lai, no_map_obj.lai)

    # FLAREReader with -1 and '.' missing AN1/AN2
    flare_path = tmp_path / "missing.anc.vcf"
    flare_path.write_text(
        "##fileformat=VCFv4.1\n"
        "##ANCESTRY=<AFR=0,EUR=1>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
        "1\t100\trs1\tA\tG\t.\t.\t.\tGT:AN1:AN2\t0|1:0:-1\n"
        "1\t200\trs2\tC\tT\t.\t.\t.\tGT:AN1:AN2\t1|1:.:1\n",
        encoding="utf-8",
    )
    flare_obj = FLAREReader(flare_path).read()
    np.testing.assert_array_equal(flare_obj.lai, [[0, -1], [-1, 1]])


def test_msp_to_bed_splits_across_chromosomes_and_fills_chr_prefixed_contigs(tmp_path: Path):
    msp_path = tmp_path / "multi_chr.msp"
    msp_path.write_text(
        "#Subpopulation order/codes: AFR=0\tEUR=1\n"
        "#chm\tspos\tepos\tsgpos\tegpos\tn snps\tS1.0\tS1.1\n"
        "chr1\t1000\t2000\t0.0\t0.1\t5\t0\t1\n"
        "chr2\t500\t1500\t0.0\t0.1\t5\t0\t1\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "bed_out"
    files = msp_files_to_bed(
        [str(msp_path)],
        num_labels=2,
        root=str(out_dir),
        build="hg38",
        fill_empty=True,
    )
    assert len(files) == 1
    bed_df = pd.read_csv(files[0], sep="\t", comment="#", header=None)
    # Two chromosomes, each with copy 1 and copy 2 plus leading and trailing grey fillers -> 12 rows
    assert set(bed_df[0].tolist()) == {"chr1", "chr2"}
    assert len(bed_df) == 12


def test_admixture_mapping_writers_align_haplotypes_and_propagate_missing_lai(tmp_path: Path):
    # Haplotypes out of order relative to samples=["S1", "S2", "S3"], with a missing (-1) haplotype
    laiobj = LocalAncestryObject(
        haplotypes=["S2.1", "S1.0", "S3.0", "S2.0", "S3.1", "S1.1"],
        samples=["S1", "S2", "S3"],
        lai=np.array([[1, 0, 1, 1, 0, -1]], dtype=np.int16),
        ancestry_map={"0": "AFR", "1": "EUR"},
        chromosomes=np.array(["1"], dtype=object),
        physical_pos=np.array([[100, 200]], dtype=np.int64),
    )

    pgen_prefix = tmp_path / "adm"
    AdmixtureMappingPGENWriter(laiobj, pgen_prefix).write()
    pgen_eur = PGENReader(tmp_path / "adm_EUR").read(genotype_mode="phased")
    assert pgen_eur.samples.tolist() == ["S1", "S2", "S3"]
    # S1 has a missing haplotype -> diploid missing [-9, -9] in PGEN; S2: (1, 1); S3: (1, 0)
    np.testing.assert_array_equal(pgen_eur.genotypes, [[[-9, -9], [1, 1], [1, 0]]])

    vcf_base = tmp_path / "adm.vcf"
    AdmixtureMappingVCFWriter(laiobj, vcf_base).write()
    vcf_eur = VCFReader(tmp_path / "adm_EUR.vcf").read(genotype_mode="phased")
    assert vcf_eur.samples.tolist() == ["S1", "S2", "S3"]
    np.testing.assert_array_equal(vcf_eur.genotypes, [[[0, -1], [1, 1], [1, 0]]])


def test_ibd_restrict_to_ancestry_supports_name_lookup_chr_prefix_and_point_markers():
    # Point-marker LAI (FLARE-style [pos, pos]) with chr-prefixed chromosome and named ancestry_map
    laiobj = LocalAncestryObject(
        haplotypes=["A.0", "A.1", "B.0", "B.1"],
        samples=["A", "B"],
        lai=np.array(
            [
                [1, 0, 1, 0],
                [1, 0, 1, 0],
                [1, 0, 1, 0],
                [0, 0, 0, 0],
            ],
            dtype=np.uint8,
        ),
        ancestry_map={"0": "AFR", "1": "EUR"},
        chromosomes=np.array(["chr1", "chr1", "chr1", "chr1"], dtype=object),
        physical_pos=np.array([[100, 100], [500, 500], [900, 900], [1300, 1300]], dtype=np.int64),
    )
    ibd = IBDObject(
        sample_id_1=np.array(["A"], dtype=object),
        haplotype_id_1=np.array([1], dtype=int),
        sample_id_2=np.array(["B"], dtype=object),
        haplotype_id_2=np.array([1], dtype=int),
        chrom=np.array(["1"], dtype=object),
        start=np.array([100], dtype=int),
        end=np.array([1300], dtype=int),
        length_cm=np.array([3.0], dtype=float),
    )

    restricted = ibd.restrict_to_ancestry(laiobj=laiobj, ancestry="EUR", method="clip")
    assert restricted.n_segments == 1
    assert restricted.start.tolist() == [100]
    assert restricted.end.tolist() == [900]
    assert restricted.length_cm[0] > 1.5
