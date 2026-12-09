from pathlib import Path

import numpy as np
import pandas as pd

from snputils.ancestry.genobj.local import LocalAncestryObject
from snputils.processing._utils.gen_tools import process_snpobj
from snputils.processing._utils.mds_distance import build_overlap, mean_impute, remove_individuals
from snputils.processing.maasmds import maasMDS
from snputils.processing.mdpca import mdPCA
from snputils.snp.genobj.snpobj import SNPObject


def test_build_overlap_and_maasmds_align_permuted_variant_orders(tmp_path: Path):
    arr1_ids = ["rs1", "rs2", "rs3", "rs4"]
    arr2_ids = ["rs4", "rs2", "rs1", "rs5"]
    mat1 = np.array([[0.0], [1.0], [0.5], [2.0]])
    mat2 = np.array([[2.0], [1.0], [0.0], [9.0]])

    sub1, sub2 = build_overlap(["rs4", "rs1", "rs2"], arr1_ids, arr2_ids, mat1, mat2)
    np.testing.assert_array_equal(sub1, sub2)

    # End-to-end maasMDS invariance when array 2's SNP order is permuted
    def _snp(samples, vids, gt_2d):
        gt_2d = np.asarray(gt_2d, dtype=np.int8)
        return SNPObject(
            genotypes=np.repeat(gt_2d[:, :, None], 2, axis=2),
            samples=np.asarray(samples, dtype=object),
            variants_id=np.asarray(vids, dtype=object),
            variants_pos=np.arange(100, 100 + len(vids), dtype=np.int64),
            variants_chrom=np.full(len(vids), "1", dtype=object),
            variants_ref=np.full(len(vids), "A", dtype=object),
            variants_alt=np.full(len(vids), "G", dtype=object),
        )

    def _lai(samples):
        return LocalAncestryObject(
            haplotypes=[f"{s}.{p}" for s in samples for p in (0, 1)],
            lai=np.zeros((1, len(samples) * 2), dtype=np.int16),
            samples=list(samples),
            ancestry_map={"0": "Target"},
            chromosomes=np.array(["1"], dtype=object),
            physical_pos=np.array([[1, 1000]], dtype=np.int64),
        )

    a1 = _snp(["A1", "A2", "A3"], ["rs1", "rs2", "rs3", "rs4"], [[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0]])
    b_gt = np.array([[0, 1, 1], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.int8)
    b_ids = ["rs1", "rs2", "rs3", "rs4"]
    perm = [3, 1, 2, 0]
    a2_ordered = _snp(["B1", "B2", "B3"], b_ids, b_gt)
    a2_permuted = _snp(["B1", "B2", "B3"], [b_ids[i] for i in perm], b_gt[perm])

    labels_path = tmp_path / "labels.tsv"
    pd.DataFrame(
        [("A1", "P1"), ("A2", "P2"), ("A3", "P1"), ("B1", "P2"), ("B2", "P1"), ("B3", "P2")],
        columns=["indID", "label"],
    ).to_csv(labels_path, sep="\t", index=False)

    laiobjs = [_lai(["A1", "A2", "A3"]), _lai(["B1", "B2", "B3"])]
    m_ord = maasMDS(
        snpobj=[a1, a2_ordered],
        laiobj=laiobjs,
        labels_file=str(labels_path),
        ancestry=0,
        average_haplotypes=True,
        min_percent_snps=0,
        rsid_or_chrompos=1,
    )
    m_perm = maasMDS(
        snpobj=[a1, a2_permuted],
        laiobj=laiobjs,
        labels_file=str(labels_path),
        ancestry=0,
        average_haplotypes=True,
        min_percent_snps=0,
        rsid_or_chrompos=1,
    )
    d_ord = np.linalg.norm(m_ord.X_new_[:, None, :] - m_ord.X_new_[None, :, :], axis=2)
    d_perm = np.linalg.norm(m_perm.X_new_[:, None, :] - m_perm.X_new_[None, :, :], axis=2)
    np.testing.assert_allclose(d_perm, d_ord, atol=1e-6)


def test_remove_individuals_and_symmetric_mean_impute():
    dist = np.array(
        [
            [0.0, 0.4, np.nan],
            [0.4, 0.0, np.nan],
            [np.nan, np.nan, 0.0],
        ]
    )
    kept_dist, groups, weights, ids = remove_individuals(
        dist,
        np.array(["G1", "G1", "G2"]),
        np.array([1.0, 1.0, 1.0]),
        np.array(["I1", "I2", "I3"]),
    )
    assert ids.tolist() == ["I1", "I2"]
    assert kept_dist.shape == (2, 2)

    d_partial = np.array(
        [
            [0.0, 0.2, 0.6],
            [0.2, 0.0, np.nan],
            [0.6, np.nan, 0.0],
        ]
    )
    imputed = mean_impute(d_partial)
    np.testing.assert_allclose(imputed, imputed.T)
    # Off-diagonal mean for row 1 is 0.2, for row 2 is 0.6 -> symmetric fill is 0.4
    assert np.isclose(imputed[1, 2], 0.4)


def test_process_snpobj_handles_non_rs_ids_and_prefixed_or_sex_chromosomes(tmp_path: Path):
    snp_mixed = SNPObject(
        genotypes=np.zeros((2, 2, 2), dtype=np.int8),
        samples=np.array(["S1", "S2"], dtype=object),
        variants_id=np.array(["1:100:A:G", "rs42"], dtype=object),
        variants_chrom=np.array(["chr1", "chrX"], dtype=object),
        variants_pos=np.array([100, 200], dtype=np.int64),
    )
    _, _, vids_1, _ = process_snpobj(snp_mixed, rsid_or_chrompos=1)
    assert vids_1 == ["1:100:A:G", 42]

    _, _, vids_mixed, _ = process_snpobj(snp_mixed, rsid_or_chrompos=2)
    assert vids_mixed == ["1:100", "x:200"]

    snp_autosome = SNPObject(
        genotypes=np.zeros((1, 2, 2), dtype=np.int8),
        samples=np.array(["S3", "S4"], dtype=object),
        variants_id=np.array(["rs10"], dtype=object),
        variants_chrom=np.array(["1"], dtype=object),
        variants_pos=np.array([100], dtype=np.int64),
    )
    _, _, vids_auto, _ = process_snpobj(snp_autosome, rsid_or_chrompos=2)
    assert vids_auto == ["1:100"]
    assert vids_auto[0] == vids_mixed[0]

    # End-to-end maasMDS with rsid_or_chrompos=2 intersecting an autosome-only input and an autosome+chrX input
    gt_a = np.repeat(np.array([[0, 0, 1], [0, 1, 1], [1, 0, 1]], dtype=np.int8)[:, :, None], 2, axis=2)
    gt_b = np.repeat(np.array([[0, 1, 1], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.int8)[:, :, None], 2, axis=2)
    arr_auto = SNPObject(
        genotypes=gt_a,
        samples=np.array(["A1", "A2", "A3"], dtype=object),
        variants_id=np.array(["v1", "v2", "v3"], dtype=object),
        variants_chrom=np.array(["1", "1", "1"], dtype=object),
        variants_pos=np.array([100, 200, 300], dtype=np.int64),
        variants_ref=np.array(["A", "C", "G"], dtype=object),
        variants_alt=np.array(["G", "T", "A"], dtype=object),
    )
    arr_with_x = SNPObject(
        genotypes=gt_b,
        samples=np.array(["B1", "B2", "B3"], dtype=object),
        variants_id=np.array(["v1", "v2", "v3", "vX"], dtype=object),
        variants_chrom=np.array(["chr1", "chr1", "chr1", "chrX"], dtype=object),
        variants_pos=np.array([100, 200, 300, 400], dtype=np.int64),
        variants_ref=np.array(["A", "C", "G", "T"], dtype=object),
        variants_alt=np.array(["G", "T", "A", "C"], dtype=object),
    )
    labels_path = tmp_path / "labels_chrx.tsv"
    pd.DataFrame(
        [("A1", "P1"), ("A2", "P2"), ("A3", "P1"), ("B1", "P2"), ("B2", "P1"), ("B3", "P2")],
        columns=["indID", "label"],
    ).to_csv(labels_path, sep="\t", index=False)

    mds = maasMDS(
        snpobj=[arr_auto, arr_with_x],
        is_masked=False,
        labels_file=str(labels_path),
        ancestry=0,
        average_haplotypes=True,
        min_percent_snps=0,
        rsid_or_chrompos=2,
    )
    mds.fit_transform()
    assert mds.X_new_.shape == (6, 2)
    assert np.all(np.isfinite(mds.X_new_))
    assert set(mds.variants_id_[0].tolist()) & set(mds.variants_id_[1].tolist()) == {"1:100", "1:200", "1:300"}


def test_mdpca_weighted_cov_handles_single_shared_snp_pairs():
    x = np.array(
        [
            [1.0, 0.0, 2.0, 1.0, 0.0],
            [0.0, 1.0, 1.0, 2.0, 1.0],
            [2.0, 1.0, 0.0, 1.0, 2.0],
            [1.0, np.nan, np.nan, np.nan, 1.0],
            [1.0, np.nan, np.nan, 2.0, np.nan],
        ]
    )
    # Samples 3 and 4 share only 1 SNP (column 0), so fact == 0 for pair (3, 4)
    model = mdPCA()
    scores = model._weighted_cov_pca(x, np.ones(5), None, 2)
    assert scores.shape == (5, 2)
    assert np.all(np.isfinite(scores))


def test_pca_and_streaming_pca_handle_nonsquare_calldata_ploidy():
    from snputils.processing.pca import PCA
    from snputils.processing.streaming_pca import StreamingPCA

    snp_3d = SNPObject(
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
        samples=np.array(["S0", "S1", "S2", "S3"]),
        variants_chrom=np.array(["X"] * 5),
        variants_pos=np.arange(1, 6) * 100,
        variants_id=np.array([f"v{i}" for i in range(5)]),
        variants_ref=np.array(["A"] * 5),
        variants_alt=np.array(["G"] * 5),
    )
    snp_2d = snp_3d.to_dosage()
    scores_2d = PCA(n_components=2).fit_transform(snp_2d)
    scores_3d = PCA(n_components=2).fit_transform(snp_3d)
    np.testing.assert_allclose(np.abs(scores_2d), 2.0 * np.abs(scores_3d), atol=1e-12)

    class _ChunkReader:
        def __init__(self, obj):
            self._obj = obj

        def iter_read(self, chunk_size=2, **kwargs):
            for s in range(0, self._obj.n_snps, chunk_size):
                yield self._obj.filter_variants(indexes=list(range(s, min(s + chunk_size, self._obj.n_snps))))

    stream_scores = StreamingPCA(n_components=2).fit_transform(_ChunkReader(snp_2d), chunk_size=2)
    np.testing.assert_allclose(np.abs(stream_scores), np.abs(scores_2d), atol=1e-12)


def test_maasmds_rsid_mode_preserves_rs_variants_with_mixed_ids(tmp_path: Path):
    def _snp(samples, vids, gt_2d):
        gt_2d = np.asarray(gt_2d, dtype=np.int8)
        return SNPObject(
            genotypes=np.repeat(gt_2d[:, :, None], 2, axis=2),
            samples=np.asarray(samples, dtype=object),
            variants_id=np.asarray(vids, dtype=object),
            variants_pos=np.arange(100, 100 + len(vids), dtype=np.int64),
            variants_chrom=np.full(len(vids), "1", dtype=object),
            variants_ref=np.full(len(vids), "A", dtype=object),
            variants_alt=np.full(len(vids), "G", dtype=object),
        )

    def _lai(samples):
        return LocalAncestryObject(
            haplotypes=[f"{s}.{p}" for s in samples for p in (0, 1)],
            lai=np.zeros((1, len(samples) * 2), dtype=np.int16),
            samples=list(samples),
            ancestry_map={"0": "Target"},
            chromosomes=np.array(["1"], dtype=object),
            physical_pos=np.array([[1, 1000]], dtype=np.int64),
        )

    labels_path = tmp_path / "mixed_labels.tsv"
    pd.DataFrame(
        [("A1", "P1"), ("A2", "P2"), ("A3", "P1"), ("B1", "P2"), ("B2", "P1"), ("B3", "P2")],
        columns=["indID", "label"],
    ).to_csv(labels_path, sep="\t", index=False)
    laiobjs = [_lai(["A1", "A2", "A3"]), _lai(["B1", "B2", "B3"])]
    a_gt = [[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0]]
    b_gt = [[0, 1, 1], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
    m_allrs = maasMDS(
        snpobj=[_snp(["A1", "A2", "A3"], ["rs1", "rs2", "rs3", "rs4"], a_gt),
                _snp(["B1", "B2", "B3"], ["rs1", "rs2", "rs3", "rs4"], b_gt)],
        laiobj=laiobjs, labels_file=str(labels_path), ancestry=0,
        average_haplotypes=True, min_percent_snps=0, rsid_or_chrompos=1,
    )
    m_mixed = maasMDS(
        snpobj=[_snp(["A1", "A2", "A3"], ["1:100:A:G", "rs2", "rs3", "rs4"], a_gt),
                _snp(["B1", "B2", "B3"], ["1:100:A:G", "rs2", "rs3", "rs4"], b_gt)],
        laiobj=laiobjs, labels_file=str(labels_path), ancestry=0,
        average_haplotypes=True, min_percent_snps=0, rsid_or_chrompos=1,
    )
    d_allrs = np.linalg.norm(m_allrs.X_new_[:, None, :] - m_allrs.X_new_[None, :, :], axis=2)
    d_mixed = np.linalg.norm(m_mixed.X_new_[:, None, :] - m_mixed.X_new_[None, :, :], axis=2)
    np.testing.assert_allclose(d_mixed, d_allrs, atol=1e-6)
