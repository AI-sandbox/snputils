from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snputils.phenotype import (
    CovariateObject,
    MultiPhenReader,
    MultiPhenotypeObject,
    PhenotypeObject,
    read_covar_file,
    read_pheno,
)


def test_phenobj_and_reader_handle_plink_missing_codes(tmp_path: Path):
    # Quantitative trait with legitimate -9 value and text missing tokens in automatic mode
    q_path = tmp_path / "quant.phe"
    q_path.write_text(
        "#FID IID TRAIT\n"
        "F1 S1 1.25\n"
        "F2 S2 -9\n"
        "F3 S3 3.50\n"
        "F4 S4 NA\n"
        "F5 S5 .\n",
        encoding="utf-8",
    )
    auto_q = read_pheno(q_path)
    assert auto_q.quantitative is True
    assert auto_q.samples == ["S1", "S2", "S3"]
    np.testing.assert_allclose(auto_q.values, [1.25, -9.0, 3.50])

    explicit_q = read_pheno(q_path, quantitative=True)
    assert explicit_q.quantitative is True
    assert explicit_q.samples == ["S1", "S2", "S3"]
    np.testing.assert_allclose(explicit_q.values, [1.25, -9.0, 3.50])

    direct_q = PhenotypeObject(
        samples=["S1", "S2", "S3"],
        values=[1.25, -9.0, 3.50],
        quantitative=None,
    )
    assert direct_q.quantitative is True
    assert direct_q.samples == ["S1", "S2", "S3"]
    np.testing.assert_allclose(direct_q.values, [1.25, -9.0, 3.50])

    # Count trait with values {0, 1, 2} remains quantitative and preserves zero-valued rows in automatic mode
    count_path = tmp_path / "counts.phe"
    count_path.write_text(
        "IID COUNT\n"
        "S1 0\n"
        "S2 1\n"
        "S3 2\n"
        "S4 0\n",
        encoding="utf-8",
    )
    count_auto = read_pheno(count_path)
    assert count_auto.quantitative is True
    assert count_auto.samples == ["S1", "S2", "S3", "S4"]
    np.testing.assert_allclose(count_auto.values, [0.0, 1.0, 2.0, 0.0])

    count_direct = PhenotypeObject(samples=["S1", "S2", "S3"], values=[0, 1, 2], quantitative=None)
    assert count_direct.quantitative is True
    np.testing.assert_allclose(count_direct.values, [0.0, 1.0, 2.0])

    # Binary {1, 2} trait with -9 missing code is recognized automatically
    b_auto_path = tmp_path / "binary_auto.phe"
    b_auto_path.write_text(
        "IID FID CC\n"
        "S1 F1 1\n"
        "S2 F2 2\n"
        "S3 F3 -9\n",
        encoding="utf-8",
    )
    b_auto = read_pheno(b_auto_path)
    assert b_auto.quantitative is False
    assert b_auto.samples == ["S1", "S2"]
    assert b_auto.controls == ["S1"]
    assert b_auto.cases == ["S2"]

    b_direct = PhenotypeObject(samples=["S1", "S2", "S3"], values=[0, 1, -9], quantitative=None)
    assert b_direct.quantitative is False
    assert b_direct.samples == ["S1", "S2"]

    # Explicit binary mode (quantitative=False) strips both 0 and -9 in PLINK 1/2 encoding
    b_path = tmp_path / "binary_12.phe"
    b_path.write_text(
        "IID FID CC\n"
        "S1 F1 1\n"
        "S2 F2 2\n"
        "S3 F3 0\n"
        "S4 F4 -9\n",
        encoding="utf-8",
    )
    binary = read_pheno(b_path, quantitative=False)
    assert binary.quantitative is False
    assert binary.samples == ["S1", "S2"]
    assert binary.controls == ["S1"]
    assert binary.cases == ["S2"]


def test_multi_phen_reader_preserves_leading_zero_ids_and_phen_headers(tmp_path: Path):
    tsv_path = tmp_path / "multi.tsv"
    tsv_path.write_text(
        "TRAIT_A\tIID\tFID\tTRAIT_B\n"
        "10.5\t00123\t0001\t1\n"
        "12.0\t00456\t0002\t2\n",
        encoding="utf-8",
    )
    multi = MultiPhenReader(tsv_path).read()
    assert multi.samples == ["00123", "00456"]
    assert multi.phenotype_names == ["TRAIT_A", "TRAIT_B"]

    filtered = multi.filter_samples(samples=["00456"])
    assert isinstance(filtered, MultiPhenotypeObject)
    assert filtered.samples == ["00456"]

    phen_path = tmp_path / "custom.phen"
    phen_path.write_text(
        "FID IID BMI SBP\n"
        "01 0007 22.1 118\n"
        "02 0008 26.4 131\n",
        encoding="utf-8",
    )
    phen_obj = MultiPhenReader(phen_path).read()
    assert phen_obj.samples == ["0007", "0008"]
    assert phen_obj.phenotype_names == ["BMI", "SBP"]


def test_covar_reader_handles_unknown_sex_codes_and_fid_after_iid(tmp_path: Path):
    cov_path = tmp_path / "covar.tsv"
    cov_path.write_text(
        "IID FID AGE SEX\n"
        "S1 F1 45 1\n"
        "S2 F2 50 2\n"
        "S3 F3 39 0\n"
        "S4 F4 61 -9\n"
        "S5 F5 55 .\n",
        encoding="utf-8",
    )
    covar = CovariateObject.from_file(cov_path)
    assert covar.covariate_names == ["AGE", "SEX"]
    assert covar.samples == ["S1", "S2"]
    np.testing.assert_allclose(covar.values, [[45.0, 1.0], [50.0, 2.0]])

    samples, names, matrix = read_covar_file(cov_path)
    assert samples == ["S1", "S2"]
    assert names == ["AGE", "SEX"]
    assert matrix.shape == (2, 2)
