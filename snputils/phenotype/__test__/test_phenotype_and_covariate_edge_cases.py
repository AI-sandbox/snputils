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


@pytest.mark.parametrize("header", ["FID IID TRAIT\t", "\tFID IID TRAIT", "FID\tIID\tTRAIT"])
def test_auto_delimiter_ignores_tabs_around_whitespace_headers(tmp_path, header):
    path = tmp_path / "traits.phe"
    sep = "\t" if "\t" in header.strip() else " "
    path.write_text(header + "\n" + f"F1{sep}001{sep}1.5\nF2{sep}002{sep}2.5\n")
    assert list(read_pheno(path).samples) == ["001", "002"]
    assert list(MultiPhenReader(path).read().samples) == ["001", "002"]
    samples, columns, values = read_covar_file(path)
    assert samples == ["001", "002"] and columns == ["TRAIT"]
    np.testing.assert_allclose(values, [[1.5], [2.5]])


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


@pytest.mark.parametrize("suffix", [".tsv", ".txt", ".phe", ".pheno", ".phen", ".tsv.gz", ".txt.zst"])
def test_tabular_readers_preserve_empty_fields(tmp_path, suffix):
    path = tmp_path / ("traits" + suffix)
    table = pd.DataFrame({"IID": ["001", "002", "003", "004"], "age": [20, None, 40, 50],
                          "score": [1, 2, None, 4], "other": [7, 8, 9, 10]})
    if suffix.endswith(".zst"):
        import zstandard
        path.write_bytes(zstandard.ZstdCompressor().compress(table.to_csv(sep="\t", index=False).encode()))
    else:
        table.to_csv(path, sep="\t", index=False)
    multi = MultiPhenReader(path).read()
    for i, column in enumerate(["age", "score", "other"], 1):
        expected = table.dropna(subset=[column])
        trait = read_pheno(path, column, quantitative=True)
        cov = CovariateObject.from_file(path, col_nums=str(i))
        assert trait.samples == cov.samples == expected.IID.tolist()
        np.testing.assert_array_equal(trait.values, expected[column])
        np.testing.assert_array_equal(cov.values[:, 0], expected[column])
        np.testing.assert_array_equal(pd.to_numeric(multi.phen_df[column]), table[column])


def test_gwas_blank_tsv_trait_matches_explicit_missing(tmp_path):
    from snputils import SNPObject, run_gwas

    samples = np.array(list("abcdefgh"))
    snps = SNPObject(samples=samples, genotypes=np.array([[0, 0, 2, 2, 0, 0, 2, 2]]))
    table = pd.DataFrame({"IID": samples, "target": [-1, 1, -1, 1] + [None] * 4,
                          "other": snps.genotypes[0]})
    path = tmp_path / "traits.tsv"
    for missing in ("", "NA"):
        table.to_csv(path, index=False, sep="\t", na_rep=missing)
        row = run_gwas(path, snps, tmp_path / "out.tsv", phe_id="target", quantitative=True).iloc[0]
        assert row.OBS_CT == 4 and row.BETA == 0 and row.P == 1


@pytest.mark.parametrize("reader", [read_pheno, CovariateObject.from_file, lambda p: MultiPhenReader(p).read()])
def test_tabular_readers_reject_empty_iid(tmp_path, reader):
    path = tmp_path / "traits.tsv"
    path.write_text("IID\tage\na\t20\n\t30\nc\t40\n")
    with pytest.raises(ValueError, match="empty"):
        reader(path)


@pytest.mark.parametrize("names", [("BP", "bp"), ("bp", "BP")])
def test_trait_selection_prefers_exact_name_and_rejects_ambiguity(tmp_path, names):
    path = tmp_path / "traits.phe"
    path.write_text(f"IID {names[0]} {names[1]} #height\na 5 2 160\nb 3 4 180\n")
    np.testing.assert_array_equal(read_pheno(path, names[1]).values, [2, 4])
    np.testing.assert_array_equal(read_pheno(path, "Height").values, [160, 180])
    with pytest.raises(ValueError, match="Ambiguous"):
        read_pheno(path, "Bp")


@pytest.mark.parametrize("header", ["IID age age", "IID #iid age"])
def test_reject_duplicate_association_columns(tmp_path, header):
    path = tmp_path / "traits.txt"
    path.write_text(f"{header}\na 5 2\nb 3 4\n")
    for read in (lambda: read_pheno(path), lambda: CovariateObject.from_file(path), MultiPhenReader(path).read):
        with pytest.raises(ValueError, match="duplicate"):
            read()


def test_masked_traits_are_excluded_before_type_inference():
    values = np.ma.array([1, 99, 2, 1], mask=[0, 1, 0, 0])
    phe = PhenotypeObject(list("abcd"), values)
    assert phe.samples == ["a", "c", "d"]
    assert phe.cases == ["c"] and phe.controls == ["a", "d"]


@pytest.mark.parametrize("masked_input", ["trait", "covariate"])
def test_masked_association_rows_match_complete_cases(tmp_path, masked_input):
    from snputils import SNPObject, run_gwas

    ids = np.array(list("abcdefghijkl"))
    g = np.tile([0, 0, 2, 2], 3)
    y = np.tile([-1, 1, -1, 1], 3)
    y[4:8] = g[4:8] - 1
    snps = SNPObject(samples=ids, genotypes=g[None, :])
    exclude = np.zeros(12, dtype=bool)
    exclude[4:8] = True
    cov = np.stack([np.arange(12) // 4, np.arange(12) % 3], axis=1)
    trait = np.ma.array(y, mask=exclude if masked_input == "trait" else False)
    matrix = np.ma.array(cov, mask=False)
    if masked_input == "covariate":
        matrix.mask[exclude, 1] = True

    actual = run_gwas(PhenotypeObject(ids, trait), snps, tmp_path / "masked.tsv",
                      covar=CovariateObject(ids, matrix))
    expected = run_gwas(PhenotypeObject(ids[~exclude], y[~exclude]), snps, tmp_path / "ref.tsv",
                        covar=CovariateObject(ids[~exclude], cov[~exclude]))
    assert actual.OBS_CT.iloc[0] == 8
    pd.testing.assert_frame_equal(actual, expected)


def test_masked_covariate_factories_only_consider_selected_columns():
    from types import SimpleNamespace

    x = np.ma.array([[0.3, 0.7], [0.5, 0.5], [0.1, 0.9]], mask=[[1, 0], [0, 1], [0, 0]])
    ids = ["s1", "s2", "s3"]
    for cov in (CovariateObject.from_global_ancestry(SimpleNamespace(Q=x, samples=ids)),
                CovariateObject.from_embedding(SimpleNamespace(X_new_=x, samples_=ids), n_components=1)):
        assert cov.samples == ["s2", "s3"]
        np.testing.assert_allclose(cov.values[:, 0], [0.5, 0.1])


@pytest.mark.parametrize("cls,shape", [(PhenotypeObject, (2,)), (CovariateObject, (2, 1))])
def test_no_observed_association_rows(cls, shape):
    with pytest.raises(ValueError, match="unmasked"):
        cls(["a", "b"], np.ma.masked_all(shape))


@pytest.mark.parametrize("table", [
    "IID\tage\na\t3\t8\nb\t4\t9\n",
    "IID age\na 3 8\nb 4 9\n",
    "IID age other\na 1 6\nb   7\n",
    "IID age other\na\t\t6\nb\t5\t7\n",
    "IID\tage\tother\na\t5\t6\nb\t7\n",
])
def test_association_readers_reject_misaligned_rows(tmp_path, table):
    path = tmp_path / "traits.txt"
    path.write_text(table)
    for read in (lambda: read_pheno(path, "age"), lambda: CovariateObject.from_file(path),
                 MultiPhenReader(path).read):
        with pytest.raises(ValueError, match="column count"):
            read()


@pytest.mark.parametrize("sep", ["\t", "   "])
@pytest.mark.parametrize("suffix", [".txt", ".phen"])
def test_association_table_validation_respects_quotes_and_blank_lines(tmp_path, sep, suffix):
    path = tmp_path / ("traits" + suffix)
    path.write_text(f'\n"IID"{sep}"my trait"\n"sample one"{sep}3\n\n"sample two"{sep}4\n')
    for obj in (read_pheno(path, "my trait"), CovariateObject.from_file(path), MultiPhenReader(path).read()):
        assert obj.samples == ["sample one", "sample two"]
        np.testing.assert_array_equal(obj.values.ravel().astype(float), [3, 4])


def test_single_phenotype_selection_still_validates_rows_and_missing_tokens(tmp_path):
    path = tmp_path / "wide.tsv"
    header = "FID\tIID\tage\tweight\tnotes\n"
    rows = "x\t001\t33\t61\ta\nx\t002\t30\t none \tb\nx\t003\t22\t52\tc\n"
    path.write_text(header + rows)
    trait = read_pheno(path, "WEIGHT")
    assert trait.samples == ["001", "003"]
    np.testing.assert_array_equal(trait.values, [61, 52])
    path.write_text(header + rows.replace(" none ", "oops"))
    with pytest.raises(ValueError, match="oops"):
        read_pheno(path, "WEIGHT")
    path.write_text(header + rows.rstrip() + "\textra\n")
    with pytest.raises(ValueError, match="column count"):
        read_pheno(path, "WEIGHT")


@pytest.mark.parametrize("suffix,sep", [(".phen", " "), (".tsv", "\t"), (".csv", ",")])
@pytest.mark.parametrize("compression", ["", ".gz", ".zst"])
def test_bom_and_blank_lines_in_trait_tables(tmp_path, suffix, sep, compression):
    text = f"IID{sep}AGE\n001{sep}31\n   \n002{sep}46\n"
    data = text.encode("utf-8-sig")
    if compression == ".gz":
        import gzip
        data = gzip.compress(data)
    if compression == ".zst":
        import zstandard
        data = zstandard.ZstdCompressor().compress(data)
    path = tmp_path / ("traits" + suffix + compression)
    path.write_bytes(data)
    assert list(MultiPhenReader(path).read().samples) == ["001", "002"]
    if suffix != ".csv":
        assert list(read_pheno(path).samples) == ["001", "002"]
        assert read_covar_file(path)[0] == ["001", "002"]


def test_multi_reader_checks_extension_before_decoding(tmp_path):
    path = tmp_path / "traits.unknown"
    path.write_bytes(b"\xff")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        MultiPhenReader(path).read()


def test_covar_selection_reads_only_requested_columns_and_validates_all_rows(tmp_path, monkeypatch):
    path = tmp_path / "covars.tsv"
    path.write_text("#IID\ta\tb\tc\n01\t1\tNA\t3\n")
    original = pd.read_csv

    def check_columns(*args, **kwargs):
        assert set(kwargs["usecols"]) == {"#IID", "a", "c"}
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", check_columns)
    ids, names, values = read_covar_file(path, col_nums="3,1")
    assert ids == ["01"]
    assert names == ["c", "a"]
    np.testing.assert_array_equal(values, [[3, 1]])
    path.write_text("#IID\ta\tb\tc\n01\t1\t2\n")
    with pytest.raises(ValueError, match="Inconsistent column count") as exc:
        read_covar_file(path, col_nums="1")
    assert "space-separated" not in str(exc.value)
