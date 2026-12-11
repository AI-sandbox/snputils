import numpy as np
import pytest

from snputils.snp.io.read import vcf
from snputils.snp.io.read.vcf import VCFReader


def _header(samples):
    return "##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples)


@pytest.mark.parametrize("line_ending", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_gt_only_order_and_missing_at_record_boundaries(tmp_path, line_ending):
    samples = ["a", "b", "c", "d"]
    rows = [
        "22\t9\t.\tA\tC,G\t.\t.\t.\tGT\t.|1\t2|0\t0|.\t1|2",
        "22\t101\t.\tA\tC,G\t.\t.\t.\tGT\t1|0\t.|.\t2|1\t.|0",
        "22\t102\t.\tA\tC,G\t.\t.\t.\tGT\t2|.\t1|2\t.|1\t0|2",
    ]
    path = tmp_path / "boundaries.vcf"
    # Leave the last record unterminated so that its final allele ends at EOF.
    path.write_bytes("\n".join([_header(samples), *rows]).replace("\n", line_ending).encode())
    obj = VCFReader(path).read(genotype_mode="phased")
    expected = np.array([
        [[-1, 1], [2, 0], [0, -1], [1, 2]],
        [[1, 0], [-1, -1], [2, 1], [-1, 0]],
        [[2, -1], [1, 2], [-1, 1], [0, 2]],
    ], dtype=np.int8)
    np.testing.assert_array_equal(obj.genotypes, expected)
    assert obj.genotypes.dtype == expected.dtype
    np.testing.assert_array_equal(obj.samples, samples)
    np.testing.assert_array_equal(obj.variants_pos, [9, 101, 102])


def test_gt_only_selection_checks_phase_only_for_returned_calls(tmp_path):
    path = tmp_path / "selection.vcf"
    path.write_text(
        _header(["a", "skip", "c", "last"]) + "\n"
        "1\t1\t.\tC\tA,G\t.\tPASS\t.\tGT\t0|1\t1/2\t1|0\t2|.\n"
        "1\t2\t.\tC\tA,G\t.\tPASS\t.\tGT\t1|2\t0/1\t.|2\t.|1\n"
    )
    reader = VCFReader(path)
    selected = reader.read(samples=["a", "last"], genotype_mode="phased")
    np.testing.assert_array_equal(selected.genotypes, [[[0, 1], [2, -1]], [[1, 2], [-1, 1]]])
    with pytest.raises(ValueError, match="unphased"):
        reader.read(samples=["skip", "last"], genotype_mode="phased")


def test_phased_gt_buffer_retains_calls_when_last_batch_needs_wider_alleles(tmp_path):
    n_variants, n_samples = 515, 257
    samples = [f"s{i}" for i in range(n_samples)]
    path = tmp_path / "wide_last_batch.vcf"
    alts = ",".join(f"<ALT{i}>" for i in range(1, 129))
    expected = np.empty((n_variants, n_samples, 2), dtype=np.int16)
    codes = np.array([[0, 1], [1, 0], [-1, 1], [0, -1]], dtype=np.int16)
    tokens = ["0|1", "1|0", ".|1", "0|."]
    with path.open("w") as out:
        print(_header(samples), file=out)
        for i in range(n_variants):
            indices = (np.arange(n_samples) + i) % len(tokens)
            expected[i] = codes[indices]
            calls = [tokens[j] for j in indices]
            alternate = "C"
            if i == n_variants - 1:
                calls[-2:] = ["1", ".|128"]
                expected[i, -2:] = [[1, -1], [-1, 128]]
                alternate = alts
            print("22", i + 1, ".", "A", alternate, ".", "PASS", ".", "GT", *calls, sep="\t", file=out)

    obj = VCFReader(path).read(genotype_mode="phased")
    assert obj.genotypes.dtype == np.int16
    np.testing.assert_array_equal(obj.genotypes, expected)


@pytest.mark.parametrize(("n_samples", "expect_prefix"), [(129, False), (257, False), (1535, False), (1536, True)])
def test_phased_tab_scan_selection(tmp_path, monkeypatch, n_samples, expect_prefix):
    if vcf.decode_phased_rows is None:
        pytest.skip("The native phased decoder is unavailable")

    prefix_scan = vcf._first_tabs_by_line
    native_decode = vcf.decode_phased_rows
    prefix_used = False
    native_used = False

    def scan(*args):
        nonlocal prefix_used
        prefix_used = True
        return prefix_scan(*args)

    def decode(*args):
        nonlocal native_used
        success = native_decode(*args)
        native_used |= success
        return success

    monkeypatch.setattr(vcf, "_first_tabs_by_line", scan)
    monkeypatch.setattr(vcf, "decode_phased_rows", decode)
    n_variants = 150_000 // n_samples + 1
    path = tmp_path / "scan.vcf"
    calls = "\t".join([".|1"] * n_samples)
    with path.open("w") as stream:
        print(_header([f"s{i}" for i in range(n_samples)]), file=stream)
        for pos in range(1, n_variants + 1):
            print("1", pos, ".", "A", "C", ".", "PASS", ".", "GT", calls, sep="\t", file=stream)

    genotypes = VCFReader(path).read(genotype_mode="phased").genotypes
    assert genotypes.shape == (n_variants, n_samples, 2)
    np.testing.assert_array_equal(genotypes[:, :, 0], -1)
    np.testing.assert_array_equal(genotypes[:, :, 1], 1)
    assert native_used
    assert prefix_used == expect_prefix


def test_equal_width_haploid_call_in_wide_phased_file(tmp_path):
    n_samples = 1536
    n_variants = 600
    path = tmp_path / "mixed.vcf"
    alt = ",".join(f"<ALT{i}>" for i in range(1, 11))
    # A phased haploid allele 10 occupies the same three bytes as diploid 1|0.
    rows = ["\t".join(["0|1"] * n_samples), "\t".join(["1|0"] * n_samples)]
    with path.open("w") as stream:
        print(_header([f"s{i}" for i in range(n_samples)]).replace("VCFv4.3", "VCFv4.4"), file=stream)
        for i in range(n_variants):
            calls = rows[i % 2]
            if i == 223:
                calls = calls[:-3] + "|10"
            print("22", i + 1, ".", "A", alt, ".", "PASS", ".", "GT", calls, sep="\t", file=stream)

    expected = np.empty((n_variants, n_samples, 2), dtype=np.int8)
    expected[::2] = [0, 1]
    expected[1::2] = [1, 0]
    expected[223, -1] = [10, -1]
    np.testing.assert_array_equal(VCFReader(path).read(genotype_mode="phased").genotypes, expected)
