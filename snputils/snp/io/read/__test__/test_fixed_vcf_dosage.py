import gzip

import numpy as np
import pytest

from snputils.snp.io.read import vcf
from snputils.snp.io.read.vcf import VCFReader


def _write_vcf(path, records):
    lines = [
        "##fileformat=VCFv4.4",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb",
        *records,
    ]
    # Include CRLF and leave the last call at EOF.
    content = "\r\n".join(lines).encode()
    path.write_bytes(gzip.compress(content) if path.suffix == ".gz" else content)


@pytest.mark.parametrize("suffix", [".vcf", ".vcf.gz"])
def test_fixed_dosage_matches_general_parser(tmp_path, monkeypatch, suffix):
    native_decode = vcf.decode_dosage_rows
    if native_decode is None:
        pytest.skip("The native dosage decoder is unavailable")

    path = tmp_path / f"fixed{suffix}"
    _write_vcf(path, [
        "1\t10\tv1\tA\tG\t.\tPASS\t.\tGT\t0/1\t./1",
        "1\t20\tv2\tC\tT\t42\tPASS\t.\tGT\t1|1\t0|0",
    ])
    reader = VCFReader(path)
    calls = []

    def track_decode(*args):
        success = native_decode(*args)
        calls.append(success)
        return success

    monkeypatch.setattr(vcf, "decode_dosage_rows", track_decode)
    observed = reader.read(genotype_mode="dosage")
    assert any(calls)
    np.testing.assert_array_equal(observed.genotypes, [[1, -1], [2, 0]])
    assert observed.genotypes.dtype == np.int8
    selected = reader.read(genotype_mode="dosage", samples=["b"])
    np.testing.assert_array_equal(selected.samples, ["b"])
    np.testing.assert_array_equal(selected.genotypes, [[-1], [0]])

    monkeypatch.setattr(vcf, "decode_dosage_rows", None)
    baseline = reader.read(genotype_mode="dosage")
    for field in (
        "genotypes", "samples", "variants_chrom", "variants_pos", "variants_id",
        "variants_ref", "variants_alt", "variants_qual", "variants_filter_pass",
    ):
        np.testing.assert_array_equal(getattr(observed, field), getattr(baseline, field))


def test_fixed_dosage_overwrites_incomplete_native_decode(tmp_path):
    path = tmp_path / "mixed.vcf"
    _write_vcf(path, [
        "1\t1\t.\tA\tG\t.\tPASS\t.\tGT\t1/1\t0|1",
        "1\t2\t.\tA\tG\t.\tPASS\t.\tGT\t|1|0\t|1",
    ])

    observed = VCFReader(path).read(genotype_mode="dosage")
    np.testing.assert_array_equal(observed.genotypes, [[2, 1], [1, -1]])


def test_fixed_dosage_preserves_chromosome_specific_missing_calls(tmp_path):
    path = tmp_path / "ploidy.vcf"
    _write_vcf(path, [
        "1\t1\t.\tA\tG\t.\tPASS\t.\tGT\t1/1\t0/.",
        "X\t2\t.\tA\tG\t.\tPASS\t.\tGT\t1/.\t./.",
    ])
    reader = VCFReader(path)

    observed = reader.read(genotype_mode="dosage")
    np.testing.assert_array_equal(observed.genotypes, [[2, -1], [2, -1]])
    autosomal = reader.read(genotype_mode="dosage", chromosome_ploidy="autosomal")
    np.testing.assert_array_equal(autosomal.genotypes, [[2, -1], [-1, -1]])
