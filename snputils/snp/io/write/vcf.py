from copy import copy
import logging
import os
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from snputils._utils.genotypes import _signed_alleles
from snputils.snp.genobj import SNPObject

log = logging.getLogger(__name__)

_PREFIX_BLOCK_ROWS = 8192


def _effective_n_jobs(n_jobs: Optional[int]) -> int:
    if n_jobs is None:
        try:
            import joblib

            _, backend_jobs = joblib.parallel.get_active_backend()
            if backend_jobs is not None and int(backend_jobs) > 1:
                return min(32, int(backend_jobs))
        except Exception:
            pass
        return 1
    n_jobs_int = int(n_jobs)
    if n_jobs_int == 0:
        return 1
    if n_jobs_int > 0:
        return min(32, n_jobs_int)
    try:
        avail = len(os.sched_getaffinity(0))
    except AttributeError:
        avail = os.cpu_count() or 1
    return max(1, min(32, avail + 1 + n_jobs_int))


def _as_item_list(values: Union[np.ndarray, Sequence[object]]) -> list:
    if isinstance(values, np.ndarray):
        if values.dtype.kind == "f" and values.dtype.itemsize < 8:
            return list(values)
        return values.tolist()
    return list(values)


def _decode_vcf_bytes(value: object) -> object:
    return value.decode("ascii") if isinstance(value, bytes) else value


def _vcf_allele_index(value: object, field: str = "GT") -> int:
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (float, np.floating)) and value.is_integer():
        value = int(value)
    token = str(value)
    if token == ".":
        return -1
    if not (token.isascii() and token.isdecimal()):
        raise ValueError(f"VCF {field} requires '.' or nonnegative integer allele indexes, got {value!r}.")
    return int(token)


def _encode_vcf_genotypes(
    genotypes: np.ndarray, before: Union[int, float, str], replacement: Optional[int],
) -> np.ndarray:
    if np.ma.is_masked(genotypes):
        # Validate only observed alleles. A mask has no dependency on the caller's marker.
        mask = np.ma.getmaskarray(genotypes)
        observed = _encode_vcf_genotypes(genotypes.data[~mask], before, replacement)
        code = -1 if replacement is None else replacement
        if code < 0 and observed.dtype == np.uint64:
            observed = _signed_alleles(observed)
        encoded = np.full(genotypes.shape, code, dtype=np.result_type(observed.dtype, np.min_scalar_type(code)))
        encoded[~mask] = observed
        return encoded
    genotypes = np.asarray(genotypes)
    if not genotypes.dtype.isnative and genotypes.dtype.kind in "biuf":
        genotypes = genotypes.astype(genotypes.dtype.newbyteorder("="))

    if genotypes.dtype.kind == "S":
        genotypes = np.char.decode(genotypes, "ascii")
    elif genotypes.dtype == object:
        genotypes = np.frompyfunc(_decode_vcf_bytes, 1, 1)(genotypes)
    elif genotypes.dtype == np.bool_:
        genotypes = genotypes.astype(np.uint8)

    native_integers = genotypes.dtype.kind in "iu"
    if native_integers:
        if genotypes.size == 0:
            return genotypes
        if replacement is None:
            if genotypes.dtype.kind == "i" and int(genotypes.min()) < 0:
                raise ValueError("VCF GT requires '.' or nonnegative integer allele indexes.")
            return genotypes
        if before == -1 and replacement == -1:
            if genotypes.dtype.kind == "u":
                return genotypes
            min_val = int(genotypes.min())
            if min_val >= -1:
                return genotypes
            if np.any((genotypes < -1) & (genotypes != -9)):
                raise ValueError("VCF GT requires '.' or nonnegative integer allele indexes.")
            return np.where(genotypes == -9, np.array(-1, dtype=genotypes.dtype), genotypes)

        if isinstance(before, (float, np.floating)) and np.isnan(before):
            if genotypes.dtype.kind == "i" and int(genotypes.min()) < 0:
                raise ValueError("VCF GT requires '.' or nonnegative integer allele indexes.")
            return genotypes

        if before == -1 and genotypes.dtype.kind == "i" and int(genotypes.min()) < -1:
            if np.any(genotypes == -9):
                genotypes = np.where(genotypes == -9, -1, genotypes)

        decoded_before = _decode_vcf_bytes(before)
        missing = genotypes == decoded_before
        if isinstance(missing, (bool, np.bool_)):
            if genotypes.dtype.kind == "i" and (not missing) and int(genotypes.min()) < 0:
                raise ValueError("VCF GT requires '.' or nonnegative integer allele indexes.")
            if not missing:
                return genotypes
            return np.full(genotypes.shape, replacement, dtype=np.int64)

        if genotypes.dtype.kind == "i" and int(genotypes.min()) < 0:
            if np.any((genotypes < 0) & ~missing):
                raise ValueError("VCF GT requires '.' or nonnegative integer allele indexes.")
        if before == replacement or not np.any(missing):
            return genotypes
        if replacement < 0 and genotypes.dtype == np.uint64:
            encoded = _signed_alleles(genotypes, where=~missing)
            encoded[missing] = replacement
            return encoded
        out_dtype = np.result_type(genotypes.dtype, np.int16 if replacement < 0 else np.min_scalar_type(replacement))
        return np.where(missing, replacement, genotypes.astype(out_dtype, copy=False))

    if replacement is None:
        missing = False
    elif isinstance(before, (float, np.floating)) and np.isnan(before):
        missing = np.not_equal(genotypes, genotypes)
    else:
        if before == -1 and genotypes.dtype.kind in "ifO" and np.any(genotypes == -9):
            genotypes = np.where(genotypes == -9, -1, genotypes)
        missing = genotypes == _decode_vcf_bytes(before)

    indices = genotypes.astype(object, copy=False)
    np.frompyfunc(_vcf_allele_index, 1, 1)(indices, where=np.logical_not(missing), out=indices)
    indices[missing] = replacement
    return np.asarray(indices, dtype=np.int64)


def _validate_haploid_padding(second: np.ndarray, before: Union[int, float, str]) -> None:
    """Validate only visible values in the unused second allele slot."""
    if np.ma.isMaskedArray(second):
        second = second.compressed()
    if not second.size:
        return
    marker = _decode_vcf_bytes(before)
    if second.dtype.kind in "biuf":
        missing = np.isnan(second) | (second == -1) | (second == -9)
        if isinstance(marker, (int, float, np.integer, np.floating)) and np.isfinite(marker):
            missing |= second == marker
    else:
        if second.dtype.kind == "S":
            second = np.char.decode(second, "ascii")
        elif second.dtype.kind == "O":
            second = np.frompyfunc(_decode_vcf_bytes, 1, 1)(second)
        missing = (second == ".") | (second == marker)
        if second.dtype.kind == "O":
            missing |= (second != second) | (second == -1) | (second == -9)
    if not np.all(missing):
        raise ValueError("A called genotype is incompatible with its recorded ploidy.")


def _vcf_alt_text(alt: object) -> str:
    alt = _decode_vcf_bytes(alt)
    return "." if alt is None or alt == "" else str(alt)


def _validate_vcf_allele_bounds(data: SNPObject) -> None:
    # An allele index is local to its record. Zero is REF and ALT entries start at one.
    max_indices = data.genotypes.max(axis=(1, 2), initial=0).tolist()
    alts = _as_item_list(data.variants_alt)
    for i, max_index in enumerate(max_indices):
        alt = _vcf_alt_text(alts[i])
        n_alt = 0 if alt == "." else alt.count(",") + 1
        if max_index > n_alt:
            raise ValueError(
                f"VCF allele index {max_index} at {data.variants_chrom[i]}:{data.variants_pos[i]} "
                f"is out of range for ALT={alt} (expected 0 to {n_alt} or '.')."
            )


def _normalize_info_values(
    data: SNPObject,
    variants_info: Optional[Sequence[str]],
) -> np.ndarray:
    if variants_info is not None:
        values = np.asarray(variants_info, dtype=object)
    elif data.variants_info is not None and len(np.asarray(data.variants_info)) == data.n_snps:
        values = np.asarray(data.variants_info, dtype=object)
    else:
        return np.full(data.n_snps, ".", dtype=object)

    if values.shape[0] != data.n_snps:
        raise ValueError("variants_info length must match the number of variants.")

    return np.asarray(
        ["." if value is None or str(value) == "" else str(value) for value in values.tolist()],
        dtype=object,
    )


def _normalize_qual_values(data: SNPObject) -> np.ndarray:
    values = data.variants_qual
    if values is None or len(np.asarray(values)) != data.n_snps:
        return np.full(data.n_snps, ".", dtype=object)
    out = []
    for value in np.asarray(values, dtype=object).tolist():
        if value is None:
            out.append(".")
        elif isinstance(value, (float, np.floating)) and np.isnan(value):
            out.append(".")
        else:
            text = str(value)
            out.append("." if text == "" else text)
    return np.asarray(out, dtype=object)


def _normalize_filter_values(data: SNPObject) -> np.ndarray:
    values = data.variants_filter_pass
    if values is None or len(np.asarray(values)) != data.n_snps:
        return np.full(data.n_snps, "PASS", dtype=object)

    arr = np.asarray(values)
    if arr.dtype == np.bool_:
        return np.where(arr, "PASS", ".").astype(object)

    out = []
    for value in np.asarray(values, dtype=object).tolist():
        if value is None:
            out.append(".")
        else:
            text = str(value)
            out.append("." if text == "" else text)
    return np.asarray(out, dtype=object)


class VCFWriter:
    """
    A writer class for exporting SNP data from a `snputils.snp.genobj.SNPObject`
    into an `.vcf` file. Supports sampleless VCF writes (annotation-only) when
    the input `SNPObject` has no samples.
    """

    def __init__(
        self,
        snpobj: SNPObject,
        filename: Union[str, Path],
        n_jobs: Optional[int] = -1,
        phased: bool = False,
    ):
        """
        Args:
            snpobj (SNPObject):
                A SNPObject instance.
            filename (str or pathlib.Path):
                Path to the file where the data will be saved. It should end with `.vcf`
                or `.vcf.gz`. If the provided path does not have a VCF extension, `.vcf`
                will be appended.
            n_jobs:
                Number of BGZF compression threads when writing `.vcf.gz`.
                - `None`: use 1 job unless within a `joblib.parallel_backend` context.
                - `-1`: use all available processors.
                - Any other integer: use the specified number of jobs.
            phased:
                If True, genotype data is written in "first_allele|second_allele" format.
                If False, genotype data is written in "first_allele/second_allele" format.
        """
        self.__snpobj = snpobj
        self.__filename = Path(filename)
        self.__phased = phased
        self.__n_jobs = n_jobs

    def write(
        self,
        chrom_partition: bool = False,
        rename_missing_values: bool = True,
        before: Union[int, float, str] = -1,
        after: Union[int, float, str] = ".",
        variants_info: Optional[Sequence[str]] = None,
    ):
        """
        Writes the SNP data to VCF file(s). If writing a sampleless VCF,
        the genotypes array must be an empty array with a variant axis.
        """
        replacement = _vcf_allele_index(after, "after") if rename_missing_values else None
        data = copy(self.__snpobj)
        genotypes = np.asanyarray(data._masked_hard_calls())
        if data.n_samples:
            ploidy = None if data.calldata_ploidy is None else np.asarray(data.calldata_ploidy)
            if genotypes.ndim == 2 and ploidy is not None:
                if ploidy.shape != genotypes.shape or np.any((ploidy < 1) | (ploidy > 2)):
                    raise ValueError("VCFWriter requires matching haploid or diploid ploidy.")
                if not np.all(ploidy == 1):
                    raise ValueError("VCFWriter requires diploid genotype arrays with shape (n_variants, n_samples, 2).")
                encoded_1d = _signed_alleles(_encode_vcf_genotypes(genotypes, before, replacement))
                padded = np.full(genotypes.shape + (2,), -2, dtype=encoded_1d.dtype)
                padded[..., 0] = encoded_1d
                data.genotypes = padded
            else:
                if genotypes.ndim != 3 or genotypes.shape[2] != 2:
                    raise ValueError("VCFWriter requires diploid genotype arrays with shape (n_variants, n_samples, 2).")
                haploid = None
                if ploidy is not None:
                    if ploidy.shape != genotypes.shape[:2] or np.any((ploidy < 1) | (ploidy > 2)):
                        raise ValueError("VCFWriter requires matching haploid or diploid ploidy.")
                    if np.any(ploidy == 1):
                        haploid = ploidy == 1
                        _validate_haploid_padding(genotypes[..., 1][haploid], before)
                        # Padding is structural. Keep it out of missing-marker conversion.
                        genotypes = genotypes.copy()
                        genotypes[..., 1][haploid] = 0
                encoded = _encode_vcf_genotypes(genotypes, before, replacement)
                if haploid is not None:
                    encoded = _signed_alleles(encoded)
                    encoded[..., 1][haploid] = -2
                data.genotypes = encoded
            _validate_vcf_allele_bounds(data)
        elif genotypes.ndim not in (2, 3):
            raise ValueError("Sampleless VCF writes require an empty genotype array with a variant axis.")

        file = self.__filename
        if file.name.lower().endswith(".vcf.gz"):
            extension = file.name[-len(".vcf.gz") :]
        elif file.suffix.lower() in (".vcf", ".bcf"):
            extension = file.suffix
        else:
            extension = ".vcf"
            file = file.with_name(file.name + extension)

        if chrom_partition:
            chroms = data.unique_chrom
            prefix = file.name[: -len(extension)]

            for chrom in chroms:
                data_chrom = data.filter_variants(chrom=chrom, inplace=False)
                if variants_info is not None:
                    mask = data.variants_chrom == chrom
                    info_chrom = [variants_info[i] for i in np.where(mask)[0]]
                else:
                    info_chrom = None
                log.debug(f"Storing chromosome {chrom}")
                chrom_file = file.with_name(f"{prefix}_{chrom}{extension}")
                self._write_chromosome_data(chrom_file, data_chrom, info_chrom)
        else:
            self._write_chromosome_data(file, data, variants_info)

    def _write_chromosome_data(
        self, file: Path, data_chrom, variants_info: Optional[Sequence[str]] = None
    ):
        from snputils.snp.io.write import _vcf

        info_values = _normalize_info_values(data_chrom, variants_info)
        qual_values = _normalize_qual_values(data_chrom)
        filter_values = _normalize_filter_values(data_chrom)
        is_bgzf = file.suffix.lower() == ".gz"
        threads = _effective_n_jobs(self.__n_jobs) if is_bgzf else 1

        header_bytes, prefix_blob, prefix_offsets, gt_contig = self._prepare_native_payload(
            data_chrom, info_values, qual_values, filter_values
        )
        _vcf.write_vcf_records(
            str(file),
            header_bytes,
            prefix_blob,
            prefix_offsets,
            gt_contig,
            1 if self.__phased else 0,
            1 if is_bgzf else 0,
            threads,
        )

    def _prepare_native_payload(self, data_chrom, info_values, qual_values, filter_values):
        genotypes = np.asarray(data_chrom.genotypes)
        n_windows = data_chrom.n_snps
        n_samples = data_chrom.n_samples
        has_samples = n_samples > 0

        header_parts = ["##fileformat=VCFv4.1\n"]
        if has_samples:
            header_parts.append('##FORMAT=<ID=GT,Number=1,Type=String,Description="Phased Genotype">\n')
        if any("END=" in s for s in info_values):
            header_parts.append('##INFO=<ID=END,Number=1,Type=Integer,Description="End position of the segment">\n')
        for c in set(data_chrom.variants_chrom):
            header_parts.append(f"##contig=<ID={c}>\n")
        cols = ["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO"]
        if has_samples:
            cols += ["FORMAT"] + list(data_chrom.samples)
        header_parts.append("\t".join(cols) + "\n")
        header_bytes = "".join(header_parts).encode("utf-8")

        if n_windows == 0:
            return header_bytes, b"", np.zeros(1, dtype=np.int64), None

        columns = (
            data_chrom.variants_chrom, data_chrom.variants_pos, data_chrom.variants_id,
            data_chrom.variants_ref, data_chrom.variants_alt, qual_values, filter_values, info_values,
        )
        suffix_tail = "\tGT\t" if has_samples else "\n"
        offsets = np.empty(n_windows + 1, dtype=np.int64)
        offsets[0] = 0
        prefix_blob = bytearray()
        for start in range(0, n_windows, _PREFIX_BLOCK_ROWS):
            stop = min(start + _PREFIX_BLOCK_ROWS, n_windows)
            rows = zip(*(_as_item_list(column[start:stop]) for column in columns))
            prefixes = [
                f"{chrom!s}\t{pos!s}\t{variant_id!s}\t{ref!s}\t{_vcf_alt_text(alt)}\t"
                f"{qual}\t{filters}\t{info}{suffix_tail}".encode("utf-8")
                for chrom, pos, variant_id, ref, alt, qual, filters, info in rows
            ]
            if len(prefixes) != stop - start:
                raise IndexError("VCF variant metadata is shorter than the genotype array.")
            block_offsets = offsets[start + 1:stop + 1]
            lengths = np.fromiter(map(len, prefixes), dtype=np.int64, count=len(prefixes))
            np.cumsum(lengths, out=block_offsets)
            block_offsets += len(prefix_blob)
            prefix_blob.extend(b"".join(prefixes))

        if not has_samples:
            gt_contig = None
        else:
            if genotypes.dtype == object:
                genotypes = genotypes.astype(np.int64)
            elif genotypes.dtype == np.bool_:
                genotypes = genotypes.astype(np.uint8)
            elif not genotypes.dtype.isnative:
                genotypes = genotypes.astype(genotypes.dtype.newbyteorder("="))
            gt_contig = np.ascontiguousarray(genotypes)
        return header_bytes, prefix_blob, offsets, gt_contig
