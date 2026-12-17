from __future__ import annotations

import logging
import math
import struct
import zlib
from importlib import import_module
from itertools import chain
from pathlib import Path
from typing import Optional, Union

import numpy as np
import zstandard as zstd

from snputils._utils.genotypes import _genotypes_with_missing, _numeric_genotypes, _probabilities_and_exclusions
from snputils.snp.genobj.snpobj import SNPObject
from snputils.snp.io.write._genotype_encoding import validate_hardcall_values

log = logging.getLogger(__name__)

_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_HARDCALL_PROBABILITY_BLOCK_BYTES = 8 * 1024 * 1024

try:
    _native_bgen = import_module("snputils.snp.io._bgen")
except ImportError:  # pragma: no cover - exercised only when the extension is unavailable
    _native_bgen = None


class BGENWriter:
    """
    Write a SNPObject to BGEN format.

    Preserve available genotype probabilities. If an unmasked call has no
    probabilities, encode its hard call as a one-hot distribution. An explicit
    mask on either source keeps the call missing.
    A fractional dosage alone cannot reconstruct the missing probabilities.
    """

    def __init__(self, snpobj: SNPObject, filename: Union[str, Path]):
        """
        Initialize the BGENWriter.

        Args:
            snpobj: SNPObject containing genotype probabilities or hard-call genotypes.
            filename: Output path. A ``.bgen`` suffix is appended if missing.
        """
        self.__snpobj = snpobj
        self.__filename = Path(filename)

    def write(
        self,
        compression: Optional[str] = "zstd",
        layout: int = 2,
        bit_depth: int = 8,
        phased: Optional[bool] = None,
        metadata: Optional[str] = None,
    ) -> None:
        """
        Write the SNPObject to a BGEN file.

        Args:
            compression: BGEN compression type. Supported by the backend: ``None``,
                ``"zlib"``, and ``"zstd"``.
            layout: BGEN layout version. The backend supports layouts 1 and 2.
            bit_depth: Number of bits used to store each probability.
            phased: Whether probabilities are phased. If None, inferred per variant
                from ``calldata_gp`` width and NaN padding when possible.
            metadata: Optional free-form BGEN metadata string.
        """
        output = self.__filename
        if output.suffix != ".bgen":
            output = output.with_name(output.name + ".bgen")

        from_hardcalls = self.__snpobj.calldata_gp is None
        recorded_ploidy = self.__snpobj.calldata_ploidy if from_hardcalls else None
        hardcalls_are_phased = from_hardcalls and bool(phased)
        diploid_width = 4 if hardcalls_are_phased else 3
        hardcalls = self.__snpobj.genotypes if from_hardcalls else None
        if hardcalls is not None:
            hardcalls = _genotypes_with_missing(hardcalls)
        if (
            hardcalls is not None and recorded_ploidy is None and hardcalls.dtype.kind in "biu"
            and (
                (hardcalls.ndim == 3 and hardcalls.shape[2] == 2 and hardcalls.max(initial=0) <= 1)
                or (hardcalls.ndim == 2 and not hardcalls_are_phased and hardcalls.max(initial=0) <= 2)
            )
        ):
            # Validate the layout and all hard calls before opening the output.
            n_variants, n_samples = hardcalls.shape[:2]
            probability_count = diploid_width
            block_rows = max(1, _HARDCALL_PROBABILITY_BLOCK_BYTES // max(1, n_samples * diploid_width * 8))
            probability_blocks = (
                self._hardcalls_to_probabilities(hardcalls[start:start + block_rows], phased)
                for start in range(0, n_variants, block_rows)
            )
        else:
            probabilities = self._probabilities(phased)
            if probabilities.ndim != 3:
                raise ValueError("BGEN genotype probabilities must have shape (n_snps, n_samples, n_probabilities).")
            n_variants, n_samples, probability_count = probabilities.shape
            probability_blocks = (probabilities,)
        diploid_hardcalls = (
            from_hardcalls and recorded_ploidy is None
            and probability_count == diploid_width
        )

        samples = self._samples(n_samples)
        variants_ref = self._required_variant_column("variants_ref", n_variants)
        variants_alt = self._required_variant_column("variants_alt", n_variants)
        variants_chrom = self._required_variant_column("variants_chrom", n_variants)
        variants_pos = self._required_variant_column("variants_pos", n_variants)
        variants_id = self._variant_ids(n_variants)

        log.info(f"Writing to {output}")
        if layout != 2:
            raise NotImplementedError("Native BGENWriter currently supports BGEN layout 2 files.")

        compression_flag = self._compression_flag(compression)
        compressor = zstd.ZstdCompressor(level=3) if compression_flag == 2 else None
        with open(output, "wb") as handle:
            self._write_header(
                handle=handle,
                n_variants=n_variants,
                n_samples=n_samples,
                samples=[str(sample) for sample in samples],
                compression_flag=compression_flag,
                metadata=metadata,
            )
            for idx, variant_probabilities in enumerate(chain.from_iterable(probability_blocks)):
                variant_probabilities = np.ascontiguousarray(variant_probabilities, dtype=np.float64)
                alleles = self._alleles(variants_ref[idx], variants_alt[idx])
                if recorded_ploidy is not None:
                    ploidy = recorded_ploidy[idx]
                    variant_phased = hardcalls_are_phased
                    max_p = int(ploidy.max(initial=0))
                    width = max_p * len(alleles) if variant_phased else max_p + 1
                    variant_probabilities = variant_probabilities[:, :width]
                elif diploid_hardcalls and len(alleles) == 2:
                    variant_phased = hardcalls_are_phased
                    ploidy = 2
                else:
                    variant_probabilities = self._trim_trailing_nan_probability_columns(variant_probabilities)
                    variant_phased = self._variant_phased(variant_probabilities, alleles, phased)
                    ploidy = self._common_case_ploidy(variant_probabilities, alleles, variant_phased)
                    if ploidy is None:
                        ploidy = self._infer_ploidy(variant_probabilities, alleles, variant_phased)
                self._write_variant(
                    handle=handle,
                    varid=str(variants_id[idx]),
                    rsid=str(variants_id[idx]),
                    chrom=str(variants_chrom[idx]),
                    pos=int(variants_pos[idx]),
                    alleles=alleles,
                    probabilities=variant_probabilities,
                    ploidy=ploidy,
                    phased=variant_phased,
                    bit_depth=int(bit_depth),
                    compression_flag=compression_flag,
                    zstd_compressor=compressor,
                )

    @staticmethod
    def _compression_flag(compression: Optional[str]) -> int:
        if compression is None:
            return 0
        if compression == "zlib":
            return 1
        if compression == "zstd":
            return 2
        raise ValueError(f"compression type {compression!r} is not one of None, 'zlib', or 'zstd'.")

    @staticmethod
    def _write_header(
        *,
        handle,
        n_variants: int,
        n_samples: int,
        samples: list[str],
        compression_flag: int,
        metadata: Optional[str],
    ) -> None:
        metadata_bytes = b"" if metadata is None else str(metadata).encode("utf-8")
        header_len = 20 + len(metadata_bytes)
        flags = compression_flag | (2 << 2) | (1 << 31)

        sample_parts = []
        for sample in samples:
            sample_bytes = sample.encode("utf-8")
            if len(sample_bytes) > np.iinfo(np.uint16).max:
                raise ValueError("BGEN sample IDs cannot exceed uint16 length.")
            sample_parts.append(_U16.pack(len(sample_bytes)) + sample_bytes)
        sample_payload = b"".join(sample_parts)
        sample_block = _U32.pack(8 + len(sample_payload)) + _U32.pack(n_samples) + sample_payload

        after_offset = (
            _U32.pack(header_len)
            + _U32.pack(n_variants)
            + _U32.pack(n_samples)
            + b"bgen"
            + metadata_bytes
            + _U32.pack(flags)
            + sample_block
        )
        handle.write(_U32.pack(len(after_offset)))
        handle.write(after_offset)

    @classmethod
    def _write_variant(
        cls,
        *,
        handle,
        varid: str,
        rsid: str,
        chrom: str,
        pos: int,
        alleles: list[str],
        probabilities: np.ndarray,
        ploidy: Union[int, np.ndarray],
        phased: bool,
        bit_depth: int,
        compression_flag: int,
        zstd_compressor: Optional[zstd.ZstdCompressor],
    ) -> None:
        if _native_bgen is None:
            raise ImportError("Native BGEN support requires the compiled snputils.snp.io._bgen extension.")
        probabilities = np.ascontiguousarray(probabilities, dtype=np.float64)
        n_samples, width = probabilities.shape
        if len(alleles) > np.iinfo(np.uint16).max:
            raise ValueError("BGEN allele count cannot exceed uint16 range.")
        min_ploidy, max_ploidy, ploidy_array = cls._normalise_ploidy(ploidy, n_samples)
        encoded = _native_bgen.encode_layout2(
            probabilities,
            n_samples,
            width,
            len(alleles),
            min_ploidy,
            max_ploidy,
            bool(phased),
            int(bit_depth),
            ploidy_array if ploidy_array is not None else None,
        )

        if compression_flag == 0:
            genotype_block = _U32.pack(len(encoded)) + encoded
        elif compression_flag == 1:
            compressed = zlib.compress(encoded, level=6)
            genotype_block = _U32.pack(len(compressed) + 4) + _U32.pack(len(encoded)) + compressed
        else:
            if zstd_compressor is None:  # pragma: no cover - guarded by caller
                raise ValueError("Missing zstd compressor.")
            compressed = zstd_compressor.compress(encoded)
            genotype_block = _U32.pack(len(compressed) + 4) + _U32.pack(len(encoded)) + compressed

        handle.write(cls._variant_header(varid, rsid, chrom, pos, alleles))
        handle.write(genotype_block)

    @staticmethod
    def _normalise_ploidy(ploidy: Union[int, np.ndarray], n_samples: int) -> tuple[int, int, Optional[np.ndarray]]:
        if isinstance(ploidy, (int, np.integer)):
            value = int(ploidy)
            if value < 0 or value > 63:
                raise ValueError("BGEN ploidy must be in the 0-63 range.")
            return value, value, None
        ploidy_array = np.ascontiguousarray(ploidy, dtype=np.uint8)
        if ploidy_array.shape != (n_samples,):
            raise ValueError("BGEN ploidy array length must match sample count.")
        if np.any(ploidy_array > 63):
            raise ValueError("BGEN ploidy values must be in the 0-63 range.")
        return int(ploidy_array.min()), int(ploidy_array.max()), ploidy_array

    @staticmethod
    def _variant_header(varid: str, rsid: str, chrom: str, pos: int, alleles: list[str]) -> bytes:
        if pos < 0 or pos > np.iinfo(np.uint32).max:
            raise ValueError("BGEN variant positions must be in the uint32 range.")
        parts = [
            BGENWriter._u16_text(varid, "variant ID"),
            BGENWriter._u16_text(rsid, "RSID"),
            BGENWriter._u16_text(chrom, "chromosome"),
            _U32.pack(int(pos)),
            _U16.pack(len(alleles)),
        ]
        for allele in alleles:
            allele_bytes = str(allele).encode("utf-8")
            if len(allele_bytes) > np.iinfo(np.uint32).max:
                raise ValueError("BGEN allele strings cannot exceed uint32 length.")
            parts.append(_U32.pack(len(allele_bytes)) + allele_bytes)
        return b"".join(parts)

    @staticmethod
    def _u16_text(value: str, field: str) -> bytes:
        value_bytes = str(value).encode("utf-8")
        if len(value_bytes) > np.iinfo(np.uint16).max:
            raise ValueError(f"BGEN {field} cannot exceed uint16 length.")
        return _U16.pack(len(value_bytes)) + value_bytes

    def _probabilities(self, phased: Optional[bool]) -> np.ndarray:
        if self.__snpobj.calldata_gp is not None:
            gp, excluded = _probabilities_and_exclusions(
                self.__snpobj.calldata_gp, np.float64,
                genotypes=self.__snpobj.genotypes, ploidy=self.__snpobj.calldata_ploidy,
            )
            if self.__snpobj.genotypes is not None:
                gp = self._fill_absent_probabilities(gp, phased, excluded)
            return gp
        if self.__snpobj.genotypes is None:
            raise ValueError("BGENWriter requires either `calldata_gp` or `genotypes`.")
        gt_arr = _genotypes_with_missing(self.__snpobj.genotypes)
        return self._hardcalls_to_probabilities(
            gt_arr,
            phased=phased,
            ploidy=self.__snpobj.calldata_ploidy,
        )

    def _fill_absent_probabilities(
        self, gp: np.ndarray, phased: Optional[bool], excluded: Optional[np.ndarray],
    ) -> np.ndarray:
        """Fill merge/concat padding before opening the file, preserving every observed GP."""
        gt = self.__snpobj.genotypes
        ploidy = self.__snpobj.calldata_ploidy
        if gt.shape[:2] != gp.shape[:2] or (ploidy is not None and ploidy.shape != gp.shape[:2]):
            raise ValueError("Genotypes, ploidy and probabilities must share the same variant and sample axes.")

        # Scan only the first column in blocks. Trailing NaNs on haploid calls
        # are padding, and do not qualify a sample for hard-call substitution.
        shared = np.shares_memory(gp, self.__snpobj.calldata_gp)
        unphased = gp.shape[2] == 3 and not phased
        block_size = max(1, _HARDCALL_PROBABILITY_BLOCK_BYTES // max(1, gp.shape[1] * 24))
        for start in range(0, len(gp), block_size):
            rows = slice(start, start + block_size)
            eligible = np.isnan(gp[rows, :, 0])
            if excluded is not None:
                eligible &= ~excluded[rows]
            candidates = eligible.any(axis=1)
            if not candidates.any():
                continue
            # With three probability columns, all diploid calls are unphased.
            # Encode them together, limiting temporary buffers to one block.
            if unphased and (ploidy is None or ploidy[rows].max(initial=0) <= 2):
                alt = self.__snpobj.variants_alt
                if alt is None or not any("," in str(a) for a in np.asarray(alt[rows])[candidates]):
                    absent = eligible & np.isnan(gp[rows]).all(axis=2)
                    calls = _numeric_genotypes(gt[rows][absent])[None]
                    if not np.any(calls >= 0):
                        continue
                    copies = None if ploidy is None else ploidy[rows][absent][None]
                    fallback = self._hardcalls_to_probabilities(calls, False, copies)[0]
                    if np.isnan(fallback).all():
                        continue
                    if shared:
                        gp = gp.copy()
                        shared = False
                    gp[rows][absent, :fallback.shape[1]] = fallback
                    continue
            for idx in start + np.flatnonzero(candidates):
                absent = eligible[idx - start] & np.isnan(gp[idx]).all(axis=1)
                calls = _numeric_genotypes(gt[idx, absent])[None]
                if not np.any(calls >= 0):
                    continue
                if self.__snpobj.variants_alt is not None and "," in str(self.__snpobj.variants_alt[idx]):
                    raise ValueError("Filling absent BGEN probabilities requires biallelic hard calls.")
                copies = None if ploidy is None else ploidy[idx, absent][None]
                # Width two is compatible with either phase. With no observed
                # diploid probabilities, follow the hard-call export default.
                use_phase = phased
                if use_phase is None:
                    widths = np.isfinite(gp[idx]).sum(axis=1)
                    use_phase = widths.max(initial=0) > 2 and SNPObject._bgen_biallelic_rows_look_phased(
                        gp[idx], widths
                    )
                if use_phase and calls.ndim == 2:
                    # Haploid and homozygous calls have unambiguous phase.
                    validate_hardcall_values(calls, allowed_values=(0, 1, 2))
                    n = 2 if copies is None else copies
                    if np.any(calls > n):
                        raise ValueError("A genotype dosage exceeds its recorded ploidy.")
                    if np.any((calls >= 0) & (calls != 0) & (calls != n)):
                        raise ValueError("Phased BGEN export requires haplotype calls for heterozygotes.")
                    allele = np.where(calls >= 0, calls > 0, -1)
                    calls = np.stack([allele, np.where(n == 1, -1, allele)], axis=-1)
                fallback = self._hardcalls_to_probabilities(calls, use_phase, copies)[0]
                if np.isnan(fallback).all():
                    continue
                width = fallback.shape[1]
                if width > gp.shape[2]:
                    expanded = np.full((*gp.shape[:2], width), np.nan, dtype=gp.dtype)
                    expanded[:, :, :gp.shape[2]] = gp
                    gp = expanded
                    shared = False
                elif shared:
                    gp = gp.copy()
                    shared = False
                gp[idx, absent, :width] = fallback
        return gp

    @staticmethod
    def _hardcalls_to_probabilities(
        genotypes: np.ndarray,
        phased: Optional[bool],
        ploidy: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if genotypes.ndim != 3 and ploidy is not None and phased:
            raise ValueError("Phased BGEN export requires haplotype calls or phased probabilities.")
        max_dosage = int(ploidy.max(initial=0)) if ploidy is not None else 2
        allowed_values = (0, 1) if genotypes.ndim == 3 else tuple(range(max_dosage + 1))
        if genotypes.dtype.kind not in "biu" or genotypes.max(initial=0) > allowed_values[-1]:
            numeric = validate_hardcall_values(genotypes, allowed_values=allowed_values)
            if genotypes.dtype.kind not in "biuf":
                genotypes = numeric
            del numeric  # Release the validation buffer before allocating probabilities.
        # Both NaN and negative sentinels are missing.
        diploid_alleles = genotypes.ndim == 3 and genotypes.shape[2] == 2
        haploid_3d = None
        if diploid_alleles:
            first, second = genotypes[..., 0], genotypes[..., 1]
            if ploidy is not None:
                if ploidy.shape != genotypes.shape[:2] or np.any((ploidy < 0) | (ploidy > 2)):
                    raise ValueError("BGEN hard-call export requires matching haploid or diploid ploidy.")
                if np.any(((ploidy == 1) & (second >= 0)) | ((ploidy == 0) & ((first >= 0) | (second >= 0)))):
                    raise ValueError("A called genotype is incompatible with its recorded ploidy.")
                haploid_3d = ploidy == 1
                missing = np.where(haploid_3d, ~(first >= 0), ~((first >= 0) & (second >= 0)))
            else:
                missing = ~((first >= 0) & (second >= 0))
        else:
            missing = ~(genotypes >= 0)
            if genotypes.ndim == 3:
                missing = missing.any(axis=2)
        if genotypes.ndim == 3 and phased:
            n_variants, n_samples, n_alleles = genotypes.shape
            if n_alleles != 2:
                raise ValueError("Phased BGEN export expects genotype shape (n_snps, n_samples, 2).")
            probabilities = np.zeros((n_variants, n_samples, 4), dtype=np.float64)
            probabilities[:, :, 0] = genotypes[:, :, 0] == 0
            probabilities[:, :, 1] = genotypes[:, :, 0] == 1
            probabilities[:, :, 2] = genotypes[:, :, 1] == 0
            probabilities[:, :, 3] = genotypes[:, :, 1] == 1
            if haploid_3d is not None and np.any(haploid_3d):
                probabilities[haploid_3d, 2:] = np.nan
            probabilities[missing, :] = np.nan
            return probabilities

        if diploid_alleles:
            dosage = np.add(first, second, dtype=np.result_type(genotypes.dtype, np.int16))
            if haploid_3d is not None and np.any(haploid_3d):
                called_hap = haploid_3d & ~missing
                dosage = dosage.copy()
                dosage[called_hap] = first[called_hap]
        elif genotypes.ndim == 3:
            dosage = genotypes.sum(axis=2, dtype=np.result_type(genotypes.dtype, np.int16))
        elif genotypes.ndim == 2:
            dosage = genotypes
        else:
            raise ValueError("`genotypes` must be a 2D hard-call or 3D allele array.")

        if ploidy is not None and np.any(dosage > ploidy):
            raise ValueError("A genotype dosage exceeds its recorded ploidy.")
        n_variants, n_samples = dosage.shape
        probabilities = np.zeros((n_variants, n_samples, max_dosage + 1), dtype=np.float64)
        for genotype_value in range(max_dosage + 1):
            probabilities[:, :, genotype_value] = dosage == genotype_value
            if ploidy is not None:
                probabilities[:, :, genotype_value][ploidy < genotype_value] = np.nan
        if haploid_3d is not None and np.any(haploid_3d):
            probabilities[haploid_3d, 2:] = np.nan
        probabilities[missing, :] = np.nan
        return probabilities

    def _samples(self, n_samples: int) -> np.ndarray:
        if self.__snpobj.samples is None:
            return np.asarray([str(i) for i in range(n_samples)], dtype=object)
        samples = np.asarray(self.__snpobj.samples, dtype=object)
        if samples.shape[0] != n_samples:
            raise ValueError(f"samples length ({samples.shape[0]}) must match genotype sample count ({n_samples}).")
        return samples

    def _required_variant_column(self, attr: str, n_variants: int) -> np.ndarray:
        values = getattr(self.__snpobj, attr)
        if values is None:
            raise ValueError(f"BGENWriter requires `{attr}`.")
        arr = np.asarray(values)
        if arr.shape[0] != n_variants:
            raise ValueError(f"{attr} length ({arr.shape[0]}) must match number of variants ({n_variants}).")
        return arr

    def _variant_ids(self, n_variants: int) -> np.ndarray:
        if self.__snpobj.variants_id is None:
            return np.asarray([f"variant_{idx}" for idx in range(n_variants)], dtype=object)
        arr = np.asarray(self.__snpobj.variants_id, dtype=object)
        if arr.shape[0] != n_variants:
            raise ValueError(f"variants_id length ({arr.shape[0]}) must match number of variants ({n_variants}).")
        return arr

    @staticmethod
    def _variant_phased(probabilities: np.ndarray, alleles: list[str], phased: Optional[bool]) -> bool:
        if phased is not None:
            return bool(phased)

        n_alleles = len(alleles)
        if n_alleles == 2:
            if probabilities.shape[1] == 3:
                return False
            if probabilities.shape[1] == 4 and not np.isnan(probabilities[:, 3]).all():
                return True

        counts = BGENWriter._nonmissing_probability_counts(probabilities)
        counts = counts[counts > 0]
        if counts.size == 0:
            return probabilities.shape[1] == 4 and n_alleles == 2

        phased_ploidy = [BGENWriter._phased_ploidy_from_width(int(count), n_alleles) for count in counts]
        unphased_ploidy = [BGENWriter._unphased_ploidy_from_width(int(count), n_alleles) for count in counts]
        phased_possible = all(ploidy is not None for ploidy in phased_ploidy)
        unphased_possible = all(ploidy is not None for ploidy in unphased_ploidy)

        if phased_possible and not unphased_possible:
            return True
        if unphased_possible and not phased_possible:
            return False

        if phased_possible and unphased_possible:
            # For phased data, each haplotype contributes one probability per allele
            # and each haplotype's allele probabilities sum to one. Unphased rows
            # instead sum to one across the full genotype distribution.
            if BGENWriter._looks_phased(probabilities, n_alleles, phased_ploidy):
                return True

        if probabilities.shape[1] == 4 and n_alleles == 2 and not np.isnan(probabilities[:, 3]).all():
            return True
        return False

    @staticmethod
    def _common_case_ploidy(
        probabilities: np.ndarray,
        alleles: list[str],
        phased: bool,
    ) -> Optional[int]:
        if len(alleles) != 2:
            return None

        expected_width = 4 if phased else 3
        if probabilities.shape[1] != expected_width:
            return None

        finite = np.isfinite(probabilities)
        if finite.all():
            return 2

        row_missing = ~finite.any(axis=1)
        if np.all(row_missing | finite.all(axis=1)):
            return 2
        return None

    @staticmethod
    def _trim_trailing_nan_probability_columns(probabilities: np.ndarray) -> np.ndarray:
        keep = probabilities.shape[1]
        while keep > 0 and np.isnan(probabilities[:, keep - 1]).all():
            keep -= 1
        # When every sample is missing, retain the width of the genotype layout.
        return probabilities[:, :keep] if keep else probabilities

    @staticmethod
    def _nonmissing_probability_counts(probabilities: np.ndarray) -> np.ndarray:
        finite = np.isfinite(probabilities)
        counts = finite.sum(axis=1)
        for sample_idx, count in enumerate(counts):
            if count == 0:
                continue
            if finite[sample_idx, :count].all() and not finite[sample_idx, count:].any():
                continue
            raise ValueError(
                "BGEN probability rows may only contain NaN values as all-missing rows "
                "or as trailing padding for lower-ploidy samples."
            )
        return counts

    @staticmethod
    def _phased_ploidy_from_width(width: int, n_alleles: int) -> Optional[int]:
        if n_alleles <= 0 or width <= 0 or width % n_alleles != 0:
            return None
        return width // n_alleles

    @staticmethod
    def _unphased_ploidy_from_width(width: int, n_alleles: int) -> Optional[int]:
        if width <= 0 or n_alleles <= 0:
            return None
        for ploidy in range(0, 64):
            if math.comb(ploidy + n_alleles - 1, n_alleles - 1) == width:
                return ploidy
        return None

    @staticmethod
    def _looks_phased(
        probabilities: np.ndarray,
        n_alleles: int,
        ploidies: list[Optional[int]],
    ) -> bool:
        for sample_probabilities, ploidy in zip(probabilities, ploidies):
            if ploidy is None:
                return False
            if np.isnan(sample_probabilities).all():
                continue
            width = ploidy * n_alleles
            haplotypes = sample_probabilities[:width].reshape(ploidy, n_alleles)
            if not np.allclose(haplotypes.sum(axis=1), 1.0, atol=1e-4, rtol=0):
                return False
        return True

    @staticmethod
    def _infer_ploidy(probabilities: np.ndarray, alleles: list[str], phased: bool) -> Union[int, np.ndarray]:
        n_alleles = len(alleles)
        counts = BGENWriter._nonmissing_probability_counts(probabilities)
        ploidies = np.empty(probabilities.shape[0], dtype=np.uint8)
        inferred = []

        for count in counts:
            if count == 0:
                inferred.append(None)
                continue
            if phased:
                ploidy = BGENWriter._phased_ploidy_from_width(int(count), n_alleles)
            else:
                ploidy = BGENWriter._unphased_ploidy_from_width(int(count), n_alleles)
            if ploidy is None:
                mode = "phased" if phased else "unphased"
                if phased and n_alleles == 2:
                    raise ValueError(
                        f"Biallelic diploid phased BGEN probabilities require 4 columns; "
                        f"got {int(count)}."
                    )
                raise ValueError(
                    f"Cannot infer {mode} BGEN ploidy from {count} probability columns "
                    f"and {n_alleles} alleles."
                )
            inferred.append(ploidy)

        fallback_ploidy = max((ploidy for ploidy in inferred if ploidy is not None), default=None)
        if fallback_ploidy is None:
            # An all-missing haploid variant can have just two probability columns.
            width = probabilities.shape[1]
            if phased:
                ploidy = BGENWriter._phased_ploidy_from_width(width, n_alleles)
            else:
                ploidy = BGENWriter._unphased_ploidy_from_width(width, n_alleles)
            return 2 if ploidy is None else ploidy
        for idx, ploidy in enumerate(inferred):
            ploidies[idx] = fallback_ploidy if ploidy is None else ploidy

        if np.all(ploidies == ploidies[0]):
            return int(ploidies[0])
        return ploidies

    @staticmethod
    def _alleles(ref: Union[str, bytes], alt: Union[str, bytes]) -> list[str]:
        ref_text = str(ref)
        alt_text = str(alt)
        if not ref_text or ref_text == "." or not alt_text or alt_text == ".":
            raise ValueError("BGENWriter requires non-missing REF and ALT alleles.")
        return [ref_text] + alt_text.split(",")
