import numpy as np


PHASED_ALLELE_FULL_READ_BYTES = 64 * 1024 * 1024
PHASED_ALLELE_CHUNK_BYTES = 16 * 1024 * 1024
PHASED_ALLELE_MAX_CHUNK_VARIANTS = 512


def _allele_int32_bytes(num_variants: int, num_samples: int) -> int:
    return int(num_variants) * 2 * int(num_samples) * np.dtype(np.int32).itemsize


def _phased_chunk_size(num_variants: int, num_samples: int) -> int:
    bytes_per_variant = 2 * int(num_samples) * np.dtype(np.int32).itemsize
    if bytes_per_variant == 0:
        return int(num_variants)
    return max(
        1,
        min(
            int(num_variants),
            PHASED_ALLELE_MAX_CHUNK_VARIANTS,
            PHASED_ALLELE_CHUNK_BYTES // bytes_per_variant,
        ),
    )


def estimate_phased_alleles_peak_bytes(
    num_variants: int,
    num_samples: int,
    *,
    require_phase: bool = False,
    threads: int = 1,
) -> int:
    output_bytes = int(num_variants) * int(num_samples) * 2 * np.dtype(np.int8).itemsize
    int32_bytes = _allele_int32_bytes(num_variants, num_samples)
    phase_bytes = (
        int(num_variants) * int(num_samples) * np.dtype(np.bool_).itemsize
        if require_phase
        else 0
    )
    if int32_bytes <= PHASED_ALLELE_FULL_READ_BYTES:
        return output_bytes + int32_bytes + phase_bytes

    worker_count = min(max(int(threads), 1), max(int(num_variants), 1))
    worker_variants = (int(num_variants) + worker_count - 1) // worker_count
    worker_int32_bytes = _allele_int32_bytes(worker_variants, num_samples)
    if worker_int32_bytes <= PHASED_ALLELE_FULL_READ_BYTES:
        return output_bytes + int32_bytes + phase_bytes

    chunk_size = _phased_chunk_size(worker_variants, num_samples)
    chunk_bytes = worker_count * _allele_int32_bytes(chunk_size, num_samples)
    chunk_phase_bytes = (
        worker_count
        * chunk_size
        * int(num_samples)
        * np.dtype(np.bool_).itemsize
        if require_phase
        else 0
    )
    return output_bytes + chunk_bytes + chunk_phase_bytes


def _is_contiguous_variant_chunk(variant_idxs: np.ndarray) -> bool:
    return (
        variant_idxs.size > 0
        and int(variant_idxs[-1]) - int(variant_idxs[0]) + 1 == variant_idxs.size
        and np.all(np.diff(variant_idxs) == 1)
    )


def _min_phased_allele_dtype(max_allele: int) -> np.dtype:
    if max_allele <= np.iinfo(np.int8).max:
        return np.dtype(np.int8)
    if max_allele <= np.iinfo(np.int16).max:
        return np.dtype(np.int16)
    return np.dtype(np.int32)


def read_phased_alleles(
    pgen_reader,
    variant_idxs: np.ndarray,
    num_variants: int,
    num_samples: int,
    *,
    require_phase: bool = False,
    dtype: np.dtype = np.int8,
) -> np.ndarray:
    """Read diploid alleles into a compact `(variants, samples, 2)` signed integer array."""
    out_dtype = np.dtype(dtype)
    if out_dtype not in (np.dtype(np.int8), np.dtype(np.int16), np.dtype(np.int32)):
        raise ValueError("Phased PGEN output dtype must be int8, int16, or int32.")
    genotypes = np.empty((num_variants, num_samples, 2), dtype=out_dtype)
    return _read_phased_alleles_impl(
        pgen_reader,
        variant_idxs,
        genotypes,
        require_phase=require_phase,
        allow_widen=True,
    )


def read_phased_alleles_into(
    pgen_reader,
    variant_idxs: np.ndarray,
    genotypes: np.ndarray,
    *,
    require_phase: bool = False,
) -> np.ndarray:
    """Read diploid alleles directly into a `(variants, samples, 2)` signed integer array."""
    if (
        genotypes.ndim != 3
        or genotypes.shape[2] != 2
        or genotypes.dtype not in (np.dtype(np.int8), np.dtype(np.int16), np.dtype(np.int32))
    ):
        raise ValueError(
            "Phased PGEN output must have shape (variants, samples, 2) and dtype int8, int16, or int32."
        )
    return _read_phased_alleles_impl(
        pgen_reader,
        variant_idxs,
        genotypes,
        require_phase=require_phase,
        allow_widen=False,
    )


def _read_phased_alleles_impl(
    pgen_reader,
    variant_idxs: np.ndarray,
    genotypes: np.ndarray,
    *,
    require_phase: bool,
    allow_widen: bool,
) -> np.ndarray:
    num_variants, num_samples, _ = genotypes.shape
    if num_variants == 0 or num_samples == 0:
        return genotypes

    variant_idxs = np.asarray(variant_idxs, dtype=np.uint32).ravel()
    if variant_idxs.size != num_variants:
        raise ValueError("The number of PGEN variant indexes must match the output row count.")
    allele_cols = 2 * int(num_samples)

    if _allele_int32_bytes(num_variants, num_samples) <= PHASED_ALLELE_FULL_READ_BYTES:
        allele_buffer = np.empty((num_variants, allele_cols), dtype=np.int32)
        if require_phase:
            phase_present = np.empty((num_variants, num_samples), dtype=np.bool_)
            if _is_contiguous_variant_chunk(variant_idxs):
                pgen_reader.read_alleles_and_phasepresent_range(
                    int(variant_idxs[0]),
                    int(variant_idxs[-1]) + 1,
                    allele_buffer,
                    phase_present,
                )
            else:
                pgen_reader.read_alleles_and_phasepresent_list(
                    variant_idxs,
                    allele_buffer,
                    phase_present,
                )
            _raise_if_unphased_heterozygote(
                allele_buffer.reshape((num_variants, num_samples, 2)),
                phase_present,
            )
        else:
            if _is_contiguous_variant_chunk(variant_idxs):
                pgen_reader.read_alleles_range(
                    int(variant_idxs[0]),
                    int(variant_idxs[-1]) + 1,
                    allele_buffer,
                )
            else:
                pgen_reader.read_alleles_list(variant_idxs, allele_buffer)
        max_allele = int(allele_buffer.max())
        if max_allele > np.iinfo(genotypes.dtype).max:
            needed = _min_phased_allele_dtype(max_allele)
            if not allow_widen:
                raise OverflowError(
                    f"PGEN allele index {max_allele} exceeds output buffer dtype {genotypes.dtype}; "
                    f"requires {needed}."
                )
            genotypes = np.empty((num_variants, num_samples, 2), dtype=needed)
        np.copyto(
            genotypes.reshape(num_variants, allele_cols),
            allele_buffer,
            casting="unsafe",
        )
        return genotypes

    chunk_size = _phased_chunk_size(num_variants, num_samples)
    allele_chunk = np.empty((chunk_size, allele_cols), dtype=np.int32)
    phase_chunk = np.empty((chunk_size, num_samples), dtype=np.bool_) if require_phase else None

    for start in range(0, num_variants, chunk_size):
        stop = min(start + chunk_size, num_variants)
        chunk_len = stop - start
        chunk_variant_idxs = variant_idxs[start:stop]
        chunk = allele_chunk[:chunk_len]
        phase = phase_chunk[:chunk_len] if phase_chunk is not None else None

        if _is_contiguous_variant_chunk(chunk_variant_idxs):
            if require_phase:
                pgen_reader.read_alleles_and_phasepresent_range(
                    int(chunk_variant_idxs[0]),
                    int(chunk_variant_idxs[-1]) + 1,
                    chunk,
                    phase,
                )
            else:
                pgen_reader.read_alleles_range(
                    int(chunk_variant_idxs[0]),
                    int(chunk_variant_idxs[-1]) + 1,
                    chunk,
                )
        else:
            if require_phase:
                pgen_reader.read_alleles_and_phasepresent_list(chunk_variant_idxs, chunk, phase)
            else:
                pgen_reader.read_alleles_list(chunk_variant_idxs, chunk)

        if require_phase:
            _raise_if_unphased_heterozygote(
                chunk.reshape((chunk_len, num_samples, 2)),
                phase,
            )

        max_allele = int(chunk.max())
        if max_allele > np.iinfo(genotypes.dtype).max:
            needed = _min_phased_allele_dtype(max_allele)
            if not allow_widen:
                raise OverflowError(
                    f"PGEN allele index {max_allele} exceeds output buffer dtype {genotypes.dtype}; "
                    f"requires {needed}."
                )
            widened = np.empty((num_variants, num_samples, 2), dtype=needed)
            if start > 0:
                widened[:start] = genotypes[:start]
            genotypes = widened

        np.copyto(
            genotypes[start:stop].reshape(chunk_len, allele_cols),
            chunk,
            casting="unsafe",
        )

    return genotypes


class UnphasedHeterozygoteError(ValueError):
    """A requested PGEN heterozygote has no known haplotype order."""


def _raise_if_unphased_heterozygote(alleles: np.ndarray, phase_present: np.ndarray) -> None:
    called = np.all(alleles >= 0, axis=2)
    heterozygous = alleles[:, :, 0] != alleles[:, :, 1]
    if np.any(called & heterozygous & ~phase_present):
        raise UnphasedHeterozygoteError(
            "Cannot read unphased heterozygous PGEN genotypes with genotype_mode='phased'; "
            "use genotype_mode='dosage' to load 0/1/2 genotype dosages."
        )
