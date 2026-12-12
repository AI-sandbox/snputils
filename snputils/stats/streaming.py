from __future__ import annotations

from itertools import chain
from os import PathLike
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from snputils._utils.genotypes import _genotypes_with_gp_mask
from snputils._utils.ancestry import (
    align_lai_columns,
    canonical_chromosome,
    identifier_strings,
    known_lai_mask,
    snp_indices_by_chromosome,
)
from snputils._utils.allele_freq import (
    _ancestry_mask, _observed_heterozygotes, _pseudohaploid_scan_length,
    _update_pseudohaploid_scan_state, _validate_allele_freq_genotypes, aggregate_pop_allele_freq,
)


def _slice_variant_axis(arr: Any, start: int, stop: int) -> Any:
    if arr is None:
        return None
    arr = np.asanyarray(arr)
    if arr.ndim == 0:
        return arr
    return arr[start:stop, ...]


def _iter_snpobject_chunks(snpobj: Any, chunk_size: int) -> Iterator[Any]:
    """
    Yield variant-axis SNPObject chunks from an in-memory SNPObject.
    """
    from snputils.snp.genobj.snpobj import SNPObject

    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1.")

    n_snps = snpobj.n_snps
    for start in range(0, n_snps, int(chunk_size)):
        stop = min(start + int(chunk_size), n_snps)
        yield SNPObject(
            genotypes=_slice_variant_axis(snpobj.genotypes, start, stop),
            calldata_gp=_slice_variant_axis(snpobj.calldata_gp, start, stop),
            samples=None if snpobj.samples is None else np.asanyarray(snpobj.samples),
            variants_ref=_slice_variant_axis(snpobj.variants_ref, start, stop),
            variants_alt=_slice_variant_axis(snpobj.variants_alt, start, stop),
            variants_chrom=_slice_variant_axis(snpobj.variants_chrom, start, stop),
            variants_filter_pass=_slice_variant_axis(snpobj.variants_filter_pass, start, stop),
            variants_id=_slice_variant_axis(snpobj.variants_id, start, stop),
            variants_pos=_slice_variant_axis(snpobj.variants_pos, start, stop),
            variants_qual=_slice_variant_axis(snpobj.variants_qual, start, stop),
            calldata_ploidy=_slice_variant_axis(snpobj.calldata_ploidy, start, stop),
            calldata_lai=_slice_variant_axis(snpobj.calldata_lai, start, stop),
            ancestry_map=snpobj.ancestry_map,
        )


def _chrom_order_key(canon: str) -> Tuple[int, int, str]:
    if canon.isdigit():
        return (0, int(canon), canon)
    special = {
        "x": 23,
        "y": 24,
        "xy": 25,
        "par1": 25,
        "par2": 25,
        "m": 26,
        "mt": 26,
        "mitochondria": 26,
        "mitochondrial": 26,
        "mitochondrion": 26,
    }.get(canon)
    if special is not None:
        return (1, special, canon)
    return (2, 0, canon)


class _IterWindowsLAIMapper:
    def __init__(
        self,
        lai_reader: Any,
        *,
        chunk_size: int,
        iter_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("lai_chunk_size must be >= 1.")
        if not hasattr(lai_reader, "iter_windows") or not callable(getattr(lai_reader, "iter_windows")):
            raise TypeError("LAI reader must implement `iter_windows(...)`.")

        self._lai_reader = lai_reader
        self._chunk_size = int(chunk_size)
        self._iter_kwargs = dict(iter_kwargs or {})
        self._window_iter = iter(
            lai_reader.iter_windows(chunk_size=self._chunk_size, **self._iter_kwargs)
        )
        self._buf_chrom: Optional[List[str]] = None
        self._buf_starts: Optional[np.ndarray] = None
        self._buf_ends: Optional[np.ndarray] = None
        self._buf_calls: Optional[Any] = None
        self._buf_idx = 0
        self._eof = False
        self._saw_any_raw_window = False
        self._calls_dtype: Optional[np.dtype] = None

        self._last_buf_chrom: Optional[str] = None
        self._last_buf_chrom_key: Optional[Tuple[int, int, str]] = None
        self._last_buf_start: Optional[float] = None
        self._seen_buf_chroms: set[str] = set()
        self._unsorted_detected = False

        self._active_chrom: Optional[str] = None
        self._active_stack: List[Tuple[float, Any]] = []
        self._last_snp_chrom_key: Optional[Tuple[int, int, str]] = None
        self._last_snp_pos: Optional[float] = None

        self._fallback_windows = None
        self._fallback_groups = None
        self._fallback_calls = None

    @staticmethod
    def _validate_and_align_window_chunk(chunk, samples, n_samples):
        from snputils._utils.ancestry import normalize_window_lai_codes

        lai = normalize_window_lai_codes(np.asanyarray(chunk.get("lai")))
        if lai.ndim != 2 or lai.shape[1] % 2:
            raise ValueError("LAI windows must have a 2D array with an even number of haplotype columns.")
        if lai.shape[0] == 0:
            return None
        chrom = np.asanyarray(chunk.get("chromosomes"))
        pos = np.asanyarray(chunk.get("physical_pos"))
        if chrom.shape != (len(lai),) or pos.shape != (len(lai), 2):
            raise ValueError("LAI windows require chromosome labels and physical start and end positions.")
        if samples is not None:
            lai = align_lai_columns(lai, chunk.get("haplotypes"), chunk.get("samples"), samples)
        if lai.shape[1] != 2 * n_samples:
            raise ValueError("LAI sample count does not match SNP sample count.")
        return chrom, pos, lai

    def _fill_buffer(self, samples, n_samples) -> bool:
        import pandas as pd

        if self._buf_calls is not None and self._buf_idx < len(self._buf_calls):
            return True
        self._buf_chrom = None
        self._buf_starts = None
        self._buf_ends = None
        self._buf_calls = None
        self._buf_idx = 0
        if self._eof:
            return False

        for chunk in self._window_iter:
            validated = self._validate_and_align_window_chunk(chunk, samples, n_samples)
            if validated is None:
                continue
            chrom, pos, lai = validated
            self._saw_any_raw_window = True
            if self._calls_dtype is None:
                self._calls_dtype = lai.dtype

            starts_raw = pos[:, 0]
            ends_raw = pos[:, 1]
            bad_coords = (
                pd.isna(np.asarray(starts_raw))
                | np.ma.getmask(starts_raw)
                | pd.isna(np.asarray(ends_raw))
                | np.ma.getmask(ends_raw)
            )
            if bool(np.all(bad_coords)):
                continue
            if bool(np.any(bad_coords)):
                valid_mask = ~bad_coords
                chrom = chrom[valid_mask]
                starts_raw = starts_raw[valid_mask]
                ends_raw = ends_raw[valid_mask]
                lai = lai[valid_mask]

            canon_chroms = [canonical_chromosome(c) for c in np.asarray(chrom).tolist()]
            starts_f = np.asarray(starts_raw, dtype=np.float64)
            ends_f = np.asarray(ends_raw, dtype=np.float64)

            for c_str, s_val in zip(canon_chroms, starts_f.tolist()):
                c_key = _chrom_order_key(c_str)
                if self._last_buf_chrom is not None:
                    if c_str != self._last_buf_chrom:
                        if c_str in self._seen_buf_chroms or (
                            self._last_buf_chrom_key is not None and c_key < self._last_buf_chrom_key
                        ):
                            self._unsorted_detected = True
                            break
                    elif self._last_buf_start is not None and s_val < self._last_buf_start:
                        self._unsorted_detected = True
                        break
                self._seen_buf_chroms.add(c_str)
                self._last_buf_chrom = c_str
                self._last_buf_chrom_key = c_key
                self._last_buf_start = s_val

            self._buf_chrom = canon_chroms
            self._buf_starts = starts_f
            self._buf_ends = ends_f
            self._buf_calls = lai.reshape(-1, n_samples, 2)
            self._buf_idx = 0
            return True

        self._eof = True
        return False

    def _switch_to_fallback(self, samples, n_samples) -> None:
        from snputils.ancestry.genobj.local import LocalAncestryObject

        self._active_stack.clear()
        self._buf_chrom = None
        self._buf_starts = None
        self._buf_ends = None
        self._buf_calls = None

        chromosomes = []
        positions = []
        calls = []
        fresh_iter = self._lai_reader.iter_windows(chunk_size=self._chunk_size, **self._iter_kwargs)
        for chunk in fresh_iter:
            validated = self._validate_and_align_window_chunk(chunk, samples, n_samples)
            if validated is None:
                continue
            chrom, pos, lai = validated
            chromosomes.append(chrom.copy())
            positions.append(pos.copy())
            calls.append(lai.copy())

        if not calls:
            raise ValueError("No LAI windows available in the provided LAI reader.")

        self._fallback_windows = LocalAncestryObject(
            haplotypes=None,
            chromosomes=_concatenate_window_arrays(chromosomes),
            physical_pos=_concatenate_window_arrays(positions),
            lai=_concatenate_window_arrays(calls),
        )
        self._fallback_groups = self._fallback_windows._windows_by_chromosome()
        self._fallback_calls = self._fallback_windows.lai.reshape(-1, n_samples, 2)

    def _map_with_fallback(self, variants_chrom, variants_pos, n_samples_expected):
        indexes = self._fallback_windows._snp_window_indices(
            np.asanyarray(variants_chrom), np.asanyarray(variants_pos), self._fallback_groups,
        )
        assigned = indexes >= 0
        lai = np.ma.masked_all((len(indexes), n_samples_expected, 2), dtype=self._fallback_calls.dtype)
        lai[assigned] = self._fallback_calls[indexes[assigned]]
        return lai

    def map_chunk(self, *, variants_chrom, variants_pos, n_samples_expected, samples):
        if self._fallback_windows is not None:
            return self._map_with_fallback(variants_chrom, variants_pos, n_samples_expected)

        if not self._saw_any_raw_window:
            self._fill_buffer(samples, n_samples_expected)
            if not self._saw_any_raw_window:
                raise ValueError("No LAI windows available in the provided LAI reader.")
        if self._unsorted_detected:
            self._switch_to_fallback(samples, n_samples_expected)
            return self._map_with_fallback(variants_chrom, variants_pos, n_samples_expected)

        chrom_arr = np.asanyarray(variants_chrom)
        pos_arr = np.asanyarray(variants_pos)
        if len(pos_arr) != len(chrom_arr):
            raise ValueError("`variants_pos` and `variants_chrom` must have the same length.")

        grouped = snp_indices_by_chromosome(chrom_arr, pos_arr)
        pos_plain = np.asarray(pos_arr)
        entries: List[Tuple[Tuple[int, int, str], float, str, int]] = []
        for raw_chrom, rows in grouped.items():
            if rows.size == 0:
                continue
            c_str = canonical_chromosome(raw_chrom)
            c_key = _chrom_order_key(c_str)
            for r_idx in rows.tolist():
                entries.append((c_key, float(pos_plain[r_idx]), c_str, int(r_idx)))

        assert self._calls_dtype is not None
        out = np.ma.masked_all((len(pos_arr), n_samples_expected, 2), dtype=self._calls_dtype)
        if not entries:
            return out

        entries.sort(key=lambda item: (item[0], item[1]))
        first_key, first_pos = entries[0][0], entries[0][1]
        if self._last_snp_chrom_key is not None:
            if first_key < self._last_snp_chrom_key or (
                first_key == self._last_snp_chrom_key
                and self._last_snp_pos is not None
                and first_pos < self._last_snp_pos
            ):
                self._switch_to_fallback(samples, n_samples_expected)
                return self._map_with_fallback(variants_chrom, variants_pos, n_samples_expected)

        for c_key, pos_f, c_str, snp_idx in entries:
            if self._active_chrom is not None and c_str != self._active_chrom:
                self._active_stack.clear()
                self._active_chrom = None

            while self._fill_buffer(samples, n_samples_expected):
                if self._unsorted_detected:
                    self._switch_to_fallback(samples, n_samples_expected)
                    return self._map_with_fallback(variants_chrom, variants_pos, n_samples_expected)
                assert self._buf_chrom is not None
                assert self._buf_starts is not None
                assert self._buf_ends is not None
                assert self._buf_calls is not None
                idx = self._buf_idx
                w_chrom = self._buf_chrom[idx]
                w_key = _chrom_order_key(w_chrom)
                if w_key < c_key:
                    self._buf_idx += 1
                    continue
                if w_key > c_key:
                    break
                w_start = float(self._buf_starts[idx])
                if w_start > pos_f:
                    break
                w_end = float(self._buf_ends[idx])
                row_copy = self._buf_calls[idx].copy()
                self._buf_idx += 1
                self._active_chrom = c_str
                while self._active_stack and self._active_stack[-1][0] <= w_end:
                    self._active_stack.pop()
                if w_end >= pos_f:
                    self._active_stack.append((w_end, row_copy))

            while self._active_stack and self._active_stack[-1][0] < pos_f:
                self._active_stack.pop()
            if self._active_stack and self._active_chrom == c_str:
                out[snp_idx] = self._active_stack[-1][1]

            self._last_snp_chrom_key = c_key
            self._last_snp_pos = pos_f

        return out


def _concatenate_window_arrays(parts):
    if len(parts) == 1:
        return parts[0]
    concatenate = np.ma.concatenate if any(np.ma.is_masked(part) for part in parts) else np.concatenate
    return concatenate(parts)


def _coerce_lai_source(
    laiobj: Any,
    *,
    lai_chunk_size: int,
    lai_iter_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Any], Optional[_IterWindowsLAIMapper]]:
    if laiobj is None:
        return None, None

    source = laiobj
    if isinstance(source, (str, PathLike)):
        from snputils.ancestry.io.local.read import LAIReader

        source = LAIReader(source)

    if hasattr(source, "iter_windows") and callable(getattr(source, "iter_windows")):
        return None, _IterWindowsLAIMapper(
            source,
            chunk_size=lai_chunk_size,
            iter_kwargs=lai_iter_kwargs,
        )

    if hasattr(source, "convert_to_snp_level") and callable(getattr(source, "convert_to_snp_level")):
        return source, None

    if hasattr(source, "read") and callable(getattr(source, "read")):
        loaded = source.read()
        if hasattr(loaded, "convert_to_snp_level") and callable(getattr(loaded, "convert_to_snp_level")):
            return loaded, None

    raise TypeError(
        "`laiobj` must be one of: LocalAncestryObject, LAI reader/path, "
        "or an object implementing `read()` that returns a LocalAncestryObject."
    )


def _frequency_chunks_with_lai(chunks, ancestry, lai_object, lai_window_mapper):
    """Resolve ancestry and verify the sample axis before scanning or counting."""
    first = True
    for chunk in chunks:
        if ancestry is None and getattr(chunk, "calldata_gp", None) is not None:
            chunk = chunk._with_probability_calls(count_partial=True)
        if chunk is None or getattr(chunk, "genotypes", None) is None:
            continue
        gt = _genotypes_with_gp_mask(chunk.genotypes, getattr(chunk, "calldata_gp", None))
        gt = np.asanyarray(gt)
        if gt.ndim not in (2, 3):
            raise ValueError("'genotypes' must be 2D or 3D array")
        n_samples = gt.shape[1]
        sample_ids = None if getattr(chunk, "samples", None) is None else tuple(chunk.samples)
        if first:
            expected_count, expected_ids = n_samples, sample_ids
            first = False
        elif n_samples != expected_count or sample_ids != expected_ids:
            raise ValueError("Genotype samples must be aligned across chunks.")

        calldata_lai = None
        if ancestry is not None:
            if lai_window_mapper is not None:
                variants_chrom = getattr(chunk, "variants_chrom", None)
                variants_pos = getattr(chunk, "variants_pos", None)
                if variants_chrom is None or variants_pos is None:
                    raise ValueError(
                        "Ancestry-specific masking with a streaming LAI reader requires "
                        "`variants_chrom` and `variants_pos` on SNP chunks."
                    )
                calldata_lai = lai_window_mapper.map_chunk(
                    variants_chrom=variants_chrom,
                    variants_pos=variants_pos,
                    n_samples_expected=n_samples,
                    samples=sample_ids,
                )
            elif lai_object is not None:
                converted_lai = lai_object.convert_to_snp_level(
                    snpobject=chunk, lai_format="3D", inplace=False
                )
                calldata_lai = converted_lai.calldata_lai
            else:
                calldata_lai = getattr(chunk, "calldata_lai", None)

        if ancestry is not None and calldata_lai is None:
            raise ValueError(
                "Ancestry-specific masking requires SNP-level LAI "
                "(provide `calldata_lai` on the chunks or pass `laiobj`)."
            )

        yield gt, getattr(chunk, "variants_alt", None), getattr(chunk, "calldata_ploidy", None), calldata_lai


def allele_freq_stream(
    data: Any,
    *,
    chunk_size: int = 10_000,
    sample_labels: Optional[Sequence[Any]] = None,
    ancestry: Optional[Union[str, int]] = None,
    laiobj: Optional[Any] = None,
    lai_chunk_size: int = 1024,
    lai_iter_kwargs: Optional[Dict[str, Any]] = None,
    pseudohaploid: Union[bool, int] = False,
    return_counts: bool = False,
    as_dataframe: bool = False,
    **iter_kwargs,
) -> Any:
    """
    Compute allele frequencies in variant chunks.

    Args:
        data:
            One of:

            - in-memory SNPObject
            - a reader implementing `iter_read(...)`
            - an iterable yielding SNPObject chunks
        chunk_size:
            Number of SNPs per chunk.
        sample_labels:
            Population label per sample. If None, computes cohort-level frequencies.
        ancestry:
            Optional ancestry code for ancestry-specific masking.
        laiobj:
            Optional LAI source used to derive SNP-level LAI when missing in chunks.
            Supported inputs:

            - in-memory LocalAncestryObject
            - LAI reader implementing `iter_windows(...)`
            - path to an LAI file understood by `snputils.ancestry.io.local.read.LAIReader`
        lai_chunk_size:
            Number of LAI windows per chunk when `laiobj` is a streaming LAI reader/path.
        lai_iter_kwargs:
            Optional kwargs forwarded to `laiobj.iter_windows(...)`. Windows are indexed
            at their native resolution to match overlapping and uncovered coordinates.
        pseudohaploid:
            If True, detects pseudo-haploid samples (samples with no heterozygotes in the first 1000 SNPs)
            and treats them as haploid. If an integer `n` is provided, checks the first `n` SNPs.
            If False, treats all samples as diploid.
        return_counts:
            If True, also return called haplotype counts.
        as_dataframe:
            If True, return pandas DataFrames.
        **iter_kwargs:
            Additional args forwarded to `iter_read(...)` when `data` is a reader.
    """
    try:
        from snputils.snp.genobj.snpobj import SNPObject
    except Exception:
        SNPObject = None  # type: ignore

    from snputils.snp.io.read.pgen import PGENReader

    grouped_output = sample_labels is not None

    is_snpobj = SNPObject is not None and isinstance(data, SNPObject)
    is_reader = (not is_snpobj) and hasattr(data, "iter_read") and callable(getattr(data, "iter_read"))
    if ancestry is not None and isinstance(data, PGENReader):
        iter_kwargs.setdefault("assume_uniform_phase", False)
    reiterable = is_snpobj or is_reader

    def _open_prepared_stream():
        if is_snpobj:
            c_iter: Iterable[Any] = _iter_snpobject_chunks(data, chunk_size=chunk_size)
        elif is_reader:
            c_iter = data.iter_read(chunk_size=chunk_size, **iter_kwargs)
        else:
            c_iter = iter(data)

        lai_obj = None
        lai_mapper: Optional[_IterWindowsLAIMapper] = None
        if ancestry is not None and laiobj is not None:
            lai_obj, lai_mapper = _coerce_lai_source(
                laiobj,
                lai_chunk_size=lai_chunk_size,
                lai_iter_kwargs=lai_iter_kwargs,
            )
        return _frequency_chunks_with_lai(c_iter, ancestry, lai_obj, lai_mapper)

    prepared = _open_prepared_stream()
    # Keep only the detection prefix buffered, including for one-shot readers.
    pseudo_samples = None
    if pseudohaploid is not False:
        target_len = _pseudohaploid_scan_length(pseudohaploid)
        prefix = []
        if pseudohaploid is True:
            observed_het = None
            called_obs = None
            buffered_rows = 0
            max_buffered_rows = max(10_000, 4 * target_len)
            overflowed_prefix = False
            for arrays in prepared:
                gt, _, ploidy, lai = arrays
                observed_het, called_obs, done = _update_pseudohaploid_scan_state(
                    observed_het,
                    called_obs,
                    gt,
                    target_len,
                    ploidy=ploidy,
                    ancestry=ancestry,
                    calldata_lai=lai,
                )
                if done:
                    if not overflowed_prefix:
                        prefix.append(arrays)
                    break
                buffered_rows += int(len(gt))
                if reiterable and buffered_rows > max_buffered_rows:
                    overflowed_prefix = True
                    prefix.clear()
                elif not overflowed_prefix:
                    prefix.append(tuple(None if arr is None else arr.copy() for arr in arrays))
            if observed_het is not None and called_obs is not None:
                pseudo_samples = (~observed_het) & (called_obs > 0)
            if overflowed_prefix:
                prepared = _open_prepared_stream()
            else:
                prepared = chain(prefix, prepared)
        else:
            remaining = target_len
            for arrays in prepared:
                gt, _, ploidy, lai = arrays
                observed = _observed_heterozygotes(
                    gt[:remaining], None if ploidy is None else ploidy[:remaining],
                    ancestry, None if lai is None else lai[:remaining],
                )
                if pseudo_samples is None:
                    pseudo_samples = ~observed
                else:
                    pseudo_samples &= ~observed
                remaining -= len(gt)
                if remaining <= 0:
                    prefix.append(arrays)
                    break
                # A reader can refill its buffers on the next iteration.
                prefix.append(tuple(None if arr is None else arr.copy() for arr in arrays))
            prepared = chain(prefix, prepared)
        del prefix

    labels = sample_labels
    pops_ref: Optional[List[Any]] = None
    afs_parts: List[np.ndarray] = []
    counts_parts: List[np.ndarray] = []

    for gt_chunk, alts, ploidy, calldata_lai in prepared:
        if labels is None:
            labels = np.repeat("__all__", gt_chunk.shape[1])
        afs_chunk, counts_chunk, pops = aggregate_pop_allele_freq(
            genotypes=gt_chunk,
            sample_labels=labels,
            alternate_alleles=alts,
            ancestry=ancestry,
            calldata_lai=calldata_lai,
            calldata_ploidy=ploidy,
            pseudohaploid_samples=pseudo_samples,
        )

        if pops_ref is None:
            pops_ref = pops
        elif pops_ref != pops:
            raise ValueError("Population labels must be consistent across chunks.")

        afs_parts.append(afs_chunk)
        counts_parts.append(counts_chunk)

    if not afs_parts:
        raise ValueError("No genotype chunks were provided.")

    afs = np.vstack(afs_parts)
    counts = np.vstack(counts_parts)

    if grouped_output:
        freq_out = afs
        count_out = counts
        if as_dataframe:
            import pandas as pd

            freq_out = pd.DataFrame(afs, columns=pops_ref)
            count_out = pd.DataFrame(counts, columns=pops_ref)
    else:
        freq_out = afs[:, 0]
        count_out = counts[:, 0]
        if as_dataframe:
            import pandas as pd

            freq_out = pd.DataFrame({"allele_freq": freq_out})
            count_out = pd.DataFrame({"called_alleles": count_out})

    if return_counts:
        return freq_out, count_out
    return freq_out


def ancestry_allele_freq_stream(
    data: Any,
    laiobj: Any,
    *,
    ancestries: Sequence[Union[str, int]],
    chunk_size: int = 1024,
    return_counts: bool = False,
    **iter_kwargs,
) -> Any:
    """Compute cohort-wide biallelic ALT frequencies by local ancestry in one pass.

    Supply a phased SNPObject, a reader exposing iter_read, or an iterable of
    phased SNPObject chunks. Supply local ancestry as a LocalAncestryObject,
    an LAI reader or a window file path. Windows stay in memory at their
    native resolution. Window starts must be sorted within each chromosome.
    Coordinate matching follows LocalAncestryObject.convert_to_snp_level.

    The result is a (variants, ancestries) float64 array. Columns follow the
    supplied order of ancestry codes. With return_counts=True, also return
    int64 called-haplotype counts of the same shape. Missing alleles, masked
    genotypes or ancestry labels, and uncovered positions contribute zero
    calls. A zero count gives a NaN
    frequency. Named genotype samples may be a reordered subset of the LAI
    samples. Additional keyword arguments are passed to the genotype reader.
    PGENReader checks phase for selected heterozygous calls by default.
    Set assume_uniform_phase=True only for PGEN inputs known to be fully phased.
    """
    from snputils.ancestry.genobj.local import LocalAncestryObject
    from snputils.ancestry.io.local.read import LAIReader
    from snputils.snp.genobj.snpobj import SNPObject
    from snputils.snp.io.read.pgen import PGENReader

    if isinstance(ancestries, (bytes, str)):
        raise ValueError("Provide a sequence of ancestry codes.")
    codes = tuple(ancestries)
    if not codes or len({str(code) for code in codes}) != len(codes):
        raise ValueError("Provide a nonempty sequence of distinct ancestry codes.")
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1.")
    if isinstance(laiobj, (str, PathLike)):
        laiobj = LAIReader(laiobj)
    if not isinstance(laiobj, LocalAncestryObject):
        laiobj = laiobj.read()
    if laiobj.chromosomes is None or laiobj.physical_pos is None:
        raise ValueError("LAI windows need chromosome labels and physical positions.")

    if "sample_labels" in iter_kwargs:
        raise TypeError("sample_labels is unsupported for cohort-wide ancestry frequencies.")
    if iter_kwargs and not callable(getattr(data, "iter_read", None)):
        raise TypeError("Genotype reader options require data with an iter_read method.")
    if isinstance(data, SNPObject):
        chunks = _iter_snpobject_chunks(data, chunk_size)
    elif hasattr(data, "iter_read"):
        if isinstance(data, PGENReader):
            iter_kwargs.setdefault("assume_uniform_phase", False)
        chunks = data.iter_read(chunk_size=chunk_size, **iter_kwargs)
    else:
        chunks = iter(data)

    window_groups = laiobj._windows_by_chromosome()
    aligned_lai = None
    first_samples = None
    counts_parts, alt_parts = [], []
    for chunk in chunks:
        calls = _genotypes_with_gp_mask(chunk.genotypes, getattr(chunk, "calldata_gp", None))
        genotype_mask = np.ma.getmask(calls)
        # Zero is a valid placeholder for every supported dtype, including
        # unsigned calls. Exclude these placeholders from the denominator below.
        gt = np.asarray(np.ma.filled(calls, 0))
        if gt.ndim != 3 or gt.shape[2] != 2:
            raise ValueError("Phased genotypes with two haplotypes per sample are required.")
        gt = _validate_allele_freq_genotypes(gt, chunk.variants_alt)
        if chunk.variants_chrom is None or chunk.variants_pos is None:
            raise ValueError("Genotypes need chromosome labels and physical positions.")
        samples = chunk.samples
        if samples is not None:
            if np.shape(samples) != (gt.shape[1],):
                raise ValueError("Sample identifiers must match the genotype sample axis.")
            samples = identifier_strings(samples, "sample")
        if aligned_lai is None:
            from snputils._utils.ancestry import normalize_window_lai_codes

            first_samples = samples
            raw_lai = (
                laiobj.lai
                if samples is None
                else align_lai_columns(laiobj.lai, laiobj.haplotypes, laiobj.samples, samples)
            )
            aligned_lai = normalize_window_lai_codes(raw_lai)
        if samples != first_samples or aligned_lai.shape[1] != 2 * gt.shape[1]:
            raise ValueError("Genotype samples must be aligned across chunks.")
        windows = laiobj._snp_window_indices(chunk.variants_chrom, chunk.variants_pos, window_groups)
        if len(windows) != len(gt):
            raise ValueError("Genotype rows and variant coordinates must be aligned.")
        counts = np.zeros((len(gt), len(codes)), dtype=np.int64)
        alt = np.zeros_like(counts)
        boundaries = np.r_[0, np.flatnonzero(windows[1:] != windows[:-1]) + 1, len(windows)]
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            if start == stop or windows[start] < 0:
                continue
            row = aligned_lai[windows[start]]
            calls = gt[start:stop].reshape(stop - start, aligned_lai.shape[1])
            membership = np.column_stack([
                np.ma.filled(_ancestry_mask(row, code), False) for code in codes
            ])
            membership &= known_lai_mask(row)[:, None]
            membership = membership.astype(np.float64)
            called = calls >= 0
            if genotype_mask is not np.ma.nomask:
                called &= ~genotype_mask[start:stop].reshape(calls.shape)
            # Each product sums unit values, exactly representable in float64.
            counts[start:stop] = called @ membership
            alt[start:stop] = (calls == 1) @ membership
        counts_parts.append(counts)
        alt_parts.append(alt)

    if not counts_parts:
        raise ValueError("No genotype chunks were provided.")
    counts = np.concatenate(counts_parts)
    alt = np.concatenate(alt_parts)
    freq = np.full(counts.shape, np.nan)
    np.divide(alt, counts, out=freq, where=counts > 0)
    return (freq, counts) if return_counts else freq


__all__ = ["allele_freq_stream", "ancestry_allele_freq_stream"]
