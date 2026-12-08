from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np


def _genotypes_with_missing(genotypes: np.ndarray) -> np.ndarray:
    values = np.asarray(genotypes)
    if np.ma.is_masked(genotypes):
        if values.dtype.kind == "u":
            values = values.astype(np.promote_types(values.dtype, np.int8))
        values = np.where(np.ma.getmaskarray(genotypes), -1, values)
    return values


def _membership_matrix(pop_indices: np.ndarray, n_pops: int, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Build a sample-by-population matrix for BLAS-backed population aggregation.
    """
    membership = np.zeros((pop_indices.size, n_pops), dtype=float)
    membership[np.arange(pop_indices.size), pop_indices] = 1.0
    if weights is not None:
        membership *= np.asarray(weights, dtype=float)[:, np.newaxis]
    return membership


def _dot_by_chunks(
    values: np.ndarray,
    membership: np.ndarray,
    *,
    missing_is_negative: bool = False,
    chunk_rows: int = 100_000,
) -> np.ndarray:
    """
    Multiply a SNP-by-sample matrix by a sample-by-population matrix without
    materializing a full float copy of large integer genotype arrays.
    """
    n_snps = values.shape[0]
    out = np.empty((n_snps, membership.shape[1]), dtype=float)
    chunk_rows = max(1, int(chunk_rows))
    for start in range(0, n_snps, chunk_rows):
        end = min(start + chunk_rows, n_snps)
        chunk = values[start:end]
        if missing_is_negative:
            chunk = np.where(chunk >= 0, chunk, 0)
        out[start:end] = chunk.astype(float, copy=False) @ membership
    return out


def _pseudohaploid_scan_length(option):
    if option is True:
        return 1000
    if not isinstance(option, (int, np.integer)) or option < 1:
        raise ValueError("pseudohaploid must be False, True, or a positive SNP count.")
    return int(option)


def _observed_heterozygotes(genotypes, ploidy=None, ancestry=None, calldata_lai=None):
    """Detect observed heterozygous calls among the selected genotypes."""
    gt = _genotypes_with_missing(genotypes)
    if gt.dtype.kind not in "biuf":
        gt = gt.astype(float)
    if gt.ndim not in (2, 3):
        raise ValueError("'genotypes' must be 2D or 3D array")
    if gt.ndim == 3:
        if ancestry is not None:
            alt = gt == 1
            lai = _normalize_lai_for_mask(calldata_lai, n_snps=gt.shape[0], n_samples=gt.shape[1])
            alt &= np.ma.filled(_ancestry_mask(lai, ancestry), False)
            het = alt.sum(axis=2) == 1
        else:
            called = (gt >= 0) if gt.dtype.kind in "biu" else (np.isfinite(gt) & (gt >= 0))
            het = called[..., 0] & called[..., 1] & (gt[..., 0] != gt[..., 1])
    else:
        het = gt == 1
        if ploidy is not None:
            het &= ploidy == 2
    return np.any(het, axis=0)


def _update_pseudohaploid_scan_state(
    observed_het: Optional[np.ndarray],
    called_obs: Optional[np.ndarray],
    genotypes: np.ndarray,
    target_len: int,
    ploidy: Optional[np.ndarray] = None,
    ancestry: Optional[Union[str, int]] = None,
    calldata_lai: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Update per-sample heterozygote detection across chunks, inspecting strictly
    each sample's first ``target_len`` called observations so classification is
    invariant to chunk boundaries.
    """
    gt = _genotypes_with_missing(genotypes)
    if gt.dtype.kind not in "biuf":
        gt = gt.astype(float)
    if gt.ndim not in (2, 3):
        raise ValueError("'genotypes' must be 2D or 3D array")

    n_snps = int(gt.shape[0])
    n_samples = int(gt.shape[1])
    if observed_het is None or called_obs is None:
        observed_het = np.zeros(n_samples, dtype=bool)
        called_obs = np.zeros(n_samples, dtype=np.int64)

    if n_snps == 0 or n_samples == 0:
        done = bool(np.all(observed_het | (called_obs >= target_len)))
        return observed_het, called_obs, done

    called = (gt >= 0) if gt.dtype.kind in "biu" else (np.isfinite(gt) & (gt >= 0))
    if gt.ndim == 3:
        if ancestry is not None:
            lai = _normalize_lai_for_mask(calldata_lai, n_snps=n_snps, n_samples=n_samples)
            anc_ok = np.ma.filled(_ancestry_mask(lai, ancestry), False)
            called_anc = called & anc_ok
            site_called = np.any(called_anc, axis=2)
            alt = (gt == 1) & anc_ok
            het = site_called & (alt.sum(axis=2) == 1)
        else:
            site_called = called[..., 0] & called[..., 1]
            het = site_called & (gt[..., 0] != gt[..., 1])
    else:
        site_called = called
        if ploidy is not None:
            site_called = site_called & (ploidy == 2)
        het = site_called & (gt == 1)

    cum_called = called_obs[None, :] + np.cumsum(site_called, axis=0, dtype=np.int64)
    within_window = site_called & (cum_called <= target_len)
    observed_het |= np.any(het & within_window, axis=0)
    called_obs[:] = cum_called[-1]
    done = bool(np.all(observed_het | (called_obs >= target_len)))
    return observed_het, called_obs, done


def _aggregate_2d_integer_genotypes(
    gt: np.ndarray,
    pop_indices: np.ndarray,
    pops: np.ndarray,
    pseudohaploid_samples: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
    """Aggregate integer diploid dosages with optional pseudo-haploid weights."""
    n_snps, n_samples = gt.shape
    n_pops = pops.size
    has_missing = gt.min(initial=0) < 0
    ploidy_per_sample = np.full(n_samples, 2.0)
    alt_weights = None
    if pseudohaploid_samples is not None:
        ploidy_per_sample[pseudohaploid_samples] = 1.0
        alt_weights = ploidy_per_sample / 2.0

    alt_membership = _membership_matrix(pop_indices, n_pops, alt_weights)
    alt_sum = _dot_by_chunks(gt, alt_membership, missing_is_negative=has_missing)

    if has_missing:
        count_membership = _membership_matrix(pop_indices, n_pops, ploidy_per_sample)
        called = _dot_by_chunks(gt >= 0, count_membership)
        counts = np.rint(called).astype(np.int64, copy=False)
    else:
        counts_per_pop = np.bincount(pop_indices, weights=ploidy_per_sample, minlength=n_pops)
        counts = np.broadcast_to(np.rint(counts_per_pop).astype(np.int64), (n_snps, n_pops)).copy()

    with np.errstate(divide="ignore", invalid="ignore"):
        afs = np.divide(alt_sum, counts, out=np.full_like(alt_sum, np.nan, dtype=float), where=counts > 0)

    return afs, counts, pops.tolist()


def _aggregate_phased_integer_genotypes(
    gt: np.ndarray, pop_indices: np.ndarray, pops: np.ndarray,
    ancestry_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
    """Count called and alternate haplotypes in contiguous population groups."""
    n_snps, n_samples, _ = gt.shape
    counts = np.empty((n_snps, pops.size), dtype=np.int64)
    afs = np.full(counts.shape, np.nan)
    if not gt.size:
        return afs, counts, pops.tolist()

    # Each sample occupies two columns after flattening the haplotype axis.
    starts = 2 * np.r_[0, np.cumsum(np.bincount(pop_indices))[:-1]]
    order = np.argsort(pop_indices) if np.any(pop_indices[1:] < pop_indices[:-1]) else None

    # Limit the integer reduction workspace to about 8 MiB per block.
    block_rows = max(1, (8 * 1024**2) // (2 * n_samples * np.dtype(np.int64).itemsize))
    for start in range(0, n_snps, block_rows):
        rows = slice(start, start + block_rows)
        calls = gt[rows]
        if order is not None:
            calls = np.take(calls, order, axis=1)
        calls = calls.reshape(len(calls), 2 * n_samples)
        # Each observed haplotype counts even if its partner is missing.
        called = calls >= 0
        alternate = calls == 1
        if ancestry_mask is not None:
            selected = ancestry_mask[rows]
            if order is not None:
                selected = np.take(selected, order, axis=1)
            selected = selected.reshape(calls.shape)
            called &= selected
            alternate &= selected
        if pops.size == 1:
            counts[rows, 0] = called.sum(axis=1, dtype=np.int64)
            alt = alternate.sum(axis=1, dtype=np.int64, keepdims=True)
        else:
            np.add.reduceat(called, starts, axis=1, dtype=np.int64, out=counts[rows])
            alt = np.add.reduceat(alternate, starts, axis=1, dtype=np.int64)
        np.divide(alt, counts[rows], out=afs[rows], where=counts[rows] > 0)
    return afs, counts, pops.tolist()


def _normalize_lai_for_mask(
    calldata_lai: np.ndarray,
    *,
    n_snps: int,
    n_samples: int,
) -> np.ndarray:
    """
    Normalize LAI to 3D shape (n_snps, n_samples, 2) for haplotype masking.
    """
    lai = np.asanyarray(calldata_lai)
    if lai.ndim == 2:
        try:
            lai = lai.reshape(n_snps, n_samples, 2)
        except Exception as exc:
            raise ValueError(
                "LAI shape is incompatible with genotypes. "
                "Expected (n_snps, n_samples*2) to reshape."
            ) from exc
    if lai.ndim != 3:
        raise ValueError("LAI must be 3D (n_snps, n_samples, 2) or 2D (n_snps, n_samples*2).")
    if lai.shape != (n_snps, n_samples, 2):
        raise ValueError(
            "LAI shape is incompatible with genotypes. "
            f"Expected {(n_snps, n_samples, 2)}, got {lai.shape}."
        )
    return lai


def _ancestry_mask(lai: np.ndarray, ancestry: Union[str, int]) -> np.ndarray:
    """Compare ancestry labels using their exact string representation."""
    if lai.dtype.kind in "iu":
        label = str(ancestry)
        try:
            value = int(label)
        except ValueError:
            pass
        else:
            # Only canonical, representable IDs can use a native comparison.
            limits = np.iinfo(lai.dtype)
            if str(value) == label and limits.min <= value <= limits.max:
                return lai == lai.dtype.type(value)
        return np.zeros(lai.shape, dtype=bool)
    return lai.astype(str, copy=False) == str(ancestry)


def _validate_allele_freq_genotypes(gt: np.ndarray, alternate_alleles: Optional[np.ndarray], ploidy=None) -> np.ndarray:
    """Validate biallelic genotypes and return their numeric representation."""
    if gt.ndim not in (2, 3):
        raise ValueError("'genotypes' must be 2D or 3D array")

    if alternate_alleles is not None:
        alts = np.asarray(alternate_alleles, dtype=object).ravel()
        if any("," in str(alt) for alt in alts if alt is not None):
            raise ValueError("Allele-frequency statistics currently support only biallelic variants.")

    if np.issubdtype(gt.dtype, np.complexfloating):
        raise ValueError("Allele-frequency statistics require real-valued genotypes.")
    if np.issubdtype(gt.dtype, np.number):
        numeric_gt = gt
    else:
        try:
            numeric_gt = gt.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Allele-frequency statistics require numeric genotypes.") from exc

    phased_integer = gt.ndim == 3 and gt.dtype.kind in "iu"
    if not phased_integer and np.any(np.isposinf(numeric_gt)):
        raise ValueError("Allele-frequency statistics do not support infinite genotype values.")
    if gt.ndim == 3:
        if phased_integer:
            # Negative integers are missing, so only the upper bound matters.
            invalid_calls = gt.max(initial=0) > 1
        else:
            called = np.isfinite(numeric_gt) & (numeric_gt >= 0)
            invalid_calls = np.any(called & (numeric_gt != 0) & (numeric_gt != 1))
        if invalid_calls:
            raise ValueError("Allele-frequency statistics currently support only biallelic allele calls.")
    elif ploidy is not None:
        if ploidy.shape != gt.shape or np.any(numeric_gt > ploidy):
            raise ValueError("Dosages must be compatible with the per-call ploidy.")
    elif np.any(numeric_gt > 2):
        raise ValueError("Allele-frequency statistics currently support only biallelic dosages between 0 and 2.")
    return numeric_gt


def aggregate_pop_allele_freq(
    genotypes: np.ndarray,
    sample_labels: Sequence[Any],
    *,
    alternate_alleles: Optional[np.ndarray] = None,
    ancestry: Optional[Union[str, int]] = None,
    calldata_lai: Optional[np.ndarray] = None,
    pseudohaploid: Union[bool, int] = False,
    calldata_ploidy: Optional[np.ndarray] = None,
    pseudohaploid_samples: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
    """
    Aggregate sample-level genotypes into per-population allele frequencies.

    Genotype encoding supported:
        - 3D (n_snps, n_samples, 2): haplotype calls in {0,1}, missing as negative or NaN
        - 2D (n_snps, n_samples): diploid dosages in {0,1,2}; missing as negative or NaN

    Returns:
        afs: float array (n_snps, n_pops)
        counts: int array (n_snps, n_pops) with called haplotypes per SNP and population
        pops: list of population labels in column order
    """
    gt = _genotypes_with_missing(genotypes)
    _validate_allele_freq_genotypes(gt, alternate_alleles, calldata_ploidy)
    phased_integer = gt.ndim == 3 and gt.dtype.kind in "iu"

    n_snps = gt.shape[0]
    n_samples = gt.shape[1]

    sample_labels = np.asarray(sample_labels)
    if sample_labels.ndim != 1:
        sample_labels = sample_labels.ravel()
    if sample_labels.shape[0] != n_samples:
        raise ValueError("'sample_labels' must have length equal to the number of samples in `genotypes`.")

    pops, pop_indices = np.unique(sample_labels, return_inverse=True)
    n_pops = pops.size

    mask = None
    if ancestry is not None:
        if gt.ndim != 3:
            raise ValueError("Ancestry-specific masking requires 3D genotype array (n_snps, n_samples, 2).")
        if calldata_lai is None:
            raise ValueError("Ancestry-specific masking requires SNP-level LAI (`calldata_lai`).")
        lai = _normalize_lai_for_mask(calldata_lai, n_snps=n_snps, n_samples=n_samples)
        mask = np.ma.filled(_ancestry_mask(lai, ancestry), False)

    if pseudohaploid is not False:
        n = _pseudohaploid_scan_length(pseudohaploid)
        if pseudohaploid is True:
            observed_het: Optional[np.ndarray] = None
            called_obs: Optional[np.ndarray] = None
            for start in range(0, n_snps, n):
                stop = min(start + n, n_snps)
                chunk_gt = gt[start:stop]
                chunk_ploidy = None if calldata_ploidy is None else calldata_ploidy[start:stop]
                chunk_lai = None if calldata_lai is None else calldata_lai[start:stop]
                observed_het, called_obs, done = _update_pseudohaploid_scan_state(
                    observed_het,
                    called_obs,
                    chunk_gt,
                    n,
                    ploidy=chunk_ploidy,
                    ancestry=ancestry,
                    calldata_lai=chunk_lai,
                )
                if done:
                    break
            if observed_het is None or called_obs is None:
                pseudohaploid_samples = np.zeros(n_samples, dtype=bool)
            else:
                pseudohaploid_samples = (~observed_het) & (called_obs > 0)
        else:
            ploidy = None if calldata_ploidy is None else calldata_ploidy[:n]
            lai_prefix = None if calldata_lai is None else calldata_lai[:n]
            pseudohaploid_samples = ~_observed_heterozygotes(gt[:n], ploidy, ancestry, lai_prefix)

    if phased_integer and gt.shape[2] == 2 and pseudohaploid_samples is None:
        return _aggregate_phased_integer_genotypes(gt, pop_indices, pops, ancestry_mask=mask)

    if mask is not None:
        gt = gt.astype(float, copy=True)
        gt[~mask] = np.nan

    if calldata_ploidy is None and gt.ndim == 2 and np.issubdtype(gt.dtype, np.integer):
        return _aggregate_2d_integer_genotypes(
            gt,
            pop_indices,
            pops,
            pseudohaploid_samples,
        )

    # Compute alt allele counts and haplotype counts per SNP and sample
    if gt.ndim == 3:
        # (n_snps, n_samples, 2)
        g = gt.astype(float)
        g[g < 0] = np.nan
        alt_counts_per_sample = np.nansum(g, axis=2)
        hap_count_per_sample = 2 - np.sum(np.isnan(g), axis=2)

    else:
        g = gt.astype(float, copy=False)
        called = np.isfinite(g) & (g >= 0)
        hap_count_per_sample = np.where(called, 2 if calldata_ploidy is None else calldata_ploidy, 0)
        alt_counts_per_sample = np.where(called, g, 0.0)

    if pseudohaploid_samples is not None:
        downweight = pseudohaploid_samples[None, :] & (hap_count_per_sample == 2)
        hap_count_per_sample[downweight] = 1
        alt_counts_per_sample[downweight] /= 2

    afs = np.zeros((n_snps, n_pops), dtype=float)
    counts = np.zeros((n_snps, n_pops), dtype=float)
    for pop_idx in range(n_pops):
        cols = np.where(pop_indices == pop_idx)[0]
        if cols.size == 0:
            continue
        counts[:, pop_idx] = np.sum(hap_count_per_sample[:, cols], axis=1)
        alt_sum = np.sum(alt_counts_per_sample[:, cols], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            afs[:, pop_idx] = np.where(counts[:, pop_idx] > 0, alt_sum / counts[:, pop_idx], np.nan)

    return afs, counts.astype(np.int64), pops.tolist()
