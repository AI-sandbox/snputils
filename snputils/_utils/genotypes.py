from __future__ import annotations

from typing import cast, Literal, Optional, overload, Union

import numpy as np


GenotypeMode = Literal["auto", "dosage", "phased"]
ExplicitGenotypeMode = Literal["dosage", "phased"]


_MULTIALLELIC_DOSAGE_ERROR = (
    "genotype_mode='dosage' only supports biallelic variants; "
    "use genotype_mode='phased' for multiallelic allele calls."
)


def _signed_alleles(values: np.ndarray, *, where=True) -> np.ndarray:
    """Make room for a negative missing code without rounding uint64 values."""
    if values.dtype.kind == "u" and values.dtype.itemsize == 8:
        if np.ma.isMaskedArray(values):
            where = where & ~np.ma.getmaskarray(values)
        largest = int(np.asarray(values).max(initial=0, where=where))
        if largest > np.iinfo(np.int64).max:
            raise ValueError(f"Allele index {largest} is out of range for a signed 64-bit integer.")
        return values.astype(np.int64)
    return values.astype(np.promote_types(values.dtype, np.int8), copy=False)


def _genotypes_with_missing(genotypes: np.ndarray, *, missing_value: int = -1) -> np.ndarray:
    """Expose masked hard calls as negative sentinels without copying ordinary arrays."""
    values = np.asarray(genotypes)
    if np.ma.is_masked(genotypes):
        mask = np.ma.getmaskarray(genotypes)
        if values.dtype.kind in "bu":
            values = _signed_alleles(values, where=~mask)
        elif values.dtype.kind in "SU":
            values = values.astype(object)
        else:
            values = values.copy()
        values[mask] = missing_value
    return values


def _genotype_exclusions(genotypes, ploidy=None):
    """Return a call-level mask, ignoring only unused haploid padding."""
    if not np.ma.is_masked(genotypes):
        return None
    mask = np.ma.getmaskarray(genotypes)
    if mask.ndim == 2:
        return mask
    if mask.ndim != 3:
        raise ValueError("Genotypes must be a 2D dosage or 3D allele-call array.")
    if mask.shape[2] == 2 and ploidy is not None:
        if ploidy.shape != mask.shape[:2]:
            raise ValueError("Genotypes and ploidy must share the same variant and sample axes.")
        return mask[..., 0] | (mask[..., 1] & (ploidy != 1))
    return mask.any(axis=2)


def _numeric_genotypes(genotypes):
    """Convert text calls after replacing any hidden data with missing codes."""
    values = _genotypes_with_missing(genotypes)
    if values.dtype.kind in "biuf":
        return values
    if values.dtype.kind in "SUO":
        try:
            return values.astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError("Genotypes must contain numeric values.") from exc
    raise ValueError("Genotypes must contain real numeric values.")


def _validate_probability_shape(probabilities, genotypes=None):
    # An empty BGEN selection has no records from which to infer GP width.
    if probabilities.ndim != 3 or (probabilities.shape[0] and not probabilities.shape[2]):
        raise ValueError("Genotype probabilities require a 3D array with at least one probability column.")
    if genotypes is not None and genotypes.shape[:2] != probabilities.shape[:2]:
        raise ValueError("Genotypes and probabilities must share the same variant and sample axes.")


def _probability_exclusions(probabilities):
    """Identify excluded calls. One finite probability can encode zero ploidy in unphased BGEN."""
    if not np.ma.is_masked(probabilities):
        return None
    mask = np.ma.getmaskarray(probabilities)
    values = np.asarray(probabilities)
    if values.dtype.kind not in "biuf":
        values = values.astype(float)
    if not values.shape[2]:
        return None
    # A masked all-NaN call is still explicitly excluded. Trailing NaNs
    # after a lower-ploidy distribution carry no probability information.
    excluded = mask[..., 0].copy()
    # Walk backwards so a NaN followed by a probability is never padding.
    padding = np.isfinite(values[..., 0])
    for column in range(values.shape[2] - 1, 0, -1):
        padding &= np.isnan(values[..., column])
        excluded |= mask[..., column] & ~padding
    return excluded


def _mask_calls(genotypes, excluded):
    """Apply a variant-by-sample exclusion to every allele without changing the input."""
    if excluded is None or not excluded.any():
        return genotypes
    if genotypes.ndim == 3:
        excluded = np.broadcast_to(excluded[..., None], genotypes.shape)
    if np.ma.is_masked(genotypes):
        excluded = excluded | np.ma.getmaskarray(genotypes)
    return np.ma.array(np.asarray(genotypes), mask=excluded, copy=False)


def _genotypes_with_gp_mask(genotypes, probabilities):
    """Honor GP exclusions even for operations requiring observed hard calls."""
    if genotypes is None or not np.ma.isMaskedArray(probabilities):
        return genotypes
    _validate_probability_shape(probabilities, genotypes)
    return _mask_calls(genotypes, _probability_exclusions(probabilities))


def _probabilities_and_exclusions(probabilities: np.ndarray, dtype, *, genotypes=None, ploidy=None):
    """Return numeric probabilities and the calls that must never fall back to GT."""
    values = np.asarray(probabilities, dtype=dtype)
    _validate_probability_shape(values, genotypes)
    excluded = _genotype_exclusions(genotypes, ploidy)
    masked = _probability_exclusions(probabilities)
    if masked is not None:
        excluded = masked if excluded is None else excluded | masked
    if excluded is not None and excluded.any():
        if np.shares_memory(values, probabilities):
            values = values.copy()
        values[excluded] = np.nan
    return values, excluded


def _check_assume_biallelic(value: bool) -> None:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError("assume_biallelic must be a boolean.")


@overload
def normalize_genotype_mode(
    genotype_mode: str,
    *,
    allow_auto: Literal[False],
) -> ExplicitGenotypeMode: ...


@overload
def normalize_genotype_mode(
    genotype_mode: str,
    *,
    allow_auto: Literal[True] = True,
) -> GenotypeMode: ...


def normalize_genotype_mode(
    genotype_mode: str,
    *,
    allow_auto: bool = True,
) -> GenotypeMode:
    """Validate and normalize a requested genotype representation."""
    if not isinstance(genotype_mode, str):
        raise TypeError("genotype_mode must be a string.")

    normalized = genotype_mode.strip().lower()
    allowed = {"dosage", "phased"}
    if allow_auto:
        allowed.add("auto")
    if normalized not in allowed:
        choices = "'auto', 'dosage', or 'phased'" if allow_auto else "'dosage' or 'phased'"
        raise ValueError(f"genotype_mode must be {choices}.")
    return cast(GenotypeMode, normalized)


def validate_biallelic_hard_calls(
    genotypes: np.ndarray,
    *,
    alternate_alleles: Optional[np.ndarray] = None,
) -> None:
    """Reject hard calls that cannot be represented by one ALT dosage value."""
    if alternate_alleles is not None:
        alts = np.asarray(alternate_alleles, dtype=object).ravel()
        if any("," in str(alt) for alt in alts if alt is not None):
            raise ValueError(_MULTIALLELIC_DOSAGE_ERROR)

    if np.any(_genotypes_with_missing(genotypes) > 1):
        raise ValueError(_MULTIALLELIC_DOSAGE_ERROR)


def sum_diploid_alleles(
    first: np.ndarray,
    second: np.ndarray,
    *,
    missing_value: Union[int, float] = -1,
    dtype: np.dtype = np.int8,
    missing_as_haploid: Optional[Union[bool, np.ndarray]] = None,
) -> np.ndarray:
    """Sum two allele-call arrays, preserving missing calls as one sentinel.

    If `missing_as_haploid` is provided, rows marked True treat one missing allele
    as haploid-like:
        0 + missing -> 0
        1 + missing -> 2
        missing + missing -> missing
    """
    first_arr = _genotypes_with_missing(first)
    second_arr = _genotypes_with_missing(second)

    summed = (first_arr + second_arr).astype(dtype, copy=False)
    missing = (first_arr < 0) | (second_arr < 0)

    if missing_as_haploid is not None and np.any(missing_as_haploid):
        haploid_mask = np.asarray(missing_as_haploid, dtype=bool)

        if haploid_mask.ndim == 0:
            haploid_mask = np.full(first_arr.shape[:1], bool(haploid_mask), dtype=bool)

        while haploid_mask.ndim < missing.ndim:
            haploid_mask = haploid_mask[..., None]

        one_missing_haploid = haploid_mask & ((first_arr < 0) ^ (second_arr < 0))
        if np.any(one_missing_haploid):
            summed = summed.copy()
            present = np.where(first_arr >= 0, first_arr, second_arr)
            summed[one_missing_haploid] = (
                2 * present[one_missing_haploid]
            ).astype(dtype, copy=False)

            missing = missing & ~one_missing_haploid

    if np.any(missing):
        if summed.base is not None or not summed.flags.writeable:
            summed = summed.copy()
        summed[missing] = missing_value

    return summed


def sum_diploid_genotypes(
    genotypes: np.ndarray,
    *,
    missing_value: Union[int, float] = -1,
    dtype: np.dtype = np.int8,
    missing_as_haploid: Optional[Union[bool, np.ndarray]] = None,
) -> np.ndarray:
    """Sum a final diploid allele axis, preserving missing calls as one sentinel."""
    gt = np.asanyarray(genotypes)
    if gt.ndim < 1 or gt.shape[-1] != 2:
        raise ValueError("Diploid genotype arrays must have a final axis of length 2.")

    return sum_diploid_alleles(
        gt[..., 0],
        gt[..., 1],
        missing_value=missing_value,
        dtype=dtype,
        missing_as_haploid=missing_as_haploid,
    )
