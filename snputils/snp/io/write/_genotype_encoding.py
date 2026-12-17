from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from snputils._utils.genotypes import _genotypes_with_missing


def _writer_genotypes(
    genotypes: np.ndarray, *, rename_missing_values: bool, before: Union[int, float, str], missing_value: int,
) -> np.ndarray:
    """Combine explicit masks and custom markers before changing the dtype."""
    values = np.asarray(genotypes)
    if rename_missing_values:
        if values.dtype.kind in "SUO":
            # Hidden text need not be decodable as an allele or even as ASCII.
            text = _genotypes_with_missing(genotypes, missing_value=missing_value)
            marker = np.char.strip(text.astype(str)) == str(before)
        elif isinstance(before, (int, float, np.integer, np.floating)) and before >= 0:
            marker = values == before
        else:
            marker = None
        if marker is not None and marker.any():
            if np.ma.is_masked(genotypes):
                marker |= np.ma.getmaskarray(genotypes)
            genotypes = np.ma.array(values, mask=marker, copy=False)
    return _genotypes_with_missing(genotypes, missing_value=missing_value)


def _plink_values(genotypes, rename_missing_values, before, *, ploidy=None):
    gt = _writer_genotypes(
        genotypes, rename_missing_values=rename_missing_values, before=before, missing_value=-9,
    )
    if gt.dtype.kind in "SUO":
        gt = gt.astype(float)
    if not rename_missing_values:
        invalid = (gt < 0) & (gt != -9)
        if gt.ndim == 3 and gt.shape[2] == 2 and ploidy is not None:
            if ploidy.shape != gt.shape[:2]:
                raise ValueError("Hard-call export requires matching haploid or diploid ploidy.")
            # A haploid's unused second slot can hold -1 even when calls require -9.
            invalid[..., 1] &= ~((ploidy == 1) & (gt[..., 1] == -1))
        if invalid.any():
            kind = "allele" if gt.ndim == 3 else "diploid dosage"
            raise ValueError(f"Unexpected {kind} {gt[invalid][0]} with missing-value renaming disabled.")
    return gt


def _native_missing_code(after: Union[int, float, str]) -> np.int32:
    if isinstance(after, (int, np.integer)):
        return np.int32(after)
    if isinstance(after, (float, np.floating)) and float(after).is_integer():
        return np.int32(after)
    return np.int32(-9)


def validate_hardcall_values(
    genotypes: np.ndarray,
    *,
    allowed_values: Optional[Tuple[int, ...]] = None,
) -> np.ndarray:
    if np.asarray(genotypes).dtype.kind == "c":
        raise ValueError("Hard-call genotypes must be real numeric values.")
    try:
        numeric = np.asarray(genotypes, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Hard-call genotypes must be numeric values.") from exc
    if np.any(np.isinf(numeric)):
        raise ValueError("Hard-call genotypes cannot contain infinite values.")

    called = np.isfinite(numeric) & (numeric >= 0)
    if allowed_values is None:
        valid = numeric == np.floor(numeric)
        expected = "nonnegative integer allele indexes"
    else:
        valid = np.isin(numeric, allowed_values)
        expected = "hard calls encoded as " + ", ".join(map(str, allowed_values))
    if np.any(called & ~valid):
        index = tuple(np.argwhere(called & ~valid)[0])
        value = numeric[index]
        raise ValueError(f"Expected {expected}; found invalid value {value!r}.")
    return numeric


def validate_hardcall_ploidy(hardcalls: np.ndarray, ploidy: np.ndarray) -> None:
    if hardcalls.shape != ploidy.shape or np.any((ploidy < 0) | (ploidy > 2)):
        raise ValueError("Hard-call export requires matching haploid or diploid ploidy.")
    if np.any((hardcalls >= 0) & ((ploidy == 0) | (hardcalls > ploidy))):
        raise ValueError("A called genotype is incompatible with its recorded ploidy.")


def plink_hardcalls(
    genotypes: np.ndarray,
    *,
    ploidy: Optional[np.ndarray],
    rename_missing_values: bool,
    before: Union[int, float, str],
    after: Union[int, float, str],
) -> np.ndarray:
    gt = _plink_values(genotypes, rename_missing_values, before, ploidy=ploidy)
    hardcalls = _hardcalls(gt, rename_missing_values, after)
    if ploidy is not None:
        if gt.ndim == 3 and gt.shape[2] == 2:
            if hardcalls.shape != ploidy.shape or np.any((ploidy < 0) | (ploidy > 2)):
                raise ValueError("Hard-call export requires matching haploid or diploid ploidy.")
            first, second = gt[..., 0], gt[..., 1]
            first_missing = ~(first >= 0)
            second_missing = ~(second >= 0)
            invalid_hap = (ploidy == 1) & ~second_missing
            invalid_zero = (ploidy == 0) & (~first_missing | ~second_missing)
            if np.any(invalid_hap | invalid_zero):
                raise ValueError("A called genotype is incompatible with its recorded ploidy.")
            called_hap = (ploidy == 1) & ~first_missing & second_missing
            hardcalls[called_hap] = 2 * first[called_hap]
        else:
            validate_hardcall_ploidy(hardcalls, ploidy)
            hardcalls[(ploidy == 1) & (hardcalls == 1)] = 2
    return hardcalls


def phased_to_hardcalls(
    genotypes: np.ndarray,
    *,
    rename_missing_values: bool,
    before: Union[int, float, str],
    after: Union[int, float, str],
) -> np.ndarray:
    gt = _plink_values(genotypes, rename_missing_values, before)
    return _hardcalls(gt, rename_missing_values, after)


def _hardcalls(gt, rename_missing_values, after):
    if gt.ndim not in (2, 3):
        raise ValueError("`genotypes` must be a 2D or 3D array.")

    missing_code = _native_missing_code(after) if rename_missing_values else -9
    max_allele = 1 if gt.ndim == 3 else 2
    if (
        gt.dtype.kind in "biu"
        and (gt.ndim == 2 or gt.shape[2] == 2)
        and -128 <= missing_code <= 127
        and gt.max(initial=0) <= max_allele
    ):
        if gt.ndim == 2:
            hardcalls = gt.astype(np.int8, copy=True)
            missing = gt < 0
        else:
            first, second = gt[..., 0], gt[..., 1]
            hardcalls = np.add(first, second, dtype=np.int8)
            missing = (first < 0) | (second < 0)
        hardcalls[missing] = missing_code
        return hardcalls

    numeric = validate_hardcall_values(
        gt,
        allowed_values=(0, 1) if gt.ndim == 3 else (0, 1, 2),
    )

    if not rename_missing_values and np.any(~np.isfinite(numeric)):
        raise ValueError("Non-finite hard calls require missing-value renaming.")
    missing = ~(numeric >= 0)
    hardcalls = np.where(missing, 0, numeric).astype(np.int8)
    if gt.ndim == 3:
        hardcalls = hardcalls.sum(axis=2, dtype=np.int8)
        missing = missing.any(axis=2)
    hardcalls[missing] = missing_code
    return hardcalls


def phased_to_flat_alleles(
    genotypes: np.ndarray,
    *,
    rename_missing_values: bool,
    before: Union[int, float, str],
    after: Union[int, float, str],
    ploidy: Optional[np.ndarray] = None,
) -> np.ndarray:
    gt = _plink_values(genotypes, rename_missing_values, before, ploidy=ploidy)
    if gt.ndim != 3:
        raise ValueError("`genotypes` must be a 3D array to write phased alleles.")

    num_variants, num_samples, num_alleles = gt.shape
    native_alleles = (
        (gt.dtype.kind == "i" and gt.dtype.itemsize <= 4)
        or (gt.dtype.kind in "bu" and gt.dtype.itemsize <= 2)
    )
    if native_alleles:
        alleles = gt.astype(np.int32, copy=rename_missing_values)
        if rename_missing_values:
            alleles[alleles < 0] = _native_missing_code(after)
        return alleles.reshape(num_variants, num_samples * num_alleles)

    numeric = validate_hardcall_values(gt)
    if np.any(numeric > np.iinfo(np.int32).max):
        raise ValueError("PLINK allele index exceeds the int32 writer range.")

    if rename_missing_values:
        missing = ~(numeric >= 0)
        alleles = np.where(missing, _native_missing_code(after), numeric).astype(np.int32)
    else:
        if np.any(~np.isfinite(numeric)):
            raise ValueError("Non-finite hard calls require missing-value renaming.")
        alleles = numeric.astype(np.int32)

    return alleles.reshape(num_variants, num_samples * num_alleles)
