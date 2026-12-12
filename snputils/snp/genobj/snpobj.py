from __future__ import annotations
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
import logging
import operator
from pathlib import Path
import numpy as np
import copy
import warnings
import re
from typing import Any, Union, Tuple, List, Sequence, Dict, Optional, TYPE_CHECKING
from scipy.stats import chi2, fisher_exact, mode

from snputils._utils.allele_freq import aggregate_pop_allele_freq
from snputils._utils.ancestry import known_lai_values, snp_indices_by_chromosome
from snputils._utils.genotypes import (
    _genotype_exclusions, _genotypes_with_gp_mask, _genotypes_with_missing, _mask_calls,
    _numeric_genotypes, _probabilities_and_exclusions, _signed_alleles,
    _validate_probability_shape, sum_diploid_genotypes, validate_biallelic_hard_calls,
)
from snputils._utils.printing import array_shape, format_repr

if TYPE_CHECKING:
    from snputils.ancestry.genobj.local import LocalAncestryObject


log = logging.getLogger(__name__)


def _is_missing_variant_id(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return True
    return str(value).strip() in {"", "."}


def _flipped_variant_info(info, dropped):
    """Reorient standard biallelic fields, preserving their original cohort."""
    if isinstance(info, bytes):
        info = info.decode()
    if isinstance(info, Mapping):
        fields = dict(info)
    elif info is None or str(info) in {"", "."}:
        return info
    else:
        fields = {}
        for item in str(info).split(";"):
            key, sep, value = item.partition("=")
            fields[key] = value if sep else None

    result = {}
    for key, value in fields.items():
        if key in {"AN", "DP", "NS", "DB", "H2", "H3", "1000G", "R2", "DR2"}:
            result[key] = value
        elif key in {"AC", "AF"}:
            if isinstance(value, str) and value == ".":
                result[key] = "."
                continue
            try:
                if key == "AC":
                    count, total = int(value), int(fields["AN"])
                    if 0 <= count <= total:
                        result[key] = total - count
                        continue
                else:
                    frequency = Decimal(str(value))
                    if frequency.is_finite() and 0 <= frequency <= 1:
                        result[key] = str(1 - frequency)
                        continue
            except (TypeError, ValueError, KeyError, InvalidOperation):
                pass
            dropped.add(key)
        else:
            # SNPObject has no INFO header schema to reorient custom annotations.
            dropped.add(key)

    if isinstance(info, Mapping):
        return result
    return ";".join(key if value is None else f"{key}={value}" for key, value in result.items()) or "."


def _paired_common_indices(
    query_identifiers: Sequence[Any],
    reference_identifiers: Sequence[Any],
) -> Tuple[List[Any], np.ndarray, np.ndarray]:
    query_positions: Dict[Any, List[int]] = {}
    reference_positions: Dict[Any, List[int]] = {}
    for index, identifier in enumerate(query_identifiers):
        if identifier is None:
            continue
        query_positions.setdefault(identifier, []).append(index)
    for index, identifier in enumerate(reference_identifiers):
        if identifier is None:
            continue
        reference_positions.setdefault(identifier, []).append(index)

    common_ids = [identifier for identifier in query_positions if identifier in reference_positions]
    duplicates = [
        identifier
        for identifier in common_ids
        if len(query_positions[identifier]) != 1 or len(reference_positions[identifier]) != 1
    ]
    if duplicates:
        preview = ", ".join(map(str, duplicates[:5]))
        raise ValueError(
            "Cannot match variants with duplicated shared identifiers: " + preview
        )

    query_idx = np.asarray([query_positions[identifier][0] for identifier in common_ids], dtype=int)
    reference_idx = np.asarray(
        [reference_positions[identifier][0] for identifier in common_ids], dtype=int
    )
    return common_ids, query_idx, reference_idx


def _concatenate_optional_arrays(
    left: Optional[np.ndarray],
    right: Optional[np.ndarray],
    *,
    axis: int,
    left_missing_shape: Tuple[int, ...],
    right_missing_shape: Tuple[int, ...],
    missing_value: Union[int, float],
    name: str,
) -> Optional[np.ndarray]:
    if left is None and right is None:
        return None

    left_array = None if left is None else np.asanyarray(left)
    right_array = None if right is None else np.asanyarray(right)
    if left_array is None or right_array is None:
        present = left_array if left_array is not None else right_array
        if np.isnan(missing_value):
            present = present.astype(np.result_type(present.dtype, np.float32), copy=False)
        elif missing_value < 0 and present.dtype.kind in "ub":
            present = _signed_alleles(present)
        if left_array is None:
            left_array = np.full(left_missing_shape, missing_value, dtype=present.dtype)
            right_array = present
        else:
            left_array = present
            right_array = np.full(right_missing_shape, missing_value, dtype=present.dtype)
    elif {left_array.dtype.kind, right_array.dtype.kind} == {"i", "u"}:
        # NumPy otherwise promotes signed integers mixed with uint64 to float64.
        if left_array.dtype.kind == "u" and left_array.dtype.itemsize == 8:
            left_array = _signed_alleles(left_array)
        if right_array.dtype.kind == "u" and right_array.dtype.itemsize == 8:
            right_array = _signed_alleles(right_array)

    if left_array.ndim != right_array.ndim:
        raise ValueError(f"Cannot concatenate SNPObjects: `{name}` dimensions differ.")
    for dimension in range(left_array.ndim):
        if dimension != axis and left_array.shape[dimension] != right_array.shape[dimension]:
            raise ValueError(f"Cannot concatenate SNPObjects: incompatible `{name}` shapes.")
    if np.ma.isMaskedArray(left_array) or np.ma.isMaskedArray(right_array):
        return np.ma.concatenate([left_array, right_array], axis=axis)
    return np.concatenate([left_array, right_array], axis=axis)


def _concatenate_dosage_ploidy(left: SNPObject, right: SNPObject, axis: int) -> Optional[np.ndarray]:
    if left.calldata_ploidy is None and right.calldata_ploidy is None:
        return None
    return _concatenate_optional_arrays(
        left.calldata_ploidy, right.calldata_ploidy, axis=axis,
        left_missing_shape=(left.n_snps, left.n_samples),
        right_missing_shape=(right.n_snps, right.n_samples),
        missing_value=2, name="calldata_ploidy",
    )


def _validate_variant_alignment_for_merge(left: Any, right: Any) -> None:
    left_n = left._n_snps_or_none()
    right_n = right._n_snps_or_none()
    if left_n is not None and right_n is not None and left_n != right_n:
        raise ValueError(
            "Cannot merge SNPObjects: the number of variants differs "
            f"({left_n} != {right_n})."
        )

    n_variants = left_n if left_n is not None else right_n
    fields = ("variants_chrom", "variants_pos", "variants_ref", "variants_alt")
    for field in fields:
        left_values = getattr(left, field)
        right_values = getattr(right, field)
        for owner, values in (("self", left_values), ("snpobj", right_values)):
            if values is not None and n_variants is not None and len(values) != n_variants:
                raise ValueError(
                    f"Cannot merge SNPObjects: `{owner}.{field}` has {len(values)} entries, "
                    f"expected {n_variants}."
                )
        if left_values is None or right_values is None:
            continue
        left_array = np.asarray(left_values)
        right_array = np.asarray(right_values)
        if left_array.shape != right_array.shape:
            raise ValueError(
                f"Cannot merge SNPObjects: `{field}` shapes differ "
                f"({left_array.shape} != {right_array.shape})."
            )
        equal = left_array == right_array
        if not np.all(equal):
            mismatch = int(np.flatnonzero(~np.asarray(equal).ravel())[0])
            raise ValueError(
                f"Cannot merge SNPObjects: `{field}` differs at variant index {mismatch} "
                f"({left_array[mismatch]!r} != {right_array[mismatch]!r})."
            )

    left_ids = left.variants_id
    right_ids = right.variants_id
    if left_ids is None or right_ids is None:
        return
    if n_variants is not None:
        for owner, values in (("self", left_ids), ("snpobj", right_ids)):
            if len(values) != n_variants:
                raise ValueError(
                    f"Cannot merge SNPObjects: `{owner}.variants_id` has {len(values)} entries, "
                    f"expected {n_variants}."
                )
    for index, (left_id, right_id) in enumerate(zip(left_ids, right_ids)):
        if _is_missing_variant_id(left_id) or _is_missing_variant_id(right_id):
            continue
        left_text = left_id.decode() if isinstance(left_id, bytes) else str(left_id)
        right_text = right_id.decode() if isinstance(right_id, bytes) else str(right_id)
        if left_text != right_text:
            raise ValueError(
                "Cannot merge SNPObjects: `variants_id` differs at variant index "
                f"{index} ({left_id!r} != {right_id!r})."
            )


def _merge_ancestry_maps(
    left: Optional[Mapping[Any, Any]],
    right: Optional[Mapping[Any, Any]],
) -> Optional[Dict[str, str]]:
    if left is None and right is None:
        return None

    merged: Dict[str, str] = {}
    for ancestry_map in (left, right):
        if ancestry_map is None:
            continue
        for code, label in ancestry_map.items():
            code_str = str(code)
            label_str = str(label)
            existing = merged.get(code_str)
            if existing is not None and existing != label_str:
                raise ValueError(
                    "Cannot merge SNPObjects: ancestry code "
                    f"{code_str!r} maps to both {existing!r} and {label_str!r}."
                )
            merged[code_str] = label_str
    return merged


def _sample_count_for_concat(snpobj: Any, owner: str) -> Optional[int]:
    sample_counts: Dict[str, int] = {}

    if snpobj.samples is not None:
        sample_counts["samples"] = len(snpobj.samples)
    if snpobj.sample_fid is not None:
        sample_counts["sample_fid"] = len(snpobj.sample_fid)
    if snpobj.sample_sex is not None:
        sample_counts["sample_sex"] = len(snpobj.sample_sex)
    if snpobj.genotypes is not None:
        genotypes = np.asarray(snpobj.genotypes)
        if genotypes.ndim not in (2, 3):
            raise ValueError(
                f"Cannot concatenate SNPObjects: `{owner}.genotypes` must be 2D or 3D."
            )
        sample_counts["genotypes"] = genotypes.shape[1]
    if snpobj.calldata_gp is not None:
        calldata_gp = np.asarray(snpobj.calldata_gp)
        if calldata_gp.ndim < 2:
            raise ValueError(
                f"Cannot concatenate SNPObjects: `{owner}.calldata_gp` must have a sample axis."
            )
        sample_counts["calldata_gp"] = calldata_gp.shape[1]
    if snpobj.calldata_lai is not None:
        calldata_lai = np.asarray(snpobj.calldata_lai)
        if calldata_lai.ndim == 2:
            if calldata_lai.shape[1] % 2:
                raise ValueError(
                    f"Cannot concatenate SNPObjects: `{owner}.calldata_lai` must contain "
                    "two haplotypes per sample."
                )
            sample_counts["calldata_lai"] = calldata_lai.shape[1] // 2
        elif calldata_lai.ndim == 3:
            sample_counts["calldata_lai"] = calldata_lai.shape[1]
        else:
            raise ValueError(
                f"Cannot concatenate SNPObjects: `{owner}.calldata_lai` must be 2D or 3D."
            )

    unique_counts = set(sample_counts.values())
    if len(unique_counts) > 1:
        details = ", ".join(f"{name}={count}" for name, count in sample_counts.items())
        raise ValueError(
            f"Cannot concatenate SNPObjects: `{owner}` has inconsistent sample dimensions "
            f"({details})."
        )
    return next(iter(unique_counts), None)


class SNPObject:
    """
    A class for Single Nucleotide Polymorphism (SNP) data, with optional support for
    SNP-level Local Ancestry Information (LAI).
    """
    _DEFAULT_IMPUTATION_INFO_KEYS = (
        "INFO",
        "R2",
        "DR2",
        "IMP",
        "INFO_SCORE",
        "IMPUTE2_INFO",
        "RSQ",
        "ER2",
    )

    # Older pickled SNPObjects predate per-call ploidy.
    calldata_ploidy: Optional[np.ndarray] = None

    def __init__(
        self,
        genotypes: Optional[np.ndarray] = None,
        samples: Optional[np.ndarray] = None,
        variants_ref: Optional[np.ndarray] = None,
        variants_alt: Optional[np.ndarray] = None,
        variants_chrom: Optional[np.ndarray] = None,
        variants_cm: Optional[np.ndarray] = None,
        variants_filter_pass: Optional[np.ndarray] = None,
        variants_id: Optional[np.ndarray] = None,
        variants_pos: Optional[np.ndarray] = None,
        variants_qual: Optional[np.ndarray] = None,
        variants_info: Optional[np.ndarray] = None,
        calldata_lai: Optional[np.ndarray] = None,
        calldata_gp: Optional[np.ndarray] = None,
        ancestry_map: Optional[Dict[str, str]] = None,
        sample_fid: Optional[np.ndarray] = None,
        sample_sex: Optional[np.ndarray] = None,
        calldata_gt: Optional[np.ndarray] = None,
        calldata_ploidy: Optional[np.ndarray] = None,
    ) -> None:
        """
        Args:
            genotypes (array, optional):
                An array containing genotype data for each sample. This array can be either 2D with shape
                `(n_snps, n_samples)` for per-sample dosages, or 3D with shape
                `(n_snps, n_samples, 2)` for phased diploid allele calls.
            samples (array of shape (n_samples,), optional):
                An array containing unique sample identifiers.
            sample_fid (array of shape (n_samples,), optional):
                PLINK-style family ID per sample (same order as ``samples``), for example population labels
                in column 1 of a ``.fam`` file. When present and not identical to ``samples``, f-statistics
                use these values as default group labels if ``sample_labels`` is omitted.
            sample_sex (array of shape (n_samples,), optional):
                PLINK-style sex code per sample, aligned with ``samples``.
            variants_ref (array of shape (n_snps,), optional):
                An array containing the reference allele for each SNP.
            variants_alt (array of shape (n_snps,), optional):
                An array containing the alternate allele for each SNP.
            variants_chrom (array of shape (n_snps,), optional):
                An array containing the chromosome for each SNP.
            variants_cm (array of shape (n_snps,), optional):
                An array containing the genetic-map position in centimorgans for each SNP.
            variants_filter_pass (array of shape (n_snps,), optional):
                An array indicating whether each SNP passed control checks.
            variants_id (array of shape (n_snps,), optional):
                An array containing unique identifiers (IDs) for each SNP.
            variants_pos (array of shape (n_snps,), optional):
                An array containing the chromosomal positions for each SNP.
            variants_qual (array of shape (n_snps,), optional):
                An array containing the Phred-scaled quality score for each SNP.
            variants_info (array of shape (n_snps,), optional):
                An array containing VCF/PVAR INFO column values for each SNP.
            calldata_lai (array, optional):
                An array containing the ancestry for each SNP. This array can be either 2D with shape
                `(n_snps, n_samples*2)`, or 3D with shape (n_snps, n_samples, 2).
            calldata_gp (array, optional):
                Genotype probabilities for each SNP and sample, with shape
                `(n_snps, n_samples, n_probabilities)`. For diploid biallelic BGEN data,
                unphased probabilities typically have three columns and phased probabilities
                typically have four columns. Mixed-width BGEN reads are padded with NaN
                columns to keep this as a single array.
            calldata_ploidy (array, optional):
                Per-call chromosome copy counts for a 2D dosage array. Omitted for
                diploid dosages. Dimensions follow the variant and sample axes.
            ancestry_map (dict of str to str, optional):
                A dictionary mapping ancestry codes to region names.
            calldata_gt (array, optional):
                Backward-compatible alias for `genotypes`.
        """
        if genotypes is not None and calldata_gt is not None:
            raise ValueError("Specify only one of `genotypes` or `calldata_gt`, not both.")
        if genotypes is None and calldata_gt is not None:
            genotypes = calldata_gt

        self.__genotypes = genotypes
        self.__samples = samples
        self.__variants_ref = variants_ref
        self.__variants_alt = variants_alt
        self.__variants_chrom = variants_chrom
        self.__variants_cm = variants_cm
        self.__variants_filter_pass = variants_filter_pass
        self.__variants_id = variants_id
        self.__variants_pos = variants_pos
        self.__variants_qual = variants_qual
        self.__variants_info = variants_info
        self.__calldata_lai = calldata_lai
        self.__calldata_gp = calldata_gp
        if calldata_ploidy is not None:
            calldata_ploidy = np.asarray(calldata_ploidy)
            if (
                genotypes is None
                or np.asarray(genotypes).ndim not in (2, 3)
                or calldata_ploidy.ndim != 2
                or calldata_ploidy.shape != np.asarray(genotypes).shape[:2]
            ):
                raise ValueError("calldata_ploidy must match the (n_snps, n_samples) shape of `genotypes`.")
            if calldata_ploidy.dtype.kind not in "ui" or np.any((calldata_ploidy < 0) | (calldata_ploidy > 63)):
                raise ValueError("calldata_ploidy must contain integer copy counts between 0 and 63.")
            self.calldata_ploidy = calldata_ploidy
        self.__ancestry_map = ancestry_map
        self.__sample_fid = None if sample_fid is None else np.asanyarray(sample_fid)
        self.__sample_sex = None if sample_sex is None else np.asarray(sample_sex)

        self._sanity_check()

    def __getitem__(self, key: str) -> Any:
        """
        To access an attribute of the class using the square bracket notation,
        similar to a dictionary.
        """
        try:
            return getattr(self, key)
        except:
            raise KeyError(f'Invalid key: {key}.')

    def __setitem__(self, key: str, value: Any):
        """
        To set an attribute of the class using the square bracket notation,
        similar to a dictionary.
        """
        try:
            setattr(self, key, value)
        except:
            raise KeyError(f'Invalid key: {key}.')

    def __repr__(self) -> str:
        return format_repr(
            self,
            shape=self.shape,
            n_snps=self._n_snps_or_none(),
            n_samples=self._n_samples_or_none(),
            genotypes_shape=array_shape(self.__genotypes),
            calldata_lai_shape=array_shape(self.__calldata_lai),
            calldata_gp_shape=array_shape(self.__calldata_gp),
            has_variant_metadata=any(
                attr is not None
                for attr in (
                    self.__variants_ref,
                    self.__variants_alt,
                    self.__variants_chrom,
                    self.__variants_cm,
                    self.__variants_filter_pass,
                    self.__variants_id,
                    self.__variants_pos,
                    self.__variants_qual,
                    self.__variants_info,
                )
            ),
            has_ancestry_map=self.__ancestry_map is not None,
        )

    def __str__(self) -> str:
        return self.__repr__()

    def _n_samples_or_none(self) -> Optional[int]:
        try:
            return self.n_samples
        except ValueError:
            return None

    def _n_snps_or_none(self) -> Optional[int]:
        try:
            return self.n_snps
        except ValueError:
            return None

    @property
    def genotypes(self) -> np.ndarray:
        """
        Retrieve `genotypes`.

        Returns:
            array:
                An array containing genotype data for each sample. This array can be either 2D with shape
                ``(n_snps, n_samples)`` for per-sample dosages, or 3D with shape
                ``(n_snps, n_samples, 2)`` for phased diploid allele calls.
        """
        return self.__genotypes

    @genotypes.setter
    def genotypes(self, x: np.ndarray):
        """
        Update `genotypes`.
        """
        self.__genotypes = x

    @property
    def calldata_gt(self) -> Optional[np.ndarray]:
        """
        Retrieve `genotypes` via legacy alias.
        """
        return self.__genotypes

    @calldata_gt.setter
    def calldata_gt(self, x: np.ndarray):
        """
        Update `genotypes` via legacy alias.
        """
        self.__genotypes = x

    @property
    def samples(self) -> Optional[np.ndarray]:
        """
        Retrieve `samples`.

        Returns:
            array of shape (n_samples,):
                An array containing unique sample identifiers.
        """
        return self.__samples

    @samples.setter
    def samples(self, x: Union[List, np.ndarray]):
        """
        Update `samples`.
        """
        self.__samples = np.asanyarray(x)
        if (
            self.__sample_fid is not None
            and self.__samples is not None
            and len(self.__sample_fid) != len(self.__samples)
        ):
            raise ValueError(
                f"Length mismatch after updating samples: sample_fid has {len(self.__sample_fid)} "
                f"entries but samples has {len(self.__samples)}."
            )
        if (
            self.__sample_sex is not None
            and self.__samples is not None
            and len(self.__sample_sex) != len(self.__samples)
        ):
            raise ValueError(
                f"Length mismatch after updating samples: sample_sex has {len(self.__sample_sex)} "
                f"entries but samples has {len(self.__samples)}."
            )

    @property
    def sample_fid(self) -> Optional[np.ndarray]:
        """
        PLINK Family ID (FID) per sample, aligned with ``samples``.
        """
        return self.__sample_fid

    @sample_fid.setter
    def sample_fid(self, x: Optional[Union[List, np.ndarray]]):
        self.__sample_fid = None if x is None else np.asanyarray(x)
        if self.__sample_fid is not None and self.__samples is not None:
            if len(self.__sample_fid) != len(self.__samples):
                raise ValueError(
                    f"Length mismatch: sample_fid has {len(self.__sample_fid)} entries "
                    f"but samples has {len(self.__samples)}."
                )

    @property
    def sample_sex(self) -> Optional[np.ndarray]:
        """
        PLINK sex code per sample, aligned with ``samples``.
        """
        return self.__sample_sex

    @sample_sex.setter
    def sample_sex(self, x: Optional[Union[List, np.ndarray]]):
        self.__sample_sex = None if x is None else np.asarray(x)
        if self.__sample_sex is not None and self.__samples is not None:
            if len(self.__sample_sex) != len(self.__samples):
                raise ValueError(
                    f"Length mismatch: sample_sex has {len(self.__sample_sex)} entries "
                    f"but samples has {len(self.__samples)}."
                )

    @property
    def variants_ref(self) -> Optional[np.ndarray]:
        """
        Retrieve `variants_ref`.

        Returns:
            array of shape (n_snps,): An array containing the reference allele for each SNP.
        """
        return self.__variants_ref

    @variants_ref.setter
    def variants_ref(self, x: np.ndarray):
        """
        Update `variants_ref`.
        """
        self.__variants_ref = x

    @property
    def variants_alt(self) -> Optional[np.ndarray]:
        """
        Retrieve `variants_alt`.

        Returns:
            array of shape (n_snps,): An array containing the alternate allele for each SNP.
        """
        return self.__variants_alt

    @variants_alt.setter
    def variants_alt(self, x: np.ndarray):
        """
        Update `variants_alt`.
        """
        self.__variants_alt = x

    @property
    def variants_chrom(self) -> Optional[np.ndarray]:
        """
        Retrieve `variants_chrom`.

        Returns:
            array of shape (n_snps,): An array containing the chromosome for each SNP.
        """
        return self.__variants_chrom

    @variants_chrom.setter
    def variants_chrom(self, x: np.ndarray):
        """
        Update `variants_chrom`.
        """
        self.__variants_chrom = x

    @property
    def variants_cm(self) -> Optional[np.ndarray]:
        """
        Retrieve `variants_cm`.

        Returns:
            array of shape (n_snps,): An array containing the genetic-map position in centimorgans for each SNP.
        """
        return self.__variants_cm

    @variants_cm.setter
    def variants_cm(self, x: np.ndarray):
        """
        Update `variants_cm`.
        """
        self.__variants_cm = x

    @property
    def variants_filter_pass(self) -> Optional[np.ndarray]:
        """
        Retrieve `variants_filter_pass`.

        Returns:
            array of shape (n_snps,): An array indicating whether each SNP passed control checks.
        """
        return self.__variants_filter_pass

    @variants_filter_pass.setter
    def variants_filter_pass(self, x: np.ndarray):
        """
        Update `variants_filter_pass`.
        """
        self.__variants_filter_pass = x

    @property
    def variants_id(self) -> Optional[np.ndarray]:
        """
        Retrieve `variants_id`.

        Returns:
            array of shape (n_snps,): An array containing unique identifiers (IDs) for each SNP.
        """
        return self.__variants_id

    @variants_id.setter
    def variants_id(self, x: np.ndarray):
        """
        Update `variants_id`.
        """
        self.__variants_id = x

    @property
    def variants_pos(self) -> Optional[np.ndarray]:
        """
        Retrieve `variants_pos`.

        Returns:
            array of shape (n_snps,): An array containing the chromosomal positions for each SNP.
        """
        return self.__variants_pos

    @variants_pos.setter
    def variants_pos(self, x: np.ndarray):
        """
        Update `variants_pos`.
        """
        self.__variants_pos = x

    @property
    def variants_qual(self) -> Optional[np.ndarray]:
        """
        Retrieve `variants_qual`.

        Returns:
            array of shape (n_snps,): An array containing the Phred-scaled quality score for each SNP.
        """
        return self.__variants_qual

    @variants_qual.setter
    def variants_qual(self, x: np.ndarray):
        """
        Update `variants_qual`.
        """
        self.__variants_qual = x

    @property
    def variants_info(self) -> Optional[np.ndarray]:
        """
        Retrieve `variants_info`.

        Returns:
            array of shape (n_snps,): An array containing VCF/PVAR INFO column values for each SNP.
        """
        return self.__variants_info

    @variants_info.setter
    def variants_info(self, x: np.ndarray):
        """
        Update `variants_info`.
        """
        self.__variants_info = x

    @property
    def calldata_lai(self) -> Optional[np.ndarray]:
        """
        Retrieve `calldata_lai`.

        Returns:
            array:
                An array containing the ancestry for each SNP. This array can be either 2D with shape
                `(n_snps, n_samples*2)`, or 3D with shape (n_snps, n_samples, 2).
        """
        return self.__calldata_lai

    @calldata_lai.setter
    def calldata_lai(self, x: np.ndarray):
        """
        Update `calldata_lai`.
        """
        self.__calldata_lai = x

    @property
    def calldata_gp(self) -> Optional[np.ndarray]:
        """
        Retrieve `calldata_gp`.

        Returns:
            array:
                Genotype probabilities with shape `(n_snps, n_samples, n_probabilities)`.
        """
        return self.__calldata_gp

    @calldata_gp.setter
    def calldata_gp(self, x: np.ndarray):
        """
        Update `calldata_gp`.
        """
        self.__calldata_gp = x

    @property
    def ancestry_map(self) -> Optional[Dict[str, str]]:
        """
        Retrieve `ancestry_map`.

        Returns:
            dict of str to str: A dictionary mapping ancestry codes to region names.
        """
        return self.__ancestry_map

    @ancestry_map.setter
    def ancestry_map(self, x):
        """
        Update `ancestry_map`.
        """
        self.__ancestry_map = x

    @property
    def n_samples(self) -> int:
        """
        Retrieve `n_samples`.

        Returns:
            int: The total number of samples.
        """
        if self.__samples is not None:
            return len(self.__samples)
        elif self.__genotypes is not None:
            return self.__genotypes.shape[1]
        elif self.__calldata_gp is not None:
            return self.__calldata_gp.shape[1]
        elif self.__calldata_lai is not None:
            if self.__calldata_lai.ndim == 2:
                return self.__calldata_lai.shape[1] // 2
            elif self.__calldata_lai.ndim == 3:
                return self.__calldata_lai.shape[1]
        else:
            raise ValueError("Unable to determine the total number of samples: no relevant data is available.")

    @property
    def n_snps(self) -> int:
        """
        Retrieve `n_snps`.

        Returns:
            int: The total number of SNPs.
        """
        # List of attributes that can indicate the number of SNPs
        potential_attributes = [
            self.__genotypes,
            self.__variants_ref,
            self.__variants_alt,
            self.__variants_chrom,
            self.__variants_cm,
            self.__variants_filter_pass,
            self.__variants_id,
            self.__variants_pos,
            self.__variants_qual,
            self.__variants_info,
            self.__calldata_lai,
            self.__calldata_gp
        ]

        # Check each attribute for its first dimension, which corresponds to `n_snps`
        for attr in potential_attributes:
            if attr is not None:
                return attr.shape[0]

        raise ValueError("Unable to determine the total number of SNPs: no relevant data is available.")

    @property
    def n_chrom(self) -> Optional[int]:
        """
        Retrieve `n_chrom`.

        Returns:
            int: The total number of unique chromosomes in `variants_chrom`.
        """
        if self.variants_chrom is None:
            warnings.warn("Chromosome data `variants_chrom` is None.")
            return None

        return len(self.unique_chrom)

    @property
    def n_ancestries(self) -> int:
        """
        Retrieve `n_ancestries`.

        Returns:
            int: The total number of unique ancestries.
        """
        if self.__calldata_lai is not None:
            return len(np.unique(known_lai_values(self.__calldata_lai)))
        else:
            raise ValueError("Unable to determine the total number of ancestries: no relevant data is available.")

    @property
    def shape(self) -> Tuple[Optional[int], ...]:
        """
        Retrieve the primary data shape.

        Returns:
            tuple: The shape of `genotypes` when present, otherwise the shape
            of `calldata_gp` or `calldata_lai`. If only metadata is available, returns
            `(n_snps, n_samples)` with unknown dimensions represented as None.
        """
        gt_shape = array_shape(self.__genotypes)
        if gt_shape is not None:
            return gt_shape

        gp_shape = array_shape(self.__calldata_gp)
        if gp_shape is not None:
            return gp_shape

        lai_shape = array_shape(self.__calldata_lai)
        if lai_shape is not None:
            return lai_shape

        return (self._n_snps_or_none(), self._n_samples_or_none())

    @property
    def unique_chrom(self) -> Optional[np.ndarray]:
        """
        Retrieve `unique_chrom`.

        Returns:
            array: The unique chromosome names in `variants_chrom`, preserving their order of appearance.
        """
        if self.variants_chrom is None:
            warnings.warn("Chromosome data `variants_chrom` is None.")
            return None

        # Identify unique chromosome names and their first indexes of occurrence
        _, idx = np.unique(self.variants_chrom, return_index=True)
        # Return chromosome names sorted by their first occurrence to maintain original order
        return self.variants_chrom[np.sort(idx)]

    @property
    def is_dosage(self) -> Optional[bool]:
        """
        Report whether ``genotypes`` stores per-sample dosages.

        Returns:
            bool:
                True when ``genotypes`` has shape ``(n_snps, n_samples)`` and
                False when it contains phased calls with shape
                ``(n_snps, n_samples, 2)``. None when genotypes are unavailable.
        """
        if self.genotypes is None:
            warnings.warn("Genotype data `genotypes` is None.")
            return None

        return self.genotypes.ndim == 2

    def copy(self) -> SNPObject:
        """
        Create and return a copy of `self`.

        Returns:
            SNPObject:
                A new instance of the current object.
        """
        return copy.deepcopy(self)

    def keys(self) -> List[str]:
        """
        Retrieve a list of public attribute names for `self`.

        Returns:
            list of str:
                A list of attribute names, with internal name-mangling removed,
                for easier reference to public attributes in the instance.
        """
        return [attr.replace('_SNPObject__', '') for attr in vars(self)]

    def _non_diploid_variant_mask(self, n_snps: int) -> Optional[np.ndarray]:
        if self.variants_chrom is None:
            return None
        chroms = np.asarray(self.variants_chrom)
        if chroms.ndim != 1 or chroms.shape[0] != n_snps:
            return None
        non_diploid_names = {
            "x", "y", "xy", "par1", "par2", "m", "mt",
            "mitochondria", "mitochondrial", "mitochondrion",
            "23", "24", "25", "26",
        }
        mask = np.empty(n_snps, dtype=bool)
        for idx, chrom in enumerate(chroms):
            value = str(chrom).strip().lower()
            if value.startswith("chrom"):
                value = value[5:]
            elif value.startswith("chr"):
                value = value[3:]
            elif value.startswith("chm"):
                value = value[3:]
            mask[idx] = value in non_diploid_names
        return mask if np.any(mask) else None

    def _masked_hard_calls(self):
        """Return stored GT with any explicit GP exclusions applied."""
        return _genotypes_with_gp_mask(self.genotypes, self.calldata_gp)

    def _hardcall_dosage_and_ploidy(
        self, rows: slice = slice(None), *, calls: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self.genotypes is None:
            raise ValueError("SNPObject requires either `calldata_gp` or `genotypes` to compute dosage.")
        gt = _numeric_genotypes(self.genotypes[rows] if calls is None else calls)
        if gt.ndim not in (2, 3):
            raise ValueError("`genotypes` must be a 2D dosage or 3D allele-call array.")
        validate_biallelic_hard_calls(
            gt if gt.ndim == 3 else np.empty(0, dtype=np.int8),
            alternate_alleles=None if self.variants_alt is None else self.variants_alt[rows],
        )
        ploidy = None if self.calldata_ploidy is None else self.calldata_ploidy[rows]
        if gt.ndim == 2:
            dosage = gt.astype(np.float32, copy=True)
        else:
            gt_num = gt.astype(np.uint8) if gt.dtype == bool else gt
            dosage = sum_diploid_genotypes(gt_num, dtype=np.float32, missing_value=-1.0)
            if gt_num.shape[2] == 2 and ploidy is not None:
                first = gt_num[..., 0]
                second = gt_num[..., 1]
                if gt_num.dtype.kind in "biu":
                    if np.any((ploidy == 1) & (second >= 0)):
                        raise ValueError("A called genotype is incompatible with its recorded ploidy.")
                    haploid = (ploidy == 1) & (first >= 0) & (second < 0)
                else:
                    if np.any((ploidy == 1) & np.isfinite(second) & (second >= 0)):
                        raise ValueError("A called genotype is incompatible with its recorded ploidy.")
                    haploid = (
                        (ploidy == 1)
                        & np.isfinite(first) & (first >= 0)
                        & (~np.isfinite(second) | (second < 0))
                    )
                if np.any(haploid):
                    dosage[haploid] = first[haploid].astype(np.float32)
        return dosage, ploidy

    def dosage(self, allele: Union[str, int] = "ALT") -> np.ndarray:
        """
        Return expected allele dosages as a 2D ``(n_snps, n_samples)`` array.

        If ``calldata_gp`` is present, this converts BGEN-style genotype
        probabilities to expected alternate-allele dosage. For now this supports
        biallelic variants, which are the common GWAS case. Where probabilities
        are entirely missing for a sample and variant, stored genotypes supply
        the dosage and ploidy. Explicit masks on required alleles or probability
        entries exclude that observation from both sources. Unmasked all-NaN
        probability rows can still use the stored genotype.
        3D biallelic calls are summed across the allele axis and 2D calls are
        returned as floating-point dosages. Multiallelic hard calls are
        rejected because a single dosage value cannot identify the counted ALT allele.

        Args:
            allele: Count ALT (1) or REF (0). Missing calls retain their missing value.

        Returns:
            A float32 dosage matrix.
        """
        selector = allele.upper() if isinstance(allele, str) else allele
        if selector not in ("REF", "ALT", 0, 1):
            raise ValueError("allele must be REF, ALT, 0, or 1.")
        reference = selector in ("REF", 0)
        if self.calldata_gp is not None:
            dosage, ploidy, _ = self._bgen_alt_dosage(with_ploidy=reference)
        else:
            dosage, ploidy = self._hardcall_dosage_and_ploidy()

        if reference:
            np.subtract(2 if ploidy is None else ploidy, dosage, out=dosage, where=dosage >= 0)
        return dosage

    def to_dosage(self, inplace: bool = False) -> Optional['SNPObject']:
        """
        Store expected dosages in ``genotypes``.

        The original probability array is preserved. When both hard calls
        and probabilities are present, this replaces observed hard calls with
        expected dosages wherever probabilities are available. Consequently,
        ``obj.to_dosage().allele_freq()`` can differ from ``obj.allele_freq()``.
        Fractional dosages are unsuitable for methods requiring hard calls.

        Args:
            inplace: If True, modifies ``self`` and returns None. If False,
                returns a copy with ``genotypes`` set to dosages.
        """
        target = self if inplace else self.copy()
        if self.calldata_gp is None:
            dosage, ploidy = self._hardcall_dosage_and_ploidy()
            target.genotypes = dosage
            target.calldata_ploidy = ploidy
        else:
            dosage, target.calldata_ploidy, excluded = self._bgen_alt_dosage(with_ploidy=True)
            target.genotypes = np.ma.array(dosage, mask=excluded.copy()) if excluded is not None else dosage
        return None if inplace else target

    def _bgen_alt_dosage(
        self, *, with_ploidy: bool
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Return ALT dosage, optional ploidy and explicit exclusions from either source."""
        if self.calldata_gp is None:
            raise ValueError("Genotype probability data `calldata_gp` is None.")

        if self.variants_alt is not None:
            alt = np.asarray(self.variants_alt, dtype=object).astype(str)
            multiallelic = np.char.find(alt, ",") >= 0
            if np.any(multiallelic):
                first = int(np.flatnonzero(multiallelic)[0])
                raise ValueError(
                    "BGEN dosage conversion currently supports only biallelic variants; "
                    f"variant {first} has ALT={alt[first]!r}."
                )

        gp, excluded = _probabilities_and_exclusions(
            self.calldata_gp, np.float32, genotypes=self.genotypes, ploidy=self.calldata_ploidy,
        )

        n_snps, n_samples, n_probabilities = gp.shape
        dosage = np.empty((n_snps, n_samples), dtype=np.float32)
        ploidy = None
        weights = np.arange(n_probabilities, dtype=np.float32)
        probability_target = 64_000_000
        chunk_size = max(1, min(n_snps, probability_target // max(1, n_samples * n_probabilities)))

        for start in range(0, n_snps, chunk_size):
            stop = min(start + chunk_size, n_snps)
            block = gp[start:stop]
            if not np.isnan(block).any():
                if n_probabilities == 3:
                    dosage[start:stop] = block[:, :, 1] + (2.0 * block[:, :, 2])
                    continue
                if n_probabilities == 4:
                    pair0 = block[:, :, 0] + block[:, :, 1]
                    pair1 = block[:, :, 2] + block[:, :, 3]
                    phased = np.all(
                        np.isclose(pair0, 1.0, atol=1e-4, rtol=0)
                        & np.isclose(pair1, 1.0, atol=1e-4, rtol=0),
                        axis=1,
                    )
                    if np.all(phased):
                        dosage[start:stop] = block[:, :, 1] + block[:, :, 3]
                    else:
                        block_dosage = (
                            block[:, :, 1]
                            + (2.0 * block[:, :, 2])
                            + (3.0 * block[:, :, 3])
                        )
                        if np.any(phased):
                            block_dosage[phased] = block[phased, :, 1] + block[phased, :, 3]
                        dosage[start:stop] = block_dosage
                        if with_ploidy:
                            if ploidy is None:
                                ploidy = np.full(dosage.shape, 2, dtype=np.uint8)
                            ploidy[start:stop] = np.where(phased[:, None], 2, 3)
                    continue

            finite = np.isfinite(block)
            widths = finite.sum(axis=2)
            expected_finite = np.arange(n_probabilities) < widths[:, :, None]
            if not np.array_equal(finite, expected_finite):
                raise ValueError(
                    "BGEN probability rows may only contain NaN values as all-missing rows "
                    "or as trailing padding for lower-ploidy samples."
                )

            block_dosage = np.nansum(block * weights, axis=2, dtype=np.float32)
            phased = np.zeros(block.shape[0], dtype=bool)
            if n_probabilities >= 2:
                observed = widths > 0
                even_widths = np.all((widths % 2 == 0) | ~observed, axis=1)
                even_indices = np.flatnonzero(even_widths)
                if even_indices.size:
                    paired_width = 2 * (n_probabilities // 2)
                    pairs = block[even_indices, :, :paired_width].reshape(
                        even_indices.size,
                        n_samples,
                        n_probabilities // 2,
                        2,
                    )
                    pair_present = np.isfinite(pairs).any(axis=3)
                    pair_sums = np.nansum(pairs, axis=3, dtype=np.float32)
                    phased[even_indices] = np.all(
                        np.isclose(pair_sums, 1.0, atol=1e-4, rtol=0) | ~pair_present,
                        axis=(1, 2),
                    )
                if np.any(phased):
                    block_dosage[phased] = np.nansum(block[phased, :, 1::2], axis=2, dtype=np.float32)
            missing = widths == 0
            block_dosage[missing] = np.nan
            # Merge and concat pad absent probabilities with NaNs. Keep the
            # genotype and its copy count together for those calls only.
            blocked = None if excluded is None else excluded[start:stop]
            absent = missing if blocked is None else missing & ~blocked
            if self.genotypes is not None and np.any(absent):
                rows = slice(start, stop)
                fallback, _ = self._hardcall_dosage_and_ploidy(
                    rows, calls=_mask_calls(self.genotypes[rows], blocked),
                )
                np.copyto(block_dosage, fallback, where=absent & np.isfinite(fallback) & (fallback >= 0))
            dosage[start:stop] = block_dosage
            if with_ploidy:
                copies = np.where(phased[:, None], widths // 2, widths - 1)
                # Preserve recorded ploidy even when every missing call is excluded.
                if self.calldata_ploidy is None:
                    copies[missing] = 2
                else:
                    copies[missing] = self.calldata_ploidy[start:stop][missing]
                if np.any(copies != 2):
                    if ploidy is None:
                        ploidy = np.full(dosage.shape, 2, dtype=np.uint8)
                    ploidy[start:stop] = copies
        return dosage, ploidy, excluded

    @staticmethod
    def _bgen_biallelic_rows_look_phased(probabilities: np.ndarray, widths: np.ndarray) -> bool:
        width = int(widths.max(initial=0))
        if width == 0 or np.any(widths % 2):
            return False

        pairs = probabilities[:, :width].reshape(len(widths), width // 2, 2)
        present = np.arange(0, width, 2) < widths[:, None]
        return np.allclose(pairs.sum(axis=2)[present], 1.0, atol=1e-4, rtol=0)

    def _with_probability_calls(self, *, count_partial: bool = False) -> SNPObject:
        """Resolve GT padding for analyses without changing stored calls or inferring phase."""
        if self.calldata_gp is None:
            return self
        if self.genotypes is None:
            dosage, ploidy, _ = self._bgen_alt_dosage(with_ploidy=True)
        else:
            calls = self._masked_hard_calls()
            gt = _numeric_genotypes(calls)
            _validate_probability_shape(self.calldata_gp, gt)
            if not gt.shape[0]:
                return self
            # Use GP only for absent calls. An explicit mask is an exclusion,
            # and an observed hard call takes precedence over imputed dosage.
            absent = (gt < 0) | np.isnan(gt)
            if gt.ndim == 3:
                absent = absent.all(axis=2)
            excluded = _genotype_exclusions(calls, self.calldata_ploidy)
            if excluded is not None:
                absent &= ~excluded
            if absent.any():
                first = self.calldata_gp[..., 0]
                if first.dtype.kind in "SUO":
                    first = first.astype(np.float32)
                absent &= np.ma.filled(np.isfinite(first), False)
            if not absent.any():
                if calls is self.genotypes and calls.dtype.kind in "biuf":
                    return self
                view = copy.copy(self)
                view.genotypes = calls if calls.dtype.kind in "biuf" else gt
                view.calldata_gp = None
                return view
            dosage, ploidy = self._hardcall_dosage_and_ploidy(calls=gt)
            probabilities = copy.copy(self)
            probabilities.genotypes = None
            probabilities.calldata_ploidy = None
            gp_dosage, gp_ploidy, _ = probabilities._bgen_alt_dosage(with_ploidy=True)
            np.copyto(dosage, gp_dosage, where=absent)
            if ploidy is not None or gp_ploidy is not None:
                ploidy = np.where(absent, 2 if gp_ploidy is None else gp_ploidy,
                                  2 if ploidy is None else ploidy)

            # Frequency estimates count each observed allele, even when its
            # partner is missing. Call rates still require complete genotypes.
            if count_partial and gt.ndim == 3:
                observed = np.isfinite(gt) & (gt >= 0)
                partial = observed[..., 0] ^ observed[..., 1]
                if partial.any():
                    dosage[partial] = gt[observed & partial[..., None]]
                    ploidy = np.where(partial, 1, 2 if ploidy is None else ploidy)

        view = copy.copy(self)
        view.genotypes = dosage
        view.calldata_ploidy = ploidy
        view.calldata_gp = None
        return view

    def allele_freq(
        self,
        sample_labels: Optional[Sequence[Any]] = None,
        ancestry: Optional[Union[str, int]] = None,
        laiobj: Optional["LocalAncestryObject"] = None,
        pseudohaploid: Union[bool, int] = False,
        return_counts: bool = False,
        as_dataframe: bool = False,
    ) -> Any:
        """
        Compute per-SNP alternate allele frequencies from `genotypes`.
        For unstratified and population frequencies, observed hard calls
        take precedence. Probabilities supply dosages for absent calls.
        Explicit masks exclude observations from fallback in either direction.
        Ancestry masking requires phased calls.

        Args:
            sample_labels (sequence, optional):
                Population label per sample. If None, computes cohort-level frequencies.
            ancestry (str or int, optional):
                If provided, compute ancestry-masked frequencies using SNP-level LAI.
            laiobj (LocalAncestryObject, optional):
                Optional LAI object used when `self.calldata_lai` is not set.
            pseudohaploid (bool or int, default=False):
                If True, detects pseudo-haploid samples (samples with no heterozygotes in the first 1000 SNPs)
                and treats them as haploid. If an integer `n` is provided, checks the first `n` SNPs.
                If False, treats all samples as diploid.
            return_counts (bool, default=False):
                If True, also return called-allele counts with the same shape as frequencies.
            as_dataframe (bool, default=False):
                If True, return pandas DataFrame output.

        Returns:
            Frequencies as a NumPy array (or DataFrame if `as_dataframe=True`).
            If `return_counts=True`, returns `(freq, counts)`.
        """
        source = self if ancestry is not None else self._with_probability_calls(count_partial=True)
        if source.genotypes is None:
            raise ValueError("Genotype data `genotypes` is None.")

        gt = np.asanyarray(source._masked_hard_calls() if ancestry is not None else source.genotypes)
        if gt.ndim not in (2, 3):
            raise ValueError("'genotypes' must be 2D or 3D array")

        n_samples = gt.shape[1]

        grouped_output = sample_labels is not None
        if sample_labels is None:
            labels = np.repeat("__all__", n_samples)
        else:
            labels = np.asarray(sample_labels)
            if labels.ndim != 1:
                labels = labels.ravel()
            if labels.shape[0] != n_samples:
                raise ValueError(
                    "'sample_labels' must have length equal to the number of samples in `genotypes`."
                )

        calldata_lai = None
        if ancestry is not None:
            if laiobj is not None:
                converted_lai = laiobj.convert_to_snp_level(
                    snpobject=self, lai_format="3D", inplace=False
                )
                calldata_lai = converted_lai.calldata_lai
            elif self.calldata_lai is not None:
                calldata_lai = self.calldata_lai

            if calldata_lai is None:
                raise ValueError(
                    "Ancestry-specific masking requires SNP-level LAI "
                    "(provide a LocalAncestryObject via 'laiobj' or ensure 'self.calldata_lai' is set)."
                )

        afs, counts, pops = aggregate_pop_allele_freq(
            genotypes=gt,
            sample_labels=labels,
            calldata_ploidy=source.calldata_ploidy,
            alternate_alleles=self.variants_alt,
            ancestry=ancestry,
            calldata_lai=calldata_lai,
            pseudohaploid=pseudohaploid,
        )

        if grouped_output:
            freq_out = afs
            count_out = counts
            if as_dataframe:
                import pandas as pd

                freq_out = pd.DataFrame(afs, columns=pops)
                count_out = pd.DataFrame(counts, columns=pops)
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

    @staticmethod
    def _format_allele_stat_output(
        values: np.ndarray,
        sample_labels: Optional[Sequence[Any]],
        cohort_column: str,
        as_dataframe: bool,
    ) -> Any:
        if not as_dataframe:
            return values

        import pandas as pd

        if sample_labels is None:
            return pd.DataFrame({cohort_column: np.asarray(values).ravel()})

        labels = np.asarray(sample_labels)
        if labels.ndim != 1:
            labels = labels.ravel()
        pops = np.unique(labels)
        return pd.DataFrame(values, columns=pops)

    def _called_genotype_mask(self, gt: Optional[np.ndarray] = None) -> np.ndarray:
        if gt is None:
            source = self._with_probability_calls()
            if source is not self:
                return source._called_genotype_mask()
            if self.genotypes is None:
                raise ValueError("Genotype data `genotypes` is None.")
            gt = _genotypes_with_missing(self.genotypes)
        if gt.ndim not in (2, 3):
            raise ValueError("'genotypes' must be a 2D or 3D array.")

        try:
            called_entries = gt >= 0 if gt.dtype.kind in "biu" else np.isfinite(gt) & (gt >= 0)
        except TypeError as exc:
            raise ValueError("'genotypes' must contain numeric values.") from exc

        if gt.ndim == 3:
            if gt.shape[2] == 2:
                if self.calldata_ploidy is not None:
                    haploid = self.calldata_ploidy == 1
                    diploid = self.calldata_ploidy == 2
                    return (diploid & called_entries[..., 0] & called_entries[..., 1]) | (
                        haploid & called_entries[..., 0] & ~called_entries[..., 1]
                    )
                return called_entries[..., 0] & called_entries[..., 1]
            return np.all(called_entries, axis=2)
        if self.calldata_ploidy is not None:
            return called_entries & (self.calldata_ploidy > 0)
        return called_entries

    def _sample_subset_indices(
        self,
        samples: Optional[Union[str, Sequence[str], np.ndarray]],
    ) -> np.ndarray:
        n_samples = self.n_samples
        if samples is None:
            return np.arange(n_samples, dtype=int)

        selector = np.atleast_1d(np.asarray(samples)).ravel()
        if selector.size == 0:
            return np.array([], dtype=int)

        if np.issubdtype(selector.dtype, np.bool_):
            if selector.shape[0] != n_samples:
                raise ValueError(
                    f"Boolean 'samples' mask must have length equal to the number of samples ({n_samples}); "
                    f"got {selector.shape[0]}."
                )
            return np.flatnonzero(selector)

        if np.issubdtype(selector.dtype, np.integer):
            out_of_bounds = selector[(selector < -n_samples) | (selector >= n_samples)]
            if out_of_bounds.size > 0:
                raise ValueError("One or more sample indexes are out of bounds.")
            indexes = np.mod(selector, n_samples).astype(int, copy=False)
            return np.array(list(dict.fromkeys(indexes.tolist())), dtype=int)

        if self.samples is None:
            raise ValueError("Sample names are required when 'samples' is not an index or boolean mask.")

        sample_names = np.asarray(self.samples)
        name_to_idx = {name: idx for idx, name in enumerate(sample_names)}
        missing = [sample for sample in selector if sample not in name_to_idx]
        if missing:
            raise ValueError(f"The following specified samples were not found: {missing}")
        indexes = [name_to_idx[sample] for sample in selector]
        return np.array(list(dict.fromkeys(indexes)), dtype=int)

    @staticmethod
    def _validate_probability_threshold(name: str, value: float) -> float:
        try:
            threshold = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'{name}' must be a numeric value between 0 and 1.") from exc
        if not 0 <= threshold <= 1:
            raise ValueError(f"'{name}' must be between 0 and 1.")
        return threshold

    @staticmethod
    def _validate_call_rate_threshold(min_call_rate: float) -> float:
        return SNPObject._validate_probability_threshold("min_call_rate", min_call_rate)

    @staticmethod
    def _validate_differential_missingness_test(test: str) -> str:
        test = str(test).lower().replace("-", "_")
        aliases = {
            "auto": "auto",
            "chi2": "chi2",
            "chi_square": "chi2",
            "chisq": "chi2",
            "fisher": "fisher",
            "fisher_exact": "fisher",
        }
        if test not in aliases:
            raise ValueError("'test' must be one of 'auto', 'chi2', or 'fisher'.")
        return aliases[test]

    @staticmethod
    def _validate_integer_parameter(name: str, value: int, min_value: int) -> int:
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'{name}' must be an integer greater than or equal to {min_value}.") from exc
        if not parsed.is_integer():
            raise ValueError(f"'{name}' must be an integer greater than or equal to {min_value}.")
        parsed_int = int(parsed)
        if parsed_int < min_value:
            raise ValueError(f"'{name}' must be greater than or equal to {min_value}.")
        return parsed_int

    @staticmethod
    def _validate_nonnegative_parameter(name: str, value: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'{name}' must be a non-negative numeric value.") from exc
        if not np.isfinite(parsed) or parsed < 0:
            raise ValueError(f"'{name}' must be non-negative.")
        return parsed

    @staticmethod
    def _format_call_rate_output(
        values: np.ndarray,
        column: str,
        as_dataframe: bool,
    ) -> Any:
        if not as_dataframe:
            return values

        import pandas as pd

        return pd.DataFrame({column: np.asarray(values, dtype=float).ravel()})

    def _format_sample_stat_output(
        self,
        values: np.ndarray,
        sample_indexes: np.ndarray,
        column: str,
        as_dataframe: bool,
    ) -> Any:
        if not as_dataframe:
            return values

        import pandas as pd

        data = {"sample_index": np.asarray(sample_indexes, dtype=int)}
        if self.samples is not None:
            data["sample"] = np.asarray(self.samples)[sample_indexes]
        data[column] = np.asarray(values, dtype=float).ravel()
        return pd.DataFrame(data)

    @staticmethod
    def _validate_duplicate_keep(keep: Union[str, bool]) -> Union[str, bool]:
        if keep is False:
            return False
        if isinstance(keep, str):
            normalized = keep.lower().replace("-", "_")
            aliases: Dict[str, Union[str, bool]] = {
                "first": "first",
                "last": "last",
                "false": False,
                "all": False,
                "none": False,
            }
            if normalized in aliases:
                return aliases[normalized]
        raise ValueError("'keep' must be 'first', 'last', or False.")

    @staticmethod
    def _duplicate_value_is_missing(value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, np.generic):
            value = value.item()
        try:
            if isinstance(value, float) and np.isnan(value):
                return True
        except TypeError:
            pass
        text = str(value).strip()
        return text == "" or text == "."

    @classmethod
    def _duplicate_key(cls, value: Any) -> Any:
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and np.isnan(value):
            return ("__nan__",)
        try:
            hash(value)
            return value
        except TypeError:
            return str(value)

    @classmethod
    def _duplicate_mask_and_groups(
        cls,
        keys: Sequence[Any],
        keep: Union[str, bool],
        valid: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        keep = cls._validate_duplicate_keep(keep)
        n_values = len(keys)
        if valid is None:
            valid = np.ones(n_values, dtype=bool)
        else:
            valid = np.asarray(valid, dtype=bool).ravel()
            if valid.shape[0] != n_values:
                raise ValueError("'valid' must have the same length as duplicate keys.")

        positions_by_key: Dict[Any, List[int]] = {}
        for idx, key in enumerate(keys):
            if not valid[idx]:
                continue
            positions_by_key.setdefault(key, []).append(idx)

        duplicate_mask = np.zeros(n_values, dtype=bool)
        duplicate_group = np.full(n_values, -1, dtype=int)
        group_idx = 0
        duplicate_groups = [
            positions for positions in positions_by_key.values()
            if len(positions) > 1
        ]
        duplicate_groups.sort(key=lambda positions: positions[0])
        for positions in duplicate_groups:
            duplicate_group[positions] = group_idx
            group_idx += 1
            if keep == "first":
                marked = positions[1:]
            elif keep == "last":
                marked = positions[:-1]
            else:
                marked = positions
            duplicate_mask[marked] = True

        return duplicate_mask, duplicate_group

    @classmethod
    def _duplicate_mask_for_values(
        cls,
        values: np.ndarray,
        keep: Union[str, bool],
        ignore_missing: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        values = np.asarray(values, dtype=object).ravel()
        valid = np.ones(values.shape[0], dtype=bool)
        if ignore_missing:
            valid = np.array(
                [not cls._duplicate_value_is_missing(value) for value in values],
                dtype=bool,
            )
        keys = [cls._duplicate_key(value) for value in values]
        return cls._duplicate_mask_and_groups(keys, keep=keep, valid=valid)

    @staticmethod
    def _normalize_variant_coordinate_fields(
        fields: Union[str, Sequence[str]],
    ) -> Tuple[Tuple[str, str], ...]:
        if isinstance(fields, str):
            raw_fields = [
                field.strip()
                for field in fields.replace("+", ",").split(",")
                if field.strip()
            ]
        else:
            raw_fields = [str(field).strip() for field in fields]

        if not raw_fields:
            raise ValueError("'fields' must include at least one variant metadata field.")

        aliases = {
            "chrom": ("variants_chrom", "chrom"),
            "chromosome": ("variants_chrom", "chrom"),
            "#chrom": ("variants_chrom", "chrom"),
            "pos": ("variants_pos", "pos"),
            "position": ("variants_pos", "pos"),
            "ref": ("variants_ref", "ref"),
            "reference": ("variants_ref", "ref"),
            "alt": ("variants_alt", "alt"),
            "alternate": ("variants_alt", "alt"),
            "id": ("variants_id", "id"),
            "variant_id": ("variants_id", "id"),
        }

        normalized: List[Tuple[str, str]] = []
        seen: set[str] = set()
        for field in raw_fields:
            key = field.lower()
            if key not in aliases:
                raise ValueError(
                    "'fields' entries must be among chrom, pos, ref, alt, or id."
                )
            attr, label = aliases[key]
            if attr in seen:
                continue
            seen.add(attr)
            normalized.append((attr, label))

        return tuple(normalized)

    def _variant_coordinate_arrays(
        self,
        fields: Union[str, Sequence[str]],
    ) -> Tuple[Tuple[str, str], List[np.ndarray]]:
        normalized_fields = self._normalize_variant_coordinate_fields(fields)
        arrays: List[np.ndarray] = []
        n_snps = self.n_snps
        for attr, _ in normalized_fields:
            values = getattr(self, attr)
            if values is None:
                raise ValueError(f"'{attr}' is required for duplicate variant coordinate QC.")
            arr = np.asarray(values, dtype=object).ravel()
            if arr.shape[0] != n_snps:
                raise ValueError(
                    f"'{attr}' must have length equal to the number of SNPs ({n_snps}); "
                    f"got {arr.shape[0]}."
                )
            arrays.append(arr)
        return normalized_fields, arrays

    @classmethod
    def _duplicate_mask_for_rows(
        cls,
        arrays: Sequence[np.ndarray],
        keep: Union[str, bool],
        ignore_missing: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not arrays:
            raise ValueError("At least one array is required for duplicate row QC.")

        n_values = arrays[0].shape[0]
        valid = np.ones(n_values, dtype=bool)
        keys: List[Tuple[Any, ...]] = []
        for idx in range(n_values):
            row = tuple(array[idx] for array in arrays)
            if ignore_missing and any(cls._duplicate_value_is_missing(value) for value in row):
                valid[idx] = False
            keys.append(tuple(cls._duplicate_key(value) for value in row))

        return cls._duplicate_mask_and_groups(keys, keep=keep, valid=valid)

    @staticmethod
    def _validate_duplicate_variant_by(by: str) -> str:
        key = str(by).lower().replace("-", "_")
        aliases = {
            "id": "id",
            "ids": "id",
            "variant_id": "id",
            "variant_ids": "id",
            "coordinate": "coordinates",
            "coordinates": "coordinates",
            "coord": "coordinates",
            "coords": "coordinates",
            "position": "coordinates",
            "positions": "coordinates",
        }
        if key not in aliases:
            raise ValueError("'by' must be either 'id' or 'coordinates'.")
        return aliases[key]

    @staticmethod
    def _group_labels_missing_mask(labels: np.ndarray) -> np.ndarray:
        try:
            import pandas as pd

            missing = np.asarray(pd.isna(labels), dtype=bool)
        except Exception:
            missing = np.zeros(labels.shape, dtype=bool)
            for idx, value in enumerate(labels):
                missing[idx] = value is None or (
                    isinstance(value, float) and np.isnan(value)
                )

        string_labels = labels.astype(str)
        missing |= np.char.strip(string_labels) == ""
        return missing

    @staticmethod
    def _hashable_group_label(label: Any) -> Any:
        if isinstance(label, np.generic):
            label = label.item()
        try:
            hash(label)
            return label
        except TypeError:
            return str(label)

    @staticmethod
    def _encode_group_labels(labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        group_to_index: Dict[Any, int] = {}
        group_names: List[Any] = []
        group_ids = np.empty(labels.shape[0], dtype=int)

        for idx, label in enumerate(labels):
            key = SNPObject._hashable_group_label(label)
            if key not in group_to_index:
                group_to_index[key] = len(group_names)
                group_names.append(label)
            group_ids[idx] = group_to_index[key]

        if len(group_names) < 2:
            raise ValueError("'groups' must contain at least two non-missing groups.")

        return np.asarray(group_names, dtype=object), group_ids

    def _align_group_labels_by_sample(
        self,
        source_samples: Sequence[Any],
        values: np.ndarray,
        sample_indexes: np.ndarray,
        *,
        source_name: str,
    ) -> np.ndarray:
        if self.samples is None:
            raise ValueError(
                f"Sample names are required to align group labels from {source_name}."
            )

        values = np.asarray(values, dtype=object)
        if values.ndim != 1:
            values = values.ravel()

        source_samples = np.asarray(source_samples, dtype=object).ravel()
        if source_samples.shape[0] != values.shape[0]:
            raise ValueError(
                f"{source_name} sample/value length mismatch: "
                f"{source_samples.shape[0]} samples but {values.shape[0]} values."
            )

        source_names = [str(sample) for sample in source_samples.tolist()]
        if len(set(source_names)) != len(source_names):
            raise ValueError(f"{source_name} sample IDs must be unique.")

        value_by_sample = {
            sample_name: values[idx] for idx, sample_name in enumerate(source_names)
        }
        selected_samples = np.asarray(self.samples, dtype=object)[sample_indexes]
        missing = [
            str(sample) for sample in selected_samples
            if str(sample) not in value_by_sample
        ]
        if missing:
            raise ValueError(
                f"{source_name} is missing group labels for samples: {missing}"
            )

        return np.asarray(
            [value_by_sample[str(sample)] for sample in selected_samples],
            dtype=object,
        )

    def _extract_group_column_values(
        self,
        values: np.ndarray,
        *,
        group_column: Optional[str],
        names: Optional[Sequence[str]],
        source_name: str,
    ) -> np.ndarray:
        values = np.asarray(values, dtype=object)
        if values.ndim == 1:
            if group_column is not None and names is not None and group_column not in names:
                raise ValueError(f"Group column '{group_column}' was not found in {source_name}.")
            return values

        if values.ndim != 2:
            raise ValueError(f"{source_name} group values must be one- or two-dimensional.")

        if group_column is None:
            if values.shape[1] == 1:
                return values[:, 0]
            raise ValueError(
                f"`group_column` is required when {source_name} contains multiple columns."
            )

        if names is None:
            raise ValueError(f"{source_name} does not expose column names for `group_column`.")

        names = [str(name) for name in names]
        if str(group_column) not in names:
            raise ValueError(f"Group column '{group_column}' was not found in {source_name}.")
        return values[:, names.index(str(group_column))]

    def _group_labels_for_samples(
        self,
        groups: Any,
        sample_indexes: np.ndarray,
        *,
        group_column: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sample_indexes = np.asarray(sample_indexes, dtype=int)
        n_selected = sample_indexes.shape[0]
        if n_selected == 0:
            raise ValueError("At least one sample is required for differential missingness.")

        labels: np.ndarray

        if isinstance(groups, Mapping):
            if self.samples is None:
                raise ValueError("Sample names are required when 'groups' is a mapping.")
            selected_samples = np.asarray(self.samples, dtype=object)[sample_indexes]
            string_mapping = {str(key): value for key, value in groups.items()}
            missing = [
                str(sample) for sample in selected_samples
                if str(sample) not in string_mapping
            ]
            if missing:
                raise ValueError(f"'groups' is missing labels for samples: {missing}")
            labels = np.asarray(
                [string_mapping[str(sample)] for sample in selected_samples],
                dtype=object,
            )
        elif hasattr(groups, "phen_df"):
            frame = groups.phen_df
            names = [str(name) for name in getattr(groups, "phenotype_names", [])]
            if group_column is None:
                if len(names) != 1:
                    raise ValueError(
                        "`group_column` is required when a MultiPhenotypeObject "
                        "contains multiple phenotype columns."
                    )
                group_column = names[0]
            columns_by_name = {str(col): col for col in frame.columns}
            if str(group_column) not in columns_by_name:
                raise ValueError(f"Group column '{group_column}' was not found in 'groups'.")
            resolved_group_column = columns_by_name[str(group_column)]
            labels = self._align_group_labels_by_sample(
                getattr(groups, "samples"),
                np.asarray(frame.loc[:, resolved_group_column], dtype=object),
                sample_indexes,
                source_name="groups",
            )
        elif hasattr(groups, "columns") and hasattr(groups, "loc"):
            if group_column is None:
                raise ValueError("`group_column` is required when 'groups' is a DataFrame.")
            columns_by_name = {str(col): col for col in groups.columns}
            if str(group_column) not in columns_by_name:
                raise ValueError(f"Group column '{group_column}' was not found in 'groups'.")
            resolved_group_column = columns_by_name[str(group_column)]
            values = np.asarray(groups.loc[:, resolved_group_column], dtype=object)
            index_values = np.asarray(groups.index, dtype=object)
            if self.samples is not None:
                selected_samples = np.asarray(self.samples, dtype=object)[sample_indexes]
                index_strings = {str(sample) for sample in index_values.tolist()}
                if all(str(sample) in index_strings for sample in selected_samples):
                    labels = self._align_group_labels_by_sample(
                        index_values,
                        values,
                        sample_indexes,
                        source_name="groups",
                    )
                elif values.shape[0] == self.n_samples:
                    labels = values[sample_indexes]
                else:
                    raise ValueError(
                        "'groups' DataFrame must be indexed by sample ID or have "
                        "one row per SNPObject sample."
                    )
            elif values.shape[0] == self.n_samples:
                labels = values[sample_indexes]
            else:
                raise ValueError(
                    "'groups' DataFrame must have one row per SNPObject sample when "
                    "SNPObject.samples is None."
                )
        elif hasattr(groups, "index") and hasattr(groups, "to_numpy"):
            values = np.asarray(groups.to_numpy(), dtype=object).ravel()
            index_values = np.asarray(groups.index, dtype=object)
            if self.samples is not None:
                selected_samples = np.asarray(self.samples, dtype=object)[sample_indexes]
                index_strings = {str(sample) for sample in index_values.tolist()}
                if all(str(sample) in index_strings for sample in selected_samples):
                    labels = self._align_group_labels_by_sample(
                        index_values,
                        values,
                        sample_indexes,
                        source_name="groups",
                    )
                elif values.shape[0] == self.n_samples:
                    labels = values[sample_indexes]
                elif values.shape[0] == n_selected:
                    labels = values
                else:
                    raise ValueError(
                        "'groups' Series must be indexed by sample ID, have one "
                        "entry per SNPObject sample, or have one entry per selected sample."
                    )
            elif values.shape[0] == self.n_samples:
                labels = values[sample_indexes]
            elif values.shape[0] == n_selected:
                labels = values
            else:
                raise ValueError(
                    "'groups' Series must have one entry per SNPObject sample or "
                    "one entry per selected sample when SNPObject.samples is None."
                )
        elif hasattr(groups, "samples") and hasattr(groups, "values"):
            names = (
                getattr(groups, "phenotype_names", None)
                or getattr(groups, "covariate_names", None)
                or getattr(groups, "names", None)
            )
            values = self._extract_group_column_values(
                np.asarray(getattr(groups, "values"), dtype=object),
                group_column=group_column,
                names=names,
                source_name=type(groups).__name__,
            )
            labels = self._align_group_labels_by_sample(
                getattr(groups, "samples"),
                values,
                sample_indexes,
                source_name=type(groups).__name__,
            )
        else:
            values = np.asarray(groups, dtype=object)
            if values.ndim == 0:
                raise ValueError("'groups' must contain one label per sample.")
            if values.ndim != 1:
                values = values.ravel()
            if values.shape[0] == self.n_samples:
                labels = values[sample_indexes]
            elif values.shape[0] == n_selected:
                labels = values
            else:
                raise ValueError(
                    "'groups' must have length equal to the number of SNPObject "
                    "samples or the number of selected samples."
                )

        missing = self._group_labels_missing_mask(labels)
        if np.any(missing):
            raise ValueError("'groups' contains missing labels for selected samples.")

        group_names, group_ids = self._encode_group_labels(labels)
        return labels, group_names, group_ids

    @staticmethod
    def _chi2_missingness_stats(
        missing_counts: np.ndarray,
        called_counts: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        missing_counts = np.asarray(missing_counts, dtype=float)
        called_counts = np.asarray(called_counts, dtype=float)
        n_variants, n_groups = missing_counts.shape

        p_values = np.full(n_variants, np.nan, dtype=float)
        statistics = np.full(n_variants, np.nan, dtype=float)
        min_expected = np.full(n_variants, np.nan, dtype=float)

        group_totals = missing_counts + called_counts
        row_missing = missing_counts.sum(axis=1)
        row_called = called_counts.sum(axis=1)
        grand_total = row_missing + row_called

        degenerate = (grand_total > 0) & ((row_missing == 0) | (row_called == 0))
        p_values[degenerate] = 1.0
        statistics[degenerate] = 0.0
        min_expected[degenerate] = 0.0

        valid = (
            (grand_total > 0)
            & (row_missing > 0)
            & (row_called > 0)
            & np.all(group_totals > 0, axis=1)
        )
        if not np.any(valid):
            return p_values, statistics, min_expected

        expected_missing = (
            row_missing[valid, None] * group_totals[valid] / grand_total[valid, None]
        )
        expected_called = (
            row_called[valid, None] * group_totals[valid] / grand_total[valid, None]
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            stat = (
                ((missing_counts[valid] - expected_missing) ** 2 / expected_missing).sum(axis=1)
                + ((called_counts[valid] - expected_called) ** 2 / expected_called).sum(axis=1)
            )
        statistics[valid] = stat
        p_values[valid] = chi2.sf(stat, df=n_groups - 1)
        min_expected[valid] = np.minimum(
            expected_missing.min(axis=1),
            expected_called.min(axis=1),
        )
        return p_values, statistics, min_expected

    @staticmethod
    def _fisher_missingness_stats(
        missing_counts: np.ndarray,
        called_counts: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if missing_counts.shape[1] != 2:
            raise ValueError("Fisher exact differential missingness requires exactly two groups.")

        n_variants = missing_counts.shape[0]
        p_values = np.full(n_variants, np.nan, dtype=float)
        statistics = np.full(n_variants, np.nan, dtype=float)

        row_missing = missing_counts.sum(axis=1)
        row_called = called_counts.sum(axis=1)
        degenerate = (row_missing == 0) | (row_called == 0)
        p_values[degenerate] = 1.0

        # Variants with identical contingency tables share the same exact test.
        valid = ~degenerate
        tables, inverse = np.unique(
            np.column_stack([missing_counts[valid], called_counts[valid]]),
            axis=0,
            return_inverse=True,
        )
        inverse = inverse.reshape(-1)
        fisher_p = np.empty(len(tables), dtype=float)
        fisher_stat = np.empty(len(tables), dtype=float)
        for index, table in enumerate(tables):
            fisher_stat[index], fisher_p[index] = fisher_exact(table.reshape(2, 2))
        p_values[valid] = fisher_p[inverse]
        statistics[valid] = fisher_stat[inverse]

        return p_values, statistics

    @staticmethod
    def _differential_missingness_column_name(
        prefix: str,
        group_name: Any,
        used: Dict[str, int],
    ) -> str:
        label = str(group_name).strip() or "group"
        column = f"{prefix}_{label}"
        seen = used.get(column, 0)
        used[column] = seen + 1
        if seen:
            return f"{column}_{seen + 1}"
        return column

    def _format_differential_missingness_output(
        self,
        p_values: np.ndarray,
        statistics: np.ndarray,
        method_names: np.ndarray,
        missing_counts: np.ndarray,
        called_counts: np.ndarray,
        group_names: np.ndarray,
        as_dataframe: bool,
    ) -> Any:
        if not as_dataframe:
            return p_values

        import pandas as pd

        total_missing = missing_counts.sum(axis=1)
        total_called = called_counts.sum(axis=1)
        total = total_missing + total_called
        data: Dict[str, Any] = {
            "differential_missingness_pvalue": np.asarray(p_values, dtype=float),
            "statistic": np.asarray(statistics, dtype=float),
            "test": np.asarray(method_names, dtype=object),
            "missing_count": total_missing.astype(int),
            "called_count": total_called.astype(int),
            "n_samples": total.astype(int),
        }

        column_counts = {column: 1 for column in data}
        for group_idx, group_name in enumerate(group_names):
            for prefix, values in (
                ("missing_count", missing_counts[:, group_idx].astype(int)),
                ("called_count", called_counts[:, group_idx].astype(int)),
            ):
                column = self._differential_missingness_column_name(
                    prefix,
                    group_name,
                    column_counts,
                )
                data[column] = values

            group_total = missing_counts[:, group_idx] + called_counts[:, group_idx]
            rate = np.full(group_total.shape, np.nan, dtype=float)
            nonzero = group_total > 0
            rate[nonzero] = missing_counts[nonzero, group_idx] / group_total[nonzero]
            column = self._differential_missingness_column_name(
                "missing_rate",
                group_name,
                column_counts,
            )
            data[column] = rate

        return pd.DataFrame(data)

    @staticmethod
    def _integer_diploid_dosages(
        gt: np.ndarray,
        sample_indexes: np.ndarray,
        error_message: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert paired integer alleles to dosages with NaN for missing calls."""
        if (
            sample_indexes.size == gt.shape[1]
            and np.array_equal(sample_indexes, np.arange(gt.shape[1]))
        ):
            subset = gt
        else:
            subset = gt[:, sample_indexes, :]
        left, right = subset[:, :, 0], subset[:, :, 1]
        called = (left >= 0) & (right >= 0)
        # Validate only complete genotypes, as in the general dosage path.
        if subset.max(initial=0) > 1 and np.any(called & ((left > 1) | (right > 1))):
            raise ValueError(error_message)
        dosage = np.full(called.shape, np.nan, dtype=float)
        np.add(left, right, out=dosage, dtype=float, where=called)
        return dosage, called

    def _hard_call_dosages(
        self,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        *,
        context: str = "HWE exact test",
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.genotypes is None:
            raise ValueError("Genotype data `genotypes` is None.")

        sample_indexes = self._sample_subset_indices(samples)
        gt = _genotypes_with_missing(self._masked_hard_calls())
        if gt.ndim not in (2, 3):
            raise ValueError("'genotypes' must be a 2D or 3D array.")
        ploidy_sub = None if self.calldata_ploidy is None else self.calldata_ploidy[:, sample_indexes]

        if gt.ndim == 3 and gt.shape[2] == 2 and gt.dtype.kind in "biu":
            dosages, called = self._integer_diploid_dosages(
                gt, sample_indexes, f"{context} requires biallelic hard calls encoded as 0/1 alleles."
            )
            if ploidy_sub is not None and np.any(ploidy_sub != 2):
                subset = gt if (sample_indexes.size == gt.shape[1] and np.array_equal(sample_indexes, np.arange(gt.shape[1]))) else gt[:, sample_indexes, :]
                if np.any((ploidy_sub == 1) & (subset[:, :, 1] >= 0)):
                    raise ValueError("A called genotype is incompatible with its recorded ploidy.")
                non_diploid = ploidy_sub != 2
                called = called & ~non_diploid
                dosages[non_diploid] = np.nan
            return dosages, called

        try:
            gt = gt.astype(float, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("'genotypes' must contain numeric hard calls.") from exc

        if gt.ndim == 3:
            subset = gt[:, sample_indexes, :]
            called_entries = np.isfinite(subset) & (subset >= 0)
            if ploidy_sub is not None and gt.shape[2] == 2 and np.any((ploidy_sub == 1) & called_entries[:, :, 1]):
                raise ValueError("A called genotype is incompatible with its recorded ploidy.")
            called = np.all(called_entries, axis=2)
            if ploidy_sub is not None:
                called = called & (ploidy_sub == 2)
            called_alleles = subset[called]
            if called_alleles.size and not np.all(np.isclose(called_alleles, 0) | np.isclose(called_alleles, 1)):
                raise ValueError(f"{context} requires biallelic hard calls encoded as 0/1 alleles.")
            dosages = np.full(called.shape, np.nan, dtype=float)
            if called_alleles.size:
                dosages[called] = called_alleles.sum(axis=1)
            return dosages, called

        subset = gt[:, sample_indexes]
        called = np.isfinite(subset) & (subset >= 0)
        called_dosages = subset[called]
        valid_dosages = (
            np.isclose(called_dosages, 0)
            | np.isclose(called_dosages, 1)
            | np.isclose(called_dosages, 2)
        )
        if called_dosages.size and not np.all(valid_dosages):
            raise ValueError(f"{context} requires hard-call dosages encoded as 0, 1, or 2.")
        rounded = np.rint(subset)
        if ploidy_sub is not None:
            if np.any(called & ((ploidy_sub == 0) | (rounded > ploidy_sub))):
                raise ValueError("A called genotype is incompatible with its recorded ploidy.")
            called = called & (ploidy_sub == 2)
        dosages = np.where(called, rounded, np.nan)
        return dosages, called

    def _diploid_dosages(
        self,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        *,
        context: str = "Diploid dosage calculation",
    ) -> np.ndarray:
        sample_indexes = self._sample_subset_indices(samples)
        if self.calldata_gp is not None:
            dosage, ploidy, _ = self._bgen_alt_dosage(with_ploidy=True)
            ploidy_sub = None if ploidy is None else ploidy[:, sample_indexes]
            subset = dosage[:, sample_indexes].astype(float, copy=False)
            called = np.isfinite(subset) & (subset >= 0)
            if ploidy_sub is not None and np.any(ploidy_sub != 2):
                if np.any(called & ((ploidy_sub < 1) | (ploidy_sub > 2) | (subset > ploidy_sub + 1e-6))):
                    raise ValueError(f"{context} requires valid haploid or diploid dosages.")
                scaled = np.where(called, subset * (2.0 / np.maximum(ploidy_sub, 1)), np.nan)
                return scaled
            called_dosages = subset[called]
            if called_dosages.size and np.any((called_dosages < 0) | (called_dosages > 2)):
                raise ValueError(f"{context} requires dosages between 0 and 2.")
            return np.where(called, subset, np.nan)

        if self.genotypes is None:
            raise ValueError("SNPObject requires either `genotypes` or `calldata_gp` for dosage-based QC.")

        ploidy_sub = None if self.calldata_ploidy is None else self.calldata_ploidy[:, sample_indexes]
        gt = _genotypes_with_missing(self.genotypes)
        if gt.ndim not in (2, 3):
            raise ValueError("'genotypes' must be a 2D or 3D array.")

        if gt.ndim == 3 and gt.shape[2] == 2 and gt.dtype.kind in "biu" and (ploidy_sub is None or not np.any(ploidy_sub != 2)):
            dosage, _ = self._integer_diploid_dosages(
                gt, sample_indexes, f"{context} requires biallelic allele calls encoded as 0/1."
            )
            return dosage

        try:
            gt = gt.astype(float, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("'genotypes' must contain numeric values.") from exc

        if gt.ndim == 3:
            subset = gt[:, sample_indexes, :]
            called_entries = np.isfinite(subset) & (subset >= 0)
            if ploidy_sub is not None and gt.shape[2] == 2 and np.any(ploidy_sub != 2):
                if np.any((ploidy_sub == 1) & called_entries[:, :, 1]):
                    raise ValueError("A called genotype is incompatible with its recorded ploidy.")
                dip_called = (ploidy_sub == 2) & called_entries[:, :, 0] & called_entries[:, :, 1]
                hap_called = (ploidy_sub == 1) & called_entries[:, :, 0] & ~called_entries[:, :, 1]
                if np.any(((ploidy_sub < 1) | (ploidy_sub > 2)) & np.any(called_entries, axis=2)):
                    raise ValueError(f"{context} requires valid haploid or diploid dosages.")
                dip_alleles = subset[dip_called]
                hap_alleles = subset[:, :, 0][hap_called]
                if (
                    (dip_alleles.size and not np.all(np.isclose(dip_alleles, 0) | np.isclose(dip_alleles, 1)))
                    or (hap_alleles.size and not np.all(np.isclose(hap_alleles, 0) | np.isclose(hap_alleles, 1)))
                ):
                    raise ValueError(f"{context} requires biallelic allele calls encoded as 0/1.")
                dosages = np.full(ploidy_sub.shape, np.nan, dtype=float)
                if dip_alleles.size:
                    dosages[dip_called] = dip_alleles.sum(axis=1)
                if hap_alleles.size:
                    dosages[hap_called] = 2.0 * hap_alleles
                return dosages
            called = np.all(called_entries, axis=2)
            called_alleles = subset[called]
            if called_alleles.size and not np.all(np.isclose(called_alleles, 0) | np.isclose(called_alleles, 1)):
                raise ValueError(f"{context} requires biallelic allele calls encoded as 0/1.")
            dosages = np.full(called.shape, np.nan, dtype=float)
            if called_alleles.size:
                dosages[called] = called_alleles.sum(axis=1)
            return dosages

        subset = gt[:, sample_indexes]
        called = np.isfinite(subset) & (subset >= 0)
        if ploidy_sub is not None and np.any(ploidy_sub != 2):
            if np.any(called & ((ploidy_sub < 1) | (ploidy_sub > 2) | (subset > ploidy_sub))):
                raise ValueError(f"{context} requires valid haploid or diploid dosages.")
            return np.where(called, subset * (2.0 / np.maximum(ploidy_sub, 1)), np.nan)
        called_dosages = subset[called]
        if called_dosages.size and np.any((called_dosages < 0) | (called_dosages > 2)):
            raise ValueError(f"{context} requires dosages between 0 and 2.")
        return np.where(called, subset, np.nan)

    def _sample_heterozygosity_components(
        self,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sample_indexes = self._sample_subset_indices(samples)
        dosages, called = self._hard_call_dosages(
            samples=sample_indexes,
            context="Sample heterozygosity",
        )
        heterozygous = called & (dosages == 1)
        called_counts = called.sum(axis=0).astype(float)
        observed_hets = heterozygous.sum(axis=0).astype(float)
        heterozygosity = np.full(called_counts.shape, np.nan, dtype=float)
        nonzero = called_counts > 0
        heterozygosity[nonzero] = observed_hets[nonzero] / called_counts[nonzero]
        return sample_indexes, dosages, called, observed_hets, called_counts, heterozygosity

    def _sample_inbreeding_components(
        self,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sample_indexes, dosages, called, observed_hets, called_counts, _ = (
            self._sample_heterozygosity_components(samples=samples)
        )
        called_alleles = called.sum(axis=1).astype(float) * 2.0
        alt_counts = np.where(called, dosages, 0.0).sum(axis=1)
        allele_freq = np.full(called_alleles.shape, np.nan, dtype=float)
        variant_called = called_alleles > 0
        allele_freq[variant_called] = alt_counts[variant_called] / called_alleles[variant_called]
        expected_per_variant = 2.0 * allele_freq * (1.0 - allele_freq)
        expected_hets = np.where(
            called,
            np.nan_to_num(expected_per_variant, nan=0.0)[:, None],
            0.0,
        ).sum(axis=0)

        inbreeding = np.full(observed_hets.shape, np.nan, dtype=float)
        informative = expected_hets > 0
        inbreeding[informative] = 1.0 - (observed_hets[informative] / expected_hets[informative])
        return sample_indexes, inbreeding, expected_hets, observed_hets, called_counts

    @staticmethod
    def _hwe_exact_pvalue(obs_hets: int, obs_hom_ref: int, obs_hom_alt: int) -> float:
        genotypes = obs_hets + obs_hom_ref + obs_hom_alt
        if genotypes == 0:
            return np.nan

        obs_hom_rare = min(obs_hom_ref, obs_hom_alt)
        rare_copies = 2 * obs_hom_rare + obs_hets
        probs = np.zeros(rare_copies + 1, dtype=float)

        mid = int(rare_copies * (2 * genotypes - rare_copies) / (2 * genotypes))
        if (rare_copies & 1) != (mid & 1):
            mid += 1

        probs[mid] = 1.0
        total = probs[mid]

        curr_hets = mid
        curr_hom_rare = (rare_copies - curr_hets) // 2
        curr_hom_common = genotypes - curr_hets - curr_hom_rare
        while curr_hets > 1:
            prob = (
                probs[curr_hets]
                * curr_hets
                * (curr_hets - 1)
                / (4.0 * (curr_hom_rare + 1) * (curr_hom_common + 1))
            )
            curr_hets -= 2
            curr_hom_rare += 1
            curr_hom_common += 1
            probs[curr_hets] = prob
            total += prob

        curr_hets = mid
        curr_hom_rare = (rare_copies - curr_hets) // 2
        curr_hom_common = genotypes - curr_hets - curr_hom_rare
        while curr_hets <= rare_copies - 2:
            prob = (
                probs[curr_hets]
                * 4.0
                * curr_hom_rare
                * curr_hom_common
                / ((curr_hets + 2) * (curr_hets + 1))
            )
            curr_hets += 2
            curr_hom_rare -= 1
            curr_hom_common -= 1
            probs[curr_hets] = prob
            total += prob

        probs /= total
        p_value = probs[probs <= probs[obs_hets] * (1.0 + 1e-12)].sum()
        return min(1.0, float(p_value))

    def _ld_dosages(
        self,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
    ) -> np.ndarray:
        return self._diploid_dosages(samples=samples, context="LD pruning")

    @staticmethod
    def _pairwise_r2_ignore_missing(
        first: np.ndarray,
        second: np.ndarray,
        min_samples: int,
    ) -> float:
        valid = np.isfinite(first) & np.isfinite(second)
        if np.count_nonzero(valid) < min_samples:
            return np.nan

        x = first[valid]
        y = second[valid]
        x_centered = x - x.mean()
        y_centered = y - y.mean()
        ssx = np.dot(x_centered, x_centered)
        ssy = np.dot(y_centered, y_centered)
        if ssx <= 0 or ssy <= 0:
            return np.nan

        r = np.dot(x_centered, y_centered) / np.sqrt(ssx * ssy)
        return min(1.0, float(r * r))

    @staticmethod
    def _validate_relatedness_method(method: str) -> str:
        method = str(method).lower().replace("-", "_")
        if method not in {"grm", "ibd"}:
            raise ValueError("'method' must be either 'grm' or 'ibd'.")
        return method

    @staticmethod
    def _validate_relatedness_scale(scale: str) -> str:
        aliases = {
            "relationship": "relationship",
            "grm": "relationship",
            "kinship": "kinship",
        }
        key = str(scale).lower().replace("-", "_")
        if key not in aliases:
            raise ValueError("'scale' must be either 'relationship' or 'kinship'.")
        return aliases[key]

    @staticmethod
    def _validate_positive_parameter(name: str, value: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'{name}' must be a positive numeric value.") from exc
        if not np.isfinite(parsed) or parsed <= 0:
            raise ValueError(f"'{name}' must be positive.")
        return parsed

    @staticmethod
    def _validate_optional_nonnegative_parameter(name: str, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        return SNPObject._validate_nonnegative_parameter(name, value)

    def _format_relatedness_output(
        self,
        values: np.ndarray,
        sample_indexes: np.ndarray,
        as_dataframe: bool,
    ) -> Any:
        if not as_dataframe:
            return values

        import pandas as pd

        if self.samples is not None:
            labels = np.asarray(self.samples)[sample_indexes]
        else:
            labels = sample_indexes
        return pd.DataFrame(values, index=labels, columns=labels)

    def _grm_relatedness_components(
        self,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        *,
        min_variants: int = 1,
        block_size: int = 10000,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        min_variants = self._validate_integer_parameter("min_variants", min_variants, 1)
        block_size = self._validate_integer_parameter("block_size", block_size, 1)
        sample_indexes = self._sample_subset_indices(samples)
        dosages = self._diploid_dosages(samples=sample_indexes, context="GRM relatedness")
        n_samples = dosages.shape[1]

        numerator = np.zeros((n_samples, n_samples), dtype=float)
        counts = np.zeros((n_samples, n_samples), dtype=np.int64)

        for start in range(0, dosages.shape[0], block_size):
            stop = min(start + block_size, dosages.shape[0])
            block = dosages[start:stop]
            called = np.isfinite(block)
            called_per_variant = called.sum(axis=1)
            informative_input = called_per_variant > 0
            if not np.any(informative_input):
                continue

            allele_sum = np.where(called, block, 0.0).sum(axis=1)
            allele_freq = np.full(block.shape[0], np.nan, dtype=float)
            allele_freq[informative_input] = (
                allele_sum[informative_input] / (2.0 * called_per_variant[informative_input])
            )
            variance = 2.0 * allele_freq * (1.0 - allele_freq)
            informative = np.isfinite(variance) & (variance > 0)
            if not np.any(informative):
                continue

            block = block[informative].astype(float, copy=True)
            called = called[informative]
            allele_freq = allele_freq[informative]
            scale = np.sqrt(2.0 * allele_freq * (1.0 - allele_freq))
            standardized = (block - (2.0 * allele_freq[:, None])) / scale[:, None]
            standardized[~called] = 0.0

            # Integer matmul bypasses BLAS. Float64 counts stay exact below 2**53.
            called_float = called.astype(np.float64)
            numerator += standardized.T @ standardized
            counts += (called_float.T @ called_float).astype(np.int64)

        relatedness = np.full(numerator.shape, np.nan, dtype=float)
        valid = counts >= min_variants
        relatedness[valid] = numerator[valid] / counts[valid]
        return sample_indexes, relatedness, counts

    def _ibd_relatedness_components(
        self,
        ibdobj: Any,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        *,
        genome_length_cm: float = 3400.0,
        min_segment_cm: Optional[float] = None,
        segment_types: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        if ibdobj is None:
            raise ValueError("`ibdobj` is required when method='ibd'.")
        if self.samples is None:
            raise ValueError("Sample names are required on `SNPObject.samples` when method='ibd'.")

        genome_length_cm = self._validate_positive_parameter("genome_length_cm", genome_length_cm)
        min_segment_cm = self._validate_optional_nonnegative_parameter("min_segment_cm", min_segment_cm)
        sample_indexes = self._sample_subset_indices(samples)
        sample_names = np.asarray(self.samples)
        sample_to_position = {str(sample_names[idx]): pos for pos, idx in enumerate(sample_indexes)}
        n_samples = sample_indexes.size

        length_cm = getattr(ibdobj, "length_cm", None)
        if length_cm is None:
            raise ValueError("`ibdobj.length_cm` is required for IBD relatedness.")
        length_cm = np.asarray(length_cm, dtype=float)

        sample_id_1 = np.asarray(getattr(ibdobj, "sample_id_1"))
        sample_id_2 = np.asarray(getattr(ibdobj, "sample_id_2"))
        if sample_id_1.shape[0] != length_cm.shape[0] or sample_id_2.shape[0] != length_cm.shape[0]:
            raise ValueError("IBD sample ID arrays must have the same length as `ibdobj.length_cm`.")

        segment_type = getattr(ibdobj, "segment_type", None)
        if segment_type is not None:
            segment_type = np.asarray(segment_type)
            if segment_type.shape[0] != length_cm.shape[0]:
                raise ValueError("`ibdobj.segment_type` must have the same length as `ibdobj.length_cm`.")
        elif segment_types is not None:
            raise ValueError("`ibdobj.segment_type` is required when filtering by `segment_types`.")

        mask = np.isfinite(length_cm) & (length_cm > 0)
        if min_segment_cm is not None:
            mask &= length_cm >= min_segment_cm
        if segment_types is not None:
            allowed_types = np.char.upper(np.atleast_1d(np.asarray(segment_types, dtype=str)))
            observed_types = np.char.upper(segment_type.astype(str))
            mask &= np.isin(observed_types, allowed_types)

        ibd1_cm = np.zeros((n_samples, n_samples), dtype=float)
        ibd2_cm = np.zeros((n_samples, n_samples), dtype=float)
        weighted_ibd_cm = np.zeros((n_samples, n_samples), dtype=float)
        n_segments = np.zeros((n_samples, n_samples), dtype=np.int64)

        for idx in np.flatnonzero(mask):
            first = sample_to_position.get(str(sample_id_1[idx]))
            second = sample_to_position.get(str(sample_id_2[idx]))
            if first is None or second is None or first == second:
                continue

            segment_length = float(length_cm[idx])
            type_label = "" if segment_type is None else str(segment_type[idx]).upper()
            weight = 2.0 if type_label == "IBD2" else 1.0
            i, j = (first, second) if first < second else (second, first)

            if weight == 2.0:
                ibd2_cm[i, j] += segment_length
            else:
                ibd1_cm[i, j] += segment_length
            weighted_ibd_cm[i, j] += segment_length * weight
            n_segments[i, j] += 1

        for matrix in (ibd1_cm, ibd2_cm, weighted_ibd_cm, n_segments):
            matrix += matrix.T

        relationship = weighted_ibd_cm / (2.0 * genome_length_cm)
        np.fill_diagonal(relationship, 1.0)

        metrics = {
            "n_segments": n_segments,
            "ibd1_cm": ibd1_cm,
            "ibd2_cm": ibd2_cm,
            "weighted_ibd_cm": weighted_ibd_cm,
        }
        return sample_indexes, relationship, metrics

    def _sample_call_rate_from_dosages(self, sample_indexes: np.ndarray) -> np.ndarray:
        dosages = self._diploid_dosages(samples=sample_indexes, context="Relatedness pruning")
        if dosages.shape[0] == 0:
            return np.full(dosages.shape[1], np.nan, dtype=float)
        return np.isfinite(dosages).mean(axis=0)

    def _sample_call_rate_for_pruning(self, sample_indexes: np.ndarray) -> np.ndarray:
        try:
            return self._sample_call_rate_from_dosages(sample_indexes)
        except ValueError:
            return np.ones(sample_indexes.shape[0], dtype=float)

    @staticmethod
    def _normalize_imputation_info_keys(
        info_keys: Optional[Union[str, Sequence[str]]],
    ) -> Tuple[str, ...]:
        if info_keys is None:
            return SNPObject._DEFAULT_IMPUTATION_INFO_KEYS
        if isinstance(info_keys, str):
            return (info_keys,)
        return tuple(str(key) for key in info_keys)

    @staticmethod
    def _coerce_info_float(value: Any) -> float:
        if value is None:
            return np.nan
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="ignore")
        if isinstance(value, (list, tuple, np.ndarray)):
            arr = np.asarray(value, dtype=object).ravel()
            if arr.size == 0:
                return np.nan
            value = arr[0]
        if isinstance(value, str):
            value = value.strip()
            if "," in value:
                value = value.split(",", 1)[0].strip()
            if value in {"", ".", "NA", "NaN", "nan", "None"}:
                return np.nan
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return np.nan
        if not np.isfinite(parsed):
            return np.nan
        return parsed

    @classmethod
    def _parse_imputation_info_value(cls, info: Any, info_keys: Tuple[str, ...]) -> float:
        if info is None:
            return np.nan
        if isinstance(info, bytes):
            info = info.decode("utf-8", errors="ignore")
        if isinstance(info, dict):
            upper_map = {str(key).upper(): value for key, value in info.items()}
            for key in info_keys:
                if key in info:
                    return cls._coerce_info_float(info[key])
                value = upper_map.get(key.upper())
                if value is not None:
                    return cls._coerce_info_float(value)
            return np.nan
        if isinstance(info, (int, float, np.number)):
            return cls._coerce_info_float(info)

        info_str = str(info).strip()
        if info_str in {"", ".", "NA", "NaN", "nan", "None"}:
            return np.nan
        bare_value = cls._coerce_info_float(info_str)
        if np.isfinite(bare_value) and "=" not in info_str and ";" not in info_str:
            return bare_value

        fields = {}
        for item in info_str.split(";"):
            if "=" not in item:
                continue
            key, value = item.split("=", 1)
            fields[key.strip()] = value.strip()
        upper_fields = {key.upper(): value for key, value in fields.items()}
        for key in info_keys:
            if key in fields:
                return cls._coerce_info_float(fields[key])
            value = upper_fields.get(key.upper())
            if value is not None:
                return cls._coerce_info_float(value)
        return np.nan

    def _imputation_r2_from_info(
        self,
        info_keys: Optional[Union[str, Sequence[str]]] = None,
    ) -> np.ndarray:
        info = self.variants_info
        values = np.full(self.n_snps, np.nan, dtype=float)
        if info is None:
            return values

        info_array = np.asarray(info, dtype=object).ravel()
        if info_array.size == 0:
            return values
        if info_array.shape[0] != self.n_snps:
            raise ValueError(
                "`variants_info` must have length equal to the number of variants "
                "to extract imputation quality metrics."
            )

        keys = self._normalize_imputation_info_keys(info_keys)
        for idx, info_value in enumerate(info_array):
            values[idx] = self._parse_imputation_info_value(info_value, keys)
        return values

    @staticmethod
    def _validate_bgen_probability_padding(probabilities: np.ndarray) -> np.ndarray:
        finite = np.isfinite(probabilities)
        widths = finite.sum(axis=1)
        if not np.array_equal(finite, np.arange(probabilities.shape[1]) < widths[:, None]):
            raise ValueError(
                "BGEN probability rows may only contain NaN values as all-missing rows "
                "or as trailing padding for lower-ploidy samples."
            )
        return widths

    def _imputation_r2_from_gp(self) -> np.ndarray:
        if self.calldata_gp is None:
            return np.full(self.n_snps, np.nan, dtype=float)

        if self.variants_alt is not None:
            alt = np.asarray(self.variants_alt, dtype=object).astype(str)
            multiallelic = np.char.find(alt, ",") >= 0
            if np.any(multiallelic):
                first = int(np.flatnonzero(multiallelic)[0])
                raise ValueError(
                    "BGEN imputation R2 currently supports only biallelic variants; "
                    f"variant {first} has ALT={alt[first]!r}."
                )

        gp, _ = _probabilities_and_exclusions(
            self.calldata_gp, np.float32, genotypes=self.genotypes, ploidy=self.calldata_ploidy,
        )

        r2 = np.full(gp.shape[0], np.nan, dtype=float)
        for variant_idx, probabilities in enumerate(gp):
            widths = self._validate_bgen_probability_padding(probabilities)
            phased = self._bgen_biallelic_rows_look_phased(probabilities, widths)
            dosage_sum = 0.0
            ploidy_sum = 0.0
            posterior_var_sum = 0.0
            called = 0

            for sample_idx, width in enumerate(widths):
                width = int(width)
                if width == 0:
                    continue

                sample_probs = probabilities[sample_idx, :width].astype(float, copy=False)

                if phased:
                    if width % 2 != 0:
                        raise ValueError(
                            f"Cannot compute phased BGEN imputation R2 for variant {variant_idx}, "
                            f"sample {sample_idx}: expected an even probability width, got {width}."
                        )
                    haplotypes = sample_probs.reshape(width // 2, 2)
                    haplotype_sums = haplotypes.sum(axis=1)
                    if not np.all(np.isfinite(haplotype_sums)) or np.any(haplotype_sums <= 0):
                        continue
                    haplotypes = haplotypes / haplotype_sums[:, None]
                    alt_probs = haplotypes[:, 1]
                    ploidy = alt_probs.size
                    dosage = float(alt_probs.sum())
                    posterior_var = float(np.sum(alt_probs * (1.0 - alt_probs)))
                else:
                    prob_sum = sample_probs.sum()
                    if not np.isfinite(prob_sum) or prob_sum <= 0:
                        continue
                    sample_probs = sample_probs / prob_sum
                    ploidy = width - 1
                    if ploidy <= 0:
                        continue
                    genotype_values = np.arange(width, dtype=float)
                    dosage = float(np.dot(sample_probs, genotype_values))
                    expected_square = float(np.dot(sample_probs, genotype_values * genotype_values))
                    posterior_var = max(0.0, expected_square - dosage * dosage)

                dosage_sum += dosage
                ploidy_sum += float(ploidy)
                posterior_var_sum += posterior_var
                called += 1

            if called == 0 or ploidy_sum <= 0:
                continue

            allele_freq = dosage_sum / ploidy_sum
            denominator = (ploidy_sum / called) * allele_freq * (1.0 - allele_freq)
            if denominator <= 0:
                continue

            estimate = 1.0 - (posterior_var_sum / called) / denominator
            r2[variant_idx] = min(1.0, max(0.0, float(estimate)))
        return r2

    def _imputation_r2_from_dosage(self) -> np.ndarray:
        dosages = self._ld_dosages()
        r2 = np.full(dosages.shape[0], np.nan, dtype=float)
        for variant_idx, row in enumerate(dosages):
            called = np.isfinite(row)
            if np.count_nonzero(called) < 2:
                continue

            observed = row[called]
            allele_freq = observed.mean() / 2.0
            denominator = 2.0 * allele_freq * (1.0 - allele_freq)
            if denominator <= 0:
                continue

            estimate = np.var(observed, ddof=0) / denominator
            r2[variant_idx] = min(1.0, max(0.0, float(estimate)))
        return r2

    @staticmethod
    def _validate_imputation_r2_source(source: str) -> str:
        aliases = {
            "auto": "auto",
            "info": "info",
            "gp": "gp",
            "bgen": "gp",
            "probability": "gp",
            "probabilities": "gp",
            "calldata_gp": "gp",
            "dosage": "dosage",
            "dosages": "dosage",
            "ds": "dosage",
        }
        key = str(source).lower().replace("-", "_")
        if key not in aliases:
            raise ValueError("'source' must be one of 'auto', 'info', 'gp', or 'dosage'.")
        return aliases[key]

    def allele_counts(
        self,
        sample_labels: Optional[Sequence[Any]] = None,
        ancestry: Optional[Union[str, int]] = None,
        laiobj: Optional["LocalAncestryObject"] = None,
        pseudohaploid: Union[bool, int] = False,
        return_called: bool = False,
        as_dataframe: bool = False,
    ) -> Any:
        """
        Compute per-SNP alternate allele counts from observed calls.

        This uses the same missing-data handling as :meth:`allele_freq`: missing
        calls do not contribute to either the alternate allele count or the
        called-allele denominator. For 2D dosage arrays, alternate allele counts
        may be fractional when dosages are fractional.

        Args:
            sample_labels (sequence, optional):
                Population label per sample. If None, computes cohort-level counts.
            ancestry (str or int, optional):
                If provided, compute ancestry-masked counts using SNP-level LAI.
            laiobj (LocalAncestryObject, optional):
                Optional LAI object used when `self.calldata_lai` is not set.
            pseudohaploid (bool or int, default=False):
                If True, detects pseudo-haploid samples using the same rule as
                :meth:`allele_freq`. If an integer `n` is provided, checks the first
                `n` SNPs.
            return_called (bool, default=False):
                If True, also return called-allele counts with the same shape as
                the alternate allele counts.
            as_dataframe (bool, default=False):
                If True, return pandas DataFrame output.

        Returns:
            Alternate allele counts as a NumPy array (or DataFrame if
            ``as_dataframe=True``). If ``return_called=True``, returns
            ``(alt_counts, called_alleles)``.
        """
        allele_freq, called_alleles = self.allele_freq(
            sample_labels=sample_labels,
            ancestry=ancestry,
            laiobj=laiobj,
            pseudohaploid=pseudohaploid,
            return_counts=True,
            as_dataframe=False,
        )
        allele_freq = np.asarray(allele_freq, dtype=float)
        called_alleles = np.asarray(called_alleles)
        called_float = called_alleles.astype(float, copy=False)

        with np.errstate(invalid="ignore"):
            alt_counts = allele_freq * called_float
        alt_counts = np.where(called_float > 0, alt_counts, np.nan)

        alt_out = self._format_allele_stat_output(
            alt_counts,
            sample_labels=sample_labels,
            cohort_column="alt_allele_count",
            as_dataframe=as_dataframe,
        )
        if not return_called:
            return alt_out

        called_out = self._format_allele_stat_output(
            called_alleles,
            sample_labels=sample_labels,
            cohort_column="called_alleles",
            as_dataframe=as_dataframe,
        )
        return alt_out, called_out

    def maf(
        self,
        sample_labels: Optional[Sequence[Any]] = None,
        ancestry: Optional[Union[str, int]] = None,
        laiobj: Optional["LocalAncestryObject"] = None,
        pseudohaploid: Union[bool, int] = False,
        as_dataframe: bool = False,
    ) -> Any:
        """
        Compute per-SNP minor allele frequency from observed calls.

        Missing calls are excluded from the denominator. Variants with no called
        alleles return ``NaN``.
        """
        allele_freq = self.allele_freq(
            sample_labels=sample_labels,
            ancestry=ancestry,
            laiobj=laiobj,
            pseudohaploid=pseudohaploid,
            return_counts=False,
            as_dataframe=False,
        )
        allele_freq = np.asarray(allele_freq, dtype=float)
        with np.errstate(invalid="ignore"):
            minor_af = np.minimum(allele_freq, 1.0 - allele_freq)
        return self._format_allele_stat_output(
            minor_af,
            sample_labels=sample_labels,
            cohort_column="maf",
            as_dataframe=as_dataframe,
        )

    def mac(
        self,
        sample_labels: Optional[Sequence[Any]] = None,
        ancestry: Optional[Union[str, int]] = None,
        laiobj: Optional["LocalAncestryObject"] = None,
        pseudohaploid: Union[bool, int] = False,
        as_dataframe: bool = False,
    ) -> Any:
        """
        Compute per-SNP minor allele count from observed calls.

        Missing calls are excluded from the denominator. Variants with no called
        alleles return ``NaN``.
        """
        alt_counts, called_alleles = self.allele_counts(
            sample_labels=sample_labels,
            ancestry=ancestry,
            laiobj=laiobj,
            pseudohaploid=pseudohaploid,
            return_called=True,
            as_dataframe=False,
        )
        alt_counts = np.asarray(alt_counts, dtype=float)
        called_alleles = np.asarray(called_alleles, dtype=float)
        with np.errstate(invalid="ignore"):
            minor_ac = np.minimum(alt_counts, called_alleles - alt_counts)
        minor_ac = np.where(called_alleles > 0, minor_ac, np.nan)
        return self._format_allele_stat_output(
            minor_ac,
            sample_labels=sample_labels,
            cohort_column="mac",
            as_dataframe=as_dataframe,
        )

    def variant_call_rate(self, as_dataframe: bool = False) -> Any:
        """
        Compute the fraction of samples with non-missing genotype calls per variant.

        Missing calls are represented as negative values or NaN. For 3D genotype
        arrays, a sample is counted as called only when all allele entries are
        non-missing.
        """
        called = self._called_genotype_mask()
        if called.shape[1] == 0:
            call_rate = np.full(called.shape[0], np.nan, dtype=float)
        else:
            call_rate = called.mean(axis=1)
        return self._format_call_rate_output(
            call_rate,
            column="variant_call_rate",
            as_dataframe=as_dataframe,
        )

    def sample_call_rate(self, as_dataframe: bool = False) -> Any:
        """
        Compute the fraction of variants with non-missing genotype calls per sample.

        Missing calls are represented as negative values or NaN. For 3D genotype
        arrays, a genotype is counted as called only when all allele entries are
        non-missing.
        """
        called = self._called_genotype_mask()
        if called.shape[0] == 0:
            call_rate = np.full(called.shape[1], np.nan, dtype=float)
        else:
            call_rate = called.mean(axis=0)
        return self._format_call_rate_output(
            call_rate,
            column="sample_call_rate",
            as_dataframe=as_dataframe,
        )

    def duplicate_sample_ids(
        self,
        keep: Union[str, bool] = "first",
        ignore_missing: bool = True,
        as_dataframe: bool = False,
    ) -> Any:
        """
        Identify duplicate sample IDs.

        Args:
            keep ({"first", "last", False}, default="first"):
                Which duplicate entry to keep unmarked. ``"first"`` marks all
                but the first entry in each duplicate group, ``"last"`` marks
                all but the last, and False marks all members of duplicate
                groups.
            ignore_missing (bool, default=True):
                If True, empty strings and ``"."`` are not considered duplicate
                IDs.
            as_dataframe (bool, default=False):
                If True, return a report with sample indexes, IDs, duplicate
                flags, and duplicate group IDs.

        Returns:
            Boolean duplicate mask over samples, or a pandas DataFrame if
            ``as_dataframe=True``.
        """
        if self.samples is None:
            raise ValueError("Sample IDs `samples` are required for duplicate sample ID QC.")

        samples = np.asarray(self.samples, dtype=object).ravel()
        duplicate_mask, duplicate_group = self._duplicate_mask_for_values(
            samples,
            keep=keep,
            ignore_missing=ignore_missing,
        )
        if not as_dataframe:
            return duplicate_mask

        import pandas as pd

        return pd.DataFrame(
            {
                "sample_index": np.arange(samples.shape[0], dtype=int),
                "sample": samples,
                "is_duplicate": duplicate_mask,
                "duplicate_group": duplicate_group,
            }
        )

    def duplicate_variant_ids(
        self,
        keep: Union[str, bool] = "first",
        ignore_missing: bool = True,
        as_dataframe: bool = False,
    ) -> Any:
        """
        Identify duplicate variant IDs.

        Args:
            keep ({"first", "last", False}, default="first"):
                Which duplicate entry to keep unmarked. ``"first"`` marks all
                but the first entry in each duplicate group, ``"last"`` marks
                all but the last, and False marks all members of duplicate
                groups.
            ignore_missing (bool, default=True):
                If True, empty strings and ``"."`` are not considered duplicate
                IDs.
            as_dataframe (bool, default=False):
                If True, return a report with variant indexes, IDs, duplicate
                flags, and duplicate group IDs.

        Returns:
            Boolean duplicate mask over variants, or a pandas DataFrame if
            ``as_dataframe=True``.
        """
        if self.variants_id is None:
            raise ValueError("Variant IDs `variants_id` are required for duplicate variant ID QC.")

        variant_ids = np.asarray(self.variants_id, dtype=object).ravel()
        n_snps = self.n_snps
        if variant_ids.shape[0] != n_snps:
            raise ValueError(
                f"'variants_id' must have length equal to the number of SNPs ({n_snps}); "
                f"got {variant_ids.shape[0]}."
            )
        duplicate_mask, duplicate_group = self._duplicate_mask_for_values(
            variant_ids,
            keep=keep,
            ignore_missing=ignore_missing,
        )
        if not as_dataframe:
            return duplicate_mask

        import pandas as pd

        return pd.DataFrame(
            {
                "variant_index": np.arange(variant_ids.shape[0], dtype=int),
                "variant_id": variant_ids,
                "is_duplicate": duplicate_mask,
                "duplicate_group": duplicate_group,
            }
        )

    def duplicate_variant_coordinates(
        self,
        fields: Union[str, Sequence[str]] = ("chrom", "pos", "ref", "alt"),
        keep: Union[str, bool] = "first",
        ignore_missing: bool = True,
        as_dataframe: bool = False,
    ) -> Any:
        """
        Identify duplicate variants by metadata coordinates.

        By default, variants are compared by chromosome, position, reference
        allele, and alternate allele. Pass a narrower ``fields`` value such as
        ``("chrom", "pos")`` to flag variants sharing only a genomic position.

        Args:
            fields (str or sequence of str, default=("chrom", "pos", "ref", "alt")):
                Variant metadata fields used as the duplicate key. Supported
                values are ``"chrom"``, ``"pos"``, ``"ref"``, ``"alt"``, and
                ``"id"``.
            keep ({"first", "last", False}, default="first"):
                Which duplicate entry to keep unmarked. ``"first"`` marks all
                but the first entry in each duplicate group, ``"last"`` marks
                all but the last, and False marks all members of duplicate
                groups.
            ignore_missing (bool, default=True):
                If True, rows with missing key fields are not considered
                duplicates.
            as_dataframe (bool, default=False):
                If True, return a report with variant indexes, key fields,
                duplicate flags, and duplicate group IDs.

        Returns:
            Boolean duplicate mask over variants, or a pandas DataFrame if
            ``as_dataframe=True``.
        """
        normalized_fields, arrays = self._variant_coordinate_arrays(fields)
        duplicate_mask, duplicate_group = self._duplicate_mask_for_rows(
            arrays,
            keep=keep,
            ignore_missing=ignore_missing,
        )
        if not as_dataframe:
            return duplicate_mask

        import pandas as pd

        data: Dict[str, Any] = {
            "variant_index": np.arange(arrays[0].shape[0], dtype=int)
        }
        for (_, label), array in zip(normalized_fields, arrays):
            data[label] = array
        data["is_duplicate"] = duplicate_mask
        data["duplicate_group"] = duplicate_group
        return pd.DataFrame(data)

    def differential_missingness(
        self,
        groups: Any,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        test: str = "auto",
        min_expected: float = 5.0,
        group_column: Optional[str] = None,
        as_dataframe: bool = False,
    ) -> Any:
        """
        Test whether genotype missingness differs across sample groups per variant.

        Missingness is computed from genotype calls or BGEN genotype
        probabilities. For 3D genotype arrays, a sample is counted as called
        only when all allele entries are non-missing. ``groups`` may be a
        sequence aligned to samples, a mapping keyed by sample ID, a pandas
        Series/DataFrame, or a snputils phenotype/covariate-style object with
        ``samples`` and ``values`` attributes.

        Args:
            groups:
                Group labels, such as case/control status or genotyping batch.
            samples (str or array_like, optional):
                Optional sample IDs, sample indexes, or boolean mask selecting
                samples used for the test.
            test (str, default="auto"):
                Statistical test. ``"chi2"`` uses the chi-square test of
                independence for 2xK tables. ``"fisher"`` uses Fisher's exact
                test and requires exactly two groups. ``"auto"`` uses chi-square
                except for two-group variants with any expected cell below
                ``min_expected``, where it uses Fisher's exact test.
            min_expected (float, default=5.0):
                Expected cell-count cutoff used by ``test="auto"``.
            group_column (str, optional):
                Column name to use when ``groups`` contains multiple columns.
            as_dataframe (bool, default=False):
                If True, return p-values, test names, statistics, and per-group
                missing/called counts as a pandas DataFrame.

        Returns:
            NumPy array of p-values, or a DataFrame if ``as_dataframe=True``.
        """
        test = self._validate_differential_missingness_test(test)
        min_expected = self._validate_nonnegative_parameter("min_expected", min_expected)
        sample_indexes = self._sample_subset_indices(samples)
        _, group_names, group_ids = self._group_labels_for_samples(
            groups,
            sample_indexes,
            group_column=group_column,
        )
        n_groups = group_names.shape[0]
        if test == "fisher" and n_groups != 2:
            raise ValueError("Fisher exact differential missingness requires exactly two groups.")

        called = self._called_genotype_mask()[:, sample_indexes]
        if called.shape[1] != group_ids.shape[0]:
            raise ValueError("Internal error: group labels and selected samples are misaligned.")

        # Group sample columns once and count each group with one reduction.
        group_sizes = np.bincount(group_ids, minlength=n_groups)
        group_starts = np.r_[0, group_sizes.cumsum()[:-1]]
        if np.any(group_ids[1:] < group_ids[:-1]):
            called = called[:, np.argsort(group_ids, kind="stable")]
        called_counts = np.add.reduceat(called, group_starts, axis=1, dtype=np.int64)
        missing_counts = group_sizes - called_counts

        chi2_p, chi2_stat, expected_min = self._chi2_missingness_stats(
            missing_counts,
            called_counts,
        )
        method_names = np.full(called.shape[0], "chi2", dtype=object)

        if test == "chi2" or (test == "auto" and n_groups > 2):
            p_values = chi2_p
            statistics = chi2_stat
        elif test == "fisher":
            p_values, statistics = self._fisher_missingness_stats(
                missing_counts,
                called_counts,
            )
            method_names[:] = "fisher"
        else:
            p_values = chi2_p.copy()
            statistics = chi2_stat.copy()
            row_missing = missing_counts.sum(axis=1)
            row_called = called_counts.sum(axis=1)
            use_fisher = (
                np.isfinite(expected_min)
                & (expected_min < min_expected)
                & (row_missing > 0)
                & (row_called > 0)
            )
            if np.any(use_fisher):
                fisher_p, fisher_stat = self._fisher_missingness_stats(
                    missing_counts[use_fisher],
                    called_counts[use_fisher],
                )
                p_values[use_fisher] = fisher_p
                statistics[use_fisher] = fisher_stat
                method_names[use_fisher] = "fisher"

        return self._format_differential_missingness_output(
            p_values,
            statistics,
            method_names,
            missing_counts,
            called_counts,
            group_names,
            as_dataframe=as_dataframe,
        )

    def relatedness(
        self,
        method: str = "grm",
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        scale: str = "relationship",
        min_variants: int = 1,
        block_size: int = 10000,
        ibdobj: Any = None,
        genome_length_cm: float = 3400.0,
        min_segment_cm: Optional[float] = None,
        segment_types: Optional[Sequence[str]] = None,
        as_dataframe: bool = False,
    ) -> Any:
        """
        Compute sample relatedness.

        ``method="grm"`` computes genotype-derived relatedness from diploid
        biallelic dosages. Genotypes are standardized per variant as
        ``(g - 2p) / sqrt(2p(1-p))`` and pairwise products are averaged over
        variants where both samples are called. ``method="ibd"`` summarizes
        already-called IBD segments from an ``IBDObject`` as
        ``(IBD1 cM + 2 * IBD2 cM) / (2 * genome_length_cm)``.

        Args:
            method (str, default="grm"):
                Relatedness estimator. Supported values are ``"grm"`` and ``"ibd"``.
            samples (str or array_like, optional):
                Sample IDs, sample indexes, or boolean mask selecting samples.
                If None, all samples are used.
            scale (str, default="relationship"):
                ``"relationship"`` returns the relationship coefficient.
                ``"kinship"`` returns half the relationship coefficient.
            min_variants (int, default=1):
                Minimum number of pairwise non-missing informative variants
                required to report a finite GRM value.
            block_size (int, default=10000):
                Number of variants per block used while accumulating the GRM.
            ibdobj (IBDObject, optional):
                IBD segments used when ``method="ibd"``.
            genome_length_cm (float, default=3400.0):
                Diploid genome length denominator for IBD normalization.
            min_segment_cm (float, optional):
                Minimum IBD segment length to include.
            segment_types (sequence of str, optional):
                IBD segment types to include, such as ``["IBD1", "IBD2"]``.
            as_dataframe (bool, default=False):
                If True, return a pandas DataFrame with sample labels.

        Returns:
            Square NumPy array of relatedness values, or a DataFrame if
            ``as_dataframe=True``.
        """
        method = self._validate_relatedness_method(method)
        scale = self._validate_relatedness_scale(scale)
        if method == "grm":
            sample_indexes, relationship, _ = self._grm_relatedness_components(
                samples=samples,
                min_variants=min_variants,
                block_size=block_size,
            )
        else:
            sample_indexes, relationship, _ = self._ibd_relatedness_components(
                ibdobj=ibdobj,
                samples=samples,
                genome_length_cm=genome_length_cm,
                min_segment_cm=min_segment_cm,
                segment_types=segment_types,
            )
        values = relationship if scale == "relationship" else relationship / 2.0
        return self._format_relatedness_output(
            values,
            sample_indexes=sample_indexes,
            as_dataframe=as_dataframe,
        )

    def flag_related_pairs(
        self,
        threshold: float = 0.0884,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        min_variants: int = 1,
        block_size: int = 10000,
        method: str = "grm",
        ibdobj: Any = None,
        genome_length_cm: float = 3400.0,
        min_segment_cm: Optional[float] = None,
        segment_types: Optional[Sequence[str]] = None,
    ) -> Any:
        """
        Return sample pairs with estimated kinship at or above ``threshold``.

        The default threshold, 0.0884, is a commonly used second-degree kinship
        cutoff. For ``method="grm"``, input variants should already be
        appropriate for relatedness QC (autosomal, reasonably common, and
        preferably LD-pruned). For ``method="ibd"``, pass an ``IBDObject`` via
        ``ibdobj``.
        """
        threshold = self._validate_nonnegative_parameter("threshold", threshold)
        method = self._validate_relatedness_method(method)
        if method == "grm":
            sample_indexes, relationship, counts = self._grm_relatedness_components(
                samples=samples,
                min_variants=min_variants,
                block_size=block_size,
            )
            extra_metrics = {"n_variants": counts}
        else:
            sample_indexes, relationship, extra_metrics = self._ibd_relatedness_components(
                ibdobj=ibdobj,
                samples=samples,
                genome_length_cm=genome_length_cm,
                min_segment_cm=min_segment_cm,
                segment_types=segment_types,
            )
        kinship = relationship / 2.0

        columns = ["sample_index_1", "sample_index_2"]
        include_names = self.samples is not None
        if include_names:
            columns.extend(["sample_1", "sample_2"])
            sample_names = np.asarray(self.samples)
        metric_columns = (
            ["n_variants"]
            if method == "grm"
            else ["n_segments", "ibd1_cm", "ibd2_cm", "weighted_ibd_cm"]
        )
        columns.extend(["relationship", "kinship", *metric_columns])

        related = np.triu(np.isfinite(kinship) & (kinship >= threshold), k=1)
        first, second = np.nonzero(related)
        first_indexes = np.asarray(sample_indexes)[first]
        second_indexes = np.asarray(sample_indexes)[second]
        data = {
            "sample_index_1": first_indexes.astype(np.int64),
            "sample_index_2": second_indexes.astype(np.int64),
            "relationship": relationship[first, second].astype(float),
            "kinship": kinship[first, second].astype(float),
        }
        if include_names:
            data["sample_1"] = sample_names[first_indexes]
            data["sample_2"] = sample_names[second_indexes]
        for column in metric_columns:
            metric_dtype = np.int64 if column in {"n_variants", "n_segments"} else float
            data[column] = np.asarray(extra_metrics[column])[first, second].astype(metric_dtype)

        import pandas as pd

        return pd.DataFrame(data, columns=columns)

    def prune_related_samples(
        self,
        threshold: float = 0.0884,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        inplace: bool = False,
        method: str = "grm",
        min_variants: int = 1,
        block_size: int = 10000,
        ibdobj: Any = None,
        genome_length_cm: float = 3400.0,
        min_segment_cm: Optional[float] = None,
        segment_types: Optional[Sequence[str]] = None,
    ) -> Optional['SNPObject']:
        """
        Greedily remove samples until no selected pair exceeds a kinship threshold.

        At each step, the removed sample is chosen by: more flagged
        relationships, then lower sample call rate, then later sample index.
        Samples outside the optional ``samples`` subset are kept.
        """
        threshold = self._validate_nonnegative_parameter("threshold", threshold)
        method = self._validate_relatedness_method(method)
        if method == "grm":
            sample_indexes, relationship, _ = self._grm_relatedness_components(
                samples=samples,
                min_variants=min_variants,
                block_size=block_size,
            )
        else:
            sample_indexes, relationship, _ = self._ibd_relatedness_components(
                ibdobj=ibdobj,
                samples=samples,
                genome_length_cm=genome_length_cm,
                min_segment_cm=min_segment_cm,
                segment_types=segment_types,
            )
        kinship = relationship / 2.0
        keep = np.ones(sample_indexes.size, dtype=bool)
        call_rate = self._sample_call_rate_for_pruning(sample_indexes)

        while np.count_nonzero(keep) > 1:
            active = np.flatnonzero(keep)
            active_kinship = kinship[np.ix_(active, active)]
            related = np.triu(np.isfinite(active_kinship) & (active_kinship >= threshold), k=1)
            if not np.any(related):
                break

            pair_positions = np.argwhere(related)
            first_positions = active[pair_positions[:, 0]]
            second_positions = active[pair_positions[:, 1]]
            degrees = np.zeros(sample_indexes.size, dtype=int)
            np.add.at(degrees, first_positions, 1)
            np.add.at(degrees, second_positions, 1)
            candidates = np.unique(np.concatenate([first_positions, second_positions]))

            def removal_key(position: int) -> Tuple[int, float, int]:
                rate = call_rate[position]
                rate_key = float(rate) if np.isfinite(rate) else -np.inf
                return degrees[position], -rate_key, int(sample_indexes[position])

            remove_position = max(candidates, key=removal_key)
            keep[remove_position] = False

        removed_indexes = sample_indexes[~keep]
        return self.filter_samples(indexes=removed_indexes, include=False, inplace=inplace)

    def imputation_r2(
        self,
        source: str = "auto",
        info_keys: Optional[Union[str, Sequence[str]]] = None,
        as_dataframe: bool = False,
    ) -> Any:
        """
        Compute per-variant imputation quality R2/INFO values.

        ``source="info"`` extracts scalar quality values from ``variants_info``
        using common keys such as ``INFO``, ``R2``, ``DR2``, and ``IMP``.
        ``source="gp"`` estimates an INFO-like value from genotype
        probabilities as ``1 - mean(posterior variance) / expected genotype
        variance``. ``source="dosage"`` computes empirical dosage R2 as
        ``Var(DS) / expected genotype variance``. ``source="auto"`` uses INFO
        values when available and fills missing values from genotype
        probabilities, then dosages.

        Args:
            source (str, default="auto"):
                One of ``"auto"``, ``"info"``, ``"gp"``, or ``"dosage"``.
                Aliases such as ``"bgen"`` and ``"ds"`` are accepted.
            info_keys (str or sequence of str, optional):
                INFO field keys to search, in priority order. Defaults to common
                imputation quality keys.
            as_dataframe (bool, default=False):
                If True, return a pandas DataFrame.

        Returns:
            NumPy array of imputation quality values, or a DataFrame if
            ``as_dataframe=True``. Values unavailable from the selected source
            are returned as NaN.
        """
        source = self._validate_imputation_r2_source(source)

        if source == "info":
            values = self._imputation_r2_from_info(info_keys=info_keys)
        elif source == "gp":
            values = self._imputation_r2_from_gp()
        elif source == "dosage":
            values = self._imputation_r2_from_dosage()
        else:
            values = np.full(self.n_snps, np.nan, dtype=float)

            info_values = self._imputation_r2_from_info(info_keys=info_keys)
            info_mask = np.isfinite(info_values)
            values[info_mask] = info_values[info_mask]

            missing = ~np.isfinite(values)
            if np.any(missing) and self.calldata_gp is not None:
                gp_values = self._imputation_r2_from_gp()
                gp_mask = missing & np.isfinite(gp_values)
                values[gp_mask] = gp_values[gp_mask]

            missing = ~np.isfinite(values)
            if np.any(missing) and self.genotypes is not None:
                dosage_values = self._imputation_r2_from_dosage()
                dosage_mask = missing & np.isfinite(dosage_values)
                values[dosage_mask] = dosage_values[dosage_mask]

        return self._format_call_rate_output(
            np.asarray(values, dtype=float),
            column="imputation_r2",
            as_dataframe=as_dataframe,
        )

    def sample_heterozygosity(
        self,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        as_dataframe: bool = False,
    ) -> Any:
        """
        Compute observed heterozygosity per sample.

        The value is the fraction of called diploid biallelic genotypes that are
        heterozygous. Missing calls are ignored. This QC statistic is typically
        most useful after restricting to autosomal, reasonably common, LD-pruned
        variants.

        Args:
            samples (str or array_like, optional):
                Sample IDs, sample indexes, or boolean mask selecting samples.
                If None, all samples are used.
            as_dataframe (bool, default=False):
                If True, return a pandas DataFrame.

        Returns:
            NumPy array of per-sample heterozygosity, or a DataFrame if
            ``as_dataframe=True``.
        """
        sample_indexes, _, _, _, _, heterozygosity = self._sample_heterozygosity_components(
            samples=samples,
        )
        return self._format_sample_stat_output(
            heterozygosity,
            sample_indexes=sample_indexes,
            column="heterozygosity",
            as_dataframe=as_dataframe,
        )

    def sample_inbreeding_coefficient(
        self,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        as_dataframe: bool = False,
    ) -> Any:
        """
        Compute per-sample inbreeding coefficients from observed and expected heterozygosity.

        The coefficient is ``1 - observed_hets / expected_hets``, where expected
        heterozygosity is summed from cohort allele frequencies estimated across
        the selected samples. Missing calls are ignored per sample. This statistic
        is typically most useful after restricting to autosomal, reasonably
        common, LD-pruned variants.

        Args:
            samples (str or array_like, optional):
                Sample IDs, sample indexes, or boolean mask selecting samples.
                If None, all samples are used.
            as_dataframe (bool, default=False):
                If True, return a pandas DataFrame.

        Returns:
            NumPy array of per-sample inbreeding coefficients, or a DataFrame if
            ``as_dataframe=True``.
        """
        sample_indexes, inbreeding, _, _, _ = self._sample_inbreeding_components(
            samples=samples,
        )
        return self._format_sample_stat_output(
            inbreeding,
            sample_indexes=sample_indexes,
            column="inbreeding_coefficient",
            as_dataframe=as_dataframe,
        )

    def flag_heterozygosity_outliers(
        self,
        n_sd: float = 3,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
    ) -> Any:
        """
        Build a per-sample heterozygosity outlier report.

        Samples are flagged when their observed heterozygosity is more than
        ``n_sd`` standard deviations from the mean among finite selected samples.
        This is best run on autosomal, reasonably common, LD-pruned variants.

        Args:
            n_sd (float, default=3):
                Number of standard deviations from the mean used for flagging.
                Must be non-negative.
            samples (str or array_like, optional):
                Sample IDs, sample indexes, or boolean mask selecting samples.
                If None, all samples are used.

        Returns:
            pandas.DataFrame:
                Sample-level QC report with heterozygosity, inbreeding coefficient,
                z-score, and outlier flag.
        """
        threshold = self._validate_nonnegative_parameter("n_sd", n_sd)
        sample_indexes, _, _, observed_hets, called_counts, heterozygosity = (
            self._sample_heterozygosity_components(samples=samples)
        )
        _, inbreeding, expected_hets, _, _ = self._sample_inbreeding_components(
            samples=sample_indexes,
        )

        finite = np.isfinite(heterozygosity)
        z_scores = np.full(heterozygosity.shape, np.nan, dtype=float)
        outliers = np.zeros(heterozygosity.shape, dtype=bool)
        if np.count_nonzero(finite) > 0:
            mean = heterozygosity[finite].mean()
            sd = heterozygosity[finite].std(ddof=0)
            if sd > 0:
                z_scores[finite] = (heterozygosity[finite] - mean) / sd
                outliers[finite] = np.abs(z_scores[finite]) > threshold
            else:
                z_scores[finite] = 0.0

        import pandas as pd

        data = {
            "sample_index": np.asarray(sample_indexes, dtype=int),
            "called_genotypes": called_counts.astype(int),
            "observed_heterozygotes": observed_hets.astype(int),
            "expected_heterozygotes": expected_hets,
            "heterozygosity": heterozygosity,
            "inbreeding_coefficient": inbreeding,
            "heterozygosity_z": z_scores,
            "heterozygosity_outlier": outliers,
        }
        if self.samples is not None:
            data = {
                "sample_index": data["sample_index"],
                "sample": np.asarray(self.samples)[sample_indexes],
                **{key: value for key, value in data.items() if key != "sample_index"},
            }
        return pd.DataFrame(data)

    def _hwe_genotype_counts(
        self,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        *,
        context: str = "HWE exact test",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.genotypes is None:
            raise ValueError("Genotype data `genotypes` is None.")

        sample_indexes = self._sample_subset_indices(samples)
        gt = _genotypes_with_missing(self._masked_hard_calls())
        if gt.ndim not in (2, 3):
            raise ValueError("'genotypes' must be a 2D or 3D array.")
        if gt.dtype.kind == "c":
            raise ValueError("'genotypes' must contain numeric hard calls.")

        if (gt.ndim == 3 and gt.shape[2] != 2) or (
            self.calldata_ploidy is not None and np.any(self.calldata_ploidy[:, sample_indexes] != 2)
        ):
            dosages, called = self._hard_call_dosages(samples=samples, context=context)
            hom_ref = np.sum(called & (dosages == 0), axis=1, dtype=np.int64)
            hets = np.sum(called & (dosages == 1), axis=1, dtype=np.int64)
            hom_alt = np.sum(called & (dosages == 2), axis=1, dtype=np.int64)
            return hets, hom_ref, hom_alt

        n_snps = int(gt.shape[0])
        n_sel = int(sample_indexes.shape[0])
        all_samples_inorder = (
            samples is None
            and n_sel == int(gt.shape[1])
        )

        hom_ref = np.zeros(n_snps, dtype=np.int64)
        hets = np.zeros(n_snps, dtype=np.int64)
        hom_alt = np.zeros(n_snps, dtype=np.int64)

        if n_snps == 0 or n_sel == 0:
            if gt.dtype.kind not in "biuf":
                try:
                    gt.astype(float, copy=False)
                except (TypeError, ValueError) as exc:
                    raise ValueError("'genotypes' must contain numeric hard calls.") from exc
            return hets, hom_ref, hom_alt

        width_factor = 2 if gt.ndim == 3 else 1
        block_rows = max(64, min(2048, (4 * 1024 * 1024) // max(1, n_sel * width_factor)))

        if gt.dtype == np.bool_ or gt.dtype.kind in "iu":
            for start in range(0, n_snps, block_rows):
                stop = min(start + block_rows, n_snps)
                if gt.ndim == 3:
                    sub = gt[start:stop] if all_samples_inorder else gt[start:stop, sample_indexes, :]
                    a0 = sub[:, :, 0]
                    a1 = sub[:, :, 1]
                    if sub.dtype == np.bool_:
                        n_called = np.full(stop - start, n_sel, dtype=np.int64)
                        hr = np.sum(~a0 & ~a1, axis=1, dtype=np.int64)
                        ha = np.sum(a0 & a1, axis=1, dtype=np.int64)
                        hom_ref[start:stop] = hr
                        hom_alt[start:stop] = ha
                        hets[start:stop] = n_called - hr - ha
                    elif sub.dtype.kind == "u":
                        if int(sub.max()) > 1:
                            raise ValueError(f"{context} requires biallelic hard calls encoded as 0/1 alleles.")
                        n_called = np.full(stop - start, n_sel, dtype=np.int64)
                        hr = np.sum((a0 == 0) & (a1 == 0), axis=1, dtype=np.int64)
                        ha = np.sum((a0 == 1) & (a1 == 1), axis=1, dtype=np.int64)
                        hom_ref[start:stop] = hr
                        hom_alt[start:stop] = ha
                        hets[start:stop] = n_called - hr - ha
                    else:
                        max_val = int(sub.max())
                        if sub.dtype == np.int8 and sub.flags.c_contiguous:
                            pairs = sub.view(np.uint16)[:, :, 0]
                            called = (pairs & np.uint16(0x8080)) == 0
                            if max_val > 1:
                                if np.any(called & ((a0 > 1) | (a1 > 1))):
                                    raise ValueError(f"{context} requires biallelic hard calls encoded as 0/1 alleles.")
                            hr = np.sum(pairs == np.uint16(0x0000), axis=1, dtype=np.int64)
                            ha = np.sum(pairs == np.uint16(0x0101), axis=1, dtype=np.int64)
                            n_called = np.sum(called, axis=1, dtype=np.int64)
                        else:
                            called = (a0 >= 0) & (a1 >= 0)
                            if max_val > 1:
                                if np.any(called & ((a0 > 1) | (a1 > 1))):
                                    raise ValueError(f"{context} requires biallelic hard calls encoded as 0/1 alleles.")
                                hr = np.sum(called & (a0 == 0) & (a1 == 0), axis=1, dtype=np.int64)
                                ha = np.sum(called & (a0 == 1) & (a1 == 1), axis=1, dtype=np.int64)
                            else:
                                hr = np.sum((a0 == 0) & (a1 == 0), axis=1, dtype=np.int64)
                                ha = np.sum((a0 == 1) & (a1 == 1), axis=1, dtype=np.int64)
                            n_called = np.sum(called, axis=1, dtype=np.int64)
                        hom_ref[start:stop] = hr
                        hom_alt[start:stop] = ha
                        hets[start:stop] = n_called - hr - ha
                else:
                    sub = gt[start:stop] if all_samples_inorder else gt[start:stop, sample_indexes]
                    if sub.dtype == np.bool_:
                        hom_ref[start:stop] = np.sum(~sub, axis=1, dtype=np.int64)
                        hets[start:stop] = np.sum(sub, axis=1, dtype=np.int64)
                    else:
                        if int(sub.max()) > 2:
                            raise ValueError(f"{context} requires hard-call dosages encoded as 0, 1, or 2.")
                        hom_ref[start:stop] = np.sum(sub == 0, axis=1, dtype=np.int64)
                        hets[start:stop] = np.sum(sub == 1, axis=1, dtype=np.int64)
                        hom_alt[start:stop] = np.sum(sub == 2, axis=1, dtype=np.int64)
            return hets, hom_ref, hom_alt

        # Float or object/string numeric fallback in bounded chunks
        for start in range(0, n_snps, block_rows):
            stop = min(start + block_rows, n_snps)
            raw = gt[start:stop] if all_samples_inorder else (
                gt[start:stop, sample_indexes, :] if gt.ndim == 3 else gt[start:stop, sample_indexes]
            )
            try:
                sub_f = raw.astype(float, copy=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("'genotypes' must contain numeric hard calls.") from exc

            if gt.ndim == 3:
                a0 = sub_f[:, :, 0]
                a1 = sub_f[:, :, 1]
                called = np.isfinite(a0) & (a0 >= 0) & np.isfinite(a1) & (a1 >= 0)
                if np.any(called):
                    exact = ((a0 == 0) | (a0 == 1)) & ((a1 == 0) | (a1 == 1))
                    if not np.all(~called | exact):
                        ca = sub_f[called]
                        if not np.all(np.isclose(ca, 0) | np.isclose(ca, 1)):
                            raise ValueError(f"{context} requires biallelic hard calls encoded as 0/1 alleles.")
                    # Keep the original HWE counting semantics for accepted near-integer alleles.
                    dosages = np.full(called.shape, np.nan)
                    np.add(a0, a1, out=dosages, where=called)
                    hom_ref[start:stop] = np.sum(dosages == 0, axis=1, dtype=np.int64)
                    hets[start:stop] = np.sum(dosages == 1, axis=1, dtype=np.int64)
                    hom_alt[start:stop] = np.sum(dosages == 2, axis=1, dtype=np.int64)
            else:
                called = np.isfinite(sub_f) & (sub_f >= 0)
                if np.any(called):
                    rd = np.rint(sub_f)
                    if not np.all((~called) | ((sub_f == rd) & (rd <= 2.0))):
                        cd = sub_f[called]
                        valid_d = np.isclose(cd, 0) | np.isclose(cd, 1) | np.isclose(cd, 2)
                        if not np.all(valid_d):
                            raise ValueError(f"{context} requires hard-call dosages encoded as 0, 1, or 2.")
                    hom_ref[start:stop] = np.sum(called & (rd == 0), axis=1, dtype=np.int64)
                    hets[start:stop] = np.sum(called & (rd == 1), axis=1, dtype=np.int64)
                    hom_alt[start:stop] = np.sum(called & (rd == 2), axis=1, dtype=np.int64)
        return hets, hom_ref, hom_alt

    @staticmethod
    def _hwe_exact_pvalue_batch(
        obs_hets: np.ndarray,
        obs_hom_ref: np.ndarray,
        obs_hom_alt: np.ndarray,
    ) -> np.ndarray:
        n_snps = int(obs_hets.shape[0])
        p_values = np.full(n_snps, np.nan, dtype=np.float64)
        if n_snps == 0:
            return p_values

        genotypes = obs_hets + obs_hom_ref + obs_hom_alt
        has_calls = genotypes > 0
        if not np.any(has_calls):
            return p_values

        obs_hom_rare = np.minimum(obs_hom_ref, obs_hom_alt)
        rare_copies = 2 * obs_hom_rare + obs_hets

        # Monomorphic (rare_copies == 0) and singleton (rare_copies == 1) have exact p == 1.0
        trivial = has_calls & (rare_copies <= 1)
        p_values[trivial] = 1.0

        nontrivial_idx = np.flatnonzero(has_calls & (rare_copies > 1))
        if nontrivial_idx.size == 0:
            return p_values

        gen_nt = genotypes[nontrivial_idx]
        rc_nt = rare_copies[nontrivial_idx]
        oh_nt = obs_hets[nontrivial_idx]

        max_gen = int(gen_nt.max())
        if max_gen < (1 << 20):
            keys = (gen_nt << 42) | (rc_nt << 21) | oh_nt
            uniq_keys, inverse = np.unique(keys, return_inverse=True)
            u_gen = uniq_keys >> 42
            u_rc = (uniq_keys >> 21) & ((1 << 21) - 1)
            u_oh = uniq_keys & ((1 << 21) - 1)
        else:
            triples = np.column_stack([gen_nt, rc_nt, oh_nt])
            uniq_triples, inverse = np.unique(triples, axis=0, return_inverse=True)
            u_gen = uniq_triples[:, 0]
            u_rc = uniq_triples[:, 1]
            u_oh = uniq_triples[:, 2]

        # Sort unique triples by rare_copies so each batch uses minimal column width
        order = np.argsort(u_rc, kind="mergesort")
        u_gen_s = u_gen[order]
        u_rc_s = u_rc[order]
        u_oh_s = u_oh[order]

        n_uniq = int(u_rc_s.shape[0])
        u_p_sorted = np.empty(n_uniq, dtype=np.float64)

        def _eval_batch(
            b_gen: np.ndarray,
            b_rc: np.ndarray,
            b_oh: np.ndarray,
            full_tails: bool = False,
        ) -> tuple[np.ndarray, bool]:
            b_len = int(b_gen.shape[0])
            mid = (b_rc * (2 * b_gen - b_rc)) // (2 * b_gen)
            mid = mid + ((b_rc & 1) != (mid & 1)).astype(np.int64)

            k_mid = mid >> 1
            k_obs = b_oh >> 1
            k_max = b_rc >> 1
            delta = k_obs - k_mid

            max_down_full = int(k_mid.max())
            max_up_full = int((k_max - k_mid).max())

            # SD(k) <= sqrt(gen)/4; beyond 6*sqrt(gen)+48 (>=24 SDs), relative prob < 1e-120.
            # When obs_hets is far in either tail, extend both tails (including up to 2*|delta|
            # on the opposite side for skewed MAF) and verify boundary decay < 1e-16 * p_obs.
            if not full_tails and (max_down_full > 128 or max_up_full > 128):
                max_gen_val = float(b_gen.max())
                band = int(6.0 * np.sqrt(max_gen_val)) + 48
                max_neg = int(np.max(np.maximum(-delta, 0)))
                max_pos = int(np.max(np.maximum(delta, 0)))
                need_down = max(max_neg, 2 * max_pos) + 64
                need_up = max(max_pos, 2 * max_neg) + 64
                d_steps = min(max_down_full, max(band, need_down))
                u_steps = min(max_up_full, max(band, need_up))
            else:
                d_steps = max_down_full
                u_steps = max_up_full

            hr_mid = ((b_rc - mid) >> 1).astype(np.float64)
            hc_mid = (b_gen - mid).astype(np.float64) - hr_mid
            mid_f = mid.astype(np.float64)

            if d_steps > 0:
                s_d = np.arange(d_steps, dtype=np.float64)[None, :]
                valid_d = s_d < k_mid[:, None]
                h_d = mid_f[:, None] - 2.0 * s_d
                hr_d = hr_mid[:, None] + s_d
                hc_d = hc_mid[:, None] + s_d
                denom_d = 4.0 * (hr_d + 1.0) * (hc_d + 1.0)
                ratio_d = np.where(valid_d, (h_d * (h_d - 1.0)) / np.where(valid_d, denom_d, 1.0), 0.0)
                probs_d = np.cumprod(ratio_d, axis=1)
                sum_d = probs_d.sum(axis=1)
            else:
                valid_d = None
                probs_d = None
                sum_d = np.zeros(b_len, dtype=np.float64)

            if u_steps > 0:
                max_u_per_row = (k_max - k_mid)[:, None]
                s_u = np.arange(u_steps, dtype=np.float64)[None, :]
                valid_u = s_u < max_u_per_row
                h_u = mid_f[:, None] + 2.0 * s_u
                hr_u = hr_mid[:, None] - s_u
                hc_u = hc_mid[:, None] - s_u
                denom_u = (h_u + 2.0) * (h_u + 1.0)
                ratio_u = np.where(valid_u, (4.0 * hr_u * hc_u) / denom_u, 0.0)
                probs_u = np.cumprod(ratio_u, axis=1)
                sum_u = probs_u.sum(axis=1)
            else:
                valid_u = None
                probs_u = None
                sum_u = np.zeros(b_len, dtype=np.float64)

            total = 1.0 + sum_d + sum_u
            inv_total = 1.0 / total
            p_mid = inv_total

            if probs_d is not None:
                probs_d *= inv_total[:, None]
            if probs_u is not None:
                probs_u *= inv_total[:, None]

            p_obs = p_mid.copy()
            neg_rows = np.flatnonzero(delta < 0)
            if neg_rows.size > 0 and probs_d is not None:
                p_obs[neg_rows] = probs_d[neg_rows, -delta[neg_rows] - 1]
            pos_rows = np.flatnonzero(delta > 0)
            if pos_rows.size > 0 and probs_u is not None:
                p_obs[pos_rows] = probs_u[pos_rows, delta[pos_rows] - 1]

            if not full_tails:
                need_full_d = (
                    d_steps < max_down_full
                    and probs_d is not None
                    and valid_d is not None
                    and bool(np.any(valid_d[:, -1] & (probs_d[:, -1] > p_obs * 1e-16)))
                )
                need_full_u = (
                    u_steps < max_up_full
                    and probs_u is not None
                    and valid_u is not None
                    and bool(np.any(valid_u[:, -1] & (probs_u[:, -1] > p_obs * 1e-16)))
                )
                if need_full_d or need_full_u:
                    return p_obs, True

            thr = p_obs * (1.0 + 1e-12)
            p_sum = np.where(p_mid <= thr, p_mid, 0.0)
            if probs_d is not None and valid_d is not None:
                p_sum += np.where(valid_d & (probs_d <= thr[:, None]), probs_d, 0.0).sum(axis=1)
            if probs_u is not None and valid_u is not None:
                p_sum += np.where(valid_u & (probs_u <= thr[:, None]), probs_u, 0.0).sum(axis=1)

            return np.minimum(1.0, p_sum), False

        batch_size = 256
        for b_start in range(0, n_uniq, batch_size):
            b_stop = min(b_start + batch_size, n_uniq)
            b_gen = u_gen_s[b_start:b_stop]
            b_rc = u_rc_s[b_start:b_stop]
            b_oh = u_oh_s[b_start:b_stop]
            p_batch, retry_full = _eval_batch(b_gen, b_rc, b_oh, full_tails=False)
            if retry_full:
                p_batch, _ = _eval_batch(b_gen, b_rc, b_oh, full_tails=True)
            u_p_sorted[b_start:b_stop] = p_batch

        u_p = np.empty(n_uniq, dtype=np.float64)
        u_p[order] = u_p_sorted
        p_values[nontrivial_idx] = u_p[inverse]
        return p_values

    def hwe_pvalue(
        self,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        as_dataframe: bool = False,
    ) -> Any:
        """
        Compute exact Hardy-Weinberg equilibrium p-values per variant.

        HWE is computed from hard-called diploid biallelic genotypes only.
        Missing calls are ignored. The optional ``samples`` argument can be used
        to restrict the calculation to a control-only subset, using sample IDs,
        sample indexes, or a boolean sample mask.

        Args:
            samples (str or array_like, optional):
                Sample IDs, sample indexes, or boolean mask selecting the samples
                used for the HWE test. If None, all samples are used.
            as_dataframe (bool, default=False):
                If True, return a pandas DataFrame.

        Returns:
            NumPy array of HWE p-values, or a DataFrame if ``as_dataframe=True``.
            Variants with no called genotypes in the selected samples return NaN.
        """
        obs_hets, obs_hom_ref, obs_hom_alt = self._hwe_genotype_counts(samples=samples)
        p_values = self._hwe_exact_pvalue_batch(
            obs_hets=obs_hets,
            obs_hom_ref=obs_hom_ref,
            obs_hom_alt=obs_hom_alt,
        )

        return self._format_call_rate_output(
            p_values,
            column="hwe_pvalue",
            as_dataframe=as_dataframe,
        )

    def _prepare_ld_tile_source(
        self,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        *,
        context: str = "LD pruning",
    ):
        if self.calldata_gp is not None:
            dosages = self._ld_dosages(samples=samples)
            n_d_snps, n_d_samples = int(dosages.shape[0]), int(dosages.shape[1])
            return (
                n_d_snps,
                n_d_samples,
                False,
                lambda a, b, s0=0, s1=None: np.ascontiguousarray(
                    dosages[a:b, s0 : (n_d_samples if s1 is None else s1)], dtype=np.float64
                ),
            )

        if self.genotypes is None:
            raise ValueError("SNPObject requires either `genotypes` or `calldata_gp` for dosage-based QC.")

        sample_indexes = self._sample_subset_indices(samples)
        gt = _genotypes_with_missing(self.genotypes)
        if gt.ndim not in (2, 3):
            raise ValueError("'genotypes' must be a 2D or 3D array.")
        if gt.dtype.kind == "c":
            raise ValueError("'genotypes' must contain numeric values.")
        if (gt.ndim == 3 and gt.shape[2] != 2) or (
            self.calldata_ploidy is not None and np.any(self.calldata_ploidy[:, sample_indexes] != 2)
        ):
            dosages = self._ld_dosages(samples=samples)
            n_d_snps, n_d_samples = int(dosages.shape[0]), int(dosages.shape[1])
            return (
                n_d_snps,
                n_d_samples,
                False,
                lambda a, b, s0=0, s1=None: np.ascontiguousarray(
                    dosages[a:b, s0 : (n_d_samples if s1 is None else s1)], dtype=np.float64
                ),
            )

        n_snps = int(gt.shape[0])
        n_sel = int(sample_indexes.shape[0])
        all_samples_inorder = samples is None and n_sel == int(gt.shape[1])

        if gt.dtype.kind not in "biuf":
            dosages = self._ld_dosages(samples=samples)
            n_d_snps, n_d_samples = int(dosages.shape[0]), int(dosages.shape[1])
            return (
                n_d_snps,
                n_d_samples,
                False,
                lambda a, b, s0=0, s1=None: np.ascontiguousarray(
                    dosages[a:b, s0 : (n_d_samples if s1 is None else s1)], dtype=np.float64
                ),
            )

        width_factor = 2 if gt.ndim == 3 else 1
        val_s_step = 32768
        eff_val_cols = min(n_sel, val_s_step) * width_factor
        val_block = max(16, min(2048, (2 * 1024 * 1024) // max(1, eff_val_cols)))

        # Upfront block-wise validation preserving exact error messages with bounded memory
        if n_snps > 0 and n_sel > 0 and gt.dtype != np.bool_:
            for v_start in range(0, n_snps, val_block):
                v_stop = min(v_start + val_block, n_snps)
                for s0 in range(0, n_sel, val_s_step):
                    s1 = min(s0 + val_s_step, n_sel)
                    full_s = s0 == 0 and s1 == n_sel
                    if gt.ndim == 3:
                        if all_samples_inorder:
                            sub = gt[v_start:v_stop] if full_s else gt[v_start:v_stop, s0:s1, :]
                        else:
                            sel_s = sample_indexes if full_s else sample_indexes[s0:s1]
                            sub = gt[v_start:v_stop, sel_s, :]
                        if gt.dtype.kind in "iu":
                            if int(sub.max()) > 1:
                                if gt.dtype.kind == "u":
                                    raise ValueError(f"{context} requires biallelic allele calls encoded as 0/1.")
                                a0 = sub[:, :, 0]
                                a1 = sub[:, :, 1]
                                called = (a0 >= 0) & (a1 >= 0)
                                if np.any(called & ((a0 > 1) | (a1 > 1))):
                                    raise ValueError(f"{context} requires biallelic allele calls encoded as 0/1.")
                        else:
                            sub_f = sub.astype(np.float64, copy=False)
                            a0 = sub_f[:, :, 0]
                            a1 = sub_f[:, :, 1]
                            called = np.isfinite(a0) & (a0 >= 0.0) & np.isfinite(a1) & (a1 >= 0.0)
                            if np.any(called):
                                r0 = np.rint(a0)
                                r1 = np.rint(a1)
                                if not np.all((~called) | ((a0 == r0) & (a1 == r1) & (r0 <= 1.0) & (r1 <= 1.0))):
                                    ca = sub_f[called]
                                    if not np.all(np.isclose(ca, 0) | np.isclose(ca, 1)):
                                        raise ValueError(f"{context} requires biallelic allele calls encoded as 0/1.")
                    else:
                        if all_samples_inorder:
                            sub = gt[v_start:v_stop] if full_s else gt[v_start:v_stop, s0:s1]
                        else:
                            sel_s = sample_indexes if full_s else sample_indexes[s0:s1]
                            sub = gt[v_start:v_stop, sel_s]
                        if gt.dtype.kind in "iu":
                            if int(sub.max()) > 2:
                                raise ValueError(f"{context} requires dosages between 0 and 2.")
                        else:
                            sub_f = sub.astype(np.float64, copy=False)
                            called = np.isfinite(sub_f) & (sub_f >= 0.0)
                            if np.any(called):
                                if np.any(sub_f[called] > 2.0):
                                    raise ValueError(f"{context} requires dosages between 0 and 2.")

        all_hardcall = bool(gt.dtype == np.bool_ or gt.dtype.kind in "iu")

        def extract_tile(
            start: int,
            stop: int,
            s_start: int = 0,
            s_stop: Optional[int] = None,
        ) -> np.ndarray:
            if s_stop is None:
                s_stop = n_sel
            full_s = s_start == 0 and s_stop == n_sel
            cur_n = s_stop - s_start
            if gt.ndim == 3:
                if all_samples_inorder:
                    sub = gt[start:stop] if full_s else gt[start:stop, s_start:s_stop, :]
                else:
                    sel_s = sample_indexes if full_s else sample_indexes[s_start:s_stop]
                    sub = gt[start:stop, sel_s, :]
                if gt.dtype == np.bool_ or gt.dtype.kind == "u":
                    return sub[:, :, 0].astype(np.float64) + sub[:, :, 1].astype(np.float64)
                if gt.dtype.kind == "i":
                    a0 = sub[:, :, 0]
                    a1 = sub[:, :, 1]
                    if sub.size == 0 or int(sub.min()) >= 0:
                        return a0.astype(np.float64) + a1.astype(np.float64)
                    called = (a0 >= 0) & (a1 >= 0)
                    out = np.full((stop - start, cur_n), np.nan, dtype=np.float64)
                    out[called] = a0[called].astype(np.float64) + a1[called].astype(np.float64)
                    return out
                sub_f = sub.astype(np.float64, copy=False)
                a0 = sub_f[:, :, 0]
                a1 = sub_f[:, :, 1]
                called = np.isfinite(a0) & (a0 >= 0.0) & np.isfinite(a1) & (a1 >= 0.0)
                if np.all(called):
                    return a0 + a1
                out = np.full((stop - start, cur_n), np.nan, dtype=np.float64)
                out[called] = a0[called] + a1[called]
                return out

            if all_samples_inorder:
                sub = gt[start:stop] if full_s else gt[start:stop, s_start:s_stop]
            else:
                sel_s = sample_indexes if full_s else sample_indexes[s_start:s_stop]
                sub = gt[start:stop, sel_s]
            if gt.dtype == np.bool_ or gt.dtype.kind == "u":
                return np.ascontiguousarray(sub, dtype=np.float64)
            if gt.dtype.kind == "i":
                if sub.size == 0 or int(sub.min()) >= 0:
                    return np.ascontiguousarray(sub, dtype=np.float64)
                out = sub.astype(np.float64)
                out[sub < 0] = np.nan
                return out
            out = np.array(sub, dtype=np.float64, copy=True, order="C")
            invalid = ~(np.isfinite(out) & (out >= 0.0))
            if np.any(invalid):
                out[invalid] = np.nan
            return out

        return n_snps, n_sel, all_hardcall, extract_tile

    def ld_prune_mask(
        self,
        window_size: int = 50,
        step_size: int = 5,
        r2_threshold: float = 0.2,
        samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
        min_samples: int = 3,
    ) -> np.ndarray:
        """
        Build a greedy LD-pruning mask using sliding windows and pairwise r-squared.

        Variants are processed in their current order. Within each window, the
        earlier variant is kept and later variants with pairwise r-squared greater
        than ``r2_threshold`` are removed. Windows advance by ``step_size`` and
        previously removed variants stay removed.

        Args:
            window_size (int, default=50):
                Number of variants per sliding window. Must be at least 2.
            step_size (int, default=5):
                Number of variants to advance the window each step. Must be at least 1.
            r2_threshold (float, default=0.2):
                Pairwise LD r-squared threshold. Must be between 0 and 1.
            samples (str or array_like, optional):
                Sample IDs, sample indexes, or boolean mask selecting samples used
                to estimate LD. If None, all samples are used.
            min_samples (int, default=3):
                Minimum number of pairwise non-missing samples needed to compute r-squared.

        Returns:
            np.ndarray:
                Boolean mask aligned to variants, where True indicates retained variants.
        """
        window_size = self._validate_integer_parameter("window_size", window_size, 2)
        step_size = self._validate_integer_parameter("step_size", step_size, 1)
        min_samples = self._validate_integer_parameter("min_samples", min_samples, 2)
        threshold = self._validate_probability_threshold("r2_threshold", r2_threshold)

        n_snps, n_samples, all_hardcall, extract_tile = self._prepare_ld_tile_source(samples=samples)
        keep = np.ones(n_snps, dtype=bool)
        if n_snps < 2 or n_samples < min_samples:
            return keep

        # Keep variant tile height fixed so sliding-window overlap is amortized;
        # memory at large n_samples (and large window_size) is bounded below by
        # streaming sample chunks of at most max_chunk_elems float64 values.
        tile_rows = 256 if window_size <= 512 else 64
        max_chunk_elems = 1_048_576  # 8 MiB per float64 chunk (~48 MiB peak working set)
        boundary_tol = 1e-9
        eps = 2.220446049250313e-16
        u_eps = (4.0 * float(n_samples) + 64.0) * eps

        for t_start in range(0, n_snps - 1, tile_rows):
            t_stop = min(t_start + tile_rows, n_snps - 1)
            if not np.any(keep[t_start:t_stop]):
                continue

            row_indices = np.arange(t_start, t_stop, dtype=np.int64)
            win_starts = (row_indices // step_size) * step_size
            in_win = row_indices < (win_starts + window_size)
            reaches = np.where(in_win, np.minimum(win_starts + window_size, n_snps), row_indices)
            has_targets = keep[t_start:t_stop] & (reaches > (row_indices + 1))
            if not np.any(has_targets):
                continue
            r_cnt = int(np.flatnonzero(has_targets)[-1]) + 1
            reaches = reaches[:r_cnt]
            col_stop = int(reaches.max())
            c_cnt = col_stop - t_start

            r_grid = np.arange(r_cnt, dtype=np.int64)[:, None]
            c_grid = np.arange(c_cnt, dtype=np.int64)[None, :]
            active_pair_mask = (c_grid > r_grid) & (c_grid < (reaches - t_start)[:, None])

            if c_cnt * n_samples <= max_chunk_elems:
                x_b = extract_tile(t_start, col_stop)
                x_a = x_b[:r_cnt]
                has_missing = bool(np.isnan(x_b).any())
                if not has_missing:
                    hc_b = (
                        np.ones(c_cnt, dtype=bool)
                        if all_hardcall
                        else np.all((x_b == 0.0) | (x_b == 1.0) | (x_b == 2.0), axis=1)
                    )
                    mean_b = x_b.mean(axis=1, keepdims=True)
                    z_b = x_b - mean_b
                    ss_b = np.einsum("ij,ij->i", z_b, z_b)
                    p_xy = z_b[:r_cnt] @ z_b.T
                else:
                    m_bool = np.isfinite(x_b)
                    hc_b = (
                        np.ones(c_cnt, dtype=bool)
                        if all_hardcall
                        else np.all((~m_bool) | (x_b == 0.0) | (x_b == 1.0) | (x_b == 2.0), axis=1)
                    )
                    m_b = m_bool.astype(np.float64)
                    cnt_b = m_b.sum(axis=1)
                    raw_b = np.where(m_bool, x_b, 0.0)
                    mean_b = np.where(cnt_b > 0.0, raw_b.sum(axis=1) / np.maximum(cnt_b, 1.0), 0.0)
                    z_b = np.where(m_bool, x_b - mean_b[:, None], 0.0)
                    z2_b = z_b * z_b

                    m_a = m_b[:r_cnt]
                    z_a = z_b[:r_cnt]
                    z2_a = z2_b[:r_cnt]

                    u_stack = np.vstack([m_a, z_a, z2_a]) @ m_b.T
                    v_stack = m_a @ np.vstack([z_b, z2_b]).T
                    p_xy = z_a @ z_b.T
            else:
                x_b = None
                x_a = None
                s_block = max(256, max_chunk_elems // max(1, c_cnt))
                sum_b = np.zeros(c_cnt, dtype=np.float64)
                cnt_b = np.zeros(c_cnt, dtype=np.float64)
                hc_b = np.ones(c_cnt, dtype=bool)
                has_missing = False

                for s0 in range(0, n_samples, s_block):
                    s1 = min(s0 + s_block, n_samples)
                    xb = extract_tile(t_start, col_stop, s0, s1)
                    if np.isnan(xb).any():
                        has_missing = True
                        mb = np.isfinite(xb)
                        if not all_hardcall:
                            hc_b &= np.all((~mb) | (xb == 0.0) | (xb == 1.0) | (xb == 2.0), axis=1)
                        cnt_b += mb.sum(axis=1, dtype=np.float64)
                        sum_b += np.where(mb, xb, 0.0).sum(axis=1)
                    else:
                        if not all_hardcall:
                            hc_b &= np.all((xb == 0.0) | (xb == 1.0) | (xb == 2.0), axis=1)
                        cnt_b += float(s1 - s0)
                        sum_b += xb.sum(axis=1)

                mean_b = np.where(cnt_b > 0.0, sum_b / np.maximum(cnt_b, 1.0), 0.0)

                if not has_missing:
                    ss_b = np.zeros(c_cnt, dtype=np.float64)
                    p_xy = np.zeros((r_cnt, c_cnt), dtype=np.float64)
                    mean_col = mean_b[:, None]
                    for s0 in range(0, n_samples, s_block):
                        s1 = min(s0 + s_block, n_samples)
                        xb = extract_tile(t_start, col_stop, s0, s1)
                        zb = xb - mean_col
                        ss_b += np.einsum("ij,ij->i", zb, zb)
                        p_xy += zb[:r_cnt] @ zb.T
                else:
                    u_stack = np.zeros((3 * r_cnt, c_cnt), dtype=np.float64)
                    v_stack = np.zeros((r_cnt, 2 * c_cnt), dtype=np.float64)
                    p_xy = np.zeros((r_cnt, c_cnt), dtype=np.float64)
                    mean_col = mean_b[:, None]
                    for s0 in range(0, n_samples, s_block):
                        s1 = min(s0 + s_block, n_samples)
                        xb = extract_tile(t_start, col_stop, s0, s1)
                        m_bool = np.isfinite(xb)
                        mb = m_bool.astype(np.float64)
                        zb = np.where(m_bool, xb - mean_col, 0.0)
                        z2b = zb * zb
                        ma = mb[:r_cnt]
                        za = zb[:r_cnt]
                        z2a = z2b[:r_cnt]
                        u_stack += np.vstack([ma, za, z2a]) @ mb.T
                        v_stack += ma @ np.vstack([zb, z2b]).T
                        p_xy += za @ zb.T

            hc_a = hc_b[:r_cnt, None]
            hc_c = hc_b[None, :]

            if not has_missing:
                ss_a = ss_b[:r_cnt]
                known_zero_var = (hc_a & (ss_a[:, None] < 0.25)) | (hc_c & (ss_b[None, :] < 0.25))
                denom = ss_a[:, None] * ss_b[None, :]
                valid_pair = (~known_zero_var) & (denom > 0.0)
                safe_denom = np.where(valid_pair, denom, 1.0)
                r2_mat = np.where(valid_pair, np.minimum(1.0, (p_xy * p_xy) / safe_denom), np.nan)

                min_var_floor = 256.0 * float(n_samples) * (eps * eps)
                ill_cond = (
                    active_pair_mask
                    & (~known_zero_var)
                    & (((~hc_a) & (ss_a[:, None] <= min_var_floor)) | ((~hc_c) & (ss_b[None, :] <= min_var_floor)))
                )
                safe_ssx = np.where(valid_pair, ss_a[:, None], 1.0)
                safe_ssy = np.where(valid_pair, ss_b[None, :], 1.0)
                quant_err = (
                    32.0
                    * eps
                    * np.sqrt(float(n_samples))
                    * (1.0 / np.sqrt(safe_ssx) + 1.0 / np.sqrt(safe_ssy))
                )
                err_bound = np.maximum(boundary_tol, 16.0 * u_eps + quant_err)
                near_thr = active_pair_mask & valid_pair & (np.abs(r2_mat - threshold) <= err_bound)
                recheck_mask = ill_cond | near_thr
            else:
                n_mat = u_stack[:r_cnt]
                s_x = u_stack[r_cnt : 2 * r_cnt]
                q_x = u_stack[2 * r_cnt :]
                s_y = v_stack[:, :c_cnt]
                q_y = v_stack[:, c_cnt:]

                enough = n_mat >= min_samples
                inv_n = np.where(enough, 1.0 / np.maximum(n_mat, 1.0), 0.0)
                ssx = q_x - s_x * s_x * inv_n
                ssy = q_y - s_y * s_y * inv_n
                cov = p_xy - s_x * s_y * inv_n

                known_zero_var = enough & ((hc_a & (ssx < 0.25)) | (hc_c & (ssy < 0.25)))
                denom = ssx * ssy
                valid_pair = enough & (~known_zero_var) & (ssx > 0.0) & (ssy > 0.0) & (denom > 0.0)
                safe_denom = np.where(valid_pair, denom, 1.0)
                r2_mat = np.where(valid_pair, np.minimum(1.0, (cov * cov) / safe_denom), np.nan)

                min_var_floor = 256.0 * np.maximum(n_mat, 1.0) * (eps * eps)
                ill_cond = (
                    active_pair_mask
                    & enough
                    & (~known_zero_var)
                    & (
                        ((~hc_a) & (ssx <= np.maximum(min_var_floor, 64.0 * u_eps * np.maximum(q_x, 0.0))))
                        | ((~hc_c) & (ssy <= np.maximum(min_var_floor, 64.0 * u_eps * np.maximum(q_y, 0.0))))
                    )
                )
                safe_ssx = np.where(valid_pair, ssx, 1.0)
                safe_ssy = np.where(valid_pair, ssy, 1.0)
                kx = np.where(valid_pair, np.maximum(q_x, 0.0) / safe_ssx, 1.0)
                ky = np.where(valid_pair, np.maximum(q_y, 0.0) / safe_ssy, 1.0)
                quant_err = (
                    32.0
                    * eps
                    * np.sqrt(np.maximum(n_mat, 1.0))
                    * (1.0 / np.sqrt(safe_ssx) + 1.0 / np.sqrt(safe_ssy))
                )
                cancel_err = 8.0 * u_eps * (kx + ky + np.sqrt(kx * ky)) + 4.0 * (u_eps * u_eps) * (kx * ky)
                err_bound = np.maximum(boundary_tol, quant_err + cancel_err)
                near_thr = active_pair_mask & valid_pair & (np.abs(r2_mat - threshold) <= err_bound)
                recheck_mask = ill_cond | near_thr

            if np.any(recheck_mask):
                rr, cc = np.nonzero(recheck_mask)
                if x_b is not None and x_a is not None:
                    for r_idx, c_idx in zip(rr.tolist(), cc.tolist()):
                        r2_mat[r_idx, c_idx] = self._pairwise_r2_ignore_missing(
                            x_a[r_idx],
                            x_b[c_idx],
                            min_samples=min_samples,
                        )
                else:
                    max_cached_rows = max(4, (4 * max_chunk_elems) // max(1, n_samples))  # ~32 MiB budget (4-row min)
                    row_cache: dict[int, np.ndarray] = {}
                    for r_idx, c_idx in zip(rr.tolist(), cc.tolist()):
                        row_r = row_cache.get(r_idx)
                        if row_r is None:
                            if len(row_cache) >= max_cached_rows:
                                row_cache.clear()
                            row_r = extract_tile(t_start + r_idx, t_start + r_idx + 1)[0]
                            row_cache[r_idx] = row_r
                        row_c = row_cache.get(c_idx)
                        if row_c is None:
                            if len(row_cache) >= max_cached_rows:
                                row_cache.clear()
                                row_cache[r_idx] = row_r
                            row_c = extract_tile(t_start + c_idx, t_start + c_idx + 1)[0]
                            row_cache[c_idx] = row_c
                        r2_mat[r_idx, c_idx] = self._pairwise_r2_ignore_missing(
                            row_r,
                            row_c,
                            min_samples=min_samples,
                        )

            prune_mat = np.isfinite(r2_mat) & (r2_mat > threshold)
            reaches_list = reaches.tolist()
            for r_idx in range(r_cnt):
                global_i = t_start + r_idx
                if not keep[global_i]:
                    continue
                reach_end = reaches_list[r_idx]
                if reach_end > global_i + 1:
                    keep[global_i + 1 : reach_end] &= ~prune_mat[r_idx, r_idx + 1 : reach_end - t_start]

        return keep

    def filter_variants(
            self,
            chrom: Optional[Union[str, Sequence[str], np.ndarray, None]] = None,
            pos: Optional[Union[int, Sequence[int], np.ndarray, None]] = None,
            indexes: Optional[Union[int, Sequence[int], np.ndarray, None]] = None,
            mask: Optional[Union[Sequence[bool], np.ndarray, None]] = None,
            include: bool = True,
            inplace: bool = False
        ) -> Optional['SNPObject']:
        """
        Filter variants based on chromosome names, variant positions, indexes, or a boolean mask.

        This method updates the `genotypes`, `variants_ref`, `variants_alt`,
        `variants_chrom`, `variants_filter_pass`, `variants_id`, `variants_pos`,
        `variants_qual`, and `lai` attributes to include or exclude the specified variants. The filtering
        criteria can be based on chromosome names, variant positions, or indexes. If multiple
        criteria are provided, their union is used for filtering. The order of the variants is preserved.

        Negative indexes are supported and follow
        [NumPy's indexing conventions](https://numpy.org/doc/stable/user/basics.indexing.html).

        Args:
            chrom (str or array_like of str, optional):
                Chromosome(s) to filter variants by. Can be a single chromosome as a string or a sequence
                of chromosomes. If both `chrom` and `pos` are provided, they must either have matching lengths
                (pairing each chromosome with a position) or `chrom` should be a single value that applies to
                all positions in `pos`. Default is None.
            pos (int or array_like of int, optional):
                Position(s) to filter variants by. Can be a single position as an integer or a sequence of positions.
                If `chrom` is also provided, `pos` should either match `chrom` in length or `chrom` should be a
                single value. Default is None.
            indexes (int or array_like of int, optional):
                Index(es) of the variants to include or exclude. Can be a single index or a sequence
                of indexes. Negative indexes are supported. Default is None.
            mask (array_like of bool, optional):
                Boolean mask aligned to the SNP axis. If provided with other criteria, the union of all
                selected variants is used before applying ``include``.
            include (bool, default=True):
                If True, includes only the specified variants. If False, excludes the specified
                variants. Default is True.
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with the variants
                filtered. Default is False.

        Returns:
            Optional[SNPObject]:
                A new `SNPObject` with the specified variants filtered if `inplace=False`.
                If `inplace=True`, modifies `self` in place and returns None.
        """
        if chrom is None and pos is None and indexes is None and mask is None:
            raise ValueError("At least one of 'chrom', 'pos', 'indexes', or 'mask' must be provided.")

        n_snps = self.n_snps

        # Convert inputs to arrays for consistency
        chrom = np.atleast_1d(chrom) if chrom is not None else None
        pos = np.atleast_1d(pos) if pos is not None else None
        indexes = np.atleast_1d(indexes) if indexes is not None else None

        # Validate chrom and pos lengths if both are provided
        if chrom is not None and pos is not None:
            if len(chrom) != len(pos) and len(chrom) > 1:
                raise ValueError(
                    "When both 'chrom' and 'pos' are provided, they must either be of the same length "
                    "or 'chrom' must be a single value."
                )

        # Create a mask for chromosome and position filtering
        mask_combined = np.zeros(n_snps, dtype=bool)
        if chrom is not None and pos is not None:
            if len(chrom) == 1:
                # Apply single chromosome to all positions in `pos`
                mask_combined = (self['variants_chrom'] == chrom[0]) & np.isin(self['variants_pos'], pos)
            else:
                # Vectorized pair matching for chrom and pos
                query_pairs = np.array(
                    list(zip(chrom, pos)),
                    dtype=[
                        ('chrom', self['variants_chrom'].dtype),
                        ('pos', self['variants_pos'].dtype)
                    ]
                )
                data_pairs = np.array(
                    list(zip(self['variants_chrom'], self['variants_pos'])),
                    dtype=[
                        ('chrom', self['variants_chrom'].dtype),
                        ('pos', self['variants_pos'].dtype)
                    ]
                )
                mask_combined = np.isin(data_pairs, query_pairs)

        elif chrom is not None:
            # Only chromosome filtering
            mask_combined = np.isin(self['variants_chrom'], chrom)
        elif pos is not None:
            # Only position filtering
            mask_combined = np.isin(self['variants_pos'], pos)

        # Create mask based on indexes if provided
        if indexes is not None:
            # Validate indexes, allowing negative indexes
            out_of_bounds_indexes = indexes[(indexes < -n_snps) | (indexes >= n_snps)]
            if out_of_bounds_indexes.size > 0:
                raise ValueError(f"One or more sample indexes are out of bounds.")

            # Handle negative indexes and check for out-of-bounds indexes
            adjusted_indexes = np.mod(indexes, n_snps)

            # Create mask for specified indexes
            mask_indexes = np.zeros(n_snps, dtype=bool)
            mask_indexes[adjusted_indexes] = True

            # Combine with `chrom` and `pos` mask using logical OR (union of all specified criteria)
            mask_combined = mask_combined | mask_indexes

        if mask is not None:
            mask_array = np.asarray(mask, dtype=bool).ravel()
            if mask_array.shape[0] != n_snps:
                raise ValueError(
                    f"'mask' must have length equal to the number of SNPs ({n_snps}); "
                    f"got {mask_array.shape[0]}."
                )
            mask_combined = mask_combined | mask_array

        # Invert mask if `include` is False
        if not include:
            mask_combined = ~mask_combined

        # Define keys to filter
        keys = [
            'genotypes', 'variants_ref', 'variants_alt', 'variants_chrom', 'variants_cm', 'variants_filter_pass',
            'variants_id', 'variants_pos', 'variants_qual', 'variants_info', 'calldata_lai', 'calldata_gp', 'calldata_ploidy'
        ]

        # Apply filtering based on inplace parameter
        def _apply_mask(snpobj: SNPObject) -> None:
            for key in keys:
                val = snpobj[key]
                if val is None:
                    continue
                arr = np.asanyarray(val)
                if arr.shape[0] != n_snps:
                    # VCF (and similar) readers use length-0 arrays as placeholders when a column
                    # was not loaded; those are not aligned to the SNP axis.
                    if arr.shape[0] == 0 and n_snps > 0:
                        snpobj[key] = None
                        continue
                    raise ValueError(
                        f"Cannot filter '{key}': length along SNP axis is {arr.shape[0]}, expected {n_snps}."
                    )
                if arr.ndim > 1:
                    snpobj[key] = arr[mask_combined, ...]
                else:
                    snpobj[key] = arr[mask_combined]

        if inplace:
            _apply_mask(self)
            return None

        snpobj = self.copy()
        _apply_mask(snpobj)
        return snpobj

    def filter_biallelic_variants(
            self,
            snv_only: bool = True,
            inplace: bool = False,
        ) -> Optional['SNPObject']:
        """
        Keep variants with exactly one alternate allele.

        Args:
            snv_only (bool, default=True):
                If True, also require REF and ALT to be single-base alleles.
            inplace (bool, default=False):
                If True, modifies ``self`` in place. If False, returns a filtered copy.

        Returns:
            Optional[SNPObject]:
                A filtered SNPObject if ``inplace=False``; otherwise modifies ``self`` and returns None.
        """
        if self.variants_ref is None or self.variants_alt is None:
            raise ValueError("'variants_ref' and 'variants_alt' are required to filter biallelic variants.")

        ref = np.asarray(self.variants_ref).astype(str)
        alt = np.asarray(self.variants_alt).astype(str)
        mask = (
            (ref != "")
            & (alt != "")
            & (ref != ".")
            & (alt != ".")
            & (np.char.find(alt, ",") < 0)
        )
        if snv_only:
            mask = mask & (np.char.str_len(ref) == 1) & (np.char.str_len(alt) == 1)
        return self.filter_variants(mask=mask, include=True, inplace=inplace)

    def filter_complete_genotypes(self, inplace: bool = False) -> Optional['SNPObject']:
        """
        Keep variants with no missing genotype calls across all samples.

        Masked, negative and non-finite genotype entries are missing.
        """
        called = self._called_genotype_mask()
        mask = np.all(called, axis=1)
        return self.filter_variants(mask=mask, include=True, inplace=inplace)

    def filter_variable_genotypes(self, inplace: bool = False) -> Optional['SNPObject']:
        """
        Keep variants with at least two observed genotype values among called samples.

        This filters on genotype variability, not allele polymorphism. For example,
        a site where every called sample is heterozygous has one observed genotype
        value and is therefore removed. Phase order is ignored when comparing
        phased allele calls. Recorded haploid calls are compared on a diploid
        scale, so a haploid ALT matches ALT/ALT and differs from REF/ALT.
        """
        source = self._with_probability_calls()
        if source.genotypes is None:
            raise ValueError("Genotype data `genotypes` is None.")
        gt = _genotypes_with_missing(source.genotypes)
        called = source._called_genotype_mask(gt)

        mask = np.zeros(gt.shape[0], dtype=bool)
        for i in range(gt.shape[0]):
            observed = gt[i, called[i]]
            if source.calldata_ploidy is not None:
                haploid = source.calldata_ploidy[i, called[i]] == 1
                if gt.ndim == 3 and gt.shape[2] == 2:
                    observed[haploid, 1] = observed[haploid, 0]
                elif gt.ndim == 2 and haploid.any():
                    observed = np.where(haploid, 2 * observed, observed)
            if gt.ndim == 3:
                observed = np.sort(observed, axis=1)
                mask[i] = np.unique(observed, axis=0).shape[0] >= 2
            else:
                mask[i] = np.unique(observed).size >= 2
        return self.filter_variants(mask=mask, include=True, inplace=inplace)

    def filter_variants_by_call_rate(
            self,
            min_call_rate: float = 0.98,
            include: bool = True,
            inplace: bool = False,
        ) -> Optional['SNPObject']:
        """
        Filter variants by genotype call rate.

        Args:
            min_call_rate (float, default=0.98):
                Minimum fraction of samples with non-missing genotype calls.
                Must be between 0 and 1.
            include (bool, default=True):
                If True, keeps variants with call rate greater than or equal to
                ``min_call_rate``. If False, excludes those variants.
            inplace (bool, default=False):
                If True, modifies ``self`` in place. If False, returns a filtered copy.

        Returns:
            Optional[SNPObject]:
                A filtered SNPObject if ``inplace=False``; otherwise modifies ``self`` and returns None.
        """
        threshold = self._validate_call_rate_threshold(min_call_rate)
        call_rate = np.asarray(self.variant_call_rate(), dtype=float).ravel()
        mask = np.isfinite(call_rate) & (call_rate >= threshold)
        return self.filter_variants(mask=mask, include=include, inplace=inplace)

    def filter_samples_by_call_rate(
            self,
            min_call_rate: float = 0.98,
            include: bool = True,
            inplace: bool = False,
        ) -> Optional['SNPObject']:
        """
        Filter samples by genotype call rate.

        Args:
            min_call_rate (float, default=0.98):
                Minimum fraction of variants with non-missing genotype calls.
                Must be between 0 and 1.
            include (bool, default=True):
                If True, keeps samples with call rate greater than or equal to
                ``min_call_rate``. If False, excludes those samples.
            inplace (bool, default=False):
                If True, modifies ``self`` in place. If False, returns a filtered copy.

        Returns:
            Optional[SNPObject]:
                A filtered SNPObject if ``inplace=False``; otherwise modifies ``self`` and returns None.
        """
        threshold = self._validate_call_rate_threshold(min_call_rate)
        call_rate = np.asarray(self.sample_call_rate(), dtype=float).ravel()
        mask = np.isfinite(call_rate) & (call_rate >= threshold)
        indexes = np.where(mask)[0]
        return self.filter_samples(indexes=indexes, include=include, inplace=inplace)

    def filter_duplicate_samples(
            self,
            keep: Union[str, bool] = "first",
            ignore_missing: bool = True,
            inplace: bool = False,
        ) -> Optional['SNPObject']:
        """
        Remove duplicate sample IDs.

        Args:
            keep ({"first", "last", False}, default="first"):
                Which sample in each duplicate ID group to keep. False removes
                every sample belonging to a duplicate group.
            ignore_missing (bool, default=True):
                If True, empty strings and ``"."`` are not considered duplicate
                sample IDs.
            inplace (bool, default=False):
                If True, modifies ``self`` in place. If False, returns a
                filtered copy.

        Returns:
            Optional[SNPObject]:
                A filtered SNPObject if ``inplace=False``; otherwise modifies
                ``self`` and returns None.
        """
        duplicate_mask = np.asarray(
            self.duplicate_sample_ids(
                keep=keep,
                ignore_missing=ignore_missing,
            ),
            dtype=bool,
        )
        return self.filter_samples(
            indexes=np.flatnonzero(duplicate_mask),
            include=False,
            inplace=inplace,
        )

    def filter_duplicate_variants(
            self,
            by: str = "id",
            fields: Union[str, Sequence[str]] = ("chrom", "pos", "ref", "alt"),
            keep: Union[str, bool] = "first",
            ignore_missing: bool = True,
            inplace: bool = False,
        ) -> Optional['SNPObject']:
        """
        Remove duplicate variants by ID or coordinate key.

        Args:
            by (str, default="id"):
                Duplicate key to use: ``"id"`` or ``"coordinates"``.
            fields (str or sequence of str, default=("chrom", "pos", "ref", "alt")):
                Coordinate fields used when ``by="coordinates"``.
            keep ({"first", "last", False}, default="first"):
                Which variant in each duplicate group to keep. False removes
                every variant belonging to a duplicate group.
            ignore_missing (bool, default=True):
                If True, rows with missing key fields are not considered
                duplicates.
            inplace (bool, default=False):
                If True, modifies ``self`` in place. If False, returns a
                filtered copy.

        Returns:
            Optional[SNPObject]:
                A filtered SNPObject if ``inplace=False``; otherwise modifies
                ``self`` and returns None.
        """
        by = self._validate_duplicate_variant_by(by)
        if by == "id":
            duplicate_mask = self.duplicate_variant_ids(
                keep=keep,
                ignore_missing=ignore_missing,
            )
        else:
            duplicate_mask = self.duplicate_variant_coordinates(
                fields=fields,
                keep=keep,
                ignore_missing=ignore_missing,
            )
        return self.filter_variants(
            indexes=np.flatnonzero(np.asarray(duplicate_mask, dtype=bool)),
            include=False,
            inplace=inplace,
        )

    def filter_differential_missingness(
            self,
            groups: Any,
            min_p: float = 1e-5,
            samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
            test: str = "auto",
            min_expected: float = 5.0,
            group_column: Optional[str] = None,
            include: bool = True,
            inplace: bool = False,
        ) -> Optional['SNPObject']:
        """
        Filter variants by differential missingness p-value.

        Args:
            groups:
                Group labels passed to :meth:`differential_missingness`.
            min_p (float, default=1e-5):
                Minimum differential missingness p-value. Must be between 0
                and 1. Variants below this threshold show evidence that
                missingness differs by group.
            samples (str or array_like, optional):
                Optional sample IDs, sample indexes, or boolean mask selecting
                samples used for the test.
            test (str, default="auto"):
                Statistical test passed to :meth:`differential_missingness`.
            min_expected (float, default=5.0):
                Expected cell-count cutoff used by ``test="auto"``.
            group_column (str, optional):
                Column name to use when ``groups`` contains multiple columns.
            include (bool, default=True):
                If True, keeps variants with p-value greater than or equal to
                ``min_p``. If False, excludes those variants.
            inplace (bool, default=False):
                If True, modifies ``self`` in place. If False, returns a
                filtered copy.

        Returns:
            Optional[SNPObject]:
                A filtered SNPObject if ``inplace=False``; otherwise modifies
                ``self`` and returns None.
        """
        threshold = self._validate_probability_threshold("min_p", min_p)
        p_values = np.asarray(
            self.differential_missingness(
                groups,
                samples=samples,
                test=test,
                min_expected=min_expected,
                group_column=group_column,
            ),
            dtype=float,
        ).ravel()
        mask = np.isfinite(p_values) & (p_values >= threshold)
        return self.filter_variants(mask=mask, include=include, inplace=inplace)

    def filter_imputation_quality(
            self,
            min_r2: float = 0.8,
            source: str = "auto",
            info_keys: Optional[Union[str, Sequence[str]]] = None,
            include: bool = True,
            inplace: bool = False,
        ) -> Optional['SNPObject']:
        """
        Filter variants by imputation quality R2/INFO.

        Args:
            min_r2 (float, default=0.8):
                Minimum imputation quality value. Must be between 0 and 1.
            source (str, default="auto"):
                Source used by :meth:`imputation_r2`: ``"auto"``, ``"info"``,
                ``"gp"``, or ``"dosage"``.
            info_keys (str or sequence of str, optional):
                INFO field keys to search when extracting values from
                ``variants_info``.
            include (bool, default=True):
                If True, keeps variants with imputation quality greater than or
                equal to ``min_r2``. If False, excludes those variants.
            inplace (bool, default=False):
                If True, modifies ``self`` in place. If False, returns a filtered copy.

        Returns:
            Optional[SNPObject]:
                A filtered SNPObject if ``inplace=False``; otherwise modifies ``self`` and returns None.
        """
        threshold = self._validate_probability_threshold("min_r2", min_r2)
        r2 = np.asarray(
            self.imputation_r2(source=source, info_keys=info_keys),
            dtype=float,
        ).ravel()
        mask = np.isfinite(r2) & (r2 >= threshold)
        return self.filter_variants(mask=mask, include=include, inplace=inplace)

    def filter_hwe(
            self,
            min_p: float = 1e-6,
            samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
            include: bool = True,
            inplace: bool = False,
        ) -> Optional['SNPObject']:
        """
        Filter variants by exact Hardy-Weinberg equilibrium p-value.

        Args:
            min_p (float, default=1e-6):
                Minimum HWE p-value. Must be between 0 and 1.
            samples (str or array_like, optional):
                Sample IDs, sample indexes, or boolean mask selecting the samples
                used for the HWE test. This is intended for control-only HWE QC
                in case-control GWAS.
            include (bool, default=True):
                If True, keeps variants with HWE p-value greater than or equal to
                ``min_p``. If False, excludes those variants.
            inplace (bool, default=False):
                If True, modifies ``self`` in place. If False, returns a filtered copy.

        Returns:
            Optional[SNPObject]:
                A filtered SNPObject if ``inplace=False``; otherwise modifies ``self`` and returns None.
        """
        threshold = self._validate_probability_threshold("min_p", min_p)
        p_values = np.asarray(self.hwe_pvalue(samples=samples), dtype=float).ravel()
        mask = np.isfinite(p_values) & (p_values >= threshold)
        return self.filter_variants(mask=mask, include=include, inplace=inplace)

    def filter_ld_pruned(
            self,
            window_size: int = 50,
            step_size: int = 5,
            r2_threshold: float = 0.2,
            samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
            min_samples: int = 3,
            include: bool = True,
            inplace: bool = False,
        ) -> Optional['SNPObject']:
        """
        Filter variants using greedy sliding-window LD pruning.

        Args:
            window_size (int, default=50):
                Number of variants per sliding window. Must be at least 2.
            step_size (int, default=5):
                Number of variants to advance the window each step. Must be at least 1.
            r2_threshold (float, default=0.2):
                Pairwise LD r-squared threshold. Must be between 0 and 1.
            samples (str or array_like, optional):
                Sample IDs, sample indexes, or boolean mask selecting samples used
                to estimate LD. If None, all samples are used.
            min_samples (int, default=3):
                Minimum number of pairwise non-missing samples needed to compute r-squared.
            include (bool, default=True):
                If True, keeps retained variants. If False, excludes retained variants.
            inplace (bool, default=False):
                If True, modifies ``self`` in place. If False, returns a filtered copy.

        Returns:
            Optional[SNPObject]:
                A filtered SNPObject if ``inplace=False``; otherwise modifies ``self`` and returns None.
        """
        mask = self.ld_prune_mask(
            window_size=window_size,
            step_size=step_size,
            r2_threshold=r2_threshold,
            samples=samples,
            min_samples=min_samples,
        )
        return self.filter_variants(mask=mask, include=include, inplace=inplace)

    def ld_prune(
            self,
            window_size: int = 50,
            step_size: int = 5,
            r2_threshold: float = 0.2,
            samples: Optional[Union[str, Sequence[str], np.ndarray]] = None,
            min_samples: int = 3,
            inplace: bool = False,
        ) -> Optional['SNPObject']:
        """
        Alias for :meth:`filter_ld_pruned`.
        """
        return self.filter_ld_pruned(
            window_size=window_size,
            step_size=step_size,
            r2_threshold=r2_threshold,
            samples=samples,
            min_samples=min_samples,
            include=True,
            inplace=inplace,
        )

    def filter_maf(
            self,
            maf: float = 0.01,
            include: bool = True,
            inplace: bool = False,
        ) -> Optional['SNPObject']:
        """
        Filter variants by minor allele frequency.

        The frequency is computed from observed allele calls only; missing calls
        do not contribute to the denominator.

        Args:
            maf (float, default=0.01):
                Minor allele frequency threshold. Must be between 0 and 0.5.
            include (bool, default=True):
                If True, keeps variants with minor allele frequency greater than
                or equal to ``maf``. If False, excludes those variants.
            inplace (bool, default=False):
                If True, modifies ``self`` in place. If False, returns a filtered copy.

        Returns:
            Optional[SNPObject]:
                A filtered SNPObject if ``inplace=False``; otherwise modifies ``self`` and returns None.
        """
        try:
            threshold = float(maf)
        except (TypeError, ValueError) as exc:
            raise ValueError("'maf' must be a numeric value between 0 and 0.5.") from exc
        if not 0 <= threshold <= 0.5:
            raise ValueError("'maf' must be between 0 and 0.5.")

        minor_af = np.asarray(self.maf(), dtype=float).ravel()
        mask = np.isfinite(minor_af) & (minor_af >= threshold)
        return self.filter_variants(mask=mask, include=include, inplace=inplace)

    def filter_mac(
            self,
            mac: Union[int, float] = 20,
            include: bool = True,
            inplace: bool = False,
        ) -> Optional['SNPObject']:
        """
        Filter variants by minor allele count.

        The count is computed from observed allele calls only; missing calls do
        not contribute to the denominator.

        Args:
            mac (int or float, default=20):
                Minor allele count threshold. Must be non-negative.
            include (bool, default=True):
                If True, keeps variants with minor allele count greater than or
                equal to ``mac``. If False, excludes those variants.
            inplace (bool, default=False):
                If True, modifies ``self`` in place. If False, returns a filtered copy.

        Returns:
            Optional[SNPObject]:
                A filtered SNPObject if ``inplace=False``; otherwise modifies ``self`` and returns None.
        """
        try:
            threshold = float(mac)
        except (TypeError, ValueError) as exc:
            raise ValueError("'mac' must be a non-negative numeric value.") from exc
        if threshold < 0:
            raise ValueError("'mac' must be non-negative.")

        minor_ac = np.asarray(self.mac(), dtype=float).ravel()
        mask = np.isfinite(minor_ac) & (minor_ac >= threshold)
        return self.filter_variants(mask=mask, include=include, inplace=inplace)

    def filter_samples(
            self,
            samples: Optional[Union[str, Sequence[str], np.ndarray, None]] = None,
            indexes: Optional[Union[int, Sequence[int], np.ndarray, None]] = None,
            include: bool = True,
            reorder: bool = False,
            inplace: bool = False
        ) -> Optional['SNPObject']:
        """
        Filter samples based on specified names or indexes.

        This method updates the `samples` and `genotypes` attributes to include or exclude the specified
        samples. The order of the samples is preserved. Set `reorder=True` to match the ordering of the
        provided `samples` and/or `indexes` lists when including.

        If both samples and indexes are provided, any sample matching either a name in samples or an index in
        indexes will be included or excluded.

        This method allows inclusion or exclusion of specific samples by their names or
        indexes. When both sample names and indexes are provided, the union of the specified samples
        is used. Negative indexes are supported and follow
        [NumPy's indexing conventions](https://numpy.org/doc/stable/user/basics.indexing.html).

        Args:
            samples (str or array_like of str, optional):
                 Name(s) of the samples to include or exclude. Can be a single sample name or a
                 sequence of sample names. Default is None.
            indexes (int or array_like of int, optional):
                Index(es) of the samples to include or exclude. Can be a single index or a sequence
                of indexes. Negative indexes are supported. Default is None.
            include (bool, default=True):
                If True, includes only the specified samples. If False, excludes the specified
                samples. Default is True.
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with the samples
                filtered. Default is False.

        Returns:
            Optional[SNPObject]:
                A new `SNPObject` with the specified samples filtered if `inplace=False`.
                If `inplace=True`, modifies `self` in place and returns None.
        """
        if samples is None and indexes is None:
            raise ValueError("At least one of 'samples' or 'indexes' must be provided.")

        n_samples = self.n_samples
        sample_names = np.array(self['samples'])

        # Create mask based on sample names
        if samples is not None:
            samples = np.asarray(samples).ravel()
            mask_samples = np.isin(sample_names, samples)
            missing_samples = samples[~np.isin(samples, sample_names)]
            if missing_samples.size > 0:
                raise ValueError(f"The following specified samples were not found: {missing_samples.tolist()}")
        else:
            mask_samples = np.zeros(n_samples, dtype=bool)

        # Create mask based on sample indexes
        if indexes is not None:
            indexes = np.asarray(indexes).ravel()

            # Validate indexes, allowing negative indexes
            out_of_bounds_indexes = indexes[(indexes < -n_samples) | (indexes >= n_samples)]
            if out_of_bounds_indexes.size > 0:
                raise ValueError(f"One or more sample indexes are out of bounds.")

            # Handle negative indexes
            adjusted_indexes = np.mod(indexes, n_samples)

            mask_indexes = np.zeros(n_samples, dtype=bool)
            mask_indexes[adjusted_indexes] = True
        else:
            mask_indexes = np.zeros(n_samples, dtype=bool)

        # Combine masks using logical OR (union of samples)
        mask_combined = mask_samples | mask_indexes

        if not include:
            mask_combined = ~mask_combined

        # If requested, compute an ordering of selected samples that follows the provided lists.
        ordered_indices = None
        if include and reorder:
            sel_indices = np.where(mask_combined)[0]
            ordered_list: List[int] = []
            added = np.zeros(n_samples, dtype=bool)

            # Prioritize the order in `samples`
            if samples is not None:
                name_to_idx = {name: idx for idx, name in enumerate(sample_names)}
                for s in samples:
                    idx = name_to_idx.get(s)
                    if idx is not None and mask_combined[idx] and not added[idx]:
                        ordered_list.append(idx)
                        added[idx] = True

            # Then respect the order in `indexes`
            if indexes is not None:
                adj_idx = np.mod(np.atleast_1d(indexes), n_samples)
                for idx in adj_idx:
                    if mask_combined[idx] and not added[idx]:
                        ordered_list.append(int(idx))
                        added[idx] = True

            # Finally, append any remaining selected samples in their original order
            for idx in sel_indices:
                if not added[idx]:
                    ordered_list.append(int(idx))

            ordered_indices = np.asarray(ordered_list, dtype=int)

        def subset_sample_axis(key: str, value: np.ndarray) -> np.ndarray:
            arr = np.asanyarray(value)
            if ordered_indices is not None:
                if key == "calldata_lai" and arr.ndim == 2:
                    hap_idx = np.ravel(
                        np.column_stack([2 * ordered_indices, 2 * ordered_indices + 1])
                    )
                    return arr[:, hap_idx]
                if arr.ndim > 1:
                    return arr[:, ordered_indices, ...]
                return arr[ordered_indices]

            if key == "calldata_lai" and arr.ndim == 2:
                return arr[:, np.repeat(mask_combined, 2)]
            if arr.ndim > 1:
                return arr[:, mask_combined, ...]
            return arr[mask_combined]

        new_samples = (
            subset_sample_axis('samples', self.samples)
            if self.samples is not None
            else None
        )
        new_sample_fid = (
            subset_sample_axis('sample_fid', self.sample_fid)
            if self.sample_fid is not None
            else None
        )
        new_sample_sex = (
            subset_sample_axis('sample_sex', self.sample_sex)
            if self.sample_sex is not None
            else None
        )
        data_updates = {
            key: subset_sample_axis(key, self[key])
            for key in ['genotypes', 'calldata_lai', 'calldata_gp', 'calldata_ploidy']
            if self[key] is not None
        }
        sample_metadata = getattr(self, "sample_metadata", None)
        new_sample_metadata = None
        if sample_metadata is not None:
            if len(sample_metadata) != n_samples:
                raise ValueError(
                    f"Cannot filter 'sample_metadata': length is {len(sample_metadata)}, "
                    f"expected {n_samples}."
                )
            sample_indices = (
                ordered_indices
                if ordered_indices is not None
                else np.where(mask_combined)[0]
            )
            new_sample_metadata = sample_metadata.iloc[sample_indices].reset_index(drop=True)

        # Apply filtering based on inplace parameter
        if inplace:
            self.sample_fid = None
            self.sample_sex = None
            if new_samples is not None:
                self.samples = new_samples
            self.sample_fid = new_sample_fid
            self.sample_sex = new_sample_sex
            for key, value in data_updates.items():
                self[key] = value
            if sample_metadata is not None:
                self.sample_metadata = new_sample_metadata
            return None
        else:
            # Create A new `SNPObject` with filtered data
            snpobj = self.copy()
            snpobj.sample_fid = None
            snpobj.sample_sex = None
            if new_samples is not None:
                snpobj.samples = new_samples
            snpobj.sample_fid = new_sample_fid
            snpobj.sample_sex = new_sample_sex
            for key, value in data_updates.items():
                snpobj[key] = value
            if sample_metadata is not None:
                snpobj.sample_metadata = new_sample_metadata
            return snpobj

    def detect_chromosome_format(self) -> str:
        """
        Detect the chromosome naming convention in `variants_chrom` based on the prefix
        of the first chromosome identifier in `unique_chrom`.

        Recognized formats:

        - `'chr'`: Format with 'chr' prefix, e.g., 'chr1', 'chr2', ..., 'chrX', 'chrY', 'chrM'.
        - `'chm'`: Format with 'chm' prefix, e.g., 'chm1', 'chm2', ..., 'chmX', 'chmY', 'chmM'.
        - `'chrom'`: Format with 'chrom' prefix, e.g., 'chrom1', 'chrom2', ..., 'chromX', 'chromY', 'chromM'.
        - `'plain'`: Plain format without a prefix, e.g., '1', '2', ..., 'X', 'Y', 'M'.

        If the format does not match any recognized pattern, `'Unknown format'` is returned.

        Returns:
            str:
                A string indicating the detected chromosome format (`'chr'`, `'chm'`, `'chrom'`, or `'plain'`).
                If no recognized format is matched, returns `'Unknown format'`.
        """
        # Select the first unique chromosome identifier for format detection
        chromosome_str = self.unique_chrom[0]

        # Define regular expressions to match each recognized chromosome format
        patterns = {
            'chr': r'^chr(\d+|X|Y|M)$',    # Matches 'chr' prefixed format
            'chm': r'^chm(\d+|X|Y|M)$',    # Matches 'chm' prefixed format
            'chrom': r'^chrom(\d+|X|Y|M)$', # Matches 'chrom' prefixed format
            'plain': r'^(\d+|X|Y|M)$'       # Matches plain format without prefix
        }

        # Iterate through the patterns to identify the chromosome format
        for prefix, pattern in patterns.items():
            if re.match(pattern, chromosome_str):
                return prefix  # Return the recognized format prefix

        # If no pattern matches, return 'Unknown format'
        return 'Unknown format'

    def convert_chromosome_format(
        self,
        from_format: str,
        to_format: str,
        inplace: bool = False
    ) -> Optional['SNPObject']:
        """
        Convert the chromosome format from one naming convention to another in `variants_chrom`.

        Supported formats:

        - `'chr'`: Format with 'chr' prefix, e.g., 'chr1', 'chr2', ..., 'chrX', 'chrY', 'chrM'.
        - `'chm'`: Format with 'chm' prefix, e.g., 'chm1', 'chm2', ..., 'chmX', 'chmY', 'chmM'.
        - `'chrom'`: Format with 'chrom' prefix, e.g., 'chrom1', 'chrom2', ..., 'chromX', 'chromY', 'chromM'.
        - `'plain'`: Plain format without a prefix, e.g., '1', '2', ..., 'X', 'Y', 'M'.

        Args:
            from_format (str):
                The current chromosome format. Acceptable values are `'chr'`, `'chm'`, `'chrom'`, or `'plain'`.
            to_format (str):
                The target format for chromosome data conversion. Acceptable values match `from_format` options.
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with the converted format.
                Default is False.

        Returns:
            Optional[SNPObject]: A new `SNPObject` with the converted chromosome format if `inplace=False`.
            If `inplace=True`, modifies `self` in place and returns None.
        """
        # Define the list of standard chromosome identifiers
        chrom_list = [*map(str, range(1, 23)), 'X', 'Y', 'M']  # M for mitochondrial chromosomes

        # Format mappings for different chromosome naming conventions
        format_mappings = {
            'chr': [f'chr{i}' for i in chrom_list],
            'chm': [f'chm{i}' for i in chrom_list],
            'chrom': [f'chrom{i}' for i in chrom_list],
            'plain': chrom_list,
        }

        # Verify that from_format and to_format are valid naming conventions
        if from_format not in format_mappings or to_format not in format_mappings:
            raise ValueError(f"Invalid format: {from_format} or {to_format}. Must be one of {list(format_mappings.keys())}.")

        # Convert chromosomes to string for consistent comparison
        variants_chrom = self['variants_chrom'].astype(str)

        # Verify that all chromosomes in the object follow the specified `from_format`
        expected_chroms = set(format_mappings[from_format])
        mismatched_chroms = set(variants_chrom) - expected_chroms

        if mismatched_chroms:
            raise ValueError(f"The following chromosomes do not match the `from_format` '{from_format}': {mismatched_chroms}.")

        # Create conditions for selecting based on current `from_format` names
        conditions = [variants_chrom == chrom for chrom in format_mappings[from_format]]

        # Rename chromosomes based on inplace flag
        if inplace:
            self['variants_chrom'] = np.select(conditions, format_mappings[to_format], default='unknown')
            return None
        else:
            snpobject = self.copy()
            snpobject['variants_chrom'] = np.select(conditions, format_mappings[to_format], default='unknown')
            return snpobject

    def match_chromosome_format(self, snpobj: 'SNPObject', inplace: bool = False) -> Optional['SNPObject']:
        """
        Convert the chromosome format in `variants_chrom` from `self` to match the format of a reference `snpobj`.

        Recognized formats:

        - `'chr'`: Format with 'chr' prefix, e.g., 'chr1', 'chr2', ..., 'chrX', 'chrY', 'chrM'.
        - `'chm'`: Format with 'chm' prefix, e.g., 'chm1', 'chm2', ..., 'chmX', 'chmY', 'chmM'.
        - `'chrom'`: Format with 'chrom' prefix, e.g., 'chrom1', 'chrom2', ..., 'chromX', 'chromY', 'chromM'.
        - `'plain'`: Plain format without a prefix, e.g., '1', '2', ..., 'X', 'Y', 'M'.

        Args:
            snpobj (SNPObject):
                The reference SNPObject whose chromosome format will be matched.
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with the
                chromosome format matching that of `snpobj`. Default is False.

        Returns:
            Optional[SNPObject]:
                A new `SNPObject` with matched chromosome format if `inplace=False`.
                If `inplace=True`, modifies `self` in place and returns None.
        """
        # Detect the chromosome naming format of the current SNPObject
        fmt1 = self.detect_chromosome_format()
        if fmt1 == 'Unknown format':
            raise ValueError("The chromosome format of the current SNPObject is unrecognized.")

        # Detect the chromosome naming format of the reference SNPObject
        fmt2 = snpobj.detect_chromosome_format()
        if fmt2 == 'Unknown format':
            raise ValueError("The chromosome format of the reference SNPObject is unrecognized.")

        # Convert the current SNPObject's chromosome format to match the reference format
        return self.convert_chromosome_format(fmt1, fmt2, inplace=inplace)

    def rename_chrom(
        self,
        to_replace: Union[Dict[str, str], str, List[str]] = {'^([0-9]+)$': r'chr\1', r'^chr([0-9]+)$': r'\1'},
        value: Optional[Union[str, List[str]]] = None,
        regex: bool = True,
        inplace: bool = False
    ) -> Optional['SNPObject']:
        """
        Replace chromosome values in `variants_chrom` using patterns or exact matches.

        This method allows flexible chromosome replacements, using regex or exact matches, useful
        for non-standard chromosome formats. For standard conversions (e.g., 'chr1' to '1'),
        consider `convert_chromosome_format`.

        Args:
            to_replace (dict, str, or list of str):
                Pattern(s) or exact value(s) to be replaced in chromosome names. Default behavior
                transforms `<chrom_num>` to `chr<chrom_num>` or vice versa. Non-matching values
                remain unchanged.
                - If str or list of str: Matches will be replaced with `value`.
                - If regex (bool), then any regex matches will be replaced with `value`.
                - If dict: Keys defines values to replace, with corresponding replacements as values.
            value (str or list of str, optional):
                Replacement value(s) if `to_replace` is a string or list. Ignored if `to_replace`
                is a dictionary.
            regex (bool, default=True):
                If True, interprets `to_replace` keys as regex patterns.
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with the chromosomes
                renamed. Default is False.

        Returns:
            Optional[SNPObject]: A new `SNPObject` with the renamed chromosome format if `inplace=False`.
            If `inplace=True`, modifies `self` in place and returns None.
        """
        # Standardize input format: convert `to_replace` and `value` to a dictionary if needed
        if isinstance(to_replace, (str, int)):
            to_replace = [to_replace]
        if isinstance(value, (str, int)):
            value = [value]
        if isinstance(to_replace, list) and isinstance(value, list):
            dictionary = dict(zip(to_replace, value))
        elif isinstance(to_replace, dict) and value is None:
            dictionary = to_replace
        else:
            raise ValueError(
            "Invalid input: `to_replace` and `value` must be compatible types (both str, list of str, or dict)."
        )

        # Vectorized function for replacing values in chromosome array
        vec_replace_values = np.vectorize(self._match_to_replace)

        # Rename chromosomes based on inplace flag
        if inplace:
            self.variants_chrom = vec_replace_values(self.variants_chrom, dictionary, regex)
            return None
        else:
            snpobj = self.copy()
            snpobj.variants_chrom = vec_replace_values(self.variants_chrom, dictionary, regex)
            return snpobj

    def rename_missings(
        self,
        before: Union[int, float, str] = -1,
        after: Union[int, float, str] = '.',
        inplace: bool = False
    ) -> Optional['SNPObject']:
        """
        Replace missing values in the `genotypes` attribute.

        This method identifies missing values in 'genotypes' and replaces them with a specified
        value. By default, it replaces occurrences of `-1` (often used to signify missing data) with `'.'`.

        Args:
            before (int, float, or str, default=-1):
                The current representation of missing values in `genotypes`. Common values might be -1, '.', or NaN.
                Default is -1.
            after (int, float, or str, default='.'):
                The value that will replace `before`. Default is '.'.
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with the applied
                replacements. Default is False.

        Returns:
            Optional[SNPObject]:
                A new `SNPObject` with the renamed missing values if `inplace=False`.
                If `inplace=True`, modifies `self` in place and returns None.
        """
        target = self if inplace else self.copy()
        gt = target.genotypes
        if isinstance(before, (float, np.floating)) and np.isnan(before):
            matches = np.not_equal(np.asarray(gt), np.asarray(gt))
        else:
            matches = np.asarray(gt) == before
        if np.ma.isMaskedArray(gt):
            mask = np.ma.getmaskarray(gt)
            target.genotypes = np.ma.array(np.where(matches & ~mask, after, gt.data), mask=mask)
        else:
            target.genotypes = np.where(matches, after, gt)
        return None if inplace else target

    def get_common_variants_intersection(
        self,
        snpobj: 'SNPObject',
        index_by: str = 'pos'
    ) -> Tuple[List[str], np.ndarray, np.ndarray]:
        """
        Identify common variants between `self` and the `snpobj` instance based on the specified `index_by` criterion,
        which may match based on chromosome and position (`variants_chrom`, `variants_pos`), ID (`variants_id`), or both.

        This method returns the identifiers of common variants and their corresponding indices in both objects.

        Args:
            snpobj (SNPObject):
                The reference SNPObject to compare against.
            index_by (str, default='pos'):
                Criteria for matching variants. Options:
                - `'pos'`: Matches by chromosome and position (`variants_chrom`, `variants_pos`), e.g., 'chr1-12345'.
                - `'id'`: Matches by variant ID alone (`variants_id`), e.g., 'rs123'.
                - `'pos+id'`: Matches by chromosome, position, and ID (`variants_chrom`, `variants_pos`, `variants_id`), e.g., 'chr1-12345-rs123'.
                Default is 'pos'.

        Returns:
            Tuple containing:
            - list of str: A list of common variant identifiers (as strings).
            - array: An array of indices in `self` where common variants are located.
            - array: An array of indices in `snpobj` where common variants are located.
        """
        # Create unique identifiers for each variant in both SNPObjects based on the specified criterion
        if index_by == 'pos':
            query_identifiers = [f"{chrom}-{pos}" for chrom, pos in zip(self['variants_chrom'], self['variants_pos'])]
            reference_identifiers = [f"{chrom}-{pos}" for chrom, pos in zip(snpobj['variants_chrom'], snpobj['variants_pos'])]
        elif index_by == 'id':
            query_identifiers = [
                None if _is_missing_variant_id(identifier) else identifier
                for identifier in self['variants_id'].tolist()
            ]
            reference_identifiers = [
                None if _is_missing_variant_id(identifier) else identifier
                for identifier in snpobj['variants_id'].tolist()
            ]
        elif index_by == 'pos+id':
            query_identifiers = [
                None if _is_missing_variant_id(identifier) else f"{chrom}-{pos}-{identifier}"
                for chrom, pos, identifier in zip(
                    self['variants_chrom'], self['variants_pos'], self['variants_id']
                )
            ]
            reference_identifiers = [
                None if _is_missing_variant_id(identifier) else f"{chrom}-{pos}-{identifier}"
                for chrom, pos, identifier in zip(
                    snpobj['variants_chrom'], snpobj['variants_pos'], snpobj['variants_id']
                )
            ]
        else:
            raise ValueError("`index_by` must be one of 'pos', 'id', or 'pos+id'.")

        return _paired_common_indices(query_identifiers, reference_identifiers)

    def get_common_markers_intersection(
        self,
        snpobj: 'SNPObject'
    ) -> Tuple[List[str], np.ndarray, np.ndarray]:
        """
        Identify common markers between between `self` and the `snpobj` instance. Common markers are identified
        based on matching chromosome (`variants_chrom`), position (`variants_pos`), reference (`variants_ref`),
        and alternate (`variants_alt`) alleles.

        This method returns the identifiers of common markers and their corresponding indices in both objects.

        Args:
            snpobj (SNPObject):
                The reference SNPObject to compare against.

        Returns:
            Tuple containing:
            - list of str: A list of common variant identifiers (as strings).
            - array: An array of indices in `self` where common variants are located.
            - array: An array of indices in `snpobj` where common variants are located.
        """
        # Generate unique identifiers based on chrom, pos, ref, and alt alleles
        query_identifiers = [
            f"{chrom}-{pos}-{ref}-{alt}" for chrom, pos, ref, alt in
            zip(self['variants_chrom'], self['variants_pos'], self['variants_ref'], self['variants_alt'])
        ]
        reference_identifiers = [
            f"{chrom}-{pos}-{ref}-{alt}" for chrom, pos, ref, alt in
            zip(snpobj['variants_chrom'], snpobj['variants_pos'], snpobj['variants_ref'], snpobj['variants_alt'])
        ]

        return _paired_common_indices(query_identifiers, reference_identifiers)

    def subset_to_common_variants(
        self,
        snpobj: 'SNPObject',
        index_by: str = 'pos',
        common_variants_intersection: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        inplace: bool = False
    ) -> Optional['SNPObject']:
        """
        Subset `self` to include only the common variants with a reference `snpobj` based on
        the specified `index_by` criterion, which may match based on chromosome and position
        (`variants_chrom`, `variants_pos`), ID (`variants_id`), or both.

        Args:
            snpobj (SNPObject):
                The reference SNPObject to compare against.
            index_by (str, default='pos'):
                Criteria for matching variants. Options:
                - `'pos'`: Matches by chromosome and position (`variants_chrom`, `variants_pos`), e.g., 'chr1-12345'.
                - `'id'`: Matches by variant ID alone (`variants_id`), e.g., 'rs123'.
                - `'pos+id'`: Matches by chromosome, position, and ID (`variants_chrom`, `variants_pos`, `variants_id`), e.g., 'chr1-12345-rs123'.
                Default is 'pos'.
            common_variants_intersection (Tuple[np.ndarray, np.ndarray], optional):
                Precomputed indices of common variants between `self` and `snpobj`. If None, intersection is
                computed within the function.
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with the common variants
                subsetted. Default is False.

        Returns:
            Optional[SNPObject]:
                A new `SNPObject` with the common variants subsetted if `inplace=False`.
                If `inplace=True`, modifies `self` in place and returns None.
        """
        # Get indices of common variants if not provided
        if common_variants_intersection is None:
            _, query_idx, _ = self.get_common_variants_intersection(snpobj, index_by=index_by)
        else:
            query_idx, _ = common_variants_intersection

        # Use filter_variants method with the identified indices, applying `inplace` as specified
        return self.filter_variants(indexes=query_idx, include=True, inplace=inplace)

    def subset_to_common_markers(
        self,
        snpobj: 'SNPObject',
        common_markers_intersection: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        inplace: bool = False
    ) -> Optional['SNPObject']:
        """
        Subset `self` to include only the common markers with a reference `snpobj`. Common markers are identified
        based on matching chromosome (`variants_chrom`), position (`variants_pos`), reference (`variants_ref`),
        and alternate (`variants_alt`) alleles.

        Args:
            snpobj (SNPObject):
                The reference SNPObject to compare against.
            common_markers_intersection (tuple of arrays, optional):
                Precomputed indices of common markers between `self` and `snpobj`. If None, intersection is
                computed within the function.
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with the common markers
                subsetted. Default is False.

        Returns:
            Optional[SNPObject]:
                A new `SNPObject` with the common markers subsetted if `inplace=False`.
                If `inplace=True`, modifies `self` in place and returns None.
        """
        # Get indices of common markers if not provided
        if common_markers_intersection is None:
            _, query_idx, _ = self.get_common_markers_intersection(snpobj)
        else:
            query_idx, _ = common_markers_intersection

        # Use filter_variants method with the identified indices, applying `inplace` as specified
        return self.filter_variants(indexes=query_idx, include=True, inplace=inplace)

    def merge(
            self,
            snpobj: 'SNPObject',
            force_samples: bool = False,
            prefix: str = '2',
            inplace: bool = False
        ) -> Optional['SNPObject']:
        """
        Merge `self` with `snpobj` along the sample axis.

        This method expects both SNPObjects to contain the same set of SNPs in the same order,
        then combines their genotype (`genotypes`) and LAI (`calldata_lai`) arrays by
        concatenating the sample dimension. Samples from `snpobj` are appended to those in `self`.

        Args:
            snpobj (SNPObject):
                The SNPObject to merge samples with.
            force_samples (bool, default=False):
                If True, duplicate sample names are resolved by prepending the `prefix` to duplicate sample names in
                `snpobj`. Otherwise, merging fails when duplicate sample names are found. Default is False.
            prefix (str, default='2'):
                A string prepended to duplicate sample names in `snpobj` when `force_samples=True`.
                Duplicates are renamed from `<sample_name>` to `<prefix>:<sample_name>`. For instance,
                if `prefix='2'` and there is a conflict with a sample called "sample_1", it becomes "2:sample_1".
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with the merged samples.
                Default is False.

        Returns:
            Optional[SNPObject]: A new SNPObject containing the merged sample data.
        """
        _validate_variant_alignment_for_merge(self, snpobj)
        ancestry_map = _merge_ancestry_maps(self.ancestry_map, snpobj.ancestry_map)

        # Merge genotypes if present and compatible
        if self.genotypes is not None and snpobj.genotypes is not None:
            if self.genotypes.shape[0] != snpobj.genotypes.shape[0]:
                raise ValueError(
                    f"Cannot merge SNPObjects: Mismatch in the number of SNPs in `genotypes`.\n"
                    f"`self.genotypes` has {self.genotypes.shape[0]} SNPs, "
                    f"while `snpobj.genotypes` has {snpobj.genotypes.shape[0]} SNPs."
                )
            if self.is_dosage and not snpobj.is_dosage:
                raise ValueError(
                    "Cannot merge SNPObjects: `self` stores dosages, but `snpobj` stores phased calls.\n"
                    "Ensure both objects have the same genotype representation before merging."
                )
            if not self.is_dosage and snpobj.is_dosage:
                raise ValueError(
                    "Cannot merge SNPObjects: `snpobj` stores dosages, but `self` stores phased calls.\n"
                    "Ensure both objects have the same genotype representation before merging."
                )
        genotype_template = self.genotypes if self.genotypes is not None else snpobj.genotypes
        if genotype_template is not None and genotype_template.ndim not in (2, 3):
            raise ValueError("Cannot merge SNPObjects: `genotypes` must be 2D or 3D.")
        genotype_tail = () if genotype_template is None else genotype_template.shape[2:]
        n_genotype_variants = 0 if genotype_template is None else genotype_template.shape[0]
        genotypes = _concatenate_optional_arrays(
            self.genotypes,
            snpobj.genotypes,
            axis=1,
            left_missing_shape=(n_genotype_variants, self.n_samples) + genotype_tail,
            right_missing_shape=(n_genotype_variants, snpobj.n_samples) + genotype_tail,
            missing_value=-1,
            name="genotypes",
        )

        # Merge samples if present and compatible, handling duplicates if `force_samples=True`
        merged_fid: Optional[np.ndarray] = None
        merged_sex: Optional[np.ndarray] = None
        if self.samples is not None and snpobj.samples is not None:
            overlapping_samples = set(self.samples).intersection(set(snpobj.samples))
            if overlapping_samples:
                if not force_samples:
                    raise ValueError(
                        f"Cannot merge SNPObjects: Found overlapping sample names {overlapping_samples}.\n"
                        "Samples must be strictly non-overlapping. To allow merging with renaming, set `force_samples=True`."
                    )
                else:
                    # Rename duplicate samples by prepending the file index
                    renamed_samples = [f"{prefix}:{sample}" if sample in overlapping_samples else sample for sample in snpobj.samples]
                    samples = np.concatenate([self.samples, renamed_samples], axis=0)
            else:
                samples = np.concatenate([self.samples, snpobj.samples], axis=0)

            fid_left = self.sample_fid if self.sample_fid is not None else self.samples
            fid_right = snpobj.sample_fid if snpobj.sample_fid is not None else snpobj.samples
            merged_fid = np.concatenate([np.asarray(fid_left), np.asarray(fid_right)], axis=0)
            if self.sample_sex is not None or snpobj.sample_sex is not None:
                sex_left = (
                    self.sample_sex
                    if self.sample_sex is not None
                    else np.repeat("0", len(self.samples))
                )
                sex_right = (
                    snpobj.sample_sex
                    if snpobj.sample_sex is not None
                    else np.repeat("0", len(snpobj.samples))
                )
                merged_sex = np.concatenate([np.asarray(sex_left), np.asarray(sex_right)], axis=0)
        else:
            samples = None

        # Merge LAI data if present and compatible
        if self.calldata_lai is not None and snpobj.calldata_lai is not None:
            if self.calldata_lai.ndim != snpobj.calldata_lai.ndim:
                raise ValueError(
                    f"Cannot merge SNPObjects: Mismatch in `calldata_lai` dimensions.\n"
                    f"`self.calldata_lai` has {self.calldata_lai.ndim} dimensions, "
                    f"while `snpobj.calldata_lai` has {snpobj.calldata_lai.ndim} dimensions."
                )
            if self.calldata_lai.shape[0] != snpobj.calldata_lai.shape[0]:
                raise ValueError(
                    f"Cannot merge SNPObjects: Mismatch in the number of SNPs in `calldata_lai`.\n"
                    f"`self.calldata_lai` has {self.calldata_lai.shape[0]} SNPs, "
                    f"while `snpobj.calldata_lai` has {snpobj.calldata_lai.shape[0]} SNPs."
                )
        lai_template = self.calldata_lai if self.calldata_lai is not None else snpobj.calldata_lai
        if lai_template is None:
            left_lai_shape = right_lai_shape = (0, 0)
        elif lai_template.ndim == 2:
            template_samples = self.n_samples if self.calldata_lai is not None else snpobj.n_samples
            if template_samples == 0 or lai_template.shape[1] % template_samples:
                raise ValueError("Cannot merge SNPObjects: invalid 2D `calldata_lai` shape.")
            haplotypes_per_sample = lai_template.shape[1] // template_samples
            left_lai_shape = (lai_template.shape[0], haplotypes_per_sample * self.n_samples)
            right_lai_shape = (lai_template.shape[0], haplotypes_per_sample * snpobj.n_samples)
        elif lai_template.ndim == 3:
            left_lai_shape = (lai_template.shape[0], self.n_samples) + lai_template.shape[2:]
            right_lai_shape = (lai_template.shape[0], snpobj.n_samples) + lai_template.shape[2:]
        else:
            raise ValueError("Cannot merge SNPObjects: `calldata_lai` must be 2D or 3D.")
        calldata_lai = _concatenate_optional_arrays(
            self.calldata_lai,
            snpobj.calldata_lai,
            axis=1,
            left_missing_shape=left_lai_shape,
            right_missing_shape=right_lai_shape,
            missing_value=-1,
            name="calldata_lai",
        )

        if self.calldata_gp is not None and snpobj.calldata_gp is not None:
            if self.calldata_gp.ndim != snpobj.calldata_gp.ndim:
                raise ValueError(
                    f"Cannot merge SNPObjects: Mismatch in `calldata_gp` dimensions.\n"
                    f"`self.calldata_gp` has {self.calldata_gp.ndim} dimensions, "
                    f"while `snpobj.calldata_gp` has {snpobj.calldata_gp.ndim} dimensions."
                )
            if self.calldata_gp.shape[0] != snpobj.calldata_gp.shape[0]:
                raise ValueError(
                    f"Cannot merge SNPObjects: Mismatch in the number of SNPs in `calldata_gp`.\n"
                    f"`self.calldata_gp` has {self.calldata_gp.shape[0]} SNPs, "
                    f"while `snpobj.calldata_gp` has {snpobj.calldata_gp.shape[0]} SNPs."
                )
            if self.calldata_gp.shape[2:] != snpobj.calldata_gp.shape[2:]:
                raise ValueError(
                    "Cannot merge SNPObjects: genotype probability columns differ."
                )
        gp_template = self.calldata_gp if self.calldata_gp is not None else snpobj.calldata_gp
        gp_tail = () if gp_template is None else gp_template.shape[2:]
        n_gp_variants = 0 if gp_template is None else gp_template.shape[0]
        calldata_gp = _concatenate_optional_arrays(
            self.calldata_gp,
            snpobj.calldata_gp,
            axis=1,
            left_missing_shape=(n_gp_variants, self.n_samples) + gp_tail,
            right_missing_shape=(n_gp_variants, snpobj.n_samples) + gp_tail,
            missing_value=np.nan,
            name="calldata_gp",
        )

        ploidy = _concatenate_dosage_ploidy(self, snpobj, axis=1)

        if inplace:
            self.genotypes = genotypes
            self.calldata_ploidy = ploidy
            self.calldata_lai = calldata_lai
            self.calldata_gp = calldata_gp
            self.sample_fid = None
            self.sample_sex = None
            self.samples = samples
            self.sample_fid = merged_fid
            self.sample_sex = merged_sex
            self.ancestry_map = ancestry_map
            return self

        # Create and return a new SNPObject containing the merged samples
        return SNPObject(
            genotypes=genotypes,
            calldata_ploidy=ploidy,
            samples=samples,
            sample_fid=merged_fid,
            sample_sex=merged_sex,
            variants_ref=self.variants_ref,
            variants_alt=self.variants_alt,
            variants_chrom=self.variants_chrom,
            variants_cm=self.variants_cm,
            variants_filter_pass=self.variants_filter_pass,
            variants_id=self.variants_id,
            variants_pos=self.variants_pos,
            variants_qual=self.variants_qual,
            variants_info=self.variants_info,
            calldata_lai=calldata_lai,
            calldata_gp=calldata_gp,
            ancestry_map=ancestry_map
        )

    def concat(
        self,
        snpobj: 'SNPObject',
        inplace: bool = False
    ) -> Optional['SNPObject']:
        """
        Concatenate self with snpobj along the SNP axis.

        This method expects both SNPObjects to contain the same set of samples in the same order,
        and that the chromosome(s) in snpobj follow (i.e. have higher numeric identifiers than)
        those in self.

        Args:
            snpobj (SNPObject):
                The SNPObject to concatenate SNPs with.
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with the concatenated SNPs.
                Default is False.

        Returns:
            Optional[SNPObject]: A new SNPObject containing the concatenated SNP data.
        """
        self_n_samples = _sample_count_for_concat(self, "self")
        snpobj_n_samples = _sample_count_for_concat(snpobj, "snpobj")
        if (
            self_n_samples is not None
            and snpobj_n_samples is not None
            and self_n_samples != snpobj_n_samples
        ):
            raise ValueError(
                "Cannot concatenate SNPObjects: sample count differs "
                f"({self_n_samples} != {snpobj_n_samples})."
            )
        ancestry_map = _merge_ancestry_maps(self.ancestry_map, snpobj.ancestry_map)

        # Merge genotypes if present and compatible
        if self.genotypes is not None and snpobj.genotypes is not None:
            if self.genotypes.shape[1] != snpobj.genotypes.shape[1]:
                raise ValueError(
                    f"Cannot merge SNPObjects: Mismatch in the number of samples in `genotypes`.\n"
                    f"`self.genotypes` has {self.genotypes.shape[1]} samples, "
                    f"while `snpobj.genotypes` has {snpobj.genotypes.shape[1]} samples."
                )
            if self.is_dosage and not snpobj.is_dosage:
                raise ValueError(
                    "Cannot merge SNPObjects: `self` stores dosages, but `snpobj` stores phased calls.\n"
                    "Ensure both objects have the same genotype representation before merging."
                )
            if not self.is_dosage and snpobj.is_dosage:
                raise ValueError(
                    "Cannot merge SNPObjects: `snpobj` stores dosages, but `self` stores phased calls.\n"
                    "Ensure both objects have the same genotype representation before merging."
                )
        genotype_template = self.genotypes if self.genotypes is not None else snpobj.genotypes
        if genotype_template is not None and genotype_template.ndim not in (2, 3):
            raise ValueError("Cannot concatenate SNPObjects: `genotypes` must be 2D or 3D.")
        genotype_tail = () if genotype_template is None else genotype_template.shape[1:]
        genotypes = _concatenate_optional_arrays(
            self.genotypes,
            snpobj.genotypes,
            axis=0,
            left_missing_shape=(self.n_snps,) + genotype_tail,
            right_missing_shape=(snpobj.n_snps,) + genotype_tail,
            missing_value=-1,
            name="genotypes",
        )

        if self.samples is not None and snpobj.samples is not None:
            if not np.array_equal(self.samples, snpobj.samples):
                raise ValueError("Cannot concatenate SNPObjects: sample IDs differ or are not in the same order.")
        elif self.samples is not None or snpobj.samples is not None:
            raise ValueError("Cannot concatenate SNPObjects: samples metadata is present in only one object.")

        if self.sample_fid is not None and snpobj.sample_fid is not None:
            if not np.array_equal(self.sample_fid, snpobj.sample_fid):
                raise ValueError("Cannot concatenate SNPObjects: sample_fid values differ.")
        elif self.sample_fid is not None or snpobj.sample_fid is not None:
            raise ValueError("Cannot concatenate SNPObjects: sample_fid metadata is present in only one object.")

        merged_sample_sex = self.sample_sex if self.sample_sex is not None else snpobj.sample_sex
        if self.sample_sex is not None and snpobj.sample_sex is not None:
            if not np.array_equal(self.sample_sex, snpobj.sample_sex):
                raise ValueError("Cannot concatenate SNPObjects: sample_sex values differ.")

        # Merge SNP-related attributes if present
        attributes = [
            'variants_ref', 'variants_alt', 'variants_chrom', 'variants_cm', 'variants_filter_pass',
            'variants_id', 'variants_pos', 'variants_qual', 'variants_info'
        ]
        merged_attrs = {}
        for attr in attributes:
            self_attr = getattr(self, attr, None)
            obj_attr = getattr(snpobj, attr, None)
            if self_attr is not None and np.size(self_attr) == 0 and self.n_snps > 0:
                self_attr = None
            if obj_attr is not None and np.size(obj_attr) == 0 and snpobj.n_snps > 0:
                obj_attr = None

            # Concatenate if both present
            if self_attr is not None and obj_attr is not None:
                merged_attrs[attr] = np.concatenate([self_attr, obj_attr], axis=0)
            else:
                # If either is None, store None
                merged_attrs[attr] = None

        # Merge LAI data if present and compatible
        if self.calldata_lai is not None and snpobj.calldata_lai is not None:
            if self.calldata_lai.ndim != snpobj.calldata_lai.ndim:
                raise ValueError(
                    f"Cannot merge SNPObjects: Mismatch in `calldata_lai` dimensions.\n"
                    f"`self.calldata_lai` has {self.calldata_lai.ndim} dimensions, "
                    f"while `snpobj.calldata_lai` has {snpobj.calldata_lai.ndim} dimensions."
                )
            if self.calldata_lai.shape[1] != snpobj.calldata_lai.shape[1]:
                raise ValueError(
                    f"Cannot merge SNPObjects: Mismatch in the number of samples in `calldata_lai`.\n"
                    f"`self.calldata_lai` has {self.calldata_lai.shape[1]} samples, "
                    f"while `snpobj.calldata_lai` has {snpobj.calldata_lai.shape[1]} samples."
                )
        lai_template = self.calldata_lai if self.calldata_lai is not None else snpobj.calldata_lai
        lai_tail = () if lai_template is None else lai_template.shape[1:]
        calldata_lai = _concatenate_optional_arrays(
            self.calldata_lai,
            snpobj.calldata_lai,
            axis=0,
            left_missing_shape=(self.n_snps,) + lai_tail,
            right_missing_shape=(snpobj.n_snps,) + lai_tail,
            missing_value=-1,
            name="calldata_lai",
        )

        if self.calldata_gp is not None and snpobj.calldata_gp is not None:
            if self.calldata_gp.ndim != snpobj.calldata_gp.ndim:
                raise ValueError(
                    f"Cannot concatenate SNPObjects: Mismatch in `calldata_gp` dimensions.\n"
                    f"`self.calldata_gp` has {self.calldata_gp.ndim} dimensions, "
                    f"while `snpobj.calldata_gp` has {snpobj.calldata_gp.ndim} dimensions."
                )
            if self.calldata_gp.shape[1:] != snpobj.calldata_gp.shape[1:]:
                raise ValueError(
                    "Cannot concatenate SNPObjects: genotype probability sample/probability dimensions differ."
                )
        gp_template = self.calldata_gp if self.calldata_gp is not None else snpobj.calldata_gp
        gp_tail = () if gp_template is None else gp_template.shape[1:]
        calldata_gp = _concatenate_optional_arrays(
            self.calldata_gp,
            snpobj.calldata_gp,
            axis=0,
            left_missing_shape=(self.n_snps,) + gp_tail,
            right_missing_shape=(snpobj.n_snps,) + gp_tail,
            missing_value=np.nan,
            name="calldata_gp",
        )

        ploidy = _concatenate_dosage_ploidy(self, snpobj, axis=0)

        if inplace:
            self.genotypes = genotypes
            self.calldata_ploidy = ploidy
            self.calldata_lai = calldata_lai
            self.calldata_gp = calldata_gp
            self.sample_sex = merged_sample_sex
            self.ancestry_map = ancestry_map
            for attr in attributes:
                self[attr] = merged_attrs[attr]
            return self

        # Create and return a new SNPObject containing the concatenated SNPs
        return SNPObject(
            genotypes=genotypes,
            calldata_ploidy=ploidy,
            calldata_lai=calldata_lai,
            calldata_gp=calldata_gp,
            samples=self.samples,
            sample_fid=self.sample_fid,
            sample_sex=merged_sample_sex,
            variants_ref=merged_attrs['variants_ref'],
            variants_alt=merged_attrs['variants_alt'],
            variants_chrom=merged_attrs['variants_chrom'],
            variants_cm=merged_attrs['variants_cm'],
            variants_id=merged_attrs['variants_id'],
            variants_pos=merged_attrs['variants_pos'],
            variants_qual=merged_attrs['variants_qual'],
            variants_info=merged_attrs['variants_info'],
            variants_filter_pass=merged_attrs['variants_filter_pass'],
            ancestry_map=ancestry_map
        )

    @classmethod
    def concat_variants(_cls, snpobjs: Sequence['SNPObject']) -> 'SNPObject':
        """
        Concatenate multiple SNPObjects along the SNP axis.

        All objects must have the same sample order and genotype representation.
        """
        if len(snpobjs) == 0:
            raise ValueError("concat_variants requires at least one SNPObject.")
        merged = snpobjs[0].copy()
        for snpobj in snpobjs[1:]:
            merged = merged.concat(snpobj, inplace=False)
        return merged

    def remove_strand_ambiguous_variants(self, inplace: bool = False) -> Optional['SNPObject']:
        """
        A strand-ambiguous variant has reference (`variants_ref`) and alternate (`variants_alt`) alleles
        in the pairs A/T, T/A, C/G, or G/C, where both alleles are complementary and thus indistinguishable
        in terms of strand orientation.

        Args:
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with the
                strand-ambiguous variants removed. Default is False.

        Returns:
            Optional[SNPObject]: A new `SNPObject` with non-ambiguous variants only if `inplace=False`.
            If `inplace=True`, modifies `self` in place and returns None.
        """
        # Identify strand-ambiguous SNPs using vectorized comparisons
        is_AT = (self['variants_ref'] == 'A') & (self['variants_alt'] == 'T')
        is_TA = (self['variants_ref'] == 'T') & (self['variants_alt'] == 'A')
        is_CG = (self['variants_ref'] == 'C') & (self['variants_alt'] == 'G')
        is_GC = (self['variants_ref'] == 'G') & (self['variants_alt'] == 'C')

        # Create a combined mask for all ambiguous variants
        ambiguous_mask = is_AT | is_TA | is_CG | is_GC
        non_ambiguous_idx = np.where(~ambiguous_mask)[0]

        # Count each type of ambiguity using numpy's sum on boolean arrays
        A_T_count = np.sum(is_AT)
        T_A_count = np.sum(is_TA)
        C_G_count = np.sum(is_CG)
        G_C_count = np.sum(is_GC)

        # Log the counts of each type of strand-ambiguous variants
        total_ambiguous = A_T_count + T_A_count + C_G_count + G_C_count
        log.info(f'{A_T_count} ambiguities of A-T type.')
        log.info(f'{T_A_count} ambiguities of T-A type.')
        log.info(f'{C_G_count} ambiguities of C-G type.')
        log.info(f'{G_C_count} ambiguities of G-C type.')

        # Filter out ambiguous variants and keep non-ambiguous ones
        log.debug(f'Removing {total_ambiguous} strand-ambiguous variants...')
        return self.filter_variants(indexes=non_ambiguous_idx, include=True, inplace=inplace)

    def correct_flipped_variants(
        self,
        snpobj: 'SNPObject',
        check_complement: bool = True,
        index_by: str = 'pos',
        common_variants_intersection: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        log_stats: bool = True,
        inplace: bool = False
    ) -> Optional['SNPObject']:
        """
        Correct flipped variants between between `self` and a reference `snpobj`, where reference (`variants_ref`)
        and alternate (`variants_alt`) alleles are swapped.

        If `check_complement=False`, only direct allele swaps are considered:
        `self.variants_ref == snpobj.variants_alt` and
        `self.variants_alt == snpobj.variants_ref`.

        If `check_complement=True`, a swap is accepted when either both original
        alleles or both complemented alleles match the swapped reference pair.
        Partial complements, strand-ambiguous orientations, and variants where
        `self.variants_ref == self.variants_alt` are not changed.

        The correction swaps `variants_ref` and `variants_alt` to align with
        `snpobj`. It flips called 2D diploid dosages as `2 - dosage` and called 3D
        allele indexes as `1 - allele`, while preserving missing values.
        Biallelic genotype probabilities are reordered to count the new ALT.
        Dosage flips use recorded per-call ploidy when available, or infer it from probabilities.
        On flipped rows AF becomes 1 - AF and AC becomes AN - AC. Standard
        allele-independent fields are retained. A warning identifies INFO tags
        omitted because their orientation cannot be recovered from the stored INFO.

        Args:
            snpobj (SNPObject):
                The reference SNPObject to compare against.
            check_complement (bool, default=True):
                If True, also checks for complementary base pairs (A/T, T/A, C/G, and G/C) when identifying swapped variants.
                Default is True.
            index_by (str, default='pos'):
                Criteria for matching variants. Options:
                - `'pos'`: Matches by chromosome and position (`variants_chrom`, `variants_pos`), e.g., 'chr1-12345'.
                - `'id'`: Matches by variant ID alone (`variants_id`), e.g., 'rs123'.
                - `'pos+id'`: Matches by chromosome, position, and ID (`variants_chrom`, `variants_pos`, `variants_id`), e.g., 'chr1-12345-rs123'.
                Default is 'pos'.
            common_variants_intersection (tuple of arrays, optional):
                Precomputed indices of common variants between `self` and `snpobj`. If None, intersection is
                computed within the function.
            log_stats (bool, default=True):
                If True, logs statistical information about matching and ambiguous alleles. Default is True.
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with corrected
                flips. Default is False.

        Returns:
            Optional[SNPObject]:
                A new `SNPObject` with corrected flips if `inplace=False`.
                If `inplace=True`, modifies `self` in place and returns None.
        """
        # Define complement mappings for nucleotides
        complement_map = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}

        # Helper function to get the complement of a base
        def get_complement(base: str) -> str:
            return complement_map.get(base, base)

        # Get common variant indices if not provided
        if common_variants_intersection != None:
            query_idx, reference_idx = common_variants_intersection
        else:
            _, query_idx, reference_idx = self.get_common_variants_intersection(snpobj, index_by=index_by)

        # Log statistics on matching alleles if enabled
        if log_stats:
            matching_ref = np.sum(self['variants_ref'][query_idx] == snpobj['variants_ref'][reference_idx])
            matching_alt = np.sum(self['variants_alt'][query_idx] == snpobj['variants_alt'][reference_idx])
            ambiguous = np.sum(self['variants_ref'][query_idx] == self['variants_alt'][query_idx])
            log.info(f"Matching reference alleles (ref=ref'): {matching_ref}, Matching alternate alleles (alt=alt'): {matching_alt}.")
            log.info(f"Number of ambiguous alleles (ref=alt): {ambiguous}.")

        query_ref = self['variants_ref'][query_idx]
        query_alt = self['variants_alt'][query_idx]
        reference_ref = snpobj['variants_ref'][reference_idx]
        reference_alt = snpobj['variants_alt'][reference_idx]

        same_orientation = (query_ref == reference_ref) & (query_alt == reference_alt)
        swapped_orientation = (query_ref == reference_alt) & (query_alt == reference_ref)
        if check_complement:
            complement = np.vectorize(get_complement, otypes=[object])
            complemented_ref = complement(query_ref)
            complemented_alt = complement(query_alt)
            same_orientation |= (
                (complemented_ref == reference_ref) & (complemented_alt == reference_alt)
            )
            swapped_orientation |= (
                (complemented_ref == reference_alt) & (complemented_alt == reference_ref)
            )

        # Filter out ambiguous variants where `ref` and `alt` alleles match (ref=alt)
        not_ambiguous = query_ref != query_alt

        flip_mask = swapped_orientation & ~same_orientation & not_ambiguous
        flip_idx_query = query_idx[flip_mask]

        if not flip_idx_query.size:
            log.info('No variant flips found to correct.')
            return self if not inplace else None

        log.info(f'Correcting {len(flip_idx_query)} variant flips...')
        has_dosages = self.genotypes is not None and self.genotypes.ndim == 2
        flipped_gp = None
        ploidy = 2
        if self.calldata_gp is not None:
            selected_gp = np.asanyarray(self.calldata_gp)[flip_idx_query]
            flipped_gp, excluded = _probabilities_and_exclusions(
                selected_gp, np.result_type(selected_gp.dtype, np.float32),
            )
            if has_dosages:
                ploidy = np.empty(flipped_gp.shape[:2], dtype=np.int16)
            for i, probabilities in enumerate(flipped_gp):
                sample_ploidy = self._flip_biallelic_probabilities(probabilities)
                if has_dosages:
                    ploidy[i] = sample_ploidy

        if has_dosages and self.calldata_ploidy is not None:
            stored_ploidy = self.calldata_ploidy[flip_idx_query]
            if flipped_gp is None:
                ploidy = stored_ploidy
            else:
                ploidy = np.where(np.isfinite(flipped_gp).any(axis=2), ploidy, stored_ploidy)

        flipped_gt = None
        if self.genotypes is not None:
            flipped_gt = np.asanyarray(self.genotypes)[flip_idx_query]
            if flipped_gt.ndim not in (2, 3):
                raise ValueError("`genotypes` must be a 2D dosage or 3D allele-call array.")
            total = 1 if flipped_gt.ndim == 3 else ploidy
            called = np.ma.filled(np.isfinite(flipped_gt) & (flipped_gt >= 0), False)
            flipped_gt[called] = (total - flipped_gt)[called]

        info = self.variants_info
        if info is not None and len(info):
            info = np.array(info, dtype=object, copy=True)
            dropped = set()
            for idx in flip_idx_query:
                info[idx] = _flipped_variant_info(info[idx], dropped)
            if dropped:
                warnings.warn(
                    "Removed INFO fields from flipped rows with unknown or unavailable allele mapping: "
                    + ", ".join(sorted(dropped)), stacklevel=2,
                )

        corrected = self if inplace else self.copy()
        # VCF reads can store single-base alleles in fixed-width string arrays.
        # Widen each column before assigning a longer insertion or deletion allele.
        for field, replacements in (("variants_ref", reference_ref[flip_mask]),
                                    ("variants_alt", reference_alt[flip_mask])):
            labels = np.asarray(corrected[field])
            dtype = np.result_type(labels.dtype, replacements.dtype)
            labels = labels.astype(dtype, copy=not labels.flags.writeable)
            labels[flip_idx_query] = replacements
            corrected[field] = labels
        if info is not None and len(info):
            corrected.variants_info = info
        if flipped_gp is not None:
            # Unmasked NaNs from a merge must remain eligible for GT fallback.
            if excluded is not None:
                flipped_gp = _mask_calls(flipped_gp, excluded)
            corrected.calldata_gp[flip_idx_query] = flipped_gp
        if flipped_gt is not None:
            corrected.genotypes[flip_idx_query] = flipped_gt
        return None if inplace else corrected

    @classmethod
    def _flip_biallelic_probabilities(cls, probabilities: np.ndarray) -> np.ndarray:
        """Flip one variant's sample probabilities in place and return ploidies for dosage flips."""
        widths = cls._validate_bgen_probability_padding(probabilities)
        columns = np.arange(probabilities.shape[1])
        if cls._bgen_biallelic_rows_look_phased(probabilities, widths):
            # Swap REF and ALT within each haplotype, preserving haplotype order.
            flipped_columns = columns ^ 1
            ploidy = widths // 2
        else:
            # Unphased states are ordered by ALT copy count, from zero to ploidy.
            flipped_columns = widths[:, None] - 1 - columns
            ploidy = widths - 1
        order = np.where(columns < widths[:, None], flipped_columns, columns)
        probabilities[:] = np.take_along_axis(probabilities, order, axis=1)
        # A called dosage without probabilities retains the diploid convention.
        return np.where(widths == 0, 2, ploidy)

    def remove_mismatching_variants(
        self,
        snpobj: 'SNPObject',
        index_by: str = 'pos',
        common_variants_intersection: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        inplace: bool = False
    ) -> Optional['SNPObject']:
        """
        Remove variants from `self`, where reference (`variants_ref`) and/or alternate (`variants_alt`) alleles
        do not match with a reference `snpobj`.

        Args:
            snpobj (SNPObject):
                The reference SNPObject to compare against.
            index_by (str, default='pos'):
                Criteria for matching variants. Options:
                - `'pos'`: Matches by chromosome and position (`variants_chrom`, `variants_pos`), e.g., 'chr1-12345'.
                - `'id'`: Matches by variant ID alone (`variants_id`), e.g., 'rs123'.
                - `'pos+id'`: Matches by chromosome, position, and ID (`variants_chrom`, `variants_pos`, `variants_id`), e.g., 'chr1-12345-rs123'.
                Default is 'pos'.
            common_variants_intersection (tuple of arrays, optional):
                Precomputed indices of common variants between `self` and the reference `snpobj`.
                If None, the intersection is computed within the function.
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` without
                mismatching variants. Default is False.

        Returns:
            Optional[SNPObject]:
                A new `SNPObject` without mismatching variants if `inplace=False`.
                If `inplace=True`, modifies `self` in place and returns None.
        """
        # Get common variant indices if not provided
        if common_variants_intersection is not None:
            query_idx, reference_idx = common_variants_intersection
        else:
            _, query_idx, reference_idx = self.get_common_variants_intersection(snpobj, index_by=index_by)

        # Vectorized comparison of `ref` and `alt` alleles
        ref_mismatch = self['variants_ref'][query_idx] != snpobj['variants_ref'][reference_idx]
        alt_mismatch = self['variants_alt'][query_idx] != snpobj['variants_alt'][reference_idx]
        mismatch_mask = ref_mismatch | alt_mismatch

        # Identify indices in `self` of mismatching variants
        mismatch_idx = query_idx[mismatch_mask]

        # Compute total number of variant mismatches
        total_mismatches = np.sum(mismatch_mask)

        # Filter out mismatching variants
        log.debug(f'Removing {total_mismatches} mismatching variants...')
        return self.filter_variants(indexes=mismatch_idx, include=False, inplace=inplace)

    def shuffle_variants(self, inplace: bool = False) -> Optional['SNPObject']:
        """
        Randomly shuffle the positions of variants in the SNPObject, ensuring that all associated
        data (e.g., `genotypes` and variant-specific attributes) remain aligned.

        Args:
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with
                shuffled variants. Default is False.

        Returns:
            Optional[SNPObject]:
                A new `SNPObject` with shuffled variant positions if `inplace=False`.
                If `inplace=True`, modifies `self` in place and returns None.
        """
        # Generate a random permutation index for shuffling variant positions
        shuffle_index = np.random.permutation(self.n_snps)

        # Apply shuffling to all relevant attributes using the class's dictionary-like interface
        target = self if inplace else self.copy()
        for key in target.keys():
            if target[key] is not None:
                if key in ('genotypes', 'calldata_lai', 'calldata_gp', 'calldata_ploidy'):
                    target[key] = target[key][shuffle_index, ...]
                elif 'variant' in key:
                    arr = np.asanyarray(target[key])
                    if arr.shape[0] == 0 and self.n_snps > 0:
                        target[key] = None
                        continue
                    target[key] = arr[shuffle_index]
        return None if inplace else target

    def set_empty_to_missing(self, inplace: bool = False) -> Optional['SNPObject']:
        """
        Replace empty strings `''` with missing values `'.'` in attributes of `self`.

        Args:
            inplace (bool, default=False):
                If True, modifies `self` in place. If False, returns a new `SNPObject` with empty
                strings `''` replaced by missing values `'.'`. Default is False.

        Returns:
            Optional[SNPObject]:
                A new `SNPObject` with empty strings replaced if `inplace=False`.
                If `inplace=True`, modifies `self` in place and returns None.
        """
        if inplace:
            if self.variants_alt is not None:
                self.variants_alt[self.variants_alt == ''] = '.'
            if self.variants_ref is not None:
                self.variants_ref[self.variants_ref == ''] = '.'
            if self.variants_qual is not None:
                self.variants_qual = self.variants_qual.astype(str)
                self.variants_qual[(self.variants_qual == '') | (self.variants_qual == 'nan')] = '.'
            if self.variants_chrom is not None:
                self.variants_chrom = self.variants_chrom.astype(str)
                self.variants_chrom[self.variants_chrom == ''] = '.'
            if self.variants_filter_pass is not None:
                self.variants_filter_pass[self.variants_filter_pass == ''] = '.'
            if self.variants_id is not None:
                self.variants_id[self.variants_id == ''] = '.'
            if self.variants_info is not None:
                self.variants_info = self.variants_info.astype(str)
                self.variants_info[(self.variants_info == '') | (self.variants_info == 'nan')] = '.'
            return self
        else:
            snpobj = self.copy()
            if snpobj.variants_alt is not None:
                snpobj.variants_alt[snpobj.variants_alt == ''] = '.'
            if snpobj.variants_ref is not None:
                snpobj.variants_ref[snpobj.variants_ref == ''] = '.'
            if snpobj.variants_qual is not None:
                snpobj.variants_qual = snpobj.variants_qual.astype(str)
                snpobj.variants_qual[(snpobj.variants_qual == '') | (snpobj.variants_qual == 'nan')] = '.'
            if snpobj.variants_chrom is not None:
                snpobj.variants_chrom[snpobj.variants_chrom == ''] = '.'
            if snpobj.variants_filter_pass is not None:
                snpobj.variants_filter_pass[snpobj.variants_filter_pass == ''] = '.'
            if snpobj.variants_id is not None:
                snpobj.variants_id[snpobj.variants_id == ''] = '.'
            if snpobj.variants_info is not None:
                snpobj.variants_info = snpobj.variants_info.astype(str)
                snpobj.variants_info[(snpobj.variants_info == '') | (snpobj.variants_info == 'nan')] = '.'
            return snpobj

    def convert_to_window_level(
        self,
        window_size: Optional[int] = None,
        physical_pos: Optional[np.ndarray] = None,
        chromosomes: Optional[np.ndarray] = None,
        window_sizes: Optional[np.ndarray] = None,
        laiobj: Optional['LocalAncestryObject'] = None
    ) -> 'LocalAncestryObject':
        """
        Aggregate the `calldata_lai` attribute into genomic windows within a
        `snputils.ancestry.genobj.LocalAncestryObject`.

        Window definitions are resolved in this precedence order: fixed window
        size via ``window_size``; explicit boundaries via ``physical_pos``
        (optionally with ``chromosomes`` and ``window_sizes``); or reuse of
        existing window metadata from ``laiobj``.
        Each row of ``calldata_lai`` must have a corresponding chromosome and position entry.
        SNPs with null or masked chromosome labels or positions are skipped with a warning.
        Windows with a masked chromosome, start, or end receive NaN ancestry.

        Args:
            window_size (int, optional):
                Target number of SNP records per window, ordered by position within each chromosome.
                A shorter chromosome forms one window. Otherwise, the last window includes any
                remainder. If a window would start partway through a group of records at the same
                position, it starts at the first such record. Windows with identical starts merge.
            physical_pos (array of shape (n_windows, 2), optional):
                A 2D array containing the start and end physical positions for each window.
            chromosomes (array of shape (n_windows,), optional):
                An array with chromosome numbers corresponding to each genomic window.
            window_sizes (array of shape (n_windows,), optional):
                An array specifying the number of SNPs in each genomic window.
            laiobj (LocalAncestryObject, optional):
                A reference `LocalAncestryObject` from which to copy existing window definitions.

        Returns:
            LocalAncestryObject:
                A LocalAncestryObject containing window-level ancestry data.
        """
        from snputils.ancestry.genobj.local import LocalAncestryObject

        if window_size is None and physical_pos is None and laiobj is None:
            raise ValueError("One of `window_size`, `physical_pos`, or `laiobj` must be provided.")

        if window_size is not None:
            window_size = operator.index(window_size)
            if window_size <= 0:
                raise ValueError("`window_size` must be a positive integer.")

        if self.variants_chrom is None or self.variants_pos is None or self.calldata_lai is None:
            raise ValueError("`variants_chrom`, `variants_pos`, and `calldata_lai` are required for window conversion.")

        chrom_labels = np.atleast_1d(np.asarray(self.variants_chrom))
        positions = np.atleast_1d(np.asarray(self.variants_pos))
        n_lai = self.calldata_lai.shape[0]
        if not (len(chrom_labels) == len(positions) == n_lai):
            raise ValueError(
                "Window conversion requires the same number of variants in all three arrays "
                f"(variants_chrom={len(chrom_labels)}, variants_pos={len(positions)}, calldata_lai={n_lai})."
            )

        snps_by_chrom = snp_indices_by_chromosome(self.variants_chrom, self.variants_pos)
        chrom_dtype = chrom_labels.dtype
        if window_size is not None:
            physical_pos = []   # Boundaries [start, end] of each window
            chromosomes = []    # Chromosome for each window
            window_sizes = []   # Number of SNPs for each window
            window_indices = []
            for chrom, chrom_indices in snps_by_chrom.items():
                if chrom_indices.size == 0:
                    continue
                order = np.argsort(positions[chrom_indices], kind="stable")
                chrom_indices = chrom_indices[order]
                sorted_positions = positions[chrom_indices]

                n_windows_chrom = max(1, chrom_indices.size // window_size)
                start_positions = sorted_positions[:n_windows_chrom * window_size:window_size]
                # Inclusive coordinate bounds must assign all records at a position to one window.
                window_starts = np.unique(np.searchsorted(sorted_positions, start_positions, side="left"))
                for indices in np.split(chrom_indices, window_starts[1:]):
                    window_indices.append(indices)
                    physical_pos.append([positions[indices[0]], positions[indices[-1]]])
                    chromosomes.append(chrom)
                    window_sizes.append(indices.size)

            physical_pos = np.asarray(physical_pos, dtype=positions.dtype).reshape(-1, 2)
            chromosomes = np.asarray(chromosomes, dtype=chrom_dtype)
            window_sizes = np.asarray(window_sizes, dtype=int)

        else:
            if physical_pos is None:
                physical_pos = laiobj.physical_pos
                chromosomes = laiobj.chromosomes
                window_sizes = laiobj.window_sizes
            elif chromosomes is None:
                chroms_with_positions = [chrom for chrom, indices in snps_by_chrom.items() if indices.size]
                candidate_chroms = chroms_with_positions or list(snps_by_chrom)
                if len(candidate_chroms) != 1:
                    raise ValueError("Multiple chromosomes detected, but `chromosomes` was not provided.")
                chromosomes = np.full(physical_pos.shape[0], candidate_chroms[0], dtype=chrom_dtype)

        # Allocate an output LAI array
        n_windows = physical_pos.shape[0]
        n_samples = self.n_samples
        if self.calldata_lai.ndim == 3:
            lai = np.zeros((n_windows, n_samples, 2))
        else:
            lai = np.zeros((n_windows, n_samples*2))

        from snputils._utils.ancestry import canonical_chromosome

        empty_indices = np.empty(0, dtype=np.intp)
        canonical_snps_by_chrom: Optional[Dict[str, np.ndarray]] = None
        for i, ((start, end), chrom) in enumerate(zip(physical_pos, chromosomes)):
            if window_size is not None:
                indices = window_indices[i]
            elif np.ma.is_masked(chrom) or np.ma.is_masked(start) or np.ma.is_masked(end):
                indices = empty_indices
            else:
                if chrom in snps_by_chrom:
                    candidates = snps_by_chrom[chrom]
                else:
                    if canonical_snps_by_chrom is None:
                        grouped_canon: Dict[str, List[np.ndarray]] = {}
                        for raw_chrom, raw_indices in snps_by_chrom.items():
                            grouped_canon.setdefault(canonical_chromosome(raw_chrom), []).append(raw_indices)
                        canonical_snps_by_chrom = {
                            key: parts[0] if len(parts) == 1 else np.sort(np.concatenate(parts))
                            for key, parts in grouped_canon.items()
                        }
                    candidates = canonical_snps_by_chrom.get(canonical_chromosome(chrom), empty_indices)
                chrom_positions = positions[candidates]
                indices = candidates[(chrom_positions >= start) & (chrom_positions <= end)]
            if indices.size:
                lai[i] = self._window_ancestry_mode(self.calldata_lai[indices])
            else:
                lai[i] = np.nan

        # Generate haplotype labels, e.g. "Sample1.0", "Sample1.1"
        sample_labels = self.samples if self.samples is not None else [f"sample_{idx}" for idx in range(n_samples)]
        haplotypes = [f"{sample}.{i}" for sample in sample_labels for i in range(2)]

        # If original data was (n_snps, n_samples, 2), flatten to (n_windows, n_samples*2)
        if self.calldata_lai.ndim == 3:
            lai = lai.reshape(n_windows, n_samples * 2)

        # Aggregate into a LocalAncestryObject
        return LocalAncestryObject(
            haplotypes=haplotypes,
            lai=lai,
            samples=self.samples,
            ancestry_map=self.ancestry_map,
            window_sizes=window_sizes,
            physical_pos=physical_pos,
            chromosomes=chromosomes
        )

    @staticmethod
    def _window_ancestry_mode(calls: np.ndarray) -> np.ndarray:
        if np.ma.isMaskedArray(calls):
            calls = np.where(np.ma.getmaskarray(calls), np.nan, np.asarray(calls, dtype=float))
        if calls.dtype.kind in "iu" and calls.size:
            minimum = int(calls.min())
            label_count = int(calls.max()) - minimum + 1
            if label_count <= 8:
                labels = np.arange(label_count, dtype=calls.dtype) + calls.dtype.type(minimum)
                counts = [np.count_nonzero(calls == label, axis=0) for label in labels]
                # SciPy chooses the smallest label when counts tie.
                return labels[np.argmax(counts, axis=0)]
        return mode(calls, axis=0, nan_policy="omit").mode

    def save(self, file: Union[str, Path]) -> None:
        """
        Save the data stored in `self` to a specified file.

        The format of the saved file is determined by the file extension provided in the `file`
        argument.

        Supported formats:

        - `.bed`: Binary PED (Plink) format.
        - `.bgen`: BGEN genotype probability format.
        - `.pgen`: Plink2 binary genotype format.
        - `.vcf`, `.vcf.gz`: Plain or BGZF-compressed Variant Call Format.
        - `.bcf`: Binary Call Format.
        - `.pkl`: Pickle format for saving `self` in serialized form.

        Args:
            file (str or pathlib.Path):
                Path to the file where the data will be saved. The extension of the file determines the save format.
                Supported extensions: `.bed`, `.bgen`, `.pgen`, `.vcf`, `.vcf.gz`, `.bcf`, `.pkl`.
        """
        ext = Path(file).suffix.lower()
        if ext == '.bed':
            self.save_bed(file)
        elif ext == '.bgen':
            self.save_bgen(file)
        elif ext == '.pgen':
            self.save_pgen(file)
        elif ext == '.vcf' or Path(file).name.lower().endswith('.vcf.gz'):
            self.save_vcf(file)
        elif ext == '.bcf':
            self.save_bcf(file)
        elif ext == '.pkl':
            self.save_pickle(file)
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

    def save_bed(
        self,
        file: Union[str, Path],
        rename_missing_values: bool = True,
        before: Union[int, float, str] = -1,
        after: Union[int, float, str] = '.',
        sample_phenotype: Optional[Union[np.ndarray, Sequence[Union[str, int, float]], str, int, float]] = None,
    ) -> None:
        """
        Save the data stored in `self` to a `.bed` file.

        Args:
            file (str or pathlib.Path):
                Path to the file where the data will be saved. It should end with `.bed`.
                If the provided path does not have this extension, it will be appended.
            rename_missing_values (bool, optional):
                If True, renames potential missing values in `genotypes` before writing.
            before (int, float, or str, default=-1):
                The current representation of missing values in `genotypes`.
            after (int, float, or str, default='.'):
                The value that will replace `before`.
            sample_phenotype (optional):
                PLINK phenotype value per sample, or a scalar used for all samples.
        """
        from snputils.snp.io.write.bed import BEDWriter
        writer = BEDWriter(snpobj=self, filename=file)
        writer.write(
            rename_missing_values=rename_missing_values,
            before=before,
            after=after,
            sample_phenotype=sample_phenotype,
        )

    def save_pgen(self, file: Union[str, Path]) -> None:
        """
        Save the data stored in `self` to a `.pgen` file.

        Args:
            file (str or pathlib.Path):
                Path to the file where the data will be saved. It should end with `.pgen`.
                If the provided path does not have this extension, it will be appended.
        """
        from snputils.snp.io.write.pgen import PGENWriter
        writer = PGENWriter(snpobj=self, filename=file)
        writer.write()

    def save_bgen(self, file: Union[str, Path]) -> None:
        """
        Save the data stored in `self` to a `.bgen` file.

        Args:
            file (str or pathlib.Path):
                Path to the file where the data will be saved. It should end with `.bgen`.
                If the provided path does not have this extension, it will be appended.
        """
        from snputils.snp.io.write.bgen import BGENWriter
        writer = BGENWriter(snpobj=self, filename=file)
        writer.write()

    def save_vcf(self, file: Union[str, Path]) -> None:
        """
        Save the data as plain VCF or as BGZF-compressed VCF with a `.vcf.gz` suffix.

        Args:
            file (str or pathlib.Path):
                Output path ending in `.vcf` or `.vcf.gz`. A missing VCF suffix is appended.
        """
        from snputils.snp.io.write.vcf import VCFWriter
        writer = VCFWriter(snpobj=self, filename=file)
        writer.write()

    def save_bcf(self, file: Union[str, Path], phased: bool = False) -> None:
        """
        Save the data stored in `self` to a `.bcf` file.

        Args:
            file (str or pathlib.Path):
                Path to the file where the data will be saved. It should end with `.bcf`.
                If the provided path does not have this extension, it will be appended.
            phased (bool, optional):
                If True, genotype data is written in phased format.
                If False, genotype data is written in unphased format. Defaults to False.
        """
        from snputils.snp.io.write.bcf import BCFWriter
        writer = BCFWriter(snpobj=self, filename=file, phased=phased)
        writer.write()

    def save_pickle(self, file: Union[str, Path]) -> None:
        """
        Save `self` in serialized form to a `.pkl` file.

        Args:
            file (str or pathlib.Path):
                Path to the file where the data will be saved. It should end with `.pkl`.
                If the provided path does not have this extension, it will be appended.
        """
        import pickle
        with open(file, 'wb') as file:
            pickle.dump(self, file)

    @staticmethod
    def _match_to_replace(val: Union[str, int, float], dictionary: Dict[Any, Any], regex: bool = True) -> Union[str, int, float]:
        """
        Find a matching key in the provided dictionary for the given value `val`
        and replace it with the corresponding value.

        Args:
            val (str, int, or float):
                The value to be matched and potentially replaced.
            dictionary (Dict):
                A dictionary containing keys and values for matching and replacement.
                The keys should match the data type of `val`.
            regex (bool):
                If True, interprets keys in `dictionary` as regular expressions.
                Default is True.

        Returns:
            str, int, or float:
                The replacement value from `dictionary` if a match is found; otherwise, the original `val`.
        """
        if regex:
            # Use regular expression matching to find replacements
            for key, value in dictionary.items():
                if isinstance(key, str):
                    match = re.match(key, val)
                    if match:
                        # Replace using the first matching regex pattern
                        return re.sub(key, value, val)
            # Return the original value if no regex match is found
            return val
        else:
            # Return the value for `val` if present in `dictionary`; otherwise, return `val`
            return dictionary.get(val, val)

    @staticmethod
    def _get_chromosome_number(chrom_string: str) -> Union[int, str]:
        """
        Extracts the chromosome number from the given chromosome string.

        Args:
            chrom_string (str):
                The chromosome identifier.

        Returns:
            int or str:
                The numeric representation of the chromosome if detected.
                Returns 10001 for 'X' or 'chrX', 10002 for 'Y' or 'chrY',
                and the original `chrom_string` if unrecognized.
        """
        if chrom_string.isdigit():
            return int(chrom_string)
        else:
            chrom_num = re.search(r'\d+', chrom_string)
            if chrom_num:
                return int(chrom_num.group())
            elif chrom_string.lower() in ['x', 'chrx']:
                return 10001
            elif chrom_string.lower() in ['y', 'chry']:
                return 10002
            else:
                log.warning(f"Chromosome nomenclature not standard. Chromosome: {chrom_string}")
                return chrom_string

    def _sanity_check(self) -> None:
        """
        Perform sanity checks to ensure LAI and ancestry map consistency.

        This method checks that all unique ancestries in the LAI data are represented
        in the ancestry map if it is provided.
        """
        if self.__calldata_lai is not None and self.__ancestry_map is not None:
            unique_ancestries = np.unique(known_lai_values(self.__calldata_lai))
            missing_ancestries = [anc for anc in unique_ancestries if str(anc) not in self.__ancestry_map]
            if missing_ancestries:
                warnings.warn(f"Missing ancestries in ancestry_map: {missing_ancestries}")
        if self.__sample_fid is not None:
            if self.__samples is None:
                raise ValueError("'sample_fid' is set but 'samples' is None; both are required together.")
            if len(self.__sample_fid) != len(self.__samples):
                raise ValueError(
                    f"Length mismatch: sample_fid has {len(self.__sample_fid)} entries "
                    f"but samples has {len(self.__samples)}."
                )
        if self.__sample_sex is not None:
            if self.__samples is None:
                raise ValueError("'sample_sex' is set but 'samples' is None; both are required together.")
            if len(self.__sample_sex) != len(self.__samples):
                raise ValueError(
                    f"Length mismatch: sample_sex has {len(self.__sample_sex)} entries "
                    f"but samples has {len(self.__samples)}."
                )
