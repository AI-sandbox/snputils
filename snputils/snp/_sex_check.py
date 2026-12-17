"""Reference-free genetic sex checking from chromosome-X zygosity distributions.

Zigo uses the ratio of homozygous-alternate to heterozygous calls. See
Molina-Sedano, Mas Montserrat, and Ioannidis (2026),
https://doi.org/10.64898/2026.03.15.711924.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from functools import lru_cache
from importlib import resources
from typing import Any, Optional, Tuple, Union

import numpy as np
import pandas as pd

from snputils._utils.genotypes import _genotypes_with_missing
from snputils.snp.genobj import SNPObject


_DEFAULT_X_CHROMOSOMES = ("X", "chrX", "23")
_NONPAR_START = 2_781_480
_NONPAR_END = 154_931_043
_SNP_ALLELES = tuple("ACGTacgt") + tuple(base.encode() for base in "ACGTacgt")


def _normalize_chromosome(value: Any) -> str:
    text = str(value).strip().lower()
    for prefix in ("chrom", "chr", "chm"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text


def _x_variant_mask(
    snpobj: SNPObject,
    n_variants: int,
    *,
    x_chromosomes: Union[str, Sequence[Union[str, int]]],
    assume_x: bool,
) -> np.ndarray:
    if assume_x:
        return np.ones(n_variants, dtype=bool)

    chromosomes = snpobj.variants_chrom
    if chromosomes is None or (n_variants > 0 and np.asarray(chromosomes).size == 0):
        raise ValueError(
            "Sex checking requires chromosome metadata to select chromosome X. "
            "Pass `assume_x=True` only when every variant in the SNPObject is from chromosome X."
        )

    chromosomes = np.asarray(chromosomes)
    if chromosomes.ndim != 1 or chromosomes.shape[0] != n_variants:
        raise ValueError(
            "`variants_chrom` must be one-dimensional and aligned with the genotype variant axis."
        )

    requested = [x_chromosomes] if isinstance(x_chromosomes, str) else list(x_chromosomes)
    normalized_x = {_normalize_chromosome(value) for value in requested}
    mask = np.fromiter(
        (_normalize_chromosome(value) in normalized_x for value in chromosomes),
        dtype=bool,
        count=n_variants,
    )
    if not np.any(mask):
        available = list(dict.fromkeys(str(value) for value in chromosomes))
        preview = available[:10]
        suffix = "..." if len(available) > len(preview) else ""
        raise ValueError(
            "No chromosome-X variants were found. "
            f"Observed chromosome labels: {preview}{suffix}."
        )
    return mask


def _zigo_variant_mask(
    snpobj: SNPObject,
    n_variants: int,
    *,
    x_chromosomes: Union[str, Sequence[Union[str, int]]] = _DEFAULT_X_CHROMOSOMES,
    assume_x: bool = False,
    pass_only: bool = False,
) -> np.ndarray:
    keep = _x_variant_mask(snpobj, n_variants, x_chromosomes=x_chromosomes, assume_x=assume_x)
    for field in ("variants_pos", "variants_ref", "variants_alt"):
        values = getattr(snpobj, field)
        if values is None or np.size(values) == 0:
            continue  # Metadata-free SNPObjects can supply preselected sites.
        values = np.asarray(values)
        if values.shape != (n_variants,):
            raise ValueError(f"`{field}` must be aligned with the genotype variant axis.")
        if field == "variants_pos":
            positions = pd.to_numeric(values, errors="coerce")
            keep &= (positions >= _NONPAR_START) & (positions <= _NONPAR_END)
        else:
            keep &= pd.Series(values, copy=False).isin(_SNP_ALLELES).to_numpy()
    if pass_only:
        filters = np.asarray(snpobj.variants_filter_pass)
        if filters.shape != (n_variants,):
            raise ValueError("`pass_only=True` requires variant-aligned FILTER metadata.")
        keep &= filters if filters.dtype.kind == "b" else np.isin(filters, ("PASS", "."))
    if not np.any(keep):
        raise ValueError("No biallelic SNPs remain in the non-PAR region of chromosome X.")
    return keep


def _zygosity_distribution(
    genotypes: np.ndarray, ploidy: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Count genotype classes after orienting each multi-sample site to its major allele."""
    gt = _genotypes_with_missing(genotypes)
    if gt.dtype.kind not in "biuf":
        raise ValueError("Sex checking requires numeric hard-call genotypes.")

    if gt.ndim == 2:
        copies = 2 if ploidy is None else ploidy
        valid = ((gt == 0) | (gt == 1) | (gt == 2)) & (gt <= copies)
        valid &= (copies == 1) | (copies == 2)
        alt = np.where(valid, gt, 0).astype(np.int8)
        ref = np.where(valid, copies - alt, 0)
    elif gt.ndim == 3 and gt.shape[2] == 2:
        ref = (gt == 0).sum(axis=2, dtype=np.int8)
        alt = (gt == 1).sum(axis=2, dtype=np.int8)
        # A single called allele paired with missing padding encodes a haploid.
        missing = (gt < 0) | np.isnan(gt)
        copies = ref + alt
        valid = (copies > 0) & (copies + missing.sum(axis=2, dtype=np.int8) == 2)
        if ploidy is not None:
            valid &= ((ploidy == 1) | (ploidy == 2)) & (copies == ploidy)
        ref[~valid] = 0
        alt[~valid] = 0
    else:
        raise ValueError("Sex checking requires 2D dosages or allele pairs with shape (variants, samples, 2).")

    if gt.shape[1] > 1:
        # Count one allele per haploid and two per diploid. Ties keep REF.
        flip = (alt.sum(axis=1) > ref.sum(axis=1))[:, None]
        ref, alt = np.where(flip, alt, ref), np.where(flip, ref, alt)

    counts = np.column_stack((
        (valid & (alt == 0)).sum(axis=0),
        ((ref > 0) & (alt > 0)).sum(axis=0),
        (valid & (ref == 0)).sum(axis=0),
    ))
    n_called = counts.sum(axis=1)
    return counts / np.maximum(n_called[:, None], 1), n_called


@lru_cache(maxsize=1)
def _zigo_intercept() -> float:
    model = resources.files("snputils.snp").joinpath("models", "zigo_ratio.json")
    with model.open("r", encoding="utf-8") as handle:
        return float(json.load(handle)["intercept"])


def _predict_zigo(frequencies: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    frequencies = np.asarray(frequencies, dtype=np.float64)
    if frequencies.ndim != 2 or frequencies.shape[1] != 3:
        raise ValueError("Zigo inference requires a feature matrix with shape (n_samples, 3).")
    het, hom_alt = frequencies[:, 1], frequencies[:, 2]
    ratio = np.divide(hom_alt, het, out=np.zeros_like(het), where=het > 0)
    p_male = np.clip(1.0 / (1.0 + np.exp(-(ratio + _zigo_intercept()))), 1e-6, 1.0 - 1e-6)
    p_male[het == 0] = 1.0
    return p_male, 1.0 - p_male


def _normalize_reported_sex(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass

    normalized = str(value).strip().lower()
    if normalized in {"1", "m", "male"}:
        return "male"
    if normalized in {"2", "f", "female"}:
        return "female"
    return None


def _reported_sex_values(
    snpobj: SNPObject,
    sample_ids: np.ndarray,
    reported_sex: Optional[Union[Mapping[str, Any], Sequence[Any], np.ndarray]],
) -> np.ndarray:
    source: Any = snpobj.sample_sex if reported_sex is None else reported_sex
    if source is None:
        return np.full(sample_ids.shape[0], None, dtype=object)

    if isinstance(source, Mapping):
        values = [source.get(str(sample)) for sample in sample_ids]
    else:
        if isinstance(source, (str, bytes)):
            raise TypeError("`reported_sex` must be a sample-aligned sequence or mapping, not a string.")
        values = np.asarray(source, dtype=object).ravel()
        if values.shape[0] != sample_ids.shape[0]:
            raise ValueError(
                f"`reported_sex` has {values.shape[0]} entries, expected {sample_ids.shape[0]}."
            )

    return np.asarray([_normalize_reported_sex(value) for value in values], dtype=object)


def sex_check(
    snpobj: SNPObject,
    reported_sex: Optional[Union[Mapping[str, Any], Sequence[Any], np.ndarray]] = None,
    *,
    x_chromosomes: Union[str, Sequence[Union[str, int]]] = _DEFAULT_X_CHROMOSOMES,
    assume_x: bool = False,
    low_information_threshold: int = 500,
    pass_only: bool = False,
) -> pd.DataFrame:
    """Infer genetic sex from chromosome-X zygosity distributions using Zigo.

    The function consumes hard-call genotypes already represented by a
    :class:`~snputils.SNPObject`. Chromosome-X variants are selected from
    ``variants_chrom``. The report contains the normalized frequencies
    of homozygous-reference, heterozygous, and homozygous-alternate calls.
    Sites with position and allele metadata are filtered to biallelic A/C/G/T
    SNPs at X:2,781,480-154,931,043 (inclusive). When those fields are omitted,
    supply sites already selected by those criteria. For multiple samples,
    each site's major allele serves as reference, with ties retaining REF.
    Haploid dosages require ``calldata_ploidy`` to distinguish them from diploids.

    Args:
        snpobj:
            SNP data with 2D dosage calls ``(variants, samples)`` or 3D biallelic
            allele calls ``(variants, samples, 2)``.
        reported_sex:
            Optional sample-aligned sex values or mapping from sample ID to sex.
            Values ``1``/``M``/``male`` and ``2``/``F``/``female`` are recognized.
            If omitted, ``snpobj.sample_sex`` is used when available.
        x_chromosomes:
            Chromosome labels treated as X. Defaults to ``X``, ``chrX``, and the
            PLINK numeric label ``23``.
        assume_x:
            Treat every variant as chromosome X. Use only when chromosome metadata
            is unavailable and the object is known to contain X variants exclusively.
        low_information_threshold:
            Callable genotype count below which a non-empty sample is marked
            ``low_information``. The prediction is retained. Set to 0 to disable
            this flag.
        pass_only:
            Select true entries in a boolean ``variants_filter_pass`` array, or
            PASS and "." entries when raw FILTER strings are available.

    Returns:
        A sample-level DataFrame containing reported and inferred sex, comparison
        status, male/female probabilities, callable counts, normalized Zigo
        features, and a QC status.

    Raises:
        TypeError: If ``snpobj`` is not an SNPObject.
        ValueError: If hard calls or chromosome-X variants are unavailable.

    Notes:
        This integrates the Zigo ratio model for *Sex checking by zygosity
        distributions* (Molina-Sedano et al., 2026),
        https://doi.org/10.64898/2026.03.15.711924. The model was not designed to
        diagnose sex-chromosome aneuploidies.
    """
    if not isinstance(snpobj, SNPObject):
        raise TypeError("`snpobj` must be an SNPObject.")
    if (
        isinstance(low_information_threshold, bool)
        or not isinstance(low_information_threshold, (int, np.integer))
        or int(low_information_threshold) < 0
    ):
        raise ValueError("`low_information_threshold` must be a non-negative integer.")
    low_information_threshold = int(low_information_threshold)

    if snpobj.genotypes is None:
        if snpobj.calldata_gp is not None:
            raise ValueError(
                "Sex checking requires hard-call genotypes; genotype probabilities must be hard-called first."
            )
        raise ValueError("Sex checking requires genotype data in `SNPObject.genotypes`.")

    genotypes = np.asanyarray(snpobj._masked_hard_calls())
    if genotypes.ndim not in (2, 3):
        raise ValueError("Sex checking requires a 2D dosage or 3D allele-call genotype array.")
    n_variants, n_samples = genotypes.shape[:2]
    x_mask = _zigo_variant_mask(
        snpobj,
        n_variants,
        x_chromosomes=x_chromosomes,
        assume_x=assume_x,
        pass_only=pass_only,
    )
    ploidy = snpobj.calldata_ploidy
    if not x_mask.all():
        genotypes = genotypes[x_mask]
        if ploidy is not None:
            ploidy = ploidy[x_mask]
    frequencies, n_called = _zygosity_distribution(genotypes, ploidy)
    probabilities_male, probabilities_female = _predict_zigo(frequencies)

    no_data = n_called == 0
    probabilities_male[no_data] = np.nan
    probabilities_female[no_data] = np.nan

    inferred_sex = np.full(n_samples, None, dtype=object)
    informative = ~no_data
    inferred_sex[informative] = np.where(
        probabilities_male[informative] > 0.5, "male", "female"
    )

    if snpobj.samples is None:
        sample_ids = np.asarray([f"sample{i + 1}" for i in range(n_samples)], dtype=object)
    else:
        sample_ids = np.asarray(snpobj.samples, dtype=object).ravel()
        if sample_ids.shape[0] != n_samples:
            raise ValueError("`samples` must be aligned with the genotype sample axis.")

    if snpobj.sample_fid is None:
        family_ids = sample_ids.copy()
    else:
        family_ids = np.asarray(snpobj.sample_fid, dtype=object).ravel()
        if family_ids.shape[0] != n_samples:
            raise ValueError("`sample_fid` must be aligned with the genotype sample axis.")

    reported = _reported_sex_values(snpobj, sample_ids, reported_sex)
    status = np.full(n_samples, "not_compared", dtype=object)
    status[no_data] = "unknown"
    has_reported_sex = np.fromiter(
        (value is not None for value in reported), dtype=bool, count=n_samples
    )
    comparable = informative & has_reported_sex
    status[comparable] = np.where(
        reported[comparable] == inferred_sex[comparable], "match", "mismatch"
    )

    qc_status = np.full(n_samples, "pass", dtype=object)
    qc_status[no_data] = "no_data"
    if low_information_threshold > 0:
        qc_status[(n_called > 0) & (n_called < low_information_threshold)] = "low_information"

    return pd.DataFrame(
        {
            "family_id": family_ids.astype(str),
            "sample": sample_ids.astype(str),
            "reported_sex": pd.array(reported, dtype="string"),
            "inferred_sex": pd.array(inferred_sex, dtype="string"),
            "status": status,
            "p_male": probabilities_male,
            "p_female": probabilities_female,
            "n_called": n_called,
            "genotype_0_frequency": frequencies[:, 0],
            "genotype_1_frequency": frequencies[:, 1],
            "genotype_2_frequency": frequencies[:, 2],
            "qc_status": qc_status,
        }
    )


__all__ = ["sex_check"]
