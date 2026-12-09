import warnings

import numpy as np


def canonical_chromosome(chromosome: object) -> str:
    if isinstance(chromosome, bytes):
        chromosome = chromosome.decode("utf-8")
    text = str(chromosome).strip()
    lower = text.lower()
    if lower.startswith("chr"):
        text = text[3:]
    text = text.strip()
    if text.isdigit():
        return str(int(text))
    return text.lower()


def snp_indices_by_chromosome(chromosomes: np.ndarray, positions: np.ndarray) -> dict[object, np.ndarray]:
    """Group original SNP indices by chromosome, excluding rows with missing coordinates."""
    import pandas as pd

    labels = np.atleast_1d(np.asarray(chromosomes))
    if np.ma.is_masked(chromosomes):
        labels = np.where(chromosomes.mask, None, labels)
    if not labels.dtype.isnative:
        labels = labels.astype(labels.dtype.newbyteorder("="), copy=False)
    codes, unique_chrom = pd.factorize(labels, sort=False)
    missing_positions = pd.isna(np.asarray(positions)) | np.ma.getmask(positions)

    missing_fields = []
    if (codes == -1).any():
        missing_fields.append("missing chromosome labels")
    if missing_positions.any():
        missing_fields.append("missing positions")
    if missing_fields:
        warnings.warn("Skipping SNPs with " + " or ".join(missing_fields) + ".", stacklevel=3)

    valid_indices = np.flatnonzero((codes >= 0) & ~missing_positions)
    valid_codes = codes[valid_indices]
    grouped_indices = valid_indices[np.argsort(valid_codes, kind="stable")]
    # Keep an empty group for a known chromosome whose positions are all missing.
    counts = np.bincount(valid_codes, minlength=len(unique_chrom))
    return dict(zip(unique_chrom, np.split(grouped_indices, counts.cumsum()[:-1])))


def known_lai_mask(lai: np.ndarray) -> np.ndarray:
    arr = np.asanyarray(lai)
    values = np.asarray(arr)
    if np.issubdtype(values.dtype, np.number):
        numeric = values.astype(float, copy=False)
        known = np.isfinite(numeric) & (numeric >= 0)
    else:
        normalized = np.char.lower(np.char.strip(values.astype(str)))
        known = ~np.isin(normalized, ("", ".", "-1", "-1.0", "na", "nan", "none"))
    if np.ma.isMaskedArray(arr):
        known = known & ~np.ma.getmaskarray(arr)
    return known


def known_lai_values(lai: np.ndarray) -> np.ndarray:
    arr = np.asanyarray(lai)
    values = np.asarray(arr).ravel()
    if np.issubdtype(values.dtype, np.unsignedinteger) and not np.ma.isMaskedArray(arr):
        return values
    return values[known_lai_mask(arr).ravel()]


def normalize_window_lai_codes(lai: np.ndarray) -> np.ndarray:
    """Convert integer-valued floating-point window LAI arrays to signed integer codes (-1 for missing)."""
    arr = np.asanyarray(lai)
    raw = np.asarray(arr)
    if raw.dtype.kind != "f":
        return arr
    known = known_lai_mask(arr)
    known_vals = raw[known]
    if known_vals.size and not np.all(known_vals == np.floor(known_vals)):
        return arr
    if known_vals.size:
        min_val = float(np.min(known_vals))
        max_val = float(np.max(known_vals))
        if min_val < np.iinfo(np.int64).min or max_val > np.iinfo(np.int64).max:
            return arr
        min_i = int(min_val)
        max_i = int(max_val)
        if min_i >= np.iinfo(np.int16).min and max_i <= np.iinfo(np.int16).max:
            out_dtype = np.int16
        elif min_i >= np.iinfo(np.int32).min and max_i <= np.iinfo(np.int32).max:
            out_dtype = np.int32
        else:
            out_dtype = np.int64
    else:
        out_dtype = np.int16
    out = np.full(raw.shape, -1, dtype=out_dtype)
    if known_vals.size:
        out[known] = known_vals.astype(out_dtype)
    return out


def identifier_strings(identifiers, label):
    """Normalize byte and text identifiers without turning nulls into names."""
    import pandas as pd

    if np.ma.is_masked(identifiers) or any(value is np.ma.masked or pd.isna(value) for value in identifiers):
        raise ValueError(f"Provide nonmissing {label} identifiers.")
    names = tuple(value.decode() if isinstance(value, bytes) else str(value) for value in identifiers)
    if any(name.strip() in {"", "."} for name in names):
        raise ValueError(f"Provide nonmissing {label} identifiers.")
    return names


def align_lai_columns(lai, haplotypes, lai_names, samples):
    """Select and order ancestry columns by genotype sample and phase."""
    lai = np.asanyarray(lai)
    if haplotypes is None:
        if lai_names is None and samples is None:
            return lai
        if lai_names is None:
            raise ValueError("LAI sample identifiers are required for named genotype samples.")
        lai_names = identifier_strings(lai_names, "LAI sample")
        # With sample identifiers alone, columns follow diploid phase order.
        haplotypes = [f"{name}.{phase}" for name in lai_names for phase in (0, 1)]
    else:
        haplotypes = identifier_strings(haplotypes, "LAI haplotype")
    if samples is None:
        raise ValueError("Genotype sample identifiers are required for named ancestry columns.")
    samples = identifier_strings(samples, "sample")
    if len(samples) != len(set(samples)):
        raise ValueError("Genotype sample identifiers must be unique.")
    expected = [f"{name}.{phase}" for name in samples for phase in (0, 1)]
    if len(haplotypes) != lai.shape[1]:
        raise ValueError("Haplotype identifiers do not match the ancestry columns.")
    if np.array_equal(haplotypes, expected):
        return lai
    by_haplotype = {name: i for i, name in enumerate(haplotypes)}
    if len(by_haplotype) != len(haplotypes):
        raise ValueError("LAI haplotype identifiers must be unique.")
    try:
        order = [by_haplotype[name] for name in expected]
    except KeyError as exc:
        raise ValueError(f"Missing ancestry for sample haplotype {exc.args[0]!r}.") from exc
    return lai[:, order]
