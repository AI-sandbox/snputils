"""Shared sample handling for association data."""

import numpy as np


def unmasked_rows(sample_ids, values):
    """Remove a sample and its values together if any selected value is masked."""
    if not np.ma.is_masked(values):
        return sample_ids, values
    if values.ndim not in (1, 2) or values.shape[0] != len(sample_ids):
        raise ValueError("Masked values must have one row per sample.")
    mask = np.ma.getmaskarray(values)
    keep = ~mask if mask.ndim == 1 else ~mask.any(axis=1)
    if not keep.any():
        raise ValueError("No samples with unmasked values remain.")
    return [sid for sid, include in zip(sample_ids, keep) if include], values.data[keep]
