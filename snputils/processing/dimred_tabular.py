"""Unified tabular export for SNP dimensionality-reduction embeddings.

Supports :class:`~snputils.processing.pca.PCA`,
:class:`~snputils.processing.mdpca.mdPCA`, and
:class:`~snputils.processing.maasmds.maasMDS` via
:func:`embedding_dataframe_from_model`, :func:`save_embedding_table_from_model`, and the low-level
:func:`save_embedding_table` / :func:`build_embedding_dataframe`.
"""

from __future__ import annotations

import pathlib
import warnings
from typing import Any, List, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

from snputils._utils.genotypes import _validate_probability_shape
from snputils.snp.genobj.snpobj import SNPObject

ComponentStyle = Literal["PC", "MDS"]


def _to_numpy2d(X: Any) -> np.ndarray:
    """Coerce embedding matrix to a 2D float ndarray (handles torch.Tensor)."""
    if hasattr(X, "detach"):
        return np.asarray(X.detach().cpu().numpy(), dtype=float)
    a = np.asanyarray(X, dtype=float)
    if a.ndim != 2:
        raise ValueError(f"embedding must be 2D, got shape {a.shape}")
    return a


def embedding_column_names(
    n_components: int,
    style: ComponentStyle = "PC",
) -> List[str]:
    """Return column names for embedding coordinates (1-based, e.g. ``PC1``)."""
    if n_components < 0:
        raise ValueError("n_components must be non-negative")
    if style == "PC":
        prefix = "PC"
    elif style == "MDS":
        prefix = "MDS"
    else:
        raise ValueError(f"unknown component style: {style!r}")
    return [f"{prefix}{i + 1}" for i in range(n_components)]


def _pca_subset_indexer(subset, axis_size: int):
    """Convert a prefix length, integer indices, or a boolean mask to a NumPy indexer."""
    if subset is None:
        return slice(None)
    if isinstance(subset, (int, np.integer)) and not isinstance(subset, (bool, np.bool_)):
        return slice(int(subset))

    index = np.asarray(subset)
    if index.ndim != 1:
        raise ValueError("PCA subset must be a prefix length or a one-dimensional index or mask.")
    if index.dtype.kind == "b":
        if index.size != axis_size:
            raise ValueError(f"PCA subset mask has length {index.size}, expected {axis_size}.")
    elif index.dtype.kind not in "iu":
        if index.size == 0 and isinstance(subset, (list, tuple)):
            return np.empty(0, dtype=np.intp)
        raise ValueError("PCA subset must contain integer indices or boolean values.")
    return index


def pca_row_haplotype_ids(
    snpobj: SNPObject,
    average_haplotypes: bool,
    samples_subset: Optional[Union[int, Sequence[int], np.ndarray]] = None,
) -> List[str]:
    """
    Row identifiers aligned with :meth:`snputils.processing.pca.PCA.fit_transform` output rows.

    Each string uniquely identifies one row of the projection (one haplotype row when
    ``average_haplotypes`` is False). Format uses ``\"indID|haplotype\"`` with haplotype ``0`` or ``1``
    when two haplotypes are expanded.

    Raises:
        ValueError: If ``snpobj.samples`` is missing while IDs are required for export.
    """
    _, row_ids = _pca_row_ids(snpobj, average_haplotypes, samples_subset)
    return row_ids


def _pca_row_ids(
    snpobj: SNPObject,
    average_haplotypes: bool,
    samples_subset: Optional[Union[int, Sequence[int], np.ndarray]],
) -> tuple[List[str], List[str]]:
    """Return the original sample ID and the haplotype label for each projection row."""
    if snpobj.samples is None:
        raise ValueError(
            "Cannot derive PCA row IDs: snpobj.samples is None. "
            "Set sample IDs on the SNPObject or pass explicit row IDs to save_embedding_table."
        )
    s = np.asarray(snpobj.samples, dtype=str)
    if snpobj.genotypes is not None:
        shape = snpobj.genotypes.shape
        if len(shape) not in (2, 3):
            raise ValueError(f"genotypes must be 2D or 3D, got {len(shape)}D")
    elif snpobj.calldata_gp is not None:
        _validate_probability_shape(snpobj.calldata_gp)
        shape = snpobj.calldata_gp.shape[:2]
    else:
        raise ValueError("PCA row IDs require genotypes or genotype probabilities.")
    if len(s) != shape[1]:
        raise ValueError(
            f"Length of samples ({len(s)}) does not match genotype matrix ({shape[1]} samples)."
        )
    samples = s[_pca_subset_indexer(samples_subset, len(s))].tolist()
    if len(shape) == 2 or average_haplotypes:
        return samples, samples
    ploidy = shape[2]
    sample_ids = [sample for sample in samples for _ in range(ploidy)]
    haplotype_ids = [f"{sample}|{i}" for sample in samples for i in range(ploidy)]
    return sample_ids, haplotype_ids


def pca_row_individual_ids(haplotype_row_ids: Sequence[str]) -> List[str]:
    """Remove the final haplotype suffix from expanded row labels."""
    return [str(h).rsplit("|", 1)[0] for h in haplotype_row_ids]


def build_embedding_dataframe(
    X_new: Any,
    *,
    ind_ids: Sequence[str],
    haplotype_ids: Optional[Sequence[str]] = None,
    array_index: Optional[Sequence[Any]] = None,
    method: str,
    component_style: ComponentStyle = "PC",
    component_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Build a table of identifiers plus embedding columns.

    Args:
        X_new: Matrix of shape ``(n_rows, n_components)`` (``numpy`` or ``torch``).
        ind_ids: Per-row individual / sample identifiers (length ``n_rows``).
        haplotype_ids: Optional per-row haplotype or replicate IDs; omitted from the frame
            when it would duplicate ``ind_ids`` on every row.
        array_index: Optional per-row genotyping array index (multi-array ``maasMDS``).
        method: Short name stored in ``method`` column (e.g. ``\"pca\"``, ``\"mdpca\"``, ``\"maasmds\"``).
        component_style: ``\"PC\"`` (``PC1``, ...) or ``\"MDS\"`` (``MDS1``, ...).
        component_names: If set, column names for coordinates; length must match ``n_components``.
    """
    x = _to_numpy2d(X_new)
    n_rows, n_comp = x.shape
    if len(ind_ids) != n_rows:
        raise ValueError(
            f"ind_ids length {len(ind_ids)} does not match embedding rows {n_rows}"
        )
    if haplotype_ids is not None and len(haplotype_ids) != n_rows:
        raise ValueError("haplotype_ids length mismatch")
    if array_index is not None and len(array_index) != n_rows:
        raise ValueError("array_index length mismatch")

    if component_names is None:
        names = embedding_column_names(n_comp, component_style)
    else:
        names = list(component_names)
        if len(names) != n_comp:
            raise ValueError("component_names length must match n_components")

    coldata = {
        "indID": list(ind_ids),
        "method": [str(method)] * n_rows,
    }
    if haplotype_ids is not None:
        hap = [str(h) for h in haplotype_ids]
        if any(h != i for h, i in zip(hap, coldata["indID"])):
            coldata["haplotype_id"] = hap
    if array_index is not None:
        coldata["array_index"] = list(array_index)

    df = pd.DataFrame(coldata)
    for j, name in enumerate(names):
        df[name] = x[:, j]
    return df


def save_embedding_table(
    path: Union[str, pathlib.Path],
    X_new: Any,
    *,
    ind_ids: Sequence[str],
    haplotype_ids: Optional[Sequence[str]] = None,
    array_index: Optional[Sequence[Any]] = None,
    method: str = "dimred",
    component_style: ComponentStyle = "PC",
    component_names: Optional[Sequence[str]] = None,
    sep: str = "\t",
    float_format: Optional[str] = "%.8g",
) -> pathlib.Path:
    """
    Write embedding coordinates and identifiers to a CSV/TSV file on disk.

    Compression is inferred from the file suffix (e.g. ``.gz``) via :meth:`pandas.DataFrame.to_csv`.
    Tab separation is used by default; use ``sep=\",\"`` for CSV.

    Returns:
        Resolved path that was written.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = build_embedding_dataframe(
        X_new,
        ind_ids=ind_ids,
        haplotype_ids=haplotype_ids,
        array_index=array_index,
        method=method,
        component_style=component_style,
        component_names=component_names,
    )
    df.to_csv(path, index=False, sep=sep, float_format=float_format)
    return path


def _samples_and_haplotypes_from_dimred(obj: Any) -> tuple[List[str], Optional[List[str]], Optional[np.ndarray]]:
    """Return (ind_ids, haplotype_ids_or_none, array_labels_or_none) from a fitted model."""
    h = getattr(obj, "haplotypes_", None) if hasattr(obj, "haplotypes_") else None
    hap_list: Optional[List[str]]
    if h is None:
        hap_list = None
    else:
        hap_list = [str(x) for x in h]

    if hasattr(obj, "samples_") and obj.samples_ is not None:
        ind_ids = [str(x) for x in obj.samples_]
    elif hap_list is not None:
        ind_ids = hap_list
    else:
        ind_ids = []

    arr = getattr(obj, "array_labels_", None)
    if arr is not None:
        arr = np.asarray(arr)

    return ind_ids, hap_list, arr


def embedding_dataframe_from_model(
    obj: Any,
    *,
    metadata: Optional[pd.DataFrame] = None,
    metadata_id_col: str = "sample",
    metadata_join_col: str = "indID",
    require_metadata_match: bool = False,
) -> pd.DataFrame:
    """
    Build a coordinate table from a fitted dimensionality-reduction model.

    This is the in-memory counterpart to :func:`save_embedding_table_from_model`.
    It reads ``obj.X_new_`` and row identifiers from fitted ``PCA``, ``mdPCA``,
    and ``maasMDS`` objects, creates component columns such as ``PC1``/``PC2``,
    and can join sample-level metadata for plotting or downstream analysis.

    Args:
        obj: Fitted dimensionality-reduction model with ``X_new_`` and row identifiers.
        metadata: Optional sample metadata table to join to the coordinates.
        metadata_id_col: Column in ``metadata`` containing sample IDs.
        metadata_join_col: Coordinate-table column to join against. Use ``"indID"``
            for sample-level metadata; use ``"haplotype_id"`` only for metadata
            keyed by expanded haplotype rows.
        require_metadata_match: If True, raise when any coordinate row lacks
            matching metadata.

    Returns:
        DataFrame containing identifiers, method, component coordinates, and
        optional metadata columns.
    """
    x = getattr(obj, "X_new_", None)
    if x is None:
        raise ValueError("Nothing to tabulate: X_new_ is None (call fit_transform or transform first).")

    cls_name = obj.__class__.__name__
    if cls_name == "PCA":
        style: ComponentStyle = "PC"
        method = "pca"
    elif cls_name == "mdPCA":
        style = "PC"
        method = "mdpca"
    elif cls_name == "maasMDS":
        style = "MDS"
        method = "maasmds"
    else:
        warnings.warn(
            f"Unknown class {cls_name!r}; using component prefix PC and method name {cls_name!r}.",
            UserWarning,
            stacklevel=2,
        )
        style = "PC"
        method = cls_name.lower()

    ind_ids, hap_list, arr = _samples_and_haplotypes_from_dimred(obj)
    x_arr = _to_numpy2d(x)
    if len(ind_ids) == 0:
        ind_ids = [f"row{i}" for i in range(x_arr.shape[0])]
        warnings.warn(
            "No sample/haplotype IDs on the model; using placeholder indID row0, row1, ...",
            UserWarning,
            stacklevel=2,
        )

    hap_arg: Optional[List[str]] = None
    if hap_list is not None and len(hap_list) == x_arr.shape[0]:
        if not all(str(a) == str(b) for a, b in zip(hap_list, ind_ids)):
            hap_arg = [str(h) for h in hap_list]

    arr_arg = arr.tolist() if arr is not None and len(arr) == x_arr.shape[0] else None
    df = build_embedding_dataframe(
        x_arr,
        ind_ids=ind_ids,
        haplotype_ids=hap_arg,
        array_index=arr_arg,
        method=method,
        component_style=style,
    )

    if metadata is None:
        return df

    if metadata_id_col not in metadata.columns:
        raise ValueError(f"metadata does not contain metadata_id_col={metadata_id_col!r}")
    if metadata_join_col not in df.columns:
        raise ValueError(f"embedding table does not contain metadata_join_col={metadata_join_col!r}")

    meta = metadata.copy()
    meta[metadata_id_col] = meta[metadata_id_col].astype(str)
    out = df.copy()
    out[metadata_join_col] = out[metadata_join_col].astype(str)
    out = out.merge(
        meta,
        left_on=metadata_join_col,
        right_on=metadata_id_col,
        how="left",
        validate="many_to_one",
    )
    if metadata_id_col != metadata_join_col and metadata_id_col in out.columns:
        out = out.drop(columns=[metadata_id_col])
    if require_metadata_match:
        metadata_cols = [c for c in meta.columns if c != metadata_id_col]
        if metadata_cols and out[metadata_cols].isna().all(axis=1).any():
            raise ValueError("metadata is missing rows for one or more embedding coordinates")
    return out


def save_embedding_table_from_model(
    obj: Any,
    path: Union[str, pathlib.Path],
    *,
    sep: str = "\t",
    float_format: Optional[str] = "%.8g",
) -> pathlib.Path:
    """
    Write ``obj.X_new_`` using identifiers from a fitted dimensionality-reduction object.

    Expects ``X_new_`` and either ``samples_`` or ``haplotypes_`` (as produced by ``mdPCA`` /
    ``maasMDS`` / ``PCA`` after :meth:`fit_transform`). Includes ``array_index`` when
    ``array_labels_`` is present (``maasMDS``).

    Args:
        obj: A fitted ``PCA``, ``mdPCA``, or ``maasMDS`` instance.
        path: Output path (``.tsv``, ``.csv``, or compressed variants).
    """
    x = getattr(obj, "X_new_", None)
    if x is None:
        raise ValueError("Nothing to save: X_new_ is None (call fit_transform first).")

    cls_name = obj.__class__.__name__
    if cls_name == "PCA":
        style: ComponentStyle = "PC"
        method = "pca"
    elif cls_name == "mdPCA":
        style = "PC"
        method = "mdpca"
    elif cls_name == "maasMDS":
        style = "MDS"
        method = "maasmds"
    else:
        warnings.warn(
            f"Unknown class {cls_name!r}; using component prefix PC and method name {cls_name!r}.",
            UserWarning,
            stacklevel=2,
        )
        style = "PC"
        method = cls_name.lower()

    ind_ids, hap_list, arr = _samples_and_haplotypes_from_dimred(obj)

    if len(ind_ids) == 0:
        n = int(_to_numpy2d(x).shape[0])
        ind_ids = [f"row{i}" for i in range(n)]
        warnings.warn(
            "No sample/haplotype IDs on the model; using placeholder indID row0, row1, ...",
            UserWarning,
            stacklevel=2,
        )

    x_arr = _to_numpy2d(x)
    if len(ind_ids) != x_arr.shape[0]:
        raise ValueError(
            f"indID count ({len(ind_ids)}) does not match X_new_ rows ({x_arr.shape[0]})"
        )

    hap_arg: Optional[List[str]] = None
    if hap_list is not None and len(hap_list) == x_arr.shape[0]:
        if not all(str(a) == str(b) for a, b in zip(hap_list, ind_ids)):
            hap_arg = [str(h) for h in hap_list]

    arr_arg = arr.tolist() if arr is not None and len(arr) == x_arr.shape[0] else None

    return save_embedding_table(
        path,
        x,
        ind_ids=ind_ids,
        haplotype_ids=hap_arg,
        array_index=arr_arg,
        method=method,
        component_style=style,
        sep=sep,
        float_format=float_format,
    )


def try_save_embedding_table(
    obj: Any,
    path: Optional[Union[str, pathlib.Path]],
    *,
    sep: str = "\t",
    float_format: Optional[str] = "%.8g",
) -> Optional[pathlib.Path]:
    """
    Call :func:`save_embedding_table_from_model` when ``path`` is not ``None``.

    Use this from ``fit_transform`` implementations so writing is a no-op unless a path
    was configured on the object.
    """
    if path is None:
        return None
    return save_embedding_table_from_model(obj, path, sep=sep, float_format=float_format)
