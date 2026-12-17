from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import copy
import pathlib
from typing import TYPE_CHECKING, Tuple, Optional, Union, List, NamedTuple, Sequence
from sklearn.decomposition import PCA as skPCA 

from snputils._utils.genotypes import _genotypes_with_missing, _validate_probability_shape
from snputils.snp.genobj.snpobj import SNPObject, _is_missing_variant_id

if TYPE_CHECKING:
    import torch


_TORCH_INSTALL_MESSAGE = (
    "PyTorch-backed PCA requires optional dependency 'torch'. "
    "Install it with `pip install snputils[torch]` or `pip install torch`."
)


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(_TORCH_INSTALL_MESSAGE) from exc
    return torch

_PCA_FITTING_OPTIONS = frozenset({"exact", "lowrank"})


def _parse_pca_fitting(fitting: str) -> str:
    if not isinstance(fitting, str):
        raise TypeError(f"fitting must be str, not {type(fitting).__name__}")
    f = fitting.lower().strip()
    if f not in _PCA_FITTING_OPTIONS:
        raise ValueError(
            f"fitting must be one of {sorted(_PCA_FITTING_OPTIONS)!r}, got {fitting!r}"
        )
    return f


def _sklearn_svd_solver_for_fitting(fitting: str) -> str:
    """Map ``fitting`` to :class:`sklearn.decomposition.PCA` ``svd_solver``."""
    if fitting == "exact":
        return "full"
    if fitting == "lowrank":
        return "randomized"
    raise AssertionError(fitting)


_PCA_FITTING_OPTIONS = frozenset({"exact", "lowrank"})


def _parse_pca_fitting(fitting: str) -> str:
    if not isinstance(fitting, str):
        raise TypeError(f"fitting must be str, not {type(fitting).__name__}")
    f = fitting.lower().strip()
    if f not in _PCA_FITTING_OPTIONS:
        raise ValueError(
            f"fitting must be one of {sorted(_PCA_FITTING_OPTIONS)!r}, got {fitting!r}"
        )
    return f


def _sklearn_svd_solver_for_fitting(fitting: str) -> str:
    """Map ``fitting`` to :class:`sklearn.decomposition.PCA` ``svd_solver``."""
    if fitting == "exact":
        return "full"
    if fitting == "lowrank":
        return "randomized"
    raise AssertionError(fitting)


def _svd_flip(u, v, u_based_decision=True):
    """
    Sign correction to ensure deterministic output from SVD.

    Adjusts the columns of u and the rows of v such that the loadings in the
    columns in u that are largest in absolute value are always positive.
    """
    torch = _require_torch()

    if u_based_decision:
        # columns of u, rows of v
        max_abs_cols = torch.argmax(torch.abs(u), axis=0)
        signs = torch.sign(u[max_abs_cols, range(u.shape[1])])
        u *= signs
        v *= signs[:, None]
    else:
        # rows of v, columns of u
        max_abs_rows = torch.argmax(torch.abs(v), axis=1)
        signs = torch.sign(v[range(v.shape[0]), max_abs_rows])
        u *= signs
        v *= signs[:, None]

    return u, v


def _validate_projection_shape(matrix, components):
    if matrix.ndim != 2:
        raise ValueError("PCA projection requires a two-dimensional matrix.")
    if matrix.shape[1] != components.shape[1]:
        raise ValueError(f"PCA projection has {matrix.shape[1]} features, expected {components.shape[1]}.")


class TorchPCA:
    """
    GPU-based Principal Component Analysis (PCA) using PyTorch tensors.

    This implementation supports exact and approximate SVD fitting modes and is
    intended for accelerated execution on CUDA-capable hardware.
    """
    def __init__(self, n_components: int = 2, fitting: str = "exact"):
        """
        Args:
            n_components (int, default=2): 
                The number of principal components. If None, defaults to the minimum of ``n_samples`` and ``n_snps``.
            fitting (str, default='exact'): 
                SVD mode for PCA. Use ``'exact'`` for economy SVD via
                ``torch.linalg.svd`` (``full_matrices=False``), or ``'lowrank'``
                for faster approximate SVD via ``torch.svd_lowrank``.
        """
        _require_torch()

        self.__n_components = n_components
        self.__fitting = _parse_pca_fitting(fitting)
        self.__n_components_ = None
        self.__components_ = None
        self.__mean_ = None
        self.__X_new_ = None  # Store transformed SNP data

    @property
    def n_components(self) -> Optional[int]:
        """
        Retrieve `n_components`.

        Returns:
            int: The number of principal components.
        """
        return self.__n_components
    
    @n_components.setter
    def n_components(self, x: Optional[int]) -> None:
        """
        Update `n_components`.
        """
        if x is not None and (not isinstance(x, int) or x <= 0):
            raise ValueError("n_components must be a positive integer or None.")
        self.__n_components = x

    @property
    def fitting(self) -> str:
        """
        Retrieve `fitting`.

        Returns:
            str: ``'exact'`` (economy SVD) or ``'lowrank'`` (approximate).
        """
        return self.__fitting

    @fitting.setter
    def fitting(self, x: str) -> None:
        """
        Update `fitting`.
        """
        self.__fitting = _parse_pca_fitting(x)

    @property
    def n_components_(self) -> Optional[int]:
        """
        Retrieve ``n_components_``.
        
        Returns:
            int: 
                The effective number of components retained after fitting, 
                calculated as ``min(self.n_components, min(n_samples, n_snps))``.
        """
        return self.__n_components_

    @n_components_.setter
    def n_components_(self, x: int) -> None:
        """
        Update ``n_components_``.
        """
        self.__n_components_ = x

    @property
    def components_(self) -> Optional[torch.Tensor]:
        """
        Retrieve `components_`.
        
        Returns:
            tensor: 
                Matrix of principal components, where each row is a principal component vector.
        """
        return self.__components_

    @components_.setter
    def components_(self, x: torch.Tensor) -> None:
        """
        Update `components_`.
        """
        self.__components_ = x

    @property
    def mean_(self) -> Optional[torch.Tensor]:
        """
        Retrieve `mean_`.

        Returns:
            tensor: 
                Per-feature mean vector of the input data used for centering.
        """
        return self.__mean_

    @mean_.setter
    def mean_(self, x: torch.Tensor) -> None:
        """
        Update `mean_`.
        """
        self.__mean_ = x

    @property
    def X_new_(self) -> Optional[Union[torch.Tensor, np.ndarray]]:
        """
        Retrieve `X_new_`.

        Returns:
            tensor: 
                The transformed SNP data projected onto the ``n_components_`` principal components.
        """
        return self.__X_new_

    @X_new_.setter
    def X_new_(self, x: torch.Tensor) -> None:
        """
        Update `X_new_`.
        """
        self.__X_new_ = x

    def copy(self) -> 'TorchPCA':
        """
        Create and return a copy of `self`.

        Returns:
            TorchPCA: 
                A new instance of the current object.
        """
        return copy.copy(self)

    def _fit(self, X: torch.Tensor) -> Tuple:
        """
        Internal method to fit the PCA model to the data `X`.

        Args:
            X (tensor): 
                Input SNP data used for fitting the model.

        Returns:
            Tuple: U, S, and Vt matrices from the SVD, where:
                - `U` has shape (n_samples, n_components).
                - `S` contains singular values (n_components).
                - `Vt` has shape (n_components, n_snps) and represents the principal components.
        """
        torch = _require_torch()

        n_samples, n_snps = X.shape
        self.n_components_ = min(self.n_components or min(X.shape), min(X.shape))

        if self.n_components_ > min(X.shape):
            raise ValueError(f"n_components should be <= min(n_samples: {n_samples}, n_snps: {n_snps})")

        # Compute the mean to center the data
        self.mean_ = torch.mean(X, dim=0)

        if self.fitting == "exact":
            U, S, Vt = torch.linalg.svd(X - self.mean_, full_matrices=False)
        elif self.fitting == "lowrank":
            U, S, V = torch.svd_lowrank(X, q=self.n_components_, M=self.mean_)
            Vt = V.mT
        else:
            raise AssertionError(self.fitting)

        # Select the first `n_components` columns and singular values
        U = U[:, :self.n_components_]
        S = S[:self.n_components_]
        Vt = Vt[:self.n_components_]

        # Ensure deterministic output for U and Vt signs
        U, Vt = _svd_flip(U, Vt)
        self.components_ = Vt

        return U, S, Vt

    def fit(self, X: torch.Tensor) -> 'TorchPCA':
        """
        Fit the model to the input SNP data.

        Args:
            X (tensor): 
                The SNP data matrix to fit the model.

        Returns:
            TorchPCA: 
                The fitted instance of `self`.
        """
        self._fit(X)
        return self

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        """
        Apply dimensionality reduction to the input SNP data using the fitted model.

        Args:
            X (tensor): 
                The SNP data matrix to be transformed.

        Returns:
            tensor: 
                The transformed SNP data projected onto the ``n_components_`` principal components, 
                stored in `self.X_new_`.
        """
        if self.components_ is None or self.mean_ is None:
            raise ValueError("The PCA model must be fitted before calling `transform`.")

        torch = _require_torch()
        _validate_projection_shape(X, self.components_)
        self.X_new_ = torch.matmul(X - self.mean_, self.components_.T)
        return self.X_new_

    def fit_transform(self, X):
        """
        Fit the model to the SNP data and apply dimensionality reduction on the same SNP data.

        Args:
            X (tensor): 
                The SNP data matrix used for both fitting and transformation.

        Returns:
            tensor: 
                The transformed SNP data projected onto the ``n_components_`` principal components, 
                stored in `self.X_new_`.
        """
        U, S, _ = self._fit(X)
        self.X_new_ = U * S.unsqueeze(0)
        return self.X_new_


class _PCAInput(NamedTuple):
    snpobj: SNPObject
    average_haplotypes: bool
    samples_subset: Optional[Union[int, Sequence[int], np.ndarray]]
    snps_subset: Optional[Union[int, Sequence[int], np.ndarray]]

    @property
    def allele_shape(self):
        gt = self.snpobj.genotypes
        return () if gt is None else gt.shape[2:]


class _VariantOrder(NamedTuple):
    indices: np.ndarray
    metadata: dict
    # Older pickles stored only the selected metadata and cannot establish global uniqueness.
    full_axis: bool = False

    @classmethod
    def from_input(cls, source: _PCAInput, *, snapshot=False):
        from .dimred_tabular import _pca_subset_indexer

        size = source.snpobj.n_snps
        index = _pca_subset_indexer(source.snps_subset, size)
        indices = np.arange(size)[index]
        metadata = {}
        for field in ("variants_id", "variants_chrom", "variants_pos", "variants_ref", "variants_alt"):
            values = getattr(source.snpobj, field)
            if values is not None and len(values):
                if len(values) != size:
                    raise ValueError(f"{field} must be aligned with the genotype variant axis.")
                array = np.asanyarray(values)
                if np.ma.is_masked(array):
                    array = np.ma.asarray(array, dtype=object).filled(None)
                if array.dtype.kind == "O" and (missing := pd.isna(array)).any():
                    array = np.where(missing, None, array)
                metadata[field] = array.copy() if snapshot else array
        return cls(indices, metadata, full_axis=True)

    def _unique_at(self, fields, rows):
        """Identify selected keys that occur exactly once on the entire input axis."""
        if not self.full_axis:
            return np.zeros(len(rows), dtype=bool)
        columns = [self.metadata[field] for field in fields]
        offsets = self.indices[rows]
        valid = [all(not _is_missing_variant_id(column[i]) for column in columns) for i in offsets]
        columns = [column.astype(str, copy=False) for column in columns]
        keys = list(zip(*(column[offsets] for column in columns)))
        counts = dict.fromkeys(keys, 0)
        for key in zip(*columns):
            if key in counts:
                counts[key] += 1
        return np.array([ok and counts[key] == 1 for ok, key in zip(valid, keys)], dtype=bool)

    def validate(self, other, *, same_source):
        error = "Projection SNPs must match the fitted variant order."
        common = self.metadata.keys() & other.metadata.keys()
        for field in common:
            left = self.metadata[field]
            if self.full_axis:
                left = left[self.indices]
            right = other.metadata[field][other.indices]
            if not np.array_equal(left, right) and not np.array_equal(left.astype(str), right.astype(str)):
                if field == "variants_id" and all(
                    _is_missing_variant_id(a) or _is_missing_variant_id(b) or a == b
                    for a, b in zip(left, right)
                ):
                    continue
                raise ValueError(f"{error} Mismatch in {field}.")

        if same_source and np.array_equal(self.indices, other.indices):
            return
        if not same_source:
            for field in ("variants_ref", "variants_alt"):
                if field not in common:
                    raise ValueError(f"{error} Cross-cohort projection requires complete REF and ALT.")
                left = self.metadata[field]
                if self.full_axis:
                    left = left[self.indices]
                right = other.metadata[field][other.indices]
                if any(_is_missing_variant_id(value) for column in (left, right) for value in column):
                    raise ValueError(f"{error} Cross-cohort projection requires complete REF and ALT.")
        # Once offsets differ, verify identity for the entire selection. A duplicate
        # from a larger file can occupy the same offset by chance in a smaller file.
        unresolved = np.arange(len(self.indices))
        if "variants_id" in common:
            matched = self._unique_at(["variants_id"], unresolved) & other._unique_at(["variants_id"], unresolved)
            unresolved = unresolved[~matched]
            if not unresolved.size:
                return
        if {"variants_chrom", "variants_pos"} <= common:
            fields = [f for f in ("variants_chrom", "variants_pos", "variants_ref", "variants_alt") if f in common]
            if np.all(self._unique_at(fields, unresolved) & other._unique_at(fields, unresolved)):
                return
        raise ValueError(error)


class PCA:
    """
    Principal Component Analysis (PCA) for SNP genotype matrices.

    ``PCA`` converts a :class:`~snputils.snp.genobj.snpobj.SNPObject` into a
    sample-by-variant matrix, centers each variant, computes principal axes
    (eigenvectors/loadings), and projects samples onto the requested principal
    components.

    Two computational backends are available:

    - ``backend="sklearn"`` uses :class:`sklearn.decomposition.PCA` on CPU.
    - ``backend="pytorch"`` uses :class:`TorchPCA` and can run on CPU or CUDA.

    The ``fitting`` parameter selects exact SVD (``"exact"``) or approximate
    low-rank SVD (``"lowrank"``) for both backends. Diploid/two-haplotype genotype
    arrays can be averaged into one row per sample or expanded into one row per
    haplotype with ``average_haplotypes``. For sample PCA, genotype probabilities
    supply missing calls while observed hard calls retain precedence. Probabilities
    cannot supply missing haplotypes for haplotype PCA.

    If ``snpobj`` is passed to the constructor, PCA is performed immediately by
    calling :meth:`fit_transform`.
    """
    def __init__(
        self, 
        snpobj: Optional['SNPObject'] = None, 
        backend: str = 'sklearn',
        n_components: int = 2, 
        fitting: str = "exact",
        device: str = 'cpu',
        average_haplotypes: bool = True,
        samples_subset: Optional[Union[int, Sequence[int], np.ndarray]] = None,
        snps_subset: Optional[Union[int, Sequence[int], np.ndarray]] = None,
        embedding_table_path: Optional[Union[str, pathlib.Path]] = None,
    ):
        """
        Args:
            snpobj (SNPObject, optional): 
                Genotype data used to perform PCA immediately. If supplied,
                :meth:`fit_transform` is called during initialization.
            backend (str, default='sklearn'):
                Computational backend: ``'sklearn'`` for scikit-learn on CPU or
                ``'pytorch'`` for the PyTorch implementation.
            n_components (int, default=2): 
                Number of principal components to compute and return.
            fitting (str, default='exact'): 
                SVD mode for both backends. Use ``'exact'`` for standard
                decomposition (PyTorch ``torch.linalg.svd`` or sklearn
                ``svd_solver='full'``), or ``'lowrank'`` for faster approximate
                decomposition (PyTorch ``torch.svd_lowrank`` or sklearn
                ``svd_solver='randomized'``). Default is ``'exact'``.
            device (str, default='cpu'): 
                Device for the PyTorch backend. Accepted values are ``'cpu'``,
                ``'gpu'``, ``'cuda'``, or ``'cuda:<index>'``. Ignored by the
                scikit-learn backend.
            average_haplotypes (bool, default=True):
                If True, average the two genotype haplotypes into one mean allele-count row
                per sample. If False, treat each haplotype as a separate row.
            samples_subset (int or array-like, optional):
                Samples to include before PCA. An integer selects the first
                ``n`` samples. An array selects samples by index or boolean mask.
            snps_subset (int or array-like, optional):
                Variants to include before PCA. An integer selects the first
                ``n`` variants. An array selects variants by index or boolean mask.
            embedding_table_path (path, optional):
                Optional TSV/CSV path written by :meth:`fit_transform` with row
                identifiers and projected PC coordinates.
        """
        self.__snpobj = snpobj
        self.__backend = backend.lower()
        self.__n_components = n_components
        self.__fitting = _parse_pca_fitting(fitting)
        self.__device = self._process_device_argument(device) if self.__backend == "pytorch" else device
        self.__average_haplotypes = average_haplotypes
        self.__samples_subset = samples_subset
        self.__snps_subset = snps_subset
        self.__X_ = None
        self._fitted_variant_order: Optional[_VariantOrder] = None
        self._cached_input: Optional[_PCAInput] = None
        self._cached_row_ids: Optional[Tuple[List[str], List[str]]] = None
        self.__X_new_ = None  # Store transformed SNP data
        self.__n_components_ = None
        self.__components_ = None
        self.__mean_ = None
        self.__embedding_table_path = (
            pathlib.Path(embedding_table_path) if embedding_table_path is not None else None
        )
        self.__sample_row_ids: Optional[List[str]] = None
        self.__haplotype_row_ids: Optional[List[str]] = None

        # Initialize PCA backend
        if self.backend == "pytorch":
            self.pca = TorchPCA(n_components=self.n_components, fitting=self.fitting)
        elif self.backend == "sklearn":
            self.pca = skPCA(
                n_components=self.n_components,
                svd_solver=_sklearn_svd_solver_for_fitting(self.fitting),
            )
        else:
            raise ValueError("Unknown backend for PCA: ", backend)

        # Fit and transform if a `snpobj` is provided
        if self.snpobj is not None:
            self.fit_transform(snpobj)

    def __setstate__(self, state):
        """Restore models saved before projection caches and variant order were recorded."""
        self._cached_input = None
        self._cached_row_ids = None
        self._fitted_variant_order = None
        self._fitted_snpobj = None
        self._fitted_allele_shape = None
        self.__sample_row_ids = None
        self.__dict__.update(state)
        if "_PCA__sample_row_ids" in state or self.haplotypes_ is None:
            return

        from .dimred_tabular import pca_row_individual_ids

        labels = self.haplotypes_
        original_ids = set()
        if self.snpobj is not None and self.snpobj.samples is not None:
            original_ids = set(map(str, self.snpobj.samples))
        samples = labels.copy()
        if labels and not all(label in original_ids for label in labels):
            # Old models could keep only the row labels. Expanded rows were written
            # as contiguous sample|0, sample|1, ... groups.
            candidates = pca_row_individual_ids(labels)
            ploidy = 0
            for i, label in enumerate(labels):
                if label != f"{candidates[0]}|{i}":
                    break
                ploidy += 1
            if ploidy and len(labels) % ploidy == 0 and all(
                label == f"{candidates[i - i % ploidy]}|{i % ploidy}"
                for i, label in enumerate(labels)
            ) and (ploidy > 1 or not self.average_haplotypes):
                samples = candidates
        self.__sample_row_ids = samples
        if self.X_ is not None and len(samples) == self.X_.shape[0]:
            self._cached_row_ids = samples, labels.copy()

    @property
    def snpobj(self) -> Optional['SNPObject']:
        """
        Retrieve `snpobj`.

        Returns:
            SNPObject: A SNPObject instance.
        """
        return self.__snpobj

    @snpobj.setter
    def snpobj(self, x) -> None:
        """
        Update `snpobj`.
        """
        self.__snpobj = x

    @property
    def backend(self) -> str:
        """
        Retrieve `backend`.
        
        Returns:
            str: The backend to use (`'sklearn'` or `'pytorch'`).
        """
        return self.__backend

    @backend.setter
    def backend(self, x: str) -> None:
        """
        Update `backend`.
        """
        self.__backend = x

    @property
    def n_components(self) -> int:
        """
        Retrieve `n_components`.
        
        Returns:
            int: The number of principal components.
        """
        return self.__n_components
    
    @n_components.setter
    def n_components(self, x: int) -> None:
        """
        Update `n_components`.
        """
        self.__n_components = x

    @property
    def fitting(self) -> str:
        """
        Retrieve `fitting`.

        Returns:
            str: ``'exact'`` or ``'lowrank'`` (same meaning for sklearn and PyTorch backends).
        """
        return self.__fitting

    @fitting.setter
    def fitting(self, x: str) -> None:
        """
        Update `fitting`.
        """
        x = _parse_pca_fitting(x)
        if self.backend == "pytorch":
            self.pca.fitting = x
        elif self.backend == "sklearn":
            self.pca.set_params(svd_solver=_sklearn_svd_solver_for_fitting(x))
        self.__fitting = x

    @property
    def device(self) -> torch.device:
        """
        Retrieve `device`.

        Returns:
            torch.device: Device to use (`'cpu'`, `'gpu'`, `'cuda'`, or `'cuda:<index>'`).
        """
        return self.__device

    @device.setter
    def device(self, x: str) -> None:
        """
        Update `device`.
        """
        self.__device = self._process_device_argument(x)

    @property
    def average_haplotypes(self) -> bool:
        """
        Retrieve `average_haplotypes`.

        Returns:
            bool: 
                True if the haplotypes from the two parents are to be combined (averaged) for each individual, or False otherwise.
        """
        return self.__average_haplotypes

    @average_haplotypes.setter
    def average_haplotypes(self, x: bool) -> None:
        """
        Update `average_haplotypes`.
        """
        self.__average_haplotypes = x

    @property
    def samples_subset(self) -> Optional[Union[int, Sequence[int], np.ndarray]]:
        """
        Retrieve `samples_subset`.

        Returns:
            int or list of int: 
                Subset of samples to include, as an integer for the first samples or an index array or boolean mask.
        """
        return self.__samples_subset

    @samples_subset.setter
    def samples_subset(self, x: Optional[Union[int, Sequence[int], np.ndarray]]) -> None:
        """
        Update `samples_subset`.
        """
        self.__samples_subset = x

    @property
    def snps_subset(self) -> Optional[Union[int, Sequence[int], np.ndarray]]:
        """
        Retrieve `snps_subset`.

        Returns:
            int or list of int: Subset of SNPs to include, as an integer for the first SNPs or an index array or boolean mask.
        """
        return self.__snps_subset

    @snps_subset.setter
    def snps_subset(self, x: Optional[Union[int, Sequence[int], np.ndarray]]) -> None:
        """
        Update `snps_subset`.
        """
        self.__snps_subset = x

    @property
    def n_components_(self) -> Optional[int]:
        """
        Retrieve ``n_components_``.

        Returns:
            int: 
                The effective number of components retained after fitting, 
                calculated as ``min(self.n_components, min(n_samples, n_snps))``.
        """
        return self.__n_components_

    @n_components_.setter
    def n_components_(self, x: int) -> None:
        """
        Update ``n_components_``.
        """
        self.__n_components_ = x

    @property
    def components_(self) -> Optional[Union[torch.Tensor, np.ndarray]]:
        """
        Retrieve `components_`.

        Returns:
            tensor or array: 
                Matrix of principal components, where each row is a principal component vector.
        """
        return self.__components_

    @components_.setter
    def components_(self, x: Union[torch.Tensor, np.ndarray]) -> None:
        """
        Update `components_`.
        """
        self.__components_ = x

    @property
    def mean_(self) -> Optional[Union[torch.Tensor, np.ndarray]]:
        """
        Retrieve `mean_`.

        Returns:
            tensor or array: 
                Per-feature mean vector of the input data used for centering.
        """
        return self.__mean_

    @mean_.setter
    def mean_(self, x: Union[torch.Tensor, np.ndarray]) -> None:
        """
        Update `mean_`.
        """
        self.__mean_ = x

    @property
    def X_(self) -> Optional[Union[torch.Tensor, np.ndarray]]:
        """
        Retrieve `X_`.

        Returns:
            tensor or array: 
                The SNP data matrix used to fit the model.
        """
        return self.__X_

    @X_.setter
    def X_(self, x: Union[torch.Tensor, np.ndarray]) -> None:
        """
        Update `X_`.
        """
        self.__X_ = x
        self._cached_input = None
        self._cached_row_ids = None

    @property
    def X_new_(self) -> Optional[Union[torch.Tensor, np.ndarray]]:
        """
        Retrieve `X_new_`.

        Returns:
            tensor or array: 
                The transformed SNP data projected onto the ``n_components_`` principal components.
        """
        return self.__X_new_

    @X_new_.setter
    def X_new_(self, x: Union[torch.Tensor, np.ndarray]) -> None:
        """
        Update `X_new_`.
        """
        self.__X_new_ = x

    @property
    def embedding_table_path(self) -> Optional[pathlib.Path]:
        """Optional path written by :meth:`fit_transform` with the embedding table (TSV/CSV)."""
        return self.__embedding_table_path

    @embedding_table_path.setter
    def embedding_table_path(self, x: Optional[Union[str, pathlib.Path]]) -> None:
        self.__embedding_table_path = pathlib.Path(x) if x is not None else None

    @property
    def haplotypes_(self) -> Optional[List[str]]:
        """
        Per-row identifiers aligned with ``X_new_`` after :meth:`fit_transform`.

        When ``average_haplotypes`` is False and genotypes are diploid/two-haplotype 3D, values look like
        ``indID|0`` and ``indID|1`` for the two expanded rows per sample.
        """
        return self.__haplotype_row_ids

    @haplotypes_.setter
    def haplotypes_(self, x: Optional[Union[List[str], np.ndarray]]) -> None:
        self.__sample_row_ids = None
        if x is None:
            self.__haplotype_row_ids = None
            return
        if isinstance(x, np.ndarray):
            self.__haplotype_row_ids = [str(v) for v in x.ravel().tolist()]
        else:
            self.__haplotype_row_ids = [str(v) for v in x]

    @property
    def samples_(self) -> Optional[List[str]]:
        """
        Sample identifiers per projection row (same length as ``X_new_`` when set).

        With expanded haplotypes, the original sample ID repeats for each haplotype.
        """
        if self.__haplotype_row_ids is None:
            return None
        if self.__sample_row_ids is not None:
            return self.__sample_row_ids.copy()

        # Row labels assigned manually have no source sample IDs.
        from .dimred_tabular import pca_row_individual_ids
        return pca_row_individual_ids(self.__haplotype_row_ids)

    def _set_projection_row_ids(self) -> None:
        if self._cached_row_ids is None:
            self.haplotypes_ = None
        else:
            sample_ids, haplotype_ids = self._cached_row_ids
            self.__sample_row_ids = sample_ids
            self.__haplotype_row_ids = haplotype_ids.copy()

    def copy(self) -> 'PCA':
        """
        Create and return a copy of `self`.

        Returns:
            PCA: 
                A new instance of the current object.
        """
        return copy.copy(self)

    def _process_device_argument(self, device: str):
        """
        Process the device argument to map user-friendly device names to PyTorch device specifications.

        Args:
            device (str): Device specified by the user.

        Returns:
            torch.device: PyTorch device object.
        """
        if isinstance(device, str):
            torch = _require_torch()
            device_lower = device.lower()
            if device_lower in ['cpu']:
                return torch.device('cpu')
            elif device_lower in ['gpu', 'cuda']:
                if torch.cuda.is_available():
                    return torch.device('cuda')
                else:
                    warnings.warn("CUDA is not available; using CPU instead.")
                    return torch.device('cpu')
            elif device_lower.startswith('cuda:'):
                if torch.cuda.is_available():
                    return torch.device(device_lower)
                else:
                    warnings.warn(f"CUDA is not available; requested device '{device}' is not available. Using CPU instead.")
                    return torch.device('cpu')
            else:
                raise ValueError(f"Unknown device type: '{device}'. Please use 'CPU', 'GPU', 'cuda', or 'cuda:<index>'.")
        else:
            torch = _require_torch()
            if isinstance(device, torch.device):
                return device
            raise TypeError(f"Device must be a string or torch.device, got {type(device)}.")

    def _resolve_input(self, snpobj, average_haplotypes, samples_subset, snps_subset, *, cached=None):
        defaults = self if cached is None else cached
        source = snpobj if snpobj is not None else defaults.snpobj
        if source is None:
            raise ValueError("A SNPObject is required to prepare PCA input.")
        return _PCAInput(
            source,
            defaults.average_haplotypes if average_haplotypes is None else average_haplotypes,
            copy.copy(defaults.samples_subset if samples_subset is None else samples_subset),
            copy.copy(defaults.snps_subset if snps_subset is None else snps_subset),
        )

    def _cache_input(self, matrix, source: _PCAInput) -> None:
        from .dimred_tabular import _pca_row_ids

        self.X_ = matrix
        self._cached_input = source
        try:
            samples, haplotypes = _pca_row_ids(source.snpobj, source.average_haplotypes, source.samples_subset)
            if len(samples) != matrix.shape[0]:
                raise ValueError(f"Got {len(samples)} row IDs for {matrix.shape[0]} projection rows.")
            self._cached_row_ids = samples, haplotypes
        except ValueError as exc:
            warnings.warn(f"Could not derive per-row sample IDs for PCA: {exc}", UserWarning, stacklevel=2)

    def _get_data_from_snpobj(
            self, 
            snpobj: Optional['SNPObject'] = None, 
            average_haplotypes: Optional[bool] = None,
            samples_subset: Optional[Union[int, Sequence[int], np.ndarray]] = None,
            snps_subset: Optional[Union[int, Sequence[int], np.ndarray]] = None
        ) -> Union[np.ndarray, torch.Tensor]:
        """
        Build the sample-by-variant matrix used for PCA.

        ``SNPObject.genotypes`` is stored with variants first. This helper
        transposes it into rows suitable for PCA. For 3D diploid arrays,
        ``average_haplotypes=True`` averages the two haplotypes into one mean allele-count row
        per sample, while ``average_haplotypes=False`` expands each haplotype into a
        separate row.

        Args:
            snpobj (SNPObject, optional): 
                Genotype data to convert. If None, defaults to ``self.snpobj``.
            average_haplotypes (bool, optional):
                Whether to average two-haplotype genotypes into one mean allele-count row per
                sample. If None, defaults to ``self.average_haplotypes``.
            samples_subset (int or array-like, optional):
                Samples to include. An integer selects the first ``n`` rows. An
                array selects samples by index or boolean mask. If None, defaults to
                ``self.samples_subset``.
            snps_subset (int or array-like, optional):
                Variants to include. An integer selects the first ``n`` columns.
                An array selects variants by index or boolean mask. If None, defaults to
                ``self.snps_subset``.

            Returns:
                numpy.ndarray or torch.Tensor: 
                    A two-dimensional matrix with rows representing samples or
                    haplotypes and columns representing variants. For the PyTorch
                    backend, the matrix is returned as a tensor on ``device``.
        """
        source = self._resolve_input(snpobj, average_haplotypes, samples_subset, snps_subset)
        return self._prepare_matrix(source)

    def _prepare_matrix(self, source: _PCAInput) -> Union[np.ndarray, torch.Tensor]:
        """Build the sample-by-variant matrix using the resolved selection."""
        snpobj, average_haplotypes, samples_subset, snps_subset = source
        from .dimred_tabular import _pca_subset_indexer

        genotypes = snpobj.genotypes
        gp = getattr(snpobj, "calldata_gp", None)
        if genotypes is None and gp is None:
            raise ValueError("PCA requires genotype calls or probabilities.")
        if genotypes is not None and genotypes.ndim not in (2, 3):
            raise ValueError(f"Invalid shape for `genotypes`: expected a 2D or 3D array, but got {genotypes.ndim}D array.")

        if gp is not None:
            _validate_probability_shape(gp, genotypes)
        n_variants, n_samples = (gp if genotypes is None else genotypes).shape[:2]
        sample_index = _pca_subset_indexer(samples_subset, n_samples)
        snp_index = _pca_subset_indexer(snps_subset, n_variants)
        index = (snp_index, sample_index)
        if isinstance(sample_index, np.ndarray) and isinstance(snp_index, np.ndarray):
            index = np.ix_(snp_index, sample_index)
        selected = None if genotypes is None else genotypes[index]
        ploidy = getattr(snpobj, "calldata_ploidy", None)
        if ploidy is not None:
            ploidy = ploidy[index]

        # Resolve only the requested slice. Keep the original object for
        # projection identity, allele scale and row labels.
        if gp is not None:
            calls = SNPObject(genotypes=selected, calldata_gp=gp[index], calldata_ploidy=ploidy)
            if average_haplotypes:
                calls = calls._with_probability_calls()
                selected, ploidy = calls.genotypes, calls.calldata_ploidy
            else:
                selected = calls._masked_hard_calls()
        if selected is None:
            raise ValueError("Haplotype PCA requires genotype calls.")
        selected = _genotypes_with_missing(selected)
        integer_pairs = selected.ndim == 3 and average_haplotypes and selected.dtype.kind in 'biu'
        X = (selected if integer_pairs else selected.astype(float)).swapaxes(0, 1)
        ploidy_t = None if ploidy is None else ploidy.T

        if selected.ndim == 3 and ploidy_t is not None and np.any(ploidy_t != 2):
            if np.any((ploidy_t < 1) | (ploidy_t > 2)):
                raise ValueError("PCA requires valid haploid or diploid dosages.")
            haploid = ploidy_t == 1
            second_called = np.isfinite(X[:, :, 1]) & (X[:, :, 1] >= 0)
            if np.any(haploid & second_called):
                raise ValueError("A called genotype is incompatible with its recorded ploidy.")
            first_valid = np.isfinite(X[:, :, 0]) & (X[:, :, 0] >= 0)
            second_valid = haploid | second_called
            if not (np.all(first_valid) and np.all(second_valid)):
                raise ValueError("PCA does not support missing or non-finite genotype values.")
            if not average_haplotypes:
                raise ValueError("Haplotype PCA requires diploid genotypes.")
            X = X.astype(float, copy=True)
            X[:, :, 1] = np.where(haploid, X[:, :, 0], X[:, :, 1])
        elif np.any(~np.isfinite(X) | (X < 0)):
            raise ValueError("PCA does not support missing or non-finite genotype values.")

        if snpobj.variants_alt is not None:
            alternate_alleles = np.asarray(snpobj.variants_alt, dtype=object).ravel()
            if alternate_alleles.size:
                if alternate_alleles.size != n_variants:
                    raise ValueError("`variants_alt` must be aligned with the genotype variant axis.")
                alternate_alleles = alternate_alleles[snp_index]
                if any("," in str(alt) for alt in alternate_alleles if alt is not None):
                    raise ValueError("PCA currently supports only biallelic variants.")

        if selected.ndim == 3:
            if np.any((X != 0) & (X != 1)):
                raise ValueError("PCA currently supports only biallelic allele calls encoded as 0/1.")
            if average_haplotypes:
                X = np.mean(X, axis=2)
            else:
                X = np.transpose(X, (0, 2, 1)).reshape(-1, X.shape[1])
        elif np.any(X > 2):
            raise ValueError("PCA currently supports only biallelic dosages between 0 and 2.")
        elif ploidy_t is not None:
            if np.any((ploidy_t < 1) | (ploidy_t > 2) | (X > ploidy_t)):
                raise ValueError("PCA requires valid haploid or diploid dosages.")
            X *= 2 / ploidy_t
        
        if selected.ndim == 2 and source.allele_shape == (2,):
            # Resolved 3D calls use the same mean-allele scale as complete pairs.
            X /= 2

        if self.backend == "pytorch":
            torch = _require_torch()
            print(f"Converting data to PyTorch tensor on device {self.device}")
            X = torch.from_numpy(X).to(self.device)

        return X

    def fit(
            self, 
            snpobj: Optional['SNPObject'] = None, 
            average_haplotypes: Optional[bool] = None,
            samples_subset: Optional[Union[int, Sequence[int], np.ndarray]] = None,
            snps_subset: Optional[Union[int, Sequence[int], np.ndarray]] = None
        ) -> 'PCA':
        """
        Compute PCA eigenvectors from SNP genotype data.

        This prepares a sample-by-variant matrix from ``snpobj``, centers each
        variant, and computes the principal axes. After fitting, the learned
        eigenvectors/loadings are available in ``components_`` and the per-
        variant centering values are available in ``mean_``. No PC coordinates
        are returned by this method; call :meth:`transform` to project data onto
        the learned PCs, or :meth:`fit_transform` to do both steps at once.

        Args:
            snpobj (SNPObject, optional): 
                Genotype data used to compute the PCA axes. If None, defaults
                to ``self.snpobj``.
            average_haplotypes (bool, optional):
                Whether to average two-haplotype genotypes into one mean allele-count row per
                sample. If None, defaults to ``self.average_haplotypes``.
            samples_subset (int or array-like, optional):
                Samples to use when computing PCs. An integer selects the first
                ``n`` samples. An array selects samples by index or boolean mask. If None,
                defaults to ``self.samples_subset``.
            snps_subset (int or array-like, optional):
                Variants to use when computing PCs. An integer selects the first
                ``n`` variants. An array selects variants by index or boolean mask. If
                None, defaults to ``self.snps_subset``.

        Returns:
            PCA: 
                The same ``PCA`` instance, with ``n_components_``,
                ``components_``, and ``mean_`` populated.
        """
        source = self._resolve_input(snpobj, average_haplotypes, samples_subset, snps_subset)
        matrix = self._prepare_matrix(source)
        order = _VariantOrder.from_input(source, snapshot=True)
        self.pca.fit(matrix)
        self._fitted_variant_order = order
        self._fitted_snpobj = source.snpobj
        self._fitted_allele_shape = source.allele_shape
        self._cache_input(matrix, source)
        self.X_new_ = None
        self.haplotypes_ = None

        # Update attributes based on the fitted model
        self.n_components_ = self.pca.n_components_
        self.components_ = self.pca.components_
        self.mean_ = self.pca.mean_
        
        return self

    def transform(
            self, 
            snpobj: Optional['SNPObject'] = None, 
            average_haplotypes: Optional[bool] = None,
            samples_subset: Optional[Union[int, Sequence[int], np.ndarray]] = None,
            snps_subset: Optional[Union[int, Sequence[int], np.ndarray]] = None
        ):
        """
        Project SNP genotype data onto previously computed principal components.

        Call :meth:`fit` before calling this method. The input data are prepared
        with the same row/column conventions as in :meth:`fit`, centered using
        the fitted ``mean_``, and multiplied by the fitted ``components_``. This
        is useful when PCA axes are computed on one dataset and another dataset
        needs to be projected into the same PC space.

        Args:
            snpobj (SNPObject, optional): 
                Genotype data to project. With no arguments, reuse the last
                prepared matrix. With only selection or haplotype arguments,
                apply them to the last input object, keeping its other settings.
                An explicit object uses the constructor defaults for omitted options.
                A different SNPObject requires identifiable variants and complete
                matching REF and ALT. Diploid dosages and paired alleles are
                projected on the scale used during fitting.
            average_haplotypes (bool, optional):
                Whether to average two-haplotype genotypes into one mean allele-count row per
                sample.
            samples_subset (int or array-like, optional):
                Samples to project. An integer selects the first ``n`` samples.
                An array selects samples by index or boolean mask.
            snps_subset (int or array-like, optional):
                Variants to use for projection. This must match the variant set
                and order used during fitting. If row positions differ, each SNP must
                be identifiable by a unique ID or genomic locus in both full inputs.
                For models saved before fitted variant order was recorded, refit before
                applying a SNP selection. The saved matrix can still be projected directly.

        Returns:
            tensor or array:
                PC coordinates with one row per projected sample or haplotype and
                one column per component. The coordinates are also stored in
                ``X_new_``.
        """
        matrix = self.X_
        source = None
        options = (average_haplotypes, samples_subset, snps_subset)
        if self.X_ is None or snpobj is not None or any(option is not None for option in options):
            source = self._resolve_input(
                snpobj, average_haplotypes, samples_subset, snps_subset,
                cached=self._cached_input if snpobj is None else None,
            )
            matrix = self._prepare_matrix(source)
        if self.components_ is not None:
            _validate_projection_shape(matrix, self.components_)
        if source is not None:
            if self._fitted_variant_order is not None:
                self._fitted_variant_order.validate(
                    _VariantOrder.from_input(source), same_source=source.snpobj is self._fitted_snpobj,
                )
                fit_shape = self._fitted_allele_shape
                shape = source.allele_shape
                if fit_shape is None:
                    if self._cached_input is None or source.snpobj is not self._cached_input.snpobj:
                        raise ValueError("Refit the PCA model to verify the projection genotype scale.")
                elif shape != fit_shape:
                    if {shape, fit_shape} != {(), (2,)}:
                        raise ValueError("Projection requires matching allele shapes or diploid dosage equivalents.")
                    matrix = matrix / 2 if fit_shape else matrix * 2
            elif self.components_ is not None and source.snps_subset is not None:
                raise ValueError("Refit this saved PCA model to validate the fitted variant order for a SNP selection.")
        scores = self.pca.transform(matrix)
        if source is not None:
            self._cache_input(matrix, source)
        self.X_new_ = scores
        self._set_projection_row_ids()
        return self.X_new_

    def fit_transform(self, snpobj: Optional['SNPObject'] = None, average_haplotypes: Optional[bool] = None,
                      samples_subset: Optional[Union[int, Sequence[int], np.ndarray]] = None, snps_subset: Optional[Union[int, Sequence[int], np.ndarray]] = None):
        """
        Compute PCA eigenvectors and project the same data onto them.

        This is the common one-step PCA workflow. It prepares the genotype
        matrix, computes the principal axes, and returns the projected PC
        coordinates for the same rows used to compute the axes. The fitted
        eigenvectors/loadings are stored in ``components_`` and the projected
        coordinates are stored in ``X_new_``.

        Args:
            snpobj (SNPObject, optional): 
                Genotype data used to compute PCs and projected coordinates. If
                None, defaults to ``self.snpobj``.
            average_haplotypes (bool, optional):
                Whether to average two-haplotype genotypes into one mean allele-count row per
                sample. If None, defaults to ``self.average_haplotypes``.
            samples_subset (int or array-like, optional):
                Samples to include. An integer selects the first ``n`` samples.
                An array selects samples by index or boolean mask. If None, defaults to
                ``self.samples_subset``.
            snps_subset (int or array-like, optional):
                Variants to include. An integer selects the first ``n`` variants.
                An array selects variants by index or boolean mask. If None, defaults to
                ``self.snps_subset``.

        Returns:
            tensor or array: 
                PC coordinates with one row per sample or haplotype and one column
                per component.
        """
        source = self._resolve_input(snpobj, average_haplotypes, samples_subset, snps_subset)
        matrix = self._prepare_matrix(source)
        order = _VariantOrder.from_input(source, snapshot=True)
        self.X_new_ = self.pca.fit_transform(matrix)
        self._fitted_variant_order = order
        self._fitted_snpobj = source.snpobj
        self._fitted_allele_shape = source.allele_shape
        self._cache_input(matrix, source)

        # Update attributes based on the fitted model
        self.n_components_ = self.pca.n_components_
        self.components_ = self.pca.components_
        self.mean_ = self.pca.mean_

        self._set_projection_row_ids()

        sobj = snpobj if snpobj is not None else self.snpobj
        if sobj is not None:
            from .dimred_tabular import try_save_embedding_table
            try_save_embedding_table(self, self.__embedding_table_path)

        return self.X_new_
