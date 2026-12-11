import pathlib
import os
import time
import gc
import logging
import logging.config
import warnings
import numpy as np
import pandas as pd
import copy
from typing import Optional, Dict, List, Union
from sklearn.decomposition import TruncatedSVD

from snputils.snp.genobj.snpobj import SNPObject
from snputils.ancestry.genobj.local import LocalAncestryObject
from ._utils.gen_tools import process_genotypes, process_labels_weights
from ._utils.iterative_svd import IterativeSVD


class mdPCA:
    """
    A class for performing missing data principal component analysis (mdPCA) on SNP data.

    The mdPCA class focuses on genotype segments from the ancestry of interest when the `is_masked` flag is set to `True`. It offers 
    flexible processing options, allowing either separate handling of masked haplotypes or combining (averaging) haplotypes into a
    single composite representation for each individual. Moreover, the analysis can be performed on individual-level data, group-level SNP 
    frequencies, or a combination of both.

    If ``snpobj``, ``laiobj``, ``labels_file``, and ``ancestry`` are all provided during instantiation, the
    :meth:`fit_transform` method will be automatically called, applying the specified mdPCA method to transform
    the data upon instantiation.
    """
    def __init__(
        self,
        snpobj: Optional['SNPObject'] = None,
        laiobj: Optional['LocalAncestryObject'] = None,
        labels_file: Optional[str] = None,
        *,
        labels: Optional[Union[pd.DataFrame, str]] = None,
        ancestry: Optional[Union[int, str]] = None,
        method: str = 'weighted_cov_pca',
        is_masked: bool = True,
        average_haplotypes: bool = False,
        require_complete_haplotype_pair: bool = False,
        is_weighted: bool = False,
        groups_to_remove: List[str] = None,
        min_percent_snps: float = 4,
        group_snp_frequencies_only: bool = True,
        save_masks: bool = False,
        load_masks: bool = False,
        masks_file: Union[str, pathlib.Path] = 'masks.npz',
        embedding_table_path: Optional[Union[str, pathlib.Path]] = None,
        output_file: Optional[Union[str, pathlib.Path]] = None,
        covariance_matrix_file: Optional[str] = None,
        n_components: int = 2,
        rsid_or_chrompos: int = 2,
        percent_vals_masked: float = 0
    ):
        """
        Args:
            method (str, default='weighted_cov_pca'): 
                The PCA method to use for dimensionality reduction. Options include:

                - `'weighted_cov_pca'`: 
                    Simple covariance-based PCA, weighted by sample strengths.
                - `'regularized_optimization_ils'`: 
                    Regularized optimization followed by iterative, weighted (via the strengths) least squares projection of 
                    missing samples using the original covariance matrix (considering only relevant elements not missing in 
                    the original covariance matrix for those samples).
                - `'cov_matrix_imputation'`: 
                    Eigen-decomposition of the covariance matrix after first imputing the covariance matrix missing values 
                    using the Iterative SVD imputation method.
                - `'cov_matrix_imputation_ils'`: 
                    The method of 'cov_matrix_imputation', but where afterwards missing samples are re-projected onto the space 
                    given by 'cov_matrix_imputation' using the same iterative method on the original covariance matrix just 
                    as done in 'regularized_optimization_ils'. To project incomplete samples, the scores of the
                    fully observed samples must span all requested components.
                    A pair of samples needs at least two shared SNPs to contribute to the projection.
                - `'nonmissing_pca_ils'`: 
                    The method of 'weighted_cov_pca' on the non-missing samples, followed by the projection of missing samples onto 
                    the space given by 'weighted_cov_pca' using the same iterative method on the original covariance matrix just as 
                    done in 'regularized_optimization_ils'.
            snpobj (SNPObject, optional): 
                A SNPObject instance.
            laiobj (LAIObject, optional): 
                A LAIObject instance.
            labels_file (str, optional): 
                Path to a `.tsv` file with metadata on individuals, including population labels, optional weights, and groupings. 
                The `indID` column must contain unique individual identifiers matching those in `laiobj` and `snpobj` for proper alignment. 
                The `label` column assigns population groups. If `is_weighted=True`, a `weight` column must be provided, assigning a weight to 
                each individual, where those with a weight of zero are removed. Optional columns include `combination` and `combination_weight` 
                to aggregate individuals into combined groups, where SNP frequencies represent their sequences. The `combination` column assigns 
                each individual to a specific group (0 for no combination, 1 for the first group, 2 for the second, etc.). All members of a group 
                must share the same `label` and `combination_weight`. If `combination_weight` column is not provided, the combinations are 
                assigned a default weight of `1`. Individuals excluded via `groups_to_remove` or those falling below `min_percent_snps` are removed 
                from the analysis.
            labels (pandas.DataFrame or str, optional):
                In-memory labels table with the same columns as ``labels_file``, or a path. Pass only one
                of ``labels`` and ``labels_file``.
            ancestry (int or str, optional): 
                Ancestry for which dimensionality reduction is to be performed. Ancestry counter starts at `0`. The ancestry input can be:

                - An integer (e.g., 0, 1, 2).
                - A string representation of an integer (e.g., '0', '1').
                - A string matching one of the ancestry map values (e.g., 'Africa').
            is_masked (bool, default=True): 
                If `True`, applies ancestry-specific masking to the genotype matrix, retaining only genotype data 
                corresponding to the specified `ancestry`. If `False`, uses the full, unmasked genotype matrix.
            average_haplotypes (bool, default=False):
                True if the two haplotypes are to be combined (averaged) for each individual, or False otherwise.
            require_complete_haplotype_pair (bool):
                If `True`, sets the result to NaN if either haplotype in a pair is NaN. 
                Otherwise, computes the mean while ignoring NaNs (e.g., 0|NaN -> 0, 1|NaN -> 1).
            is_weighted (bool, default=False): 
                If `True`, assigns individual weights from the `weight` column in `labels_file`. Otherwise, all individuals have equal weight of `1`.
            groups_to_remove (list of str, optional): 
                List with groups to exclude from analysis. Example: ['group1', 'group2'].
            min_percent_snps (float, default=4): 
                Minimum percentage of SNPs that must be known for an individual and of the ancestry of interest to be included in the analysis.
                All individuals with fewer percent of unmasked SNPs than this threshold will be excluded.
            group_snp_frequencies_only (bool, default=True):
                If True, mdPCA is performed exclusively on group-level SNP frequencies, ignoring individual-level data. This applies when `is_weighted` is 
                set to True and a `combination` column is provided in the `labels_file`,  meaning individuals are aggregated into groups based on their assigned 
                labels. If False, mdPCA is performed on individual-level SNP data alone or on both individual-level and group-level SNP frequencies when 
                `is_weighted` is True and a `combination` column is provided.
            save_masks (bool, default=False): 
                True if the masked matrices are to be saved in a `.npz` file, or False otherwise.
            load_masks (bool, default=False): 
                True if the masked matrices are to be loaded from a pre-existing `.npz` file specified by `masks_file`, or False otherwise.
            masks_file (str or pathlib.Path, default='masks.npz'): 
                Path to the `.npz` file used for saving/loading masked matrices.
            embedding_table_path (str or pathlib.Path, optional): 
                If set, :meth:`fit_transform` writes the projection (``X_new_``) to this path as
                TSV/CSV with per-row IDs; see :mod:`snputils.processing.dimred_tabular`. Default
                is ``None`` (no table written).
            output_file (str or pathlib.Path, optional): 
                Deprecated synonym for ``embedding_table_path``. If both are given, a ``ValueError``
                is raised.
            covariance_matrix_file (str, optional): 
                Path to save the covariance matrix file in `.npy` format. If None, the covariance matrix is not saved. Default is None.
            n_components (int, default=2): 
                The number of principal components.
            rsid_or_chrompos (int, default=2): 
                Format indicator for SNP IDs in `self.__X_new_`. Use 1 for `rsID` format or 2 for `chromosome_position`.
            percent_vals_masked (float, default=0): 
                Percentage of covariance entries to mask for `'cov_matrix_imputation'` or
                `'cov_matrix_imputation_ils'`. Both entries of each off-diagonal pair are
                masked together, rounding down if the cutoff would split a pair.
        """
        if labels is not None:
            if labels_file is not None:
                raise ValueError("Pass only one of labels and labels_file.")
            labels_file = labels
        if (embedding_table_path is not None) and (output_file is not None):
            raise ValueError("Pass only one of embedding_table_path and output_file.")
        if output_file is not None:
            warnings.warn(
                "mdPCA(..., output_file=...) is deprecated; use embedding_table_path instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        _embed_path = embedding_table_path if output_file is None else output_file

        self.__snpobj = snpobj
        self.__laiobj = laiobj
        self.__labels_file = labels_file
        if ancestry is not None and laiobj is not None:
            self.__ancestry = self._define_ancestry(ancestry, laiobj.ancestry_map)
        elif isinstance(ancestry, int):
            self.__ancestry = ancestry
        else:
            self.__ancestry = None
        self.__method = method
        self.__is_masked = is_masked
        self.__average_haplotypes = average_haplotypes
        self.__require_complete_haplotype_pair = require_complete_haplotype_pair
        self.__is_weighted = is_weighted
        self.__groups_to_remove = groups_to_remove
        self.__min_percent_snps = min_percent_snps
        self.__group_snp_frequencies_only = group_snp_frequencies_only
        self.__save_masks = save_masks
        self.__load_masks = load_masks
        self.__masks_file = masks_file
        self.__embedding_table_path = (
            pathlib.Path(_embed_path) if _embed_path is not None else None
        )
        self.__covariance_matrix_file = covariance_matrix_file
        self.__n_components = n_components
        self.__rsid_or_chrompos = rsid_or_chrompos
        self.__percent_vals_masked = percent_vals_masked
        self.__X_new_ = None  # Store transformed SNP data
        self.__haplotypes_ = None  # Store haplotypes of X_new_ (after filtering if min_percent_snps > 0)
        self.__samples_ = None  # Store samples of X_new_ (after filtering if min_percent_snps > 0)
        self.__variants_id_ = None  # Store variants ID (after filtering SNPs not in laiobj)

        # Fit and transform if a `snpobj`, `laiobj`, `labels_file`, and `ancestry` are provided
        if self.snpobj is not None and self.laiobj is not None and self.labels_file is not None and self.ancestry is not None:
            self.fit_transform(snpobj, laiobj, labels_file, ancestry)

    def __getitem__(self, key):
        """
        To access an attribute of the class using the square bracket notation,
        similar to a dictionary.
        """
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(f'Invalid key: {key}')

    def __setitem__(self, key, value):
        """
        To set an attribute of the class using the square bracket notation,
        similar to a dictionary.
        """
        try:
            setattr(self, key, value)
        except AttributeError:
            raise KeyError(f'Invalid key: {key}')

    @property
    def method(self) -> str:
        """
        Retrieve `method`.
        
        Returns:
            str: The PCA method to use for dimensionality reduction.
        """
        return self.__method

    @method.setter
    def method(self, x: str) -> None:
        """
        Update `method`.
        """
        self.__method = x

    @property
    def snpobj(self) -> Optional['SNPObject']:
        """
        Retrieve `snpobj`.
        
        Returns:
            SNPObject: A SNPObject instance.
        """
        return self.__snpobj

    @snpobj.setter
    def snpobj(self, x: 'SNPObject') -> None:
        """
        Update `snpobj`.
        """
        self.__snpobj = x

    @property
    def laiobj(self) -> Optional['LocalAncestryObject']:
        """
        Retrieve `laiobj`.
        
        Returns:
            LocalAncestryObject: A LocalAncestryObject instance.
        """
        return self.__laiobj

    @laiobj.setter
    def laiobj(self, x: 'LocalAncestryObject') -> None:
        """
        Update `laiobj`.
        """
        self.__laiobj = x

    @property
    def labels_file(self) -> Optional[str]:
        """
        Retrieve `labels_file`.
        
        Returns:
            str: Path to the labels file in `.tsv` format.
        """
        return self.__labels_file

    @labels_file.setter
    def labels_file(self, x: str) -> None:
        """
        Update `labels_file`.
        """
        self.__labels_file = x

    @property
    def ancestry(self) -> Optional[str]:
        """
        Retrieve `ancestry`.
        
        Returns:
            str: Ancestry for which dimensionality reduction is to be performed. Ancestry counter starts at 0.
        """
        return self.__ancestry

    @ancestry.setter
    def ancestry(self, x: str) -> None:
        """
        Update `ancestry`.
        """
        self.__ancestry = x

    @property
    def is_masked(self) -> bool:
        """
        Retrieve `is_masked`.
        
        Returns:
            bool: True if an ancestry file is passed for ancestry-specific masking, or False otherwise.
        """
        return self.__is_masked

    @is_masked.setter
    def is_masked(self, x: bool) -> None:
        """
        Update `is_masked`.
        """
        self.__is_masked = x

    @property
    def average_haplotypes(self) -> bool:
        """
        Retrieve `average_haplotypes`.
        
        Returns:
            bool: True if the two haplotypes are to be combined (averaged) for each individual, or False otherwise.
        """
        return self.__average_haplotypes

    @average_haplotypes.setter
    def average_haplotypes(self, x: bool) -> None:
        """
        Update `average_haplotypes`.
        """
        self.__average_haplotypes = x

    @property
    def require_complete_haplotype_pair(self) -> bool:
        """
        Retrieve `require_complete_haplotype_pair`.
        
        Returns:
            bool: If `True`, sets the result to NaN if either haplotype in a pair is NaN.
                      Otherwise, computes the mean while ignoring NaNs (e.g., 0|NaN -> 0, 1|NaN -> 1).
        """
        return self.__require_complete_haplotype_pair

    @require_complete_haplotype_pair.setter
    def require_complete_haplotype_pair(self, x: bool) -> None:
        """
        Update `require_complete_haplotype_pair`.
        """
        self.__require_complete_haplotype_pair = x

    @property
    def is_weighted(self) -> bool:
        """
        Retrieve `is_weighted`.
        
        Returns:
            bool: True if weights are provided in the labels file, or False otherwise.
        """
        return self.__is_weighted

    @is_weighted.setter
    def is_weighted(self, x: bool) -> None:
        """
        Update `is_weighted`.
        """
        self.__is_weighted = x

    @property
    def groups_to_remove(self) -> Dict[int, List[str]]:
        """
        Retrieve `groups_to_remove`.
        
        Returns:
            dict of int to list of str: Dictionary specifying groups to exclude from analysis. Keys are array numbers, and values are 
                lists of groups to remove for each array. Example: `{1: ['group1', 'group2'], 2: [], 3: ['group3']}`.
        """
        return self.__groups_to_remove

    @groups_to_remove.setter
    def groups_to_remove(self, x: Dict[int, List[str]]) -> None:
        """
        Update `groups_to_remove`.
        """
        self.__groups_to_remove = x

    @property
    def min_percent_snps(self) -> float:
        """
        Retrieve `min_percent_snps`.
        
        Returns:
            float: 
                Minimum percentage of SNPs that must be known for an individual to be included in the analysis.
                All individuals with fewer percent of unmasked SNPs than this threshold will be excluded.
        """
        return self.__min_percent_snps

    @min_percent_snps.setter
    def min_percent_snps(self, x: float) -> None:
        """
        Update `min_percent_snps`.
        """
        self.__min_percent_snps = x

    @property
    def group_snp_frequencies_only(self) -> bool:
        """
        Retrieve `group_snp_frequencies_only`.
        
        Returns:
            bool: 
                If True, mdPCA is performed exclusively on group-level SNP frequencies, ignoring individual-level data. This applies 
                when `is_weighted` is set to True and a `combination` column is provided in the `labels_file`,  meaning individuals are 
                aggregated into groups based on their assigned labels. If False, mdPCA is performed on individual-level SNP data alone 
                or on both individual-level and group-level SNP frequencies when `is_weighted` is True and a `combination` column is provided.
        """
        return self.__group_snp_frequencies_only

    @group_snp_frequencies_only.setter
    def group_snp_frequencies_only(self, x: bool) -> None:
        """
        Update `group_snp_frequencies_only`.
        """
        self.__group_snp_frequencies_only = x

    @property
    def save_masks(self) -> bool:
        """
        Retrieve `save_masks`.
        
        Returns:
            bool: True if the masked matrices are to be saved in a `.npz` file, or False otherwise.
        """
        return self.__save_masks

    @save_masks.setter
    def save_masks(self, x: bool) -> None:
        """
        Update `save_masks`.
        """
        self.__save_masks = x

    @property
    def load_masks(self) -> bool:
        """
        Retrieve `load_masks`.
        
        Returns:
            bool: 
                True if the masked matrices are to be loaded from a pre-existing `.npz` file specified 
                by `masks_file`, or False otherwise.
        """
        return self.__load_masks

    @load_masks.setter
    def load_masks(self, x: bool) -> None:
        """
        Update `load_masks`.
        """
        self.__load_masks = x

    @property
    def masks_file(self) -> Union[str, pathlib.Path]:
        """
        Retrieve `masks_file`.
        
        Returns:
            str or pathlib.Path: Path to the `.npz` file used for saving/loading masked matrices.
        """
        return self.__masks_file

    @masks_file.setter
    def masks_file(self, x: Union[str, pathlib.Path]) -> None:
        """
        Update `masks_file`.
        """
        self.__masks_file = x

    @property
    def embedding_table_path(self) -> Optional[pathlib.Path]:
        """
        If set, :meth:`fit_transform` writes a TSV/CSV embedding table to this path
        (see :mod:`snputils.processing.dimred_tabular`).
        """
        return self.__embedding_table_path

    @embedding_table_path.setter
    def embedding_table_path(self, x: Optional[Union[str, pathlib.Path]]) -> None:
        self.__embedding_table_path = pathlib.Path(x) if x is not None else None

    @property
    def output_file(self) -> Optional[pathlib.Path]:
        """
        Deprecated alias for :attr:`embedding_table_path` (no warning on access).
        """
        return self.__embedding_table_path

    @output_file.setter
    def output_file(self, x: Optional[Union[str, pathlib.Path]]) -> None:
        self.__embedding_table_path = pathlib.Path(x) if x is not None else None

    @property
    def covariance_matrix_file(self) -> Optional[str]:
        """
        Retrieve `covariance_matrix_file`.
        
        Returns:
            str: Path to save the covariance matrix file in `.npy` format.
        """
        return self.__covariance_matrix_file
    
    @covariance_matrix_file.setter
    def covariance_matrix_file(self, x: Optional[str]) -> None:
        """
        Update `covariance_matrix_file`.
        """
        self.__covariance_matrix_file = x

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
    def rsid_or_chrompos(self) -> int:
        """
        Retrieve `rsid_or_chrompos`.
        
        Returns:
            int: Format indicator for SNP IDs in the SNP data. Use 1 for `rsID` format or 2 for `chromosome_position`.
        """
        return self.__rsid_or_chrompos

    @rsid_or_chrompos.setter
    def rsid_or_chrompos(self, x: int) -> None:
        """
        Update `rsid_or_chrompos`.
        """
        self.__rsid_or_chrompos = x

    @property
    def percent_vals_masked(self) -> float:
        """
        Retrieve `percent_vals_masked`.
        
        Returns:
            float: 
                Percentage of values in the covariance matrix to be masked and then imputed. Only applicable if `method` is 
                `'cov_matrix_imputation'` or `'cov_matrix_imputation_ils'`.
        """
        return self.__percent_vals_masked

    @percent_vals_masked.setter
    def percent_vals_masked(self, x: float) -> None:
        """
        Update `percent_vals_masked`.
        """
        self.__percent_vals_masked = x

    @property
    def X_new_(self) -> Optional[np.ndarray]:
        """
        Retrieve `X_new_`.

        Returns:
            array: 
                The transformed SNP data projected onto the `n_components` principal components.
                ``n_haplotypes_`` is the number of haplotypes, potentially reduced if filtering is applied 
                (`min_percent_snps > 0`). For diploid individuals without filtering, the shape is 
                `(n_samples * 2, n_components)`.
        """
        return self.__X_new_

    @X_new_.setter
    def X_new_(self, x: np.ndarray) -> None:
        """
        Update `X_new_`.
        """
        self.__X_new_ = x

    @property
    def haplotypes_(self) -> Optional[List[str]]:
        """
        Retrieve `haplotypes_`.

        Returns:
            list of str:
                A list of unique haplotype identifiers.
        """
        if isinstance(self.__haplotypes_, np.ndarray):
            return self.__haplotypes_.ravel().tolist()  # Flatten and convert NumPy array to a list
        elif isinstance(self.__haplotypes_, list):
            if len(self.__haplotypes_) == 1 and isinstance(self.__haplotypes_[0], np.ndarray):
                return self.__haplotypes_[0].ravel().tolist()  # Handle list containing a single array
            return self.__haplotypes_  # Already a flat list
        elif self.__haplotypes_ is None:
            return None  # If no haplotypes are set
        else:
            raise TypeError("`haplotypes_` must be a list or a NumPy array.")

    @haplotypes_.setter
    def haplotypes_(self, x: Union[np.ndarray, List[str]]) -> None:
        """
        Update `haplotypes_`.
        """
        if isinstance(x, np.ndarray):
            self.__haplotypes_ = x.ravel().tolist()  # Flatten and convert to a list
        elif isinstance(x, list):
            if len(x) == 1 and isinstance(x[0], np.ndarray):  # Handle list containing a single array
                self.__haplotypes_ = x[0].ravel().tolist()
            else:
                self.__haplotypes_ = x  # Use directly if already a list
        else:
            raise TypeError("`x` must be a list or a NumPy array.")

    @property
    def samples_(self) -> Optional[List[str]]:
        """
        Retrieve `samples_`.

        Returns:
            list of str:
                A list of sample identifiers based on `haplotypes_` and `average_haplotypes`.
        """
        haplotypes = self.haplotypes_
        if haplotypes is None:
            return None
        if self.__average_haplotypes:
            return haplotypes
        else:
            return [x[:-2] for x in haplotypes]

    @property
    def variants_id_(self) -> Optional[np.ndarray]:
        """
        Retrieve `variants_id_`.

        Returns:
            array: 
                An array containing unique identifiers (IDs) for each SNP,
                potentially reduced if there are SNPs not present in the `laiobj`.
                The format will depend on `rsid_or_chrompos`.
        """
        return self.__variants_id_

    @variants_id_.setter
    def variants_id_(self, x: np.ndarray) -> None:
        """
        Update `variants_id_`.
        """
        self.__variants_id_ = x

    @property
    def n_haplotypes(self) -> Optional[int]:
        """
        Retrieve `n_haplotypes`.

        Returns:
            int:
                The total number of haplotypes, potentially reduced if filtering is applied 
                (`min_percent_snps > 0`).
        """
        return len(self.haplotypes_)

    @property
    def n_samples(self) -> Optional[int]:
        """
        Retrieve ``n_samples``.

        Returns:
            int:
                The total number of samples, potentially reduced if filtering is applied 
                (`min_percent_snps > 0`).
        """
        return len(np.unique(self.samples_))

    def copy(self) -> 'mdPCA':
        """
        Create and return a copy of `self`.

        Returns:
            mdPCA: 
                A new instance of the current object.
        """
        return copy.copy(self)

    @staticmethod
    def _define_ancestry(ancestry, ancestry_map):
        """
        Determine the ancestry index based on different input types.

        Args:
            ancestry (int or str): The ancestry input, which can be:
                - An integer (e.g., 0, 1, 2).
                - A string representation of an integer (e.g., '0', '1').
                - A string matching one of the ancestry map values (e.g., 'Africa').
            ancestry_map (dict): A dictionary mapping ancestry indices (as strings) to ancestry names.

        Returns:
            int: The corresponding ancestry index.
        """
        if isinstance(ancestry, int):  
            return ancestry  
        elif isinstance(ancestry, str) and ancestry.isdigit():  
            return int(ancestry)  
        elif ancestry in ancestry_map.values():  
            return int(next(key for key, value in ancestry_map.items() if value == ancestry))  
        else:  
            raise ValueError(f"Invalid ancestry input: {ancestry}")

    def _load_mask_file(self):
        """
        Load previously saved masked genotype data from an `.npz` file.
        """
        mask_files = np.load(self.masks_file, allow_pickle=True)
        mask = mask_files['mask']
        rs_ID_list = mask_files['rs_ID_list']
        ind_ID_list = mask_files['ind_ID_list']
        labels = mask_files['labels']
        weights = mask_files['weights']
        return mask, rs_ID_list, ind_ID_list, labels, weights

    @staticmethod
    def _compute_strength_vector(X):
        strength_vector = np.sum(~np.isnan(X), axis=1) / X.shape[1]
        return strength_vector

    @staticmethod
    def _compute_strength_matrix(X):
        notmask = (~np.isnan(X)).astype(np.float32)
        strength_matrix = np.dot(notmask, notmask.T)
        strength_matrix /= X.shape[1]
        return strength_matrix

    @staticmethod
    def _pairwise_covariance(x, *, preserve_undefined=False):
        ddof = 1
        x = np.ma.array(x, ndmin=2, copy=True, dtype=np.float32)
        xmask = np.ma.getmaskarray(x)
        xnotmask = np.logical_not(xmask).astype(np.float32)
        fact = np.dot(xnotmask, xnotmask.T) * 1. - ddof
        del xnotmask
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.ma.dot(x, x.T, strict=False) / fact
        result = np.ma.masked_where(fact <= 0, result)
        return result.filled(np.nan) if preserve_undefined else result.filled(0.0).squeeze()

    def _cov(self, x, *, preserve_undefined=False):
        covariance = self._pairwise_covariance(x, preserve_undefined=preserve_undefined)
        values = np.ma.array(x, dtype=np.float32, ndmin=2, copy=False).data
        return covariance, self._compute_strength_vector(values), self._compute_strength_matrix(values)

    @staticmethod
    def _demean(S, w):
        w_sum = np.matmul(w, S)
        w_rowsum = w_sum.reshape((1, S.shape[0]))
        w_colsum = w_sum.reshape((S.shape[0], 1))
        w_totalsum = np.dot(w_sum, w)
        S -= (w_rowsum + w_colsum) - w_totalsum
        return S

    @staticmethod
    def _iterative_svd_matrix_completion(cov):
        missing = np.isnan(cov)
        if missing.any():
            start_time = time.time()
            start_rank = 1
            end_rank = 10
            rank = 5
            choose_best = True
            num_cores = 5
            cov_complete = IterativeSVD(
                start_rank=start_rank, end_rank=end_rank, rank=rank, choose_best=choose_best,
                num_cores=num_cores, symmetric=True,
            ).fit_transform(cov)
            # A missing pair gets one estimate. If its mirror was observed, use that value.
            mirror = cov.T[missing]
            pair_mean = (cov_complete[missing] + cov_complete.T[missing]) / 2
            cov_complete[missing] = np.where(np.isnan(mirror), pair_mean, mirror)
            logging.info("Iterative SVD --- %s seconds ---" % (time.time() - start_time))
        else:
            cov_complete = cov
        return cov_complete

    def _weighted_cov_pca(self, X_incomplete, weights, covariance_matrix_file, n_components):
        start_time = time.time()
        X_incomplete = np.ma.array(X_incomplete, mask=np.isnan(X_incomplete))
        S = self._pairwise_covariance(X_incomplete)
        logging.info("Covariance Matrix --- %s seconds ---" % (time.time() - start_time))
        weights_normalized = weights / weights.sum()
        S = self._demean(S, weights_normalized)
        scale = np.sqrt(weights)
        if np.any(scale == 0):
            raise np.linalg.LinAlgError("Singular matrix")
        WSW = (scale[:, None] * S) * scale
        if covariance_matrix_file:
            np.save(covariance_matrix_file, S.data)
        svd = TruncatedSVD(n_components, algorithm="arpack")
        svd.fit(WSW)
        U = svd.components_.T / scale[:, None]
        T = U * np.sqrt(svd.singular_values_)
        total_var = np.trace(S)
        for i in range(n_components):
            pc_percentvar = 100 * svd.singular_values_[i] / total_var
            logging.info("Percent variance explained by the principal component %d: %s", i + 1, pc_percentvar)
        return T

    @staticmethod
    def _create_validation_mask(X_incomplete, percent_inds):
        np.random.seed(1)
        masked_rows = np.isnan(X_incomplete).any(axis=1)
        masked_inds = np.flatnonzero(masked_rows)
        X_masked = X_incomplete[masked_rows] 
        percent_masked = 100 * np.isnan(X_masked).sum() / (X_masked.shape[0] * X_masked.shape[1])
        unmasked_rows = ~masked_rows
        X_unmasked = X_incomplete[unmasked_rows]
        masked_rows = np.random.choice(range(X_unmasked.shape[0]), size=int(X_unmasked.shape[0] * percent_inds / 100), replace=False)
        X_masked_rows = X_unmasked[masked_rows,:]
        mask = np.zeros(X_masked_rows.shape[0] * X_masked_rows.shape[1], dtype=np.int8)
        mask[:int(X_masked_rows.shape[0] * X_masked_rows.shape[1] * percent_masked / 100)] = 1
        np.random.shuffle(mask)
        mask = mask.astype(bool)
        mask = mask.reshape(X_masked_rows.shape)
        X_masked_rows[mask] = np.nan
        X_unmasked[masked_rows] = X_masked_rows
        X_incomplete[unmasked_rows] = X_unmasked
        masked_rows_new = np.isnan(X_incomplete).any(axis=1)
        masked_inds_new = np.flatnonzero(masked_rows_new)
        masked_inds_val = sorted(list(set(masked_inds_new) - set(masked_inds)))
        return X_incomplete, masked_inds_val

    @staticmethod
    def _create_cov_mask(cov, strength_mat, percent_vals_masked):
        """Mask the weakest pairs, rounding down if the cell budget would split a pair."""
        masked = cov.copy()
        budget = int(percent_vals_masked * cov.size / 100)
        if budget == 0:
            return masked

        rows, cols = np.triu_indices_from(cov)
        # At a given overlap, visit disjoint pairs first. Within each round
        # a sample i has just one partner j with (i + j) % n equal to that round.
        pair_round = (rows + cols) % len(cov)
        order = np.lexsort((pair_round, strength_mat[rows, cols]))[:budget]
        pair_sizes = np.where(rows[order] == cols[order], 1, 2)
        selected = order[np.cumsum(pair_sizes) <= budget]
        i, j = rows[selected], cols[selected]
        masked[i, j] = np.nan
        masked[j, i] = np.nan
        return masked

    def _regularized_optimization_ils(self, X_incomplete, covariance_matrix_file, n_components):
        def run_cov_matrix_regularized_optimization_ils(X_incomplete, covariance_matrix_file):
            start_time = time.time()
            X_incomplete = np.ma.array(X_incomplete, mask=np.isnan(X_incomplete))
            has_missing = np.isnan(X_incomplete.data).sum() > 0
            S, _, strength_mat = self._cov(X_incomplete)
            logging.info("Covariance Matrix --- %s seconds ---" % (time.time() - start_time))
            S = self._demean(S, np.ones(S.shape[0]) / S.shape[0])
            if has_missing: 
                logging.info("Starting matrix completion. This will take a few minutes...")
                start_time = time.time()
                percent_inds_val = 20 # Percent of unmasked individuals to be masked for cross-validation 
                X_incomplete, masked_inds_val = self._create_validation_mask(X_incomplete.data, percent_inds_val) # masked_inds_val is the list of indices of the individuals masked for validation
                X_incomplete = np.ma.array(X_incomplete, mask=np.isnan(X_incomplete))
                S_prime, _, w_mat_prime = self._cov(X_incomplete)
                del X_incomplete
                gc.collect()
                S_prime = self._demean(S_prime, np.ones(S_prime.shape[0]) / S_prime.shape[0])
                S_robust, lam = self.matrix_completion(S, strength_mat, S_prime, w_mat_prime, lams=None, method="NN", 
                                                cv_inds=masked_inds_val)
                logging.info(f"Covariance Matrix --- %{time.time() - start_time:.2}s seconds ---")
            else:
                S_robust = S.copy()
            if covariance_matrix_file:
                np.save(covariance_matrix_file, S.data)
                if has_missing:
                    base, ext = os.path.splitext(covariance_matrix_file)
                    np.save(f"{base}_completed_{lam}{ext}", S_robust.data)
            return S, S_robust

        def _compute_projection_regularized_optimization_ils(X_incomplete, S, S_robust, n_components):
            _, _, strength_mat = self._cov(np.ma.array(X_incomplete, mask=np.isnan(X_incomplete)))
            nonmissing = np.flatnonzero(np.isnan(X_incomplete).sum(axis=1) == 0)
            missing = np.flatnonzero(np.isnan(X_incomplete).sum(axis=1) > 0)
            missing_sorted = sorted(missing, key=lambda x: (~np.isnan(X_incomplete[x])).sum(), reverse=True)
            svd = TruncatedSVD(n_components, algorithm="arpack")
            svd.fit(S_robust)
            U = svd.components_.T
            U_nonmissing = U[nonmissing]
            D_nonmissing = np.diag(np.sqrt(svd.singular_values_))
            T = np.zeros((X_incomplete.shape[0], n_components))
            T_filled = np.matmul(U_nonmissing, D_nonmissing)
            i_filled = nonmissing
            T[nonmissing] = T_filled
            notmask = (~np.isnan(X_incomplete)).astype(np.float32)
            shared_counts = np.dot(notmask, notmask.T)
            for i in missing_sorted:
                S_i = S[i][i_filled]
                w_vec = np.where(shared_counts[i, i_filled] > 1, strength_mat[i][i_filled], 0.0)
                W_i = np.diag(w_vec)
                A = np.matmul(W_i, T_filled)
                b = np.matmul(W_i, S_i)
                t = np.linalg.lstsq(A, b, rcond=None)[0]
                T[i] = t
                i_filled = np.append(i_filled, i)
                T_filled = np.append(T_filled, [t], axis=0)
            total_var = np.trace(S)
            for i in range(n_components):
                pc_percentvar = 100 * svd.singular_values_[i] / total_var
                logging.info("Percent variance explained by the principal component %d: %s", i + 1, pc_percentvar)
            return T
        
        S, S_robust = run_cov_matrix_regularized_optimization_ils(X_incomplete, covariance_matrix_file)
        T = _compute_projection_regularized_optimization_ils(X_incomplete, S, S_robust, n_components)
        return T

    def _complete_covariance(self, X_incomplete, percent_vals_masked):
        start_time = time.time()
        masked = np.ma.masked_invalid(X_incomplete)
        observed, _, strength = self._cov(masked, preserve_undefined=True)
        logging.info("Covariance Matrix --- %s seconds ---", time.time() - start_time)
        to_impute = self._create_cov_mask(observed, strength, percent_vals_masked)
        cross_covariances = np.isfinite(to_impute)
        np.fill_diagonal(cross_covariances, False)
        isolated = np.flatnonzero(~cross_covariances.any(axis=1))
        if isolated.size:
            raise ValueError(
                f"Sample at index {isolated[0]} has no observed covariance with another sample "
                "after masking. Check SNP overlap or reduce percent_vals_masked."
            )
        completed = self._iterative_svd_matrix_completion(to_impute)
        return observed, completed, strength

    def _fit_completed_covariance(self, completed, covariance_matrix_file, n_components):
        weights = np.full(len(completed), 1 / len(completed))
        centered = self._demean(completed, weights)
        if covariance_matrix_file:
            np.save(covariance_matrix_file, centered)
        svd = TruncatedSVD(n_components, algorithm="arpack")
        svd.fit(centered.astype(np.float64, copy=False))
        total_var = np.trace(centered)
        for i in range(n_components):
            pc_percentvar = 100 * svd.singular_values_[i] / total_var
            logging.info("Percent variance explained by the principal component %d: %s", i + 1, pc_percentvar)
        return svd.components_.T * np.sqrt(svd.singular_values_)

    def _cov_matrix_imputation(self, X_incomplete, percent_vals_masked, covariance_matrix_file, n_components):
        _, completed, _ = self._complete_covariance(X_incomplete, percent_vals_masked)
        return self._fit_completed_covariance(completed, covariance_matrix_file, n_components)

    def _cov_matrix_imputation_ils(self, X_incomplete, percent_vals_masked, covariance_matrix_file, n_components):
        missing_counts = np.isnan(X_incomplete).sum(axis=1)
        fitted = np.flatnonzero(missing_counts == 0)
        if not fitted.size:
            raise ValueError("cov_matrix_imputation_ils requires at least one fully observed sample.")
        missing = np.flatnonzero(missing_counts)
        if missing.size and fitted.size < n_components:
            raise ValueError(
                f"Projecting {n_components} components requires at least {n_components} fully observed samples, "
                f"but found {fitted.size}."
            )

        observed, completed, strength = self._complete_covariance(X_incomplete, percent_vals_masked)
        # Use imputed entries to compute centering offsets for incomplete rows.
        # Only defined, originally observed covariances enter the least-squares fit.
        undefined = np.isnan(observed)
        observed[undefined] = completed[undefined]
        self._demean(observed, np.full(len(observed), 1 / len(observed)))
        observed[undefined] = np.nan

        scores = self._fit_completed_covariance(completed, covariance_matrix_file, n_components)
        for i in missing[np.argsort(missing_counts[missing], kind="stable")]:
            neighbors = fitted[np.isfinite(observed[i, fitted])]
            if not neighbors.size:
                raise ValueError(f"Cannot project sample at index {i}: no previously fitted sample "
                                 "shares at least two observed SNPs with it.")
            weights = strength[i, neighbors]
            projected, _, rank, _ = np.linalg.lstsq(
                scores[neighbors] * weights[:, None], observed[i, neighbors] * weights, rcond=None
            )
            if rank < n_components:
                raise ValueError(
                    f"Cannot project sample at index {i}: the weighted sample scores have rank {rank} "
                    f"for {n_components} requested components. Reduce n_components or include more "
                    "independent fully observed samples."
                )
            scores[i] = projected
            fitted = np.append(fitted, i)
        return scores

    def _nonmissing_pca_ils(self, X_incomplete, covariance_matrix_file, n_components):
    
        def run_cov_matrix_nonmissing_pca_ils(X_incomplete, covariance_matrix_file):
            start_time = time.time()
            nonmissing = np.flatnonzero(np.isnan(X_incomplete).sum(axis=1) == 0)
            X_incomplete_nonmissing = X_incomplete[nonmissing]
            X_incomplete_nonmissing = np.ma.array(X_incomplete_nonmissing, mask=np.isnan(X_incomplete_nonmissing))
            S_nonmissing, _, _ = self._cov(X_incomplete_nonmissing)
            logging.info("Covariance Matrix --- %s seconds ---" % (time.time() - start_time))
            S_nonmissing = self._demean(S_nonmissing, np.ones(S_nonmissing.shape[0]) / S_nonmissing.shape[0])    
            if covariance_matrix_file:
                np.save(covariance_matrix_file, S_nonmissing.data)
            return S_nonmissing
        
        def compute_projection_nonmissing_pca_ils(X_incomplete, S_nonmissing, n_components):
            S, _, strength_mat = self._cov(np.ma.array(X_incomplete, mask=np.isnan(X_incomplete)))
            S = self._demean(S, np.ones(S.shape[0]) / S.shape[0])
            nonmissing = np.flatnonzero(np.isnan(X_incomplete).sum(axis=1) == 0)
            missing = np.flatnonzero(np.isnan(X_incomplete).sum(axis=1) > 0)
            missing_sorted = sorted(missing, key=lambda x: (~np.isnan(X_incomplete[x])).sum(), reverse=True)
            svd = TruncatedSVD(n_components, algorithm="arpack")
            svd.fit(S_nonmissing)
            U_nonmissing = svd.components_.T
            D_nonmissing = np.diag(np.sqrt(svd.singular_values_))
            T = np.zeros((X_incomplete.shape[0], n_components))
            T_filled = np.matmul(U_nonmissing, D_nonmissing)
            i_filled = nonmissing
            T[nonmissing] = T_filled
            notmask = (~np.isnan(X_incomplete)).astype(np.float32)
            shared_counts = np.dot(notmask, notmask.T)
            for i in missing_sorted:
                S_i = S[i][i_filled]
                w_vec = np.where(shared_counts[i, i_filled] > 1, strength_mat[i][i_filled], 0.0)
                W_i = np.diag(w_vec)
                A = np.matmul(W_i, T_filled)
                b = np.matmul(W_i, S_i)
                t = np.linalg.lstsq(A, b, rcond=None)[0]
                T[i] = t
                i_filled = np.append(i_filled, i)
                T_filled = np.append(T_filled, [t], axis=0)
            total_var = np.trace(S)
            for i in range(n_components):
                pc_percentvar = 100 * svd.singular_values_[i] / total_var
                logging.info("Percent variance explained by the principal component %d: %s", i + 1, pc_percentvar)
            return T
        
        S_nonmissing = run_cov_matrix_nonmissing_pca_ils(X_incomplete, covariance_matrix_file)
        T = compute_projection_nonmissing_pca_ils(X_incomplete, S_nonmissing, n_components)
        return T

    def _run_cov_matrix(self, X_incomplete, weights):
        """
        Runs the specified PCA method on the incomplete data.
        """
        if self.method == "weighted_cov_pca":
            return self._weighted_cov_pca(X_incomplete, weights, self.covariance_matrix_file, self.n_components)
        elif self.method == "regularized_optimization_ils":
            return self._regularized_optimization_ils(X_incomplete, self.covariance_matrix_file, self.n_components)
        elif self.method == "cov_matrix_imputation":
            return self._cov_matrix_imputation(X_incomplete, self.percent_vals_masked, self.covariance_matrix_file, self.n_components)
        elif self.method == "cov_matrix_imputation_ils":
            return self._cov_matrix_imputation_ils(X_incomplete, self.percent_vals_masked, self.covariance_matrix_file, self.n_components)
        elif self.method == "nonmissing_pca_ils":
            return self._nonmissing_pca_ils(X_incomplete, self.covariance_matrix_file, self.n_components)
        else:
            raise ValueError(f"Unsupported method: {self.method}")

    def fit_transform(
            self,
            snpobj: Optional['SNPObject'] = None,
            laiobj: Optional['LocalAncestryObject'] = None,
            labels_file: Optional[Union[str, pd.DataFrame]] = None,
            ancestry: Optional[Union[int, str]] = None,
            *,
            labels: Optional[Union[pd.DataFrame, str]] = None,
            average_haplotypes: Optional[bool] = None,
        ) -> np.ndarray:
        """
        Fit the model to the SNP data stored in the provided `snpobj` and apply the dimensionality reduction on the same SNP data.
        
        This method starts by loading or updating SNP and ancestry data. Then, it manages missing values by applying 
        masks based on ancestry, either by loading a pre-existing mask or generating new ones. After processing these 
        masks to produce an incomplete SNP data matrix, it applies the chosen mdPCA method to reduce dimensionality 
        while handling missing data as specified.

        Args:
            snpobj (SNPObject, optional): 
                A SNPObject instance.
            laiobj (LAIObject, optional): 
                A LAIObject instance.
            labels_file (str or pandas.DataFrame, optional): 
                Path to the labels file in .tsv format, or an in-memory labels DataFrame. The first column, `indID`, contains the individual identifiers, and the second 
                column, `label`, specifies the groups for all individuals. If `is_weighted=True`, a `weight` column with individual 
                weights is required. Optionally, `combination` and `combination_weight` columns can specify sets of individuals to be 
                combined into groups, with respective weights.
            labels (pandas.DataFrame or str, optional):
                Alias for ``labels_file``. Pass only one of ``labels`` and ``labels_file``.
            ancestry (str, optional): 
                Ancestry for which dimensionality reduction is to be performed. Ancestry counter starts at 0.
            average_haplotypes (bool, optional):
                True if the two haplotypes are to be combined (averaged) for each individual, or False otherwise.
                If None, defaults to `self.average_haplotypes`.

        Returns:
            array: 
                The transformed SNP data projected onto the `n_components` principal components, stored in `self.X_new_`.
        """
        if labels is not None:
            if labels_file is not None:
                raise ValueError("Pass only one of labels and labels_file.")
            labels_file = labels
        if snpobj is None:
            snpobj = self.snpobj
        if laiobj is None:
            laiobj = self.laiobj
        if labels_file is None:
            labels_file = self.labels_file
        if ancestry is None:
            ancestry = self.ancestry
        if average_haplotypes is None:
            average_haplotypes = self.average_haplotypes

        if ancestry is not None:
            ancestry_map = laiobj.ancestry_map if laiobj is not None else None
            if isinstance(ancestry, int) or (isinstance(ancestry, str) and ancestry.isdigit()):
                ancestry = int(ancestry)
            elif ancestry_map is not None:
                ancestry = self._define_ancestry(ancestry, ancestry_map)
            else:
                raise ValueError("A named ancestry requires a LocalAncestryObject with an ancestry map.")

        self.snpobj = snpobj
        self.laiobj = laiobj
        self.labels_file = labels_file
        self.ancestry = ancestry
        self.average_haplotypes = average_haplotypes
        
        if self.load_masks:
            # Load precomputed ancestry-based masked genotype matrix, SNP identifiers, haplotype identifiers, and weights
            mask, variants_id, haplotypes, _, weights = self._load_mask_file()
        else:
            # Process genotype data with optional ancestry-based masking and return the corresponding SNP and individual identifiers
            mask, variants_id, haplotypes, _ = process_genotypes(
                snpobj,
                laiobj,
                ancestry,
                average_haplotypes,
                self.require_complete_haplotype_pair,
                self.is_masked,
                self.rsid_or_chrompos
            )

            # Process individual genomic labels and weights, aligning them with a masked genotype matrix by 
            # filtering out low-coverage individuals, reordering data to match the matrix structure, and 
            # handling group-based adjustments
            mask, haplotypes, _, weights = process_labels_weights(
                labels_file,
                mask,
                variants_id,
                haplotypes,
                average_haplotypes,
                ancestry,
                self.min_percent_snps,
                self.group_snp_frequencies_only,
                self.groups_to_remove,
                self.is_weighted,
                self.save_masks,
                self.masks_file
            )

        # Call run_cov_matrix with the specified method
        self.X_new_ = self._run_cov_matrix(
            mask[ancestry].T,
            weights
        )

        self.haplotypes_ = haplotypes
        self.variants_id_ = variants_id

        from .dimred_tabular import try_save_embedding_table

        try_save_embedding_table(self, self.__embedding_table_path)

        return self.X_new_
