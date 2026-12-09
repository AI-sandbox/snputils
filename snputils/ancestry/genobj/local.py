import logging
from pathlib import Path
import numpy as np
import copy
import warnings
from typing import Union, List, Dict, Sequence, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from snputils.snp.genobj.snpobj import SNPObject

from snputils._utils.printing import array_shape, format_repr
from snputils._utils.ancestry import align_lai_columns, canonical_chromosome, known_lai_mask, known_lai_values, snp_indices_by_chromosome
from .base import AncestryObject

log = logging.getLogger(__name__)


def _sample_id_from_haplotype(haplotype: object) -> str:
    text = str(haplotype)
    sample, separator, phase = text.rpartition('.')
    if separator and sample and phase in {'0', '1'}:
        return sample
    return text


class LocalAncestryObject(AncestryObject):
    """
    A class for window-level Local Ancestry Inference (LAI) data.
    """
    def __init__(
        self,
        haplotypes: List[str], 
        lai: Optional[np.ndarray] = None,
        samples: Optional[List[str]] = None, 
        ancestry_map: Optional[Dict[str, str]] = None, 
        window_sizes: Optional[np.ndarray] = None,
        centimorgan_pos: Optional[np.ndarray] = None,
        chromosomes: Optional[np.ndarray] = None,
        physical_pos: Optional[np.ndarray] = None,
        calldata_lai: Optional[np.ndarray] = None,
    ) -> None:
        """
        Args:
            haplotypes (list of str of length n_haplotypes):
                A list of unique haplotype identifiers.
            lai (array of shape (n_windows, n_haplotypes)): 
                A 2D array containing local ancestry inference values, where each row represents a 
                genomic window, and each column corresponds to a haplotype phase for each sample.
            samples (list of str of length n_samples, optional):
                A list of unique sample identifiers.
            ancestry_map (dict of str to str, optional):
                A dictionary mapping ancestry codes to region names.
            window_sizes (array of shape (n_windows,), optional): 
                An array specifying the number of SNPs in each genomic window.
            centimorgan_pos (array of shape (n_windows, 2), optional): 
                A 2D array containing the start and end centimorgan positions for each window.
            chromosomes (array of shape (n_windows,), optional): 
                An array with chromosome numbers corresponding to each genomic window.
            physical_pos (array of shape (n_windows, 2), optional): 
                A 2D array containing the start and end physical positions for each window.
            calldata_lai (array of shape (n_windows, n_haplotypes), optional):
                Backward-compatible alias for `lai`.
        """
        if lai is not None and calldata_lai is not None:
            raise ValueError("Specify only one of `lai` or `calldata_lai`, not both.")
        if lai is None and calldata_lai is not None:
            lai = calldata_lai

        if lai is None:
            raise ValueError("Either `lai` or its alias `calldata_lai` must be provided.")

        if lai.ndim != 2:
            raise ValueError("`lai` must be a 2D array with shape (n_windows, n_haplotypes).")
        
        # Determine the number of unique ancestries and samples from the LAI array
        n_ancestries = len(np.unique(known_lai_values(lai)))
        n_haplotypes = lai.shape[1]
        n_samples = n_haplotypes // 2

        super(LocalAncestryObject, self).__init__(n_samples, n_ancestries)

        self.__haplotypes = haplotypes
        self.__lai = lai
        self.__window_sizes = window_sizes
        self.__centimorgan_pos = centimorgan_pos
        self.__samples = samples
        self.__chromosomes = chromosomes
        self.__physical_pos = physical_pos
        self.__ancestry_map = ancestry_map

        # Perform sanity check to ensure all unique ancestries in LAI data are represented in the ancestry map
        self._sanity_check()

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

    def __repr__(self) -> str:
        return format_repr(
            self,
            shape=self.shape,
            n_windows=self.n_windows,
            n_samples=self.n_samples,
            n_haplotypes=self.n_haplotypes,
            n_ancestries=self.n_ancestries,
            has_window_metadata=any(
                attr is not None
                for attr in (
                    self.__window_sizes,
                    self.__centimorgan_pos,
                    self.__chromosomes,
                    self.__physical_pos,
                )
            ),
            has_ancestry_map=self.__ancestry_map is not None,
        )

    def __str__(self) -> str:
        return self.__repr__()

    @property
    def haplotypes(self) -> List[str]:
        """
        Retrieve `haplotypes`.

        Returns:
            list of length n_haplotypes: A list of unique haplotype identifiers.
        """
        return self.__haplotypes

    @haplotypes.setter
    def haplotypes(self, x):
        """
        Update `haplotypes`.
        """
        self.__haplotypes = x

    @property
    def lai(self) -> np.ndarray:
        """
        Retrieve `lai`.

        Returns:
            array of shape (n_windows, n_haplotypes): 
                A 2D array containing local ancestry inference values, where each row represents a 
                genomic window, and each column corresponds to a haplotype phase for each sample.
        """
        return self.__lai

    @lai.setter
    def lai(self, x):
        """
        Update `lai`.
        """
        self.__lai = x

    @property
    def calldata_lai(self) -> np.ndarray:
        """
        Retrieve `lai` via legacy alias.
        """
        return self.__lai

    @calldata_lai.setter
    def calldata_lai(self, x):
        """
        Update `lai` via legacy alias.
        """
        self.__lai = x

    @property
    def samples(self) -> Optional[List[str]]:
        """
        Retrieve `samples`.

        Returns:
            list of str: A list of unique sample identifiers.
        """
        if self.__samples is not None:
            return self.__samples
        elif self.__haplotypes is not None:
            return list(dict.fromkeys(_sample_id_from_haplotype(hap) for hap in self.__haplotypes))
        else:
            return None
    
    @samples.setter
    def samples(self, x):
        """
        Update `samples`.
        """
        self.__samples = x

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
    def window_sizes(self) -> Optional[np.ndarray]:
        """
        Retrieve `window_sizes`.

        Returns:
            array of shape (n_windows,): 
                An array specifying the number of SNPs in each genomic window.
        """
        return self.__window_sizes
        
    @window_sizes.setter
    def window_sizes(self, x):
        """
        Update `window_sizes`.
        """
        self.__window_sizes = x

    @property
    def centimorgan_pos(self) -> Optional[np.ndarray]:
        """
        Retrieve `centimorgan_pos`.

        Returns:
            array of shape (n_windows, 2): 
                A 2D array containing the start and end centimorgan positions for each window.
        """
        return self.__centimorgan_pos

    @centimorgan_pos.setter
    def centimorgan_pos(self, x):
        """
        Update `centimorgan_pos`.
        """
        self.__centimorgan_pos = x

    @property
    def chromosomes(self) -> Optional[np.ndarray]:
        """
        Retrieve `chromosomes`.

        Returns:
            array of shape (n_windows,): 
                An array with chromosome numbers corresponding to each genomic window.
        """
        return self.__chromosomes
        
    @chromosomes.setter
    def chromosomes(self, x):
        """
        Update `chromosomes`.
        """
        self.__chromosomes = x

    @property
    def physical_pos(self) -> Optional[np.ndarray]:
        """
        Retrieve `physical_pos`.

        Returns:
            array of shape (n_windows, 2): 
                A 2D array containing the start and end physical positions for each window.
        """
        return self.__physical_pos

    @physical_pos.setter
    def physical_pos(self, x):
        """
        Update `physical_pos`.
        """
        self.__physical_pos = x

    @property
    def n_samples(self) -> int:
        """
        Retrieve `n_samples`.

        Returns:
            int: 
                The total number of samples.
        """
        if self.__samples is not None:
            return len(self.__samples)
        elif self.__haplotypes is not None:
            # Divide by 2 because each sample has two associated haplotypes
            return len(self.__haplotypes) // 2
        else:
            # Divide by 2 because columns represent haplotypes
            return self.__lai.shape[1] // 2

    @property
    def n_ancestries(self) -> int:
        """
        Retrieve `n_ancestries`.

        Returns:
            int: The total number of unique ancestries.
        """
        return len(np.unique(known_lai_values(self.__lai)))
    
    @property
    def n_haplotypes(self) -> int:
        """
        Retrieve `n_haplotypes`.

        Returns:
            int: The total number of haplotypes.
        """
        if self.__haplotypes is not None:
            return len(self.__haplotypes)
        else:
            return self.__lai.shape[1]

    @property
    def n_windows(self) -> int:
        """
        Retrieve `n_windows`.

        Returns:
            int: The total number of genomic windows.
        """
        return self.__lai.shape[0]

    @property
    def shape(self) -> tuple[int, int]:
        """
        Retrieve the shape of the LAI matrix.

        Returns:
            tuple: `(n_windows, n_haplotypes)`.
        """
        lai_shape = array_shape(self.__lai)
        if lai_shape is None:
            return (self.n_windows, self.n_haplotypes)
        return lai_shape

    def copy(self) -> 'LocalAncestryObject':
        """
        Create and return a copy of `self`.

        Returns:
            LocalAncestryObject: 
                A new instance of the current object.
        """
        return copy.copy(self)

    def keys(self) -> List[str]:
        """
        Retrieve a list of public attribute names for `self`.

        Returns:
            list of str: 
                A list of attribute names, with internal name-mangling removed, 
                for easier reference to public attributes in the instance.
        """
        return [attr.replace('_LocalAncestryObject__', '').replace('_AncestryObject__', '') for attr in vars(self)]

    def filter_windows(
            self,
            indexes: Union[int, Sequence[int], np.ndarray],
            include: bool = True,
            inplace: bool = False
        ) -> Optional['LocalAncestryObject']:
        """
        Filter genomic windows based on specified indexes. 

        This method updates the `lai` attribute to include or exclude the specified genomic windows. 
        Attributes such as `window_sizes`, `centimorgan_pos`, `chromosomes`, and `physical_pos` will also be 
        updated accordingly if they are not None. The order of genomic windows is preserved.

        Negative indexes are supported and follow 
        [NumPy's indexing conventions](https://numpy.org/doc/stable/user/basics.indexing.html). 

        Args:
            indexes (int or array-like of int): 
                Index(es) of the windows to include or exclude. Can be a single integer or a
                sequence of integers. Negative indexes are supported.
            include (bool, default=True): 
                If True, includes only the specified windows. If False, excludes the specified
                windows. Default is True.
            inplace (bool, default=False): 
                If True, modifies `self` in place. If False, returns a new `LocalAncestryObject` with 
                the windows filtered. Default is False.

        Returns:
            Optional[LocalAncestryObject]: 
                A new `LocalAncestryObject` with the specified windows filtered if `inplace=False`. 
                If `inplace=True`, modifies `self` in place and returns None.
        """
        # Convert indexes to a NumPy array
        indexes = np.atleast_1d(indexes)

        # Get total number of windows
        n_windows = self.n_windows

        # Validate indexes, allowing negative indexes
        if np.any((indexes < -n_windows) | (indexes >= n_windows)):
            raise IndexError("One or more indexes are out of bounds.")

        # Create boolean mask
        mask = np.zeros(n_windows, dtype=bool)
        mask[indexes] = True

        # Invert mask if `include=False`
        if not include:
            mask = ~mask
        
        # Filter `lai`
        filtered_lai = self['lai'][mask, :] 
        
        # Filter `window_sizes`, `chromosomes`, `centimorgan_pos`, and `physical_pos`, checking if they are None before filtering
        filtered_window_sizes = self['window_sizes'][mask] if self['window_sizes'] is not None else None
        filtered_chromosomes = self['chromosomes'][mask] if self['chromosomes'] is not None else None
        filtered_centimorgan_pos = self['centimorgan_pos'][mask, :] if self['centimorgan_pos'] is not None else None
        filtered_physical_pos = self['physical_pos'][mask, :] if self['physical_pos'] is not None else None

        # Modify the original object if `inplace=True`, otherwise create and return a copy
        if inplace:
            self['lai'] = filtered_lai
            if filtered_window_sizes is not None:
                self['window_sizes'] = filtered_window_sizes
            if filtered_chromosomes is not None:
                self['chromosomes'] = filtered_chromosomes
            if filtered_centimorgan_pos is not None:
                self['centimorgan_pos'] = filtered_centimorgan_pos
            if filtered_physical_pos is not None:
                self['physical_pos'] = filtered_physical_pos
            return None
        else:
            laiobj = self.copy()
            laiobj['lai'] = filtered_lai
            if filtered_window_sizes is not None:
                laiobj['window_sizes'] = filtered_window_sizes
            if filtered_chromosomes is not None:
                laiobj['chromosomes'] = filtered_chromosomes
            if filtered_centimorgan_pos is not None:
                laiobj['centimorgan_pos'] = filtered_centimorgan_pos
            if filtered_physical_pos is not None:
                laiobj['physical_pos'] = filtered_physical_pos
            return laiobj

    def filter_samples(
        self,
        samples: Optional[Union[str, Sequence[str], np.ndarray, None]] = None,
        indexes: Optional[Union[int, Sequence[int], np.ndarray, None]] = None,
        include: bool = True,
        reorder: bool = False,
        inplace: bool = False
    ) -> Optional['LocalAncestryObject']:
        """
        Filter samples based on specified names or indexes.

        This method updates the `lai`, `haplotypes`, and `samples` attributes to include or exclude the specified 
        samples. Each sample is associated with two haplotypes, which are included or excluded together.
        The order of the samples is preserved. Set `reorder=True` to match the ordering of the
        provided `samples` and/or `indexes` lists when including.

        If both samples and indexes are provided, any sample matching either a name in samples or an index in 
        indexes will be included or excluded.
        
        Negative indexes are supported and follow 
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
                If True, modifies `self` in place. If False, returns a new `LocalAncestryObject` with the 
                samples filtered. Default is False.

        Returns:
            Optional[LocalAncestryObject]: 
                A new `LocalAncestryObject` with the specified samples filtered if `inplace=False`. 
                If `inplace=True`, modifies `self` in place and returns None.
        """
        if samples is None and indexes is None:
            raise UserWarning("At least one of 'samples' or 'indexes' must be provided.")

        n_haplotypes = self.n_haplotypes
        n_samples = self.n_samples

        # Create mask based on sample names
        if samples is not None:
            samples = np.asarray(samples).ravel()
            # Extract sample names from haplotype identifiers
            haplotype_ids = np.array(self['haplotypes'])
            sample_names = np.array([_sample_id_from_haplotype(hap) for hap in haplotype_ids])
            # Create mask for haplotypes belonging to specified samples
            mask_samples = np.isin(sample_names, samples)
        else:
            mask_samples = np.zeros(n_haplotypes, dtype=bool)

        # Create mask based on sample indexes
        if indexes is not None:
            indexes = np.asarray(indexes).ravel()

            # Validate indexes, allowing negative indexes
            out_of_bounds_indexes = indexes[(indexes < -n_samples) | (indexes >= n_samples)]
            if out_of_bounds_indexes.size > 0:
                raise ValueError(f"One or more sample indexes are out of bounds.")

            # Adjust negative indexes
            indexes = np.mod(indexes, n_samples)
            
            # Get haplotype indexes for the specified sample indexes
            haplotype_indexes = np.concatenate([2*indexes, 2*indexes+1])
            # Create mask for haplotypes
            mask_indexes = np.zeros(n_haplotypes, dtype=bool)
            mask_indexes[haplotype_indexes] = True
        else:
            mask_indexes = np.zeros(n_haplotypes, dtype=bool)

        # Combine masks using logical OR (union of samples)
        mask_combined = mask_samples | mask_indexes

        if not include:
            mask_combined = ~mask_combined

        # Optionally compute an ordering of selected samples that follows the provided lists
        ordered_sample_indices = None
        sample_mask = mask_combined.reshape(-1, 2).any(axis=1)
        if include and reorder:
            sel_sample_indices = np.where(sample_mask)[0]
            ordered_list: List[int] = []
            added = np.zeros(self.n_samples, dtype=bool)

            # Source of sample names for ordering logic
            haplotype_ids = np.array(self['haplotypes'])
            sample_names_by_sample = np.array(
                [_sample_id_from_haplotype(hap) for hap in haplotype_ids]
            )[::2]

            # Respect the order in `samples`
            if samples is not None:
                for s in np.atleast_1d(samples):
                    # Find the sample index by name (first occurrence)
                    matches = np.where(sample_names_by_sample == s)[0]
                    for idx in matches:
                        if sample_mask[idx] and not added[idx]:
                            ordered_list.append(int(idx))
                            added[idx] = True

            # Then respect the order in `indexes`
            if indexes is not None:
                adj_idx = np.mod(np.atleast_1d(indexes), self.n_samples)
                for idx in adj_idx:
                    if sample_mask[idx] and not added[idx]:
                        ordered_list.append(int(idx))
                        added[idx] = True

            # Append any remaining selected samples in their original order
            for idx in sel_sample_indices:
                if not added[idx]:
                    ordered_list.append(int(idx))

            ordered_sample_indices = np.asarray(ordered_list, dtype=int)

        # Filter / reorder arrays
        if ordered_sample_indices is not None:
            hap_idx = np.column_stack(
                (2 * ordered_sample_indices, 2 * ordered_sample_indices + 1)
            ).ravel()
            filtered_lai = self['lai'][:, hap_idx]
            filtered_haplotypes = np.array(self['haplotypes'])[hap_idx].tolist()
            filtered_samples = (
                np.array(self['samples'])[ordered_sample_indices].tolist()
                if self['samples'] is not None else None
            )
        else:
            # Filter `lai`
            filtered_lai = self['lai'][:, mask_combined]
            # Filter `haplotypes`
            filtered_haplotypes = np.array(self['haplotypes'])[mask_combined].tolist()
            # Filter `samples`, checking if they are None before filtering
            filtered_samples = np.array(self['samples'])[sample_mask].tolist() if self['samples'] is not None else None

        if inplace:
            self['haplotypes'] = filtered_haplotypes
            self['samples'] = filtered_samples
            self['lai'] = filtered_lai
            return None
        else:
            laiobj = self.copy()
            laiobj['haplotypes'] = filtered_haplotypes
            laiobj['samples'] = filtered_samples
            laiobj['lai'] = filtered_lai
            return laiobj

    def _windows_by_chromosome(self):
        """Index windows by the same chromosome names used by the streaming mapper."""
        import pandas as pd

        starts = self.physical_pos[:, 0]
        ends = self.physical_pos[:, 1]
        missing_ends = pd.isna(np.asarray(ends)) | np.ma.getmask(ends)
        has_missing_ends = bool(np.any(missing_ends))
        groups = {}
        for chrom, rows in snp_indices_by_chromosome(self.chromosomes, starts).items():
            if has_missing_ends:
                rows = rows[~missing_ends[rows]]
            groups.setdefault(canonical_chromosome(chrom), []).append(rows)
        raw_starts = np.asarray(starts)
        for chrom, parts in groups.items():
            rows = parts[0] if len(parts) == 1 else np.sort(np.concatenate(parts))
            if rows.size > 1 and np.any(raw_starts[rows[1:]] < raw_starts[rows[:-1]]):
                rows = rows[np.argsort(raw_starts[rows], kind="stable")]
            groups[chrom] = rows
        return groups

    def _snp_window_indices(self, chromosomes: np.ndarray, positions: np.ndarray, window_groups=None) -> np.ndarray:
        """Return each SNP's window index, with -1 for unassigned SNPs."""
        if len(positions) != len(chromosomes):
            raise ValueError("`variants_pos` and `variants_chrom` must have the same length.")
        if window_groups is None:
            window_groups = self._windows_by_chromosome()
        result = np.full(len(positions), -1, dtype=np.intp)
        for chrom, rows in snp_indices_by_chromosome(chromosomes, positions).items():
            windows = window_groups.get(canonical_chromosome(chrom))
            if windows is None or windows.size == 0:
                continue
            pos = np.asarray(positions)[rows]
            within = np.searchsorted(self.physical_pos[windows, 0], pos, side="right") - 1
            ends = self.physical_pos[windows, 1]
            valid = (within >= 0) & (pos <= ends[within])
            result[rows[valid]] = windows[within[valid]]
            if valid.all() or not np.any(ends[1:] < ends[:-1]):
                continue

            # A nested window can end before an earlier window. For misses,
            # sweep in position order, keeping the latest covering window on top.
            misses = np.flatnonzero(~valid & (within >= 0))
            active = []
            next_window = 0
            for i in misses[np.argsort(pos[misses])]:
                active.extend(range(next_window, within[i] + 1))
                next_window = within[i] + 1
                while active and ends[active[-1]] < pos[i]:
                    active.pop()
                if active:
                    result[rows[i]] = windows[active[-1]]
        return result

    def _lai_for_samples(self, samples):
        if samples is None:
            return self.lai
        return align_lai_columns(self.lai, self.haplotypes, self.samples, samples)

    def convert_to_snp_level(
        self,
        snpobject: Optional['SNPObject'] = None,
        variants_chrom: Optional[np.ndarray] = None,
        variants_pos: Optional[np.ndarray] = None,
        variants_ref: Optional[np.ndarray] = None,
        variants_alt: Optional[np.ndarray] = None,
        variants_filter_pass: Optional[np.ndarray] = None,
        variants_id: Optional[np.ndarray] = None,
        variants_qual: Optional[np.ndarray] = None,
        lai_format: str = "3D",
        inplace: bool = True,
    ) -> 'SNPObject':
        """
        Convert `self` into a `snputils.snp.genobj.SNPObject` SNP-level Local Ancestry Information (LAI), 
        with optional support for SNP data.
        
        If SNP positions (`variants_pos`) and/or chromosomes (`variants_chrom`) are not specified, the method generates 
        SNPs uniformly across the start and end positions of each genomic window. Otherwise, the provided SNP 
        coordinates are used to assign ancestry values based on their respective windows.
        At overlapping positions, the covering window with the latest start takes
        precedence. For equal starts, the later input row takes precedence.
        SNPs with null or masked chromosome labels or positions retain missing ancestry (``-1``)
        and produce one warning per conversion.

        If a `SNPObject` is provided, its attributes are used unless explicitly overridden by the function arguments.
        Named genotype samples select the matching LAI haplotypes in genotype sample
        and phase order. With unnamed genotype samples, LAI columns retain their input order.
        The SNPObject is updated with the computed `calldata_lai` and returned.

        Args:
            snpobject (SNPObject, optional):
                An existing `SNPObject` to extract SNP attributes from.
            variants_chrom (array, optional): 
                An array containing the chromosome for each SNP.
            variants_pos (array, optional): 
                An array containing the chromosomal positions for each SNP.
            variants_ref (array, optional): 
                An array containing the reference allele for each SNP.
            variants_alt (array, optional): 
                An array containing the alternate allele for each SNP.
            variants_filter_pass (array, optional): 
                An array indicating whether each SNP passed control checks.
            variants_id (array, optional): 
                An array containing unique identifiers (IDs) for each SNP.
            variants_qual (array, optional): 
                An array containing the Phred-scaled quality score for each SNP.
            lai_format (str, optional):
                Determines the shape of `calldata_lai`:
                    - `"3D"` (default): Shape `(n_snps, n_samples, 2)`.
                    - `"2D"`: Shape `(n_snps, n_samples * 2)`.

        Returns:
            SNPObject: 
                A `SNPObject` containing SNP-level ancestry data and updated SNP attributes.
        """
        from snputils.snp.genobj.snpobj import SNPObject

        assert lai_format in {"2D", "3D"}, "Invalid `lai_format`. Must be '2D' or '3D'."

        # Extract attributes from SNPObject if provided
        if snpobject is not None:
            if variants_chrom is None:
                variants_chrom = snpobject.variants_chrom
            if variants_pos is None:
                variants_pos = snpobject.variants_pos
            if variants_ref is None:
                variants_ref = snpobject.variants_ref
            if variants_alt is None:
                variants_alt = snpobject.variants_alt
            if variants_filter_pass is None:
                variants_filter_pass = snpobject.variants_filter_pass
            if variants_id is None:
                variants_id = snpobject.variants_id
            if variants_qual is None:
                variants_qual = snpobject.variants_qual

        lai_raw = self._lai_for_samples(snpobject.samples) if snpobject is not None else self.lai
        n_samples = lai_raw.shape[1] // 2
        if snpobject is not None and snpobject.genotypes is not None and snpobject.genotypes.shape[1] != n_samples:
            raise ValueError("LAI sample count does not match SNP sample count.")
        known_mask = known_lai_mask(lai_raw)
        raw_values = np.asarray(lai_raw)
        if np.issubdtype(raw_values.dtype, np.number):
            known_nums = raw_values[known_mask]
            max_val = int(np.max(known_nums)) if known_nums.size else 0
            min_val = int(np.min(known_nums)) if known_nums.size else 0
            if min_val >= np.iinfo(np.int16).min and max_val <= np.iinfo(np.int16).max:
                out_dtype = np.int16
            elif min_val >= np.iinfo(np.int32).min and max_val <= np.iinfo(np.int32).max:
                out_dtype = np.int32
            else:
                out_dtype = np.int64
            missing_sentinel = out_dtype(-1)
            lai = np.full(raw_values.shape, missing_sentinel, dtype=out_dtype)
            if np.any(known_mask):
                lai[known_mask] = np.rint(raw_values[known_mask]).astype(out_dtype)
        else:
            out_dtype = object
            missing_sentinel = "-1"
            lai = np.full(raw_values.shape, missing_sentinel, dtype=object)
            if np.any(known_mask):
                lai[known_mask] = raw_values[known_mask]
        lai_reshaped = lai.reshape(self.n_windows, n_samples, 2) if lai_format == "3D" else None

        if variants_pos is None or variants_chrom is None:
            # Generate all SNP positions and corresponding chromosome labels between window boundaries
            import pandas as pd

            starts = self.physical_pos[:, 0]
            ends = self.physical_pos[:, 1]
            missing_coords = (
                pd.isna(np.asarray(self.chromosomes)) | np.ma.getmask(self.chromosomes)
                | pd.isna(np.asarray(starts)) | np.ma.getmask(starts)
                | pd.isna(np.asarray(ends)) | np.ma.getmask(ends)
            )
            variants_pos_list = []
            variants_chrom_list = []
            ancestry_list = []

            for i in range(self.n_windows):
                if missing_coords[i]:
                    continue
                start = int(starts[i])
                end = int(ends[i])
                chrom = self.chromosomes[i]

                # Generate SNP positions at each base pair within the window range
                positions_in_window = np.arange(start, end + 1)
                if positions_in_window.size == 0:
                    continue  # Skip windows that contain no valid SNP positions

                n_positions = positions_in_window.size
                variants_pos_list.append(positions_in_window)
                variants_chrom_list.append(np.full(n_positions, chrom))

                ancestry_repeated = (
                    np.repeat(lai_reshaped[i, np.newaxis, :, :], n_positions, axis=0)
                    if lai_format == "3D" else np.repeat(lai[i, np.newaxis, :], n_positions, axis=0)
                )
                ancestry_list.append(ancestry_repeated)

            # Store SNP positions, their corresponding chromosome labels, and their associated ancestry
            if variants_pos_list:
                variants_pos = np.concatenate(variants_pos_list)
                variants_chrom = np.concatenate(variants_chrom_list)
                calldata_lai = np.concatenate(ancestry_list)
            else:
                variants_pos = np.empty(0, dtype=int)
                variants_chrom = np.empty(0, dtype=np.asarray(self.chromosomes).dtype)
                calldata_lai = lai_reshaped[:0] if lai_format == "3D" else lai[:0]
        else:
            snp_to_window_indices = self._snp_window_indices(variants_chrom, variants_pos)
            n_snps = len(snp_to_window_indices)

            # Initialize SNP-level ancestry array with a missing-value sentinel.
            # `-1` marks SNPs that do not fall within any LAI window.
            shape = (n_snps, n_samples, 2) if lai_format == "3D" else (n_snps, n_samples * 2)
            calldata_lai = np.full(shape, missing_sentinel, dtype=out_dtype)

            # Assign ancestry values to SNPs with valid window assignments
            valid_mask = (snp_to_window_indices != -1)
            snp_indices = np.where(valid_mask)[0]
            snp_to_window_indices = snp_to_window_indices[snp_indices]

            if lai_format == "3D":
                calldata_lai[snp_indices] = lai_reshaped[snp_to_window_indices]
            else:  # "2D"
                calldata_lai[snp_indices] = lai[snp_to_window_indices]

        if snpobject is not None:
            target = snpobject if inplace else snpobject.copy()
            # If a SNPObject was provided, update its attributes with any new values and add `calldata_lai``
            target.variants_chrom = variants_chrom
            target.variants_pos = variants_pos
            target.variants_ref = variants_ref
            target.variants_alt = variants_alt
            target.variants_filter_pass = variants_filter_pass
            target.variants_id = variants_id
            target.variants_qual = variants_qual
            target.calldata_lai = calldata_lai
            target.ancestry_map = self.ancestry_map
            return target
        else:
            # Otherwise, create a new SNPObject
            return SNPObject(
                calldata_lai=calldata_lai.view(),
                samples=self.samples,
                variants_ref=variants_ref.view() if isinstance(variants_ref, np.ndarray) else variants_ref,
                variants_alt=variants_alt.view() if isinstance(variants_alt, np.ndarray) else variants_alt,
                variants_filter_pass=variants_filter_pass.view() if isinstance(variants_filter_pass, np.ndarray) else variants_filter_pass,
                variants_chrom=variants_chrom.view(),
                variants_id=variants_id.view() if isinstance(variants_id, np.ndarray) else variants_id,
                variants_pos=variants_pos.view(),
                variants_qual=variants_qual.view() if isinstance(variants_qual, np.ndarray) else variants_qual,
                ancestry_map=self.ancestry_map
            )

    def _sanity_check(self) -> None:
        """
        Perform sanity checks on the parsed data to ensure data integrity.

        This method checks that all unique ancestries in LAI are represented 
        in the ancestry map.

        Args:
            lai (np.ndarray): The LAI data array.
            ancestry_map (dict, optional): A dictionary mapping ancestry codes to region names, if available.
        """
        # Get unique ancestries from LAI data
        unique_ancestries = np.unique(known_lai_values(self.lai))

        if self.ancestry_map is not None:
            # Check if all unique ancestries in the LAI are present in the ancestry map
            for ancestry in unique_ancestries:
                int_key = (
                    str(int(ancestry))
                    if isinstance(ancestry, (float, np.floating)) and np.isfinite(ancestry) and float(ancestry).is_integer()
                    else str(ancestry)
                )
                if str(ancestry) not in self.ancestry_map and int_key not in self.ancestry_map:
                    warnings.warn(
                        f"Ancestry '{ancestry}' found in LAI data is not represented in the ancestry map."
                    )

    def save(self, file: Union[str, Path]) -> None:
        """
        Save the data stored in `self` to a specified file.
        If the file already exists, it will be overwritten.

        The format of the saved file is determined by the file extension provided in the `file` 
        argument.

        Supported formats:

        - `.msp`: Text-based MSP format.
        - `.msp.tsv`: Text-based MSP format with TSV extension.
        - `.lanc`: admix-kit local ancestry change-point format.
        - `.pkl`: Pickle format for saving `self` in serialized form.

        FLARE `.anc.vcf` / `.anc.vcf.gz` output requires genotype data and
        should be written with :meth:`save_flare`.

        Args:
            file (str or pathlib.Path): 
                Path to the file where the data will be saved. The extension of the file determines the save format. 
                Supported extensions: `.msp`, `.msp.tsv`, `.lanc`, `.pkl`.
        """
        path = Path(file)
        suffixes = [suffix.lower() for suffix in path.suffixes]

        is_msp = (
            suffixes[-1] == '.msp'
            or (suffixes[-2:] == ['.msp', '.tsv'])
            or (len(suffixes) >= 2 and suffixes[-1] in ('.zst', '.gz') and (suffixes[-2] == '.msp' or suffixes[-3:-1] == ['.msp', '.tsv']))
        )
        is_lanc = (
            suffixes[-1] == '.lanc'
            or (len(suffixes) >= 2 and suffixes[-1] in ('.zst', '.gz') and suffixes[-2] == '.lanc')
        )

        if is_msp:
            self.save_msp(file)
        elif is_lanc:
            self.save_lanc(file)
        elif (
            suffixes[-3:] in (['.anc', '.vcf', '.gz'], ['.anc', '.vcf', '.zst'])
            or suffixes[-2:] in (['.anc', '.vcf'], ['.vcf', '.gz'], ['.vcf', '.zst'])
            or suffixes[-1] == '.vcf'
        ):
            raise ValueError(
                "FLARE output requires genotype data. Use "
                "`save_flare(file, snpobj=...)` or `save_flare(file, genotype_file=...)`."
            )
        elif suffixes[-1] == '.pkl':
            self.save_pickle(file)
        else:
            raise ValueError(
                f"Unsupported file extension: {suffixes[-1]}"
                "Supported extensions are: .msp, .msp.tsv, .lanc, .pkl. "
                "Use save_flare(...) for .anc.vcf/.anc.vcf.gz output."
            )

    def save_msp(self, file: Union[str, Path]) -> None:
        """
        Save the data stored in `self` to a `.msp` file.
        If the file already exists, it will be overwritten.

        Args:
            file (str or pathlib.Path): 
                Path to the file where the data will be saved. It should end with `.msp` or `.msp.tsv`. 
                If the provided path does not have one of these extensions, the `.msp` extension will be appended.
        """
        from snputils.ancestry.io.local.write import MSPWriter

        MSPWriter(self, file).write()

    def save_lanc(
        self,
        file: Union[str, Path],
        *,
        write_sidecars: bool = True,
        pvar_file: Optional[Union[str, Path]] = None,
        psam_file: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Save the data stored in `self` to an admix-kit `.lanc` file.

        By default this also writes matching `.pvar` and `.psam` sidecars so a
        subsequent `.lanc` read can reconstruct SNP coordinates and sample IDs.

        Note: ``ancestry_map`` is not part of the ``.lanc`` format and will not
        be preserved.
        """
        from snputils.ancestry.io.local.write import LANCWriter

        LANCWriter(
            self,
            file,
            write_sidecars=write_sidecars,
            pvar_file=pvar_file,
            psam_file=psam_file,
        ).write()

    def save_flare(
        self,
        file: Union[str, Path],
        *,
        snpobj: Optional['SNPObject'] = None,
        genotype_file: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Save the data stored in `self` to a FLARE-style `.anc.vcf` or `.anc.vcf.gz` file.

        FLARE output VCFs include phased input genotypes and variant metadata,
        so pass either ``snpobj`` or ``genotype_file``.
        """
        from snputils.ancestry.io.local.write import FLAREWriter

        FLAREWriter(self, file, snpobj=snpobj, genotype_file=genotype_file).write()

    def save_pickle(self, file: Union[str, Path]) -> None:
        """
        Save `self` in serialized form to a `.pkl` file.
        If the file already exists, it will be overwritten.

        Args:
            file (str or pathlib.Path): 
                Path to the file where the data will be saved. It should end with `.pkl`. 
                If the provided path does not have this extension, it will be appended.
        """
        import pickle
        with open(file, 'wb') as file:
            pickle.dump(self, file)
