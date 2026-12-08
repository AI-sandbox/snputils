import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Sequence, Union

from snputils.snp.genobj import SNPObject
from snputils.snp.io.write._genotype_encoding import plink_hardcalls
from snputils.snp.io.write._plink import coerce_sex_codes

log = logging.getLogger(__name__)

# PLINK 1 two-bit codes indexed by the unsigned byte of each int8 hard call.
_BED_INDEX = np.array([-9, 0, 1, 2], dtype=np.int8).view(np.uint8)
_BED_CODE = np.zeros(256, dtype=np.uint8)
_BED_CODE[_BED_INDEX] = [0b01, 0b11, 0b10, 0b00]
_BED_VALID = np.zeros(256, dtype=bool)
_BED_VALID[_BED_INDEX] = True
_BED_BLOCK_BYTES = 1 << 24


def _pack_bed_rows(hardcalls: np.ndarray, row_bytes: int) -> bytes:
    """Pack variant-major hard calls into SNP-major PLINK 1 bytes."""
    codes = np.zeros((hardcalls.shape[0], 4 * row_bytes), dtype=np.uint8)
    codes[:, :hardcalls.shape[1]] = _BED_CODE[hardcalls.view(np.uint8)]
    quads = codes.reshape(hardcalls.shape[0], row_bytes, 4)
    packed = (
        quads[..., 0]
        | (quads[..., 1] << np.uint8(2))
        | (quads[..., 2] << np.uint8(4))
        | (quads[..., 3] << np.uint8(6))
    )
    return packed.tobytes()


class BEDWriter:
    """Writes an object in bed/bim/fam formats in the specified output path.

    Args:
        snpobj: The SNPObject to be written.
        file: The output file path.

    """

    def __init__(self, snpobj: SNPObject, filename: str):
        self.__snpobj = snpobj.copy()
        path = Path(filename)
        if path.suffix in (".bed", ".bim", ".fam"):
            self.__filename = path.with_suffix(".bed")
        else:
            self.__filename = path.with_name(path.name + ".bed")

    def write(
            self,
            rename_missing_values: bool = True, 
            before: Union[int, float, str] = -1, 
            after: Union[int, float, str] = '.',
            sample_phenotype: Optional[Union[np.ndarray, Sequence[Union[str, int, float]], str, int, float]] = None,
        ):
        """
        Writes the SNPObject to bed/bim/fam formats.

        Args:
            rename_missing_values (bool, optional):
                If True, renames potential missing values in `snpobj.genotypes` before writing. 
                Defaults to True.
            before (int, float, or str, default=-1): 
                The current representation of missing values in `genotypes`. Common values might be -1, '.', or NaN.
                Default is -1.
            after (int, float, or str, default='.'): 
                The value that will replace `before`. Default is '.'.
            sample_phenotype (optional): PLINK phenotype value per sample, or a scalar used for all samples.
                Defaults to ``-9`` for all samples.
        """
        log.info(f"Writing .bed file: {self.__filename}")

        gt_arr = np.asarray(self.__snpobj.genotypes)
        hardcalls = plink_hardcalls(
            gt_arr,
            ploidy=self.__snpobj.calldata_ploidy,
            non_diploid=self.__snpobj._non_diploid_variant_mask(gt_arr.shape[0]),
            rename_missing_values=rename_missing_values,
            before=before,
            after=after,
        )
        hardcalls = np.ascontiguousarray(hardcalls, dtype=np.int8)
        variants, samples = hardcalls.shape
        row_bytes = (samples + 3) // 4
        rows_per_block = max(1, _BED_BLOCK_BYTES // max(1, 4 * row_bytes))
        for start in range(0, variants, rows_per_block):
            block = hardcalls[start:start + rows_per_block]
            valid = _BED_VALID[block.view(np.uint8)]
            if not np.all(valid):
                raise ValueError(f"Unexpected diploid dosage {int(block[~valid][0])}")

        with self.__filename.open("wb") as handle:
            handle.write(bytes([0x6C, 0x1B, 0x01]))
            for start in range(0, variants, rows_per_block):
                handle.write(_pack_bed_rows(hardcalls[start:start + rows_per_block], row_bytes))

        log.info(f"Finished writing .bed file: {self.__filename}")

        # Save .fam file
        fam_path = self.__filename.with_suffix(".fam")
        log.info(f"Writing .fam file: {fam_path}")

        # Fill .fam file
        fam_file = pd.DataFrame(columns=['fid', 'iid', 'father', 'mother', 'gender', 'trait'])
        fam_file['iid'] = self.__snpobj.samples
        fid = getattr(self.__snpobj, "sample_fid", None)
        if fid is None:
            fam_file['fid'] = self.__snpobj.samples
        else:
            fid_arr = np.asarray(fid)
            if fid_arr.shape[0] != len(self.__snpobj.samples):
                raise ValueError(
                    f"snpobj.sample_fid length ({fid_arr.shape[0]}) must match number of samples "
                    f"({len(self.__snpobj.samples)})."
                )
            fam_file['fid'] = fid_arr
        fam_file['father'] = 0
        fam_file['mother'] = 0
        sample_sex = getattr(self.__snpobj, "sample_sex", None)
        fam_file['gender'] = coerce_sex_codes(sample_sex, len(self.__snpobj.samples), missing_code="0")
        fam_file['trait'] = self._coerce_phenotypes(sample_phenotype, len(self.__snpobj.samples))

        # Save .fam file
        fam_file.to_csv(fam_path, sep='\t', index=False, header=False)
        log.info(f"Finished writing .fam file: {fam_path}")

        # Save .bim file
        bim_path = self.__filename.with_suffix(".bim")
        log.info(f"Writing .bim file: {bim_path}")

        # Fill .bim file
        bim_file = pd.DataFrame(columns=['chrom', 'snp', 'cm', 'pos', 'a0', 'a1'])
        bim_file['chrom'] = self.__snpobj.variants_chrom
        bim_file['snp'] = self.__snpobj.variants_id
        bim_file['cm'] = self._coerce_centimorgans(self.__snpobj.variants_cm, self.__snpobj.n_snps)
        bim_file['pos'] = self.__snpobj.variants_pos
        bim_file['a0'] = self.__snpobj.variants_alt
        bim_file['a1'] = self.__snpobj.variants_ref

        # Save .bim file
        bim_file.to_csv(bim_path, sep='\t', index=False, header=False)
        log.info(f"Finished writing .bim file: {bim_path}")

    @staticmethod
    def _coerce_centimorgans(
        variants_cm: Optional[Union[np.ndarray, Sequence[Union[str, int, float]]]],
        n_variants: int,
    ) -> np.ndarray:
        if variants_cm is None:
            return np.zeros(n_variants)
        cm = np.asarray(variants_cm)
        if cm.shape[0] != n_variants:
            raise ValueError(f"variants_cm length ({cm.shape[0]}) must match number of variants ({n_variants}).")
        return cm

    @staticmethod
    def _coerce_phenotypes(
        sample_phenotype: Optional[Union[np.ndarray, Sequence[Union[str, int, float]], str, int, float]],
        n_samples: int,
    ) -> np.ndarray:
        if sample_phenotype is None:
            return np.repeat("-9", n_samples)
        phenotype = np.asarray(sample_phenotype)
        if phenotype.ndim == 0:
            return np.repeat(str(phenotype.item()), n_samples)
        if phenotype.shape[0] != n_samples:
            raise ValueError(
                f"sample_phenotype length ({phenotype.shape[0]}) must match number of samples ({n_samples})."
            )
        return phenotype.astype(str)
