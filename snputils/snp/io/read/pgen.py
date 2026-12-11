import logging
import operator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterator, List, Optional
import os

import numpy as np
import polars as pl
import pgenlib as pg

from snputils._utils.genotypes import (
    ExplicitGenotypeMode,
    GenotypeMode,
    _MULTIALLELIC_DOSAGE_ERROR,
    _check_assume_biallelic,
    normalize_genotype_mode,
    sum_diploid_alleles,
)
from snputils.snp.genobj.snpobj import SNPObject
from snputils.snp.io.read._plink_samples import open_plink_text, read_sample_table, select_samples
from snputils.snp.io.read.base import SNPBaseReader
from snputils.snp.io.read._pgenlib import (
    UnphasedHeterozygoteError,
    estimate_phased_alleles_peak_bytes,
    read_phased_alleles,
    read_phased_alleles_into,
)

log = logging.getLogger(__name__)


def _normalized_non_diploid_chromosome(chrom: Any) -> Optional[str]:
    value = str(chrom).strip().lower()
    if value.startswith("chrom"):
        value = value[5:]
    elif value.startswith("chr"):
        value = value[3:]
    elif value.startswith("chm"):
        value = value[3:]
    if value in {"x", "y", "xy", "par1", "par2", "m", "mt", "mitochondria", "mitochondrial", "mitochondrion", "23", "24", "25", "26"}:
        return value
    return None


def _non_diploid_chromosome_mask_or_none(chromosomes: np.ndarray) -> Optional[np.ndarray]:
    mask = np.fromiter(
        (_normalized_non_diploid_chromosome(chrom) is not None for chrom in chromosomes),
        dtype=bool,
        count=len(chromosomes),
    )
    return mask if np.any(mask) else None


def _normalize_chromosome_ploidy(value: Optional[str]) -> str:
    if value is None:
        return "auto"

    value = str(value).strip().lower()
    if value not in {"auto", "autosomal", "mixed"}:
        raise ValueError(
            "chromosome_ploidy must be one of None, 'auto', 'autosomal', or 'mixed'."
        )
    return value


def _detect_pvar_separator(line: str) -> str:
    if "\t" in line:
        return "\t"
    return " "


def _find_pvar_path(filename_noext: str) -> Optional[str]:
    return next(
        (
            filename_noext + extension
            for extension in (".pvar", ".pvar.zst", ".pvar.gz")
            if os.path.exists(filename_noext + extension)
        ),
        None,
    )


def _open_pgen_reader(
    filename_noext: str,
    *,
    raw_sample_ct: Optional[int],
    variant_ct: Optional[int],
    sample_subset: Optional[np.ndarray],
    allele_idx_offsets: Optional[np.ndarray],
) -> pg.PgenReader:
    return pg.PgenReader(
        str.encode(filename_noext + ".pgen"),
        raw_sample_ct=raw_sample_ct,
        variant_ct=variant_ct,
        sample_subset=sample_subset,
        allele_idx_offsets=allele_idx_offsets,
    )


def _read_dosage_parallel(
    filename_noext: str,
    *,
    raw_sample_ct: Optional[int],
    variant_ct: Optional[int],
    sample_subset: Optional[np.ndarray],
    variant_idxs: np.ndarray,
    num_variants: int,
    num_samples: int,
    threads: int,
    allele_idx_offsets: Optional[np.ndarray],
) -> np.ndarray:
    """Decode ordered biallelic hardcalls with independent pgenlib readers."""
    genotypes = np.empty((num_variants, num_samples), dtype=np.int8)
    if num_variants == 0 or num_samples == 0:
        return genotypes

    worker_count = min(threads, num_variants)
    output_boundaries = np.linspace(
        0,
        num_variants,
        worker_count + 1,
        dtype=np.int64,
    )

    def read_partition(worker_idx: int) -> None:
        output_start = int(output_boundaries[worker_idx])
        output_stop = int(output_boundaries[worker_idx + 1])
        partition_variant_idxs = variant_idxs[output_start:output_stop]
        partition_output = genotypes[output_start:output_stop]
        reader = _open_pgen_reader(
            filename_noext,
            raw_sample_ct=raw_sample_ct,
            variant_ct=variant_ct,
            sample_subset=sample_subset,
            allele_idx_offsets=allele_idx_offsets,
        )
        try:
            if (
                int(partition_variant_idxs[-1])
                - int(partition_variant_idxs[0])
                + 1
                == partition_variant_idxs.size
                and np.all(np.diff(partition_variant_idxs) == 1)
            ):
                reader.read_range(
                    int(partition_variant_idxs[0]),
                    int(partition_variant_idxs[-1]) + 1,
                    partition_output,
                )
            else:
                reader.read_list(partition_variant_idxs, partition_output)
        finally:
            reader.close()

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        list(executor.map(read_partition, range(worker_count)))
    return genotypes


def _read_phased_parallel(
    filename_noext: str,
    *,
    raw_sample_ct: Optional[int],
    variant_ct: Optional[int],
    sample_subset: Optional[np.ndarray],
    variant_idxs: np.ndarray,
    num_variants: int,
    num_samples: int,
    threads: int,
    allele_idx_offsets: Optional[np.ndarray] = None,
    require_phase: bool = False,
) -> np.ndarray:
    """Decode ordered phased alleles with independent pgenlib readers."""
    out_dtype = np.int8
    if allele_idx_offsets is not None and num_variants > 0:
        max_allele_idx = int(np.max(allele_idx_offsets[variant_idxs + 1] - allele_idx_offsets[variant_idxs])) - 1
        if max_allele_idx > np.iinfo(np.int16).max:
            out_dtype = np.int32
        elif max_allele_idx > np.iinfo(np.int8).max:
            out_dtype = np.int16
    genotypes = np.empty((num_variants, num_samples, 2), dtype=out_dtype)
    if num_variants == 0 or num_samples == 0:
        return genotypes

    worker_count = min(threads, num_variants)
    output_boundaries = np.linspace(
        0,
        num_variants,
        worker_count + 1,
        dtype=np.int64,
    )

    def read_partition(worker_idx: int) -> None:
        output_start = int(output_boundaries[worker_idx])
        output_stop = int(output_boundaries[worker_idx + 1])
        partition_variant_idxs = variant_idxs[output_start:output_stop]
        partition_output = genotypes[output_start:output_stop]
        reader = _open_pgen_reader(
            filename_noext,
            raw_sample_ct=raw_sample_ct,
            variant_ct=variant_ct,
            sample_subset=sample_subset,
            allele_idx_offsets=allele_idx_offsets,
        )
        try:
            read_phased_alleles_into(
                reader,
                partition_variant_idxs,
                partition_output,
                require_phase=require_phase,
            )
        finally:
            reader.close()

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        list(executor.map(read_partition, range(worker_count)))
    return genotypes


@SNPBaseReader.register
class PGENReader(SNPBaseReader):
    def read(
        self,
        fields: Optional[List[str]] = None,
        exclude_fields: Optional[List[str]] = None,
        sample_ids: Optional[np.ndarray] = None,
        sample_idxs: Optional[np.ndarray] = None,
        variant_ids: Optional[np.ndarray] = None,
        variant_idxs: Optional[np.ndarray] = None,
        genotype_mode: GenotypeMode = "auto",
        chromosome_ploidy: Optional[str] = None,
        separator: str = None,
        threads: int = 1,
        *,
        assume_uniform_phase: bool = True,
        assume_biallelic: bool = False,
    ) -> SNPObject:
        """
        Read a pgen fileset (pgen, psam, pvar) into a SNPObject.

        Args:
            fields (str, None, or list of str, optional): Fields to extract data for that should be included in the returned SNPObject.
                Available fields are 'GT', 'IID', 'REF', 'ALT', '#CHROM', 'CM', 'ID', 'POS', 'FILTER', 'QUAL', 'INFO'.
                To extract all fields, set fields to None. Defaults to None.
            exclude_fields (str, None, or list of str, optional): Fields to exclude from the returned SNPObject.
                Available fields are 'GT', 'IID', 'REF', 'ALT', '#CHROM', 'CM', 'ID', 'POS', 'FILTER', 'QUAL', 'INFO'.
                To exclude no fields, set exclude_fields to None. Defaults to None.
            sample_ids: List of sample IDs to read. If None and sample_idxs is None, all samples are read.
            sample_idxs: Sample indices in the desired output order. Repeated indices repeat the sample.
            variant_ids: List of variant IDs to read. If None and variant_idxs is None, all variants are read.
            variant_idxs: List of variant indices to read. If None and variant_ids is None, all variants are read.
            genotype_mode: ``"dosage"`` returns one biallelic ALT-copy count per
                sample as an ``int8`` value in ``{0, 1, 2}``. All selected variants must be biallelic.
                ``"phased"`` returns allele pairs and requires the file to contain hardcall phase
                information. ``"auto"`` (default) returns allele pairs when the file contains
                phase information and biallelic dosages otherwise.
            chromosome_ploidy:
                Optional hint for chromosome-specific dosage conversion. Use "autosomal" when
                all selected variants should be treated as ordinary diploid/autosomal; this
                skips non-diploid chromosome checks and can be faster. The default None/"auto"
                preserves existing behavior.
            separator: Separator used in the pvar file. If None, the separator is automatically detected.
                If the automatic detection fails, please specify the separator manually.
            threads: Number of independent native pgenlib decoder threads. Values
                above one are supported for explicit ``genotype_mode="dosage"``
                and ``genotype_mode="phased"`` reads.
            assume_biallelic: Set to True when every variant in the fileset has at most
                one ALT allele. This skips the PVAR allele-count checks. Unfiltered
                genotype-only reads then need only the PGEN file. Defaults to False.
            assume_uniform_phase: By default, use the file-level phase flag and skip per-call
                validation. In a partially phased file, allele order is arbitrary for unphased
                heterozygotes. Set to False to validate the selected calls. If any selected
                heterozygote is unphased, ``"phased"`` raises a ValueError and ``"auto"``
                falls back to dosage when all selected variants are biallelic.

        Returns:
            **SNPObject**: 
                A SNPObject instance.
        """
        assert (
            sample_idxs is None or sample_ids is None
        ), "Only one of sample_idxs and sample_ids can be specified"
        assert (
            variant_idxs is None or variant_ids is None
        ), "Only one of variant_idxs and variant_ids can be specified"
        _check_assume_biallelic(assume_biallelic)
        genotype_mode = normalize_genotype_mode(genotype_mode)
        chromosome_ploidy_mode = _normalize_chromosome_ploidy(chromosome_ploidy)
        try:
            threads = operator.index(threads)
        except TypeError as exc:
            raise TypeError("PGENReader threads must be an integer.") from exc
        if threads < 1:
            raise ValueError("PGENReader threads must be at least 1.")
        if threads != 1 and genotype_mode == "auto":
            raise ValueError(
                "PGENReader threads require an explicit genotype_mode of "
                "'dosage' or 'phased'."
            )

        if isinstance(fields, str):
            fields = [fields]
        if isinstance(exclude_fields, str):
            exclude_fields = [exclude_fields]

        fields = fields or ["GT", "IID", "REF", "ALT", "#CHROM", "CM", "ID", "POS", "FILTER", "QUAL", "INFO"]
        exclude_fields = exclude_fields or []
        fields = [field for field in fields if field not in exclude_fields]
        only_read_pgen = fields == ["GT"] and all(
            selector is None for selector in (variant_idxs, sample_idxs, variant_ids, sample_ids)
        )

        filename_noext = str(self.filename)
        for ext in [".pgen", ".pvar", ".pvar.zst", ".pvar.gz", ".psam", ".psam.zst", ".psam.gz"]:
            if filename_noext.endswith(ext):
                filename_noext = filename_noext[:-len(ext)]
                break

        pvar_filename = None if only_read_pgen and assume_biallelic else _find_pvar_path(filename_noext)
        allele_idx_offsets = None
        sample_order = None
        if only_read_pgen:
            file_num_samples = None
            file_num_variants = None
            if pvar_filename is not None:
                with pg.PvarReader(os.fsencode(pvar_filename), omit_chrom=True, omit_pos=True) as pvar_reader:
                    file_num_variants = pvar_reader.get_variant_ct()
                    if pvar_reader.get_max_allele_ct() > 2:
                        allele_idx_offsets = pvar_reader.get_allele_idx_offsets()
        else:
            if pvar_filename is None:
                raise FileNotFoundError(f"No .pvar, .pvar.zst, or .pvar.gz file found for {filename_noext}")

            log.info(f"Reading {pvar_filename}")

            pvar_has_header = True
            pvar_header_line_num = 0
            with open_plink_text(pvar_filename) as file:
                for line_num, line in enumerate(file):
                    if line.startswith("##"):  # Metadata
                        continue
                    else:
                        if separator is None:
                            separator = _detect_pvar_separator(line)
                        if line.startswith("#CHROM"):  # Header
                            pvar_header_line_num = line_num
                            header = line.strip().split()
                            break
                        elif not line.startswith("#"):  # If no header, look at line 1
                            pvar_has_header = False
                            cols_in_pvar = len(line.strip().split(separator))
                            if cols_in_pvar == 5:
                                header = ["#CHROM", "ID", "POS", "ALT", "REF"]
                            elif cols_in_pvar == 6:
                                header = ["#CHROM", "ID", "CM", "POS", "ALT", "REF"]
                            else:
                                raise ValueError(
                                    f"{pvar_filename} is not a valid pvar file."
                                )
                            break

            pvar_reading_args = {
                'separator': separator,
                'skip_rows': pvar_header_line_num,
                'has_header': pvar_has_header,
                'new_columns': None if pvar_has_header else header,
                'schema_overrides': {
                    "#CHROM": pl.String,
                    "CM": pl.Float64,
                    "POS": pl.UInt32,
                    "ID": pl.String,
                    "REF": pl.String,
                    "ALT": pl.String,
                    "QUAL": pl.String,
                    "FILTER": pl.String,
                    "INFO": pl.String,
                },
                'null_values': ["NA"],
            }
            if pvar_filename.endswith(('.zst', '.gz')):
                pvar = pl.read_csv(pvar_filename, **pvar_reading_args).lazy()
            else:
                pvar = pl.scan_csv(pvar_filename, **pvar_reading_args)

            # We need to map requested IDs to row positions before reading genotypes.
            variant_columns = [pl.col("ID"), pl.col("#CHROM"), pl.col("POS")]
            check_allele_counts = "GT" in fields and not assume_biallelic
            if check_allele_counts:
                variant_columns.append(pl.col("ALT").str.count_matches(",").fill_null(0).alias("extra_alts"))
            variant_meta = pvar.select(variant_columns).with_row_index().collect()
            file_num_variants = variant_meta.height
            if check_allele_counts and variant_meta["extra_alts"].max():
                # pgenlib needs offsets for the whole file, including unselected variants.
                allele_counts = 2 + variant_meta["extra_alts"].to_numpy()
                allele_idx_offsets = np.empty(file_num_variants + 1, dtype=np.uintp)
                allele_idx_offsets[0] = 0
                np.cumsum(allele_counts, dtype=np.uintp, out=allele_idx_offsets[1:])

            if variant_ids is not None:
                variant_id_values = [str(v) for v in np.atleast_1d(variant_ids)]
                variant_id_or_pos = (
                    pl.col("ID").is_in(variant_id_values)
                    | pl.concat_str(
                        [pl.col("#CHROM"), pl.lit(":"), pl.col("POS").cast(pl.String)]
                    ).is_in(variant_id_values)
                )
                variant_idxs = (
                    variant_meta.filter(variant_id_or_pos)
                    .select("index")
                    .to_series()
                    .to_numpy()
                )

            if variant_idxs is None:
                num_variants = file_num_variants
                variant_idxs = np.arange(num_variants, dtype=np.uint32)
                pvar = pvar.collect()
            else:
                requested_variant_idxs = np.asarray(variant_idxs, dtype=np.uint32).ravel()
                if np.any(requested_variant_idxs >= file_num_variants):
                    raise ValueError("One or more variant indexes are out of bounds.")
                selector = pl.DataFrame({"index": requested_variant_idxs}).with_row_index("_selector_order")
                pvar = (
                    selector.lazy()
                    .join(pvar.with_row_index(), on="index", how="left")
                    .sort("_selector_order")
                    .collect()
                )
                variant_idxs = requested_variant_idxs
                num_variants = np.size(variant_idxs)
                pvar = pvar.drop(["_selector_order", "index"])

            psam_extensions = [".psam", ".psam.zst", ".psam.gz"]
            psam_filename = None
            for ext in psam_extensions:
                possible_psam = filename_noext + ext
                if os.path.exists(possible_psam):
                    psam_filename = possible_psam
                    break
            if psam_filename is None:
                raise FileNotFoundError(f"No .psam, .psam.zst, or .psam.gz file found for {filename_noext}")

            log.info(f"Reading {psam_filename}")

            psam = read_sample_table(
                psam_filename, separator, psam=True,
                headerless_columns=["FID", "IID", "PAT", "MAT", "SEX", "PHENO1"],
                schema={field: pl.String for field in ("#FID", "FID", "#IID", "IID", "PAT", "MAT", "SEX", "PHENO1")},
            )
            if "#IID" in psam.columns:
                psam = psam.rename({"#IID": "IID"})
            if "#FID" in psam.columns:
                psam = psam.rename({"#FID": "FID"})

            file_num_samples = psam.height

            psam, sample_idxs, sample_order = select_samples(psam, sample_ids, sample_idxs)
            num_samples = file_num_samples if sample_idxs is None else sample_idxs.size

        ploidy = None
        if "GT" in fields:
            log.info(f"Reading {filename_noext}.pgen")
            try:
                pgen_reader = _open_pgen_reader(
                    filename_noext,
                    raw_sample_ct=file_num_samples,
                    variant_ct=file_num_variants,
                    sample_subset=sample_idxs,
                    allele_idx_offsets=allele_idx_offsets,
                )
            except RuntimeError as exc:
                if "multiallelic variants present" not in str(exc):
                    raise
                if assume_biallelic:
                    raise ValueError("Multiallelic PGEN data detected. Read with assume_biallelic=False.") from exc
                if pvar_filename is not None:
                    raise
                if genotype_mode == "dosage":
                    raise ValueError(_MULTIALLELIC_DOSAGE_ERROR) from exc
                raise FileNotFoundError(f"Multiallelic PGEN reads require a PVAR file for {filename_noext}") from exc

            try:
                if only_read_pgen:
                    num_samples = pgen_reader.get_raw_sample_ct()
                    num_variants = pgen_reader.get_variant_ct()
                    variant_idxs = np.arange(num_variants, dtype=np.uint32)

                hardcall_phase_present = pgen_reader.hardcall_phase_present()
                auto_mode = genotype_mode == "auto"
                effective_return_dosage = genotype_mode == "dosage"
                if auto_mode:
                    effective_return_dosage = not hardcall_phase_present
                elif not effective_return_dosage and not hardcall_phase_present:
                    raise ValueError(
                        "This PGEN file does not contain hardcall phase information, so "
                        "genotype_mode='phased' is not supported. Use genotype_mode='dosage' "
                        "to load 0/1/2 genotype dosages."
                    )
                if not effective_return_dosage:
                    require_phase = not assume_uniform_phase
                    required_ram = (
                        (num_samples + num_variants) * 4
                        + estimate_phased_alleles_peak_bytes(
                            num_variants,
                            num_samples,
                            threads=threads,
                            require_phase=require_phase,
                        )
                    )
                    log.info(f">{required_ram / 1024**3:.2f} GiB of RAM are required to process {num_samples} samples with {num_variants} variants each")
                    try:
                        if threads == 1:
                            genotypes = read_phased_alleles(
                                pgen_reader,
                                variant_idxs,
                                num_variants,
                                num_samples,
                                require_phase=require_phase,
                            )
                        else:
                            genotypes = _read_phased_parallel(
                                filename_noext,
                                raw_sample_ct=file_num_samples,
                                variant_ct=file_num_variants,
                                sample_subset=sample_idxs,
                                variant_idxs=variant_idxs,
                                num_variants=num_variants,
                                num_samples=num_samples,
                                threads=threads,
                                allele_idx_offsets=allele_idx_offsets,
                                require_phase=require_phase,
                            )
                    except UnphasedHeterozygoteError:
                        if not auto_mode:
                            raise
                        effective_return_dosage = True

                if effective_return_dosage:
                    if allele_idx_offsets is not None and (
                        only_read_pgen or np.any(allele_idx_offsets[variant_idxs + 1] - allele_idx_offsets[variant_idxs] > 2)
                    ):
                        if auto_mode:
                            raise ValueError(
                                "Selected PGEN genotypes lack complete phase information and include "
                                "multiallelic variants. Select biallelic variants for dosage output."
                            )
                        raise ValueError(_MULTIALLELIC_DOSAGE_ERROR)
                    detect_non_diploid = chromosome_ploidy_mode != "autosomal"

                    non_diploid_mask = None
                    if detect_non_diploid:
                        if only_read_pgen:
                            log.debug(
                                "Skipping chromosome-specific non-diploid correction because "
                                ".pvar metadata is unavailable in GT-only fast path."
                            )
                        elif "#CHROM" in pvar.columns:
                            non_diploid_mask = _non_diploid_chromosome_mask_or_none(
                                pvar.get_column("#CHROM").to_numpy()
                            )

                    required_ram = (num_samples + num_variants) * 4 + num_variants * num_samples
                    if non_diploid_mask is not None and hardcall_phase_present:
                        num_non_diploid = int(np.sum(non_diploid_mask))
                        required_ram += estimate_phased_alleles_peak_bytes(
                            num_non_diploid,
                            num_samples,
                            threads=threads,
                        )
                    log.info(f">{required_ram / 1024**3:.2f} GiB of RAM are required to process {num_samples} samples with {num_variants} variants each")
                    if threads == 1:
                        genotypes = np.empty((num_variants, num_samples), dtype=np.int8)
                        pgen_reader.read_list(variant_idxs, genotypes)
                    else:
                        genotypes = _read_dosage_parallel(
                            filename_noext,
                            raw_sample_ct=file_num_samples,
                            variant_ct=file_num_variants,
                            sample_subset=sample_idxs,
                            variant_idxs=variant_idxs,
                            num_variants=num_variants,
                            num_samples=num_samples,
                            threads=threads,
                            allele_idx_offsets=allele_idx_offsets,
                        )
                    if detect_non_diploid and non_diploid_mask is not None:
                        if hardcall_phase_present:
                            non_diploid_output_rows = np.flatnonzero(non_diploid_mask)
                            non_diploid_variant_idxs = np.asarray(
                                variant_idxs[non_diploid_output_rows],
                                dtype=np.uint32,
                            )
                            if threads == 1:
                                separate = read_phased_alleles(
                                    pgen_reader,
                                    non_diploid_variant_idxs,
                                    non_diploid_variant_idxs.size,
                                    num_samples,
                                )
                            else:
                                separate = _read_phased_parallel(
                                    filename_noext,
                                    raw_sample_ct=file_num_samples,
                                    variant_ct=file_num_variants,
                                    sample_subset=sample_idxs,
                                    variant_idxs=non_diploid_variant_idxs,
                                    num_variants=non_diploid_variant_idxs.size,
                                    num_samples=num_samples,
                                    threads=threads,
                                    allele_idx_offsets=allele_idx_offsets,
                                )
                            non_diploid_dosages = sum_diploid_alleles(
                                separate[:, :, 0],
                                separate[:, :, 1],
                                missing_as_haploid=True,
                            )
                            haploid_calls = (separate[:, :, 0] >= 0) ^ (separate[:, :, 1] >= 0)
                            if np.any(haploid_calls):
                                present = np.where(
                                    separate[:, :, 0] >= 0,
                                    separate[:, :, 0],
                                    separate[:, :, 1],
                                )
                                non_diploid_dosages = non_diploid_dosages.copy()
                                non_diploid_dosages[haploid_calls] = present[haploid_calls].astype(
                                    non_diploid_dosages.dtype,
                                    copy=False,
                                )
                                ploidy = np.full(genotypes.shape, 2, dtype=np.uint8)
                                ploidy[non_diploid_output_rows] = np.where(
                                    haploid_calls, np.uint8(1), np.uint8(2)
                                )
                            genotypes[non_diploid_output_rows] = non_diploid_dosages
                        else:
                            log.debug(
                                "Skipping non-diploid haploid-missing correction because "
                                "separate allele calls are unavailable."
                            )
            finally:
                pgen_reader.close()
        else:
            genotypes = None

        if genotypes is not None and sample_order is not None:
            genotypes = np.take(genotypes, sample_order, axis=1)
        if ploidy is not None and sample_order is not None:
            ploidy = np.take(ploidy, sample_order, axis=1)

        log.info("Constructing SNPObject")

        fid_col = None
        if "IID" in fields and "FID" in psam.columns:
            fid_col = psam.get_column("FID").fill_null("NA").cast(pl.String).to_numpy()
        sex_col = None
        if "IID" in fields and "SEX" in psam.columns:
            sex_col = psam.get_column("SEX").fill_null("NA").cast(pl.String).to_numpy()

        snpobj = SNPObject(
            genotypes=genotypes if "GT" in fields else None,
            calldata_ploidy=ploidy if "GT" in fields else None,
            samples=psam.get_column("IID").to_numpy() if "IID" in fields and "IID" in psam.columns else None,
            sample_fid=fid_col,
            sample_sex=sex_col,
            **{f'variants_{k.lower()}': pvar.get_column(v).to_numpy() if v in fields and v in pvar.columns else None
               for k, v in {'ref': 'REF', 'alt': 'ALT', 'chrom': '#CHROM', 'cm': 'CM', 'id': 'ID', 'pos': 'POS', 'filter_pass': 'FILTER', 'qual': 'QUAL', 'info': 'INFO'}.items()}
        )

        log.info("Finished constructing SNPObject")
        return snpobj

    def _resolve_variant_idxs_for_iter(
        self,
        *,
        variant_ids: Optional[np.ndarray],
        variant_idxs: Optional[np.ndarray],
        separator: str = None,
    ) -> np.ndarray:
        """
        Resolve variant selectors to canonical file-order row indices.
        """
        filename_noext = str(self.filename)
        for ext in [".pgen", ".pvar", ".pvar.zst", ".pvar.gz", ".psam", ".psam.zst", ".psam.gz"]:
            if filename_noext.endswith(ext):
                filename_noext = filename_noext[:-len(ext)]
                break

        pvar_filename = None
        for ext in [".pvar", ".pvar.zst", ".pvar.gz"]:
            candidate = filename_noext + ext
            if os.path.exists(candidate):
                pvar_filename = candidate
                break
        if pvar_filename is None:
            raise FileNotFoundError(f"No .pvar, .pvar.zst, or .pvar.gz file found for {filename_noext}")

        local_separator = separator

        pvar_has_header = True
        pvar_header_line_num = 0
        with open_plink_text(pvar_filename) as file:
            for line_num, line in enumerate(file):
                if line.startswith("##"):
                    continue
                if local_separator is None:
                    local_separator = _detect_pvar_separator(line)
                if line.startswith("#CHROM"):
                    pvar_header_line_num = line_num
                    header = line.strip().split()
                    break
                if not line.startswith("#"):
                    pvar_has_header = False
                    cols_in_pvar = len(line.strip().split(local_separator))
                    if cols_in_pvar == 5:
                        header = ["#CHROM", "ID", "POS", "ALT", "REF"]
                    elif cols_in_pvar == 6:
                        header = ["#CHROM", "ID", "CM", "POS", "ALT", "REF"]
                    else:
                        raise ValueError(f"{pvar_filename} is not a valid pvar file.")
                    break

        pvar_reading_args = {
            "separator": local_separator,
            "skip_rows": pvar_header_line_num,
            "has_header": pvar_has_header,
            "new_columns": None if pvar_has_header else header,
            "schema_overrides": {
                "#CHROM": pl.String,
                "CM": pl.Float64,
                "POS": pl.UInt32,
                "ID": pl.String,
                "REF": pl.String,
                "ALT": pl.String,
                "QUAL": pl.String,
                "FILTER": pl.String,
                "INFO": pl.String,
            },
            "null_values": ["NA"],
        }
        if pvar_filename.endswith(((".zst", ".gz"))):
            pvar = pl.read_csv(pvar_filename, **pvar_reading_args)
        else:
            pvar = pl.scan_csv(pvar_filename, **pvar_reading_args).collect()

        variant_meta = pvar.select(["ID", "#CHROM", "POS"]).with_row_index()

        if variant_ids is not None:
            variant_id_values = [str(v) for v in np.atleast_1d(variant_ids)]
            variant_id_or_pos = (
                pl.col("ID").is_in(variant_id_values)
                | pl.concat_str([pl.col("#CHROM"), pl.lit(":"), pl.col("POS").cast(pl.String)]).is_in(
                    variant_id_values
                )
            )
            resolved = (
                variant_meta.filter(variant_id_or_pos)
                .select("index")
                .to_series()
                .to_numpy()
            )
            return np.asarray(resolved, dtype=np.uint32)

        if variant_idxs is not None:
            requested = np.asarray(variant_idxs, dtype=np.uint32).ravel()
            if np.any(requested >= variant_meta.height):
                raise ValueError("One or more variant indexes are out of bounds.")
            return requested

        return np.arange(variant_meta.height, dtype=np.uint32)

    def iter_read(
        self,
        fields: Optional[List[str]] = None,
        exclude_fields: Optional[List[str]] = None,
        sample_ids: Optional[np.ndarray] = None,
        sample_idxs: Optional[np.ndarray] = None,
        variant_ids: Optional[np.ndarray] = None,
        variant_idxs: Optional[np.ndarray] = None,
        genotype_mode: ExplicitGenotypeMode = "phased",
        chromosome_ploidy: Optional[str] = None,
        separator: str = None,
        chunk_size: int = 10_000,
        threads: int = 1,
        *,
        assume_uniform_phase: bool = True,
        assume_biallelic: bool = False,
    ) -> Iterator[SNPObject]:
        """
        Stream the PGEN fileset in variant chunks.

        This yields a sequence of SNPObject chunks along the SNP axis.

        chromosome_ploidy:
            Optional hint for chromosome-specific dosage conversion. Use "autosomal" when
            all selected variants should be treated as ordinary diploid/autosomal; this
            skips non-diploid chromosome checks and can be faster. The default None/"auto"
            preserves existing behavior.

        threads: Number of pgenlib decoder threads used for each chunk.

        assume_biallelic: Skip PVAR allele-count checks for a known-biallelic fileset.
            Defaults to False.

        assume_uniform_phase: Use the file-level phase flag by default. Set to False
            to reject unphased heterozygotes in a phased chunk.
        """
        _check_assume_biallelic(assume_biallelic)
        genotype_mode = normalize_genotype_mode(genotype_mode, allow_auto=False)
        _normalize_chromosome_ploidy(chromosome_ploidy)
        try:
            threads = operator.index(threads)
        except TypeError as exc:
            raise TypeError("PGENReader threads must be an integer.") from exc
        if threads < 1:
            raise ValueError("PGENReader threads must be at least 1.")
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1.")
        if sample_idxs is not None and sample_ids is not None:
            raise ValueError("Only one of sample_idxs and sample_ids can be specified.")
        if variant_idxs is not None and variant_ids is not None:
            raise ValueError("Only one of variant_idxs and variant_ids can be specified.")

        selectors = self._resolve_variant_idxs_for_iter(
            variant_ids=variant_ids,
            variant_idxs=variant_idxs,
            separator=separator,
        )

        n_selectors = int(selectors.size)
        for start in range(0, n_selectors, int(chunk_size)):
            stop = min(start + int(chunk_size), n_selectors)
            selector_chunk = np.asarray(selectors[start:stop], dtype=np.uint32)
            yield self.read(
                fields=fields,
                exclude_fields=exclude_fields,
                sample_ids=sample_ids,
                sample_idxs=sample_idxs,
                variant_idxs=selector_chunk,
                genotype_mode=genotype_mode,
                chromosome_ploidy=chromosome_ploidy,
                separator=separator,
                threads=threads,
                assume_uniform_phase=assume_uniform_phase,
                assume_biallelic=assume_biallelic,
            )
