"""File-backed and command-line integration for Zigo-based sex checking."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from snputils.snp import sex_check
from snputils.snp._sex_check import _zigo_variant_mask
from snputils.snp.genobj import SNPObject
from snputils.snp.io.read import (
    BCFReader,
    BEDReader,
    BGENReader,
    PGENReader,
    SNPReader,
    VCFReader,
)


log = logging.getLogger(__name__)


def _read_zigo_snps(path: Union[str, Path], *, assume_x: bool, pass_only: bool) -> SNPObject:
    reader = SNPReader(Path(path))
    if isinstance(reader, BGENReader):
        raise ValueError(
            "BGEN input stores genotype probabilities rather than the hard calls required "
            "for sex checking. Convert or hard-call the data before running this command."
        )

    fields = ["#CHROM", "POS", "REF", "ALT"]
    if isinstance(reader, VCFReader):
        metadata = reader.read(fields=fields, samples=[], genotype_mode="phased")
    elif isinstance(reader, (BEDReader, PGENReader, BCFReader)):
        if pass_only and isinstance(reader, BCFReader):
            fields.append("FILTER")
        metadata = reader.read(fields=fields, genotype_mode="phased")
    else:
        raise ValueError(f"Sex checking does not support {type(reader).__name__} file input.")

    keep = _zigo_variant_mask(
        metadata, len(metadata.variants_chrom), assume_x=assume_x,
        pass_only=pass_only and isinstance(reader, BCFReader),
    )
    if isinstance(reader, VCFReader):
        return reader._read_genotype_pairs(keep, pass_only=pass_only)
    indexes = np.flatnonzero(keep)
    if isinstance(reader, BCFReader):
        return reader._read_genotype_pairs(indexes)
    return reader.read(fields=["GT", "IID"], variant_idxs=indexes, genotype_mode="dosage")


def _canonical_column_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower().lstrip("#"))


def read_reported_sex(path: Union[str, Path]) -> dict[str, Any]:
    """Read a headered sample-sex table into a mapping keyed by sample ID."""
    table = pd.read_csv(path, sep=None, engine="python", dtype=str)
    if table.empty:
        raise ValueError("Reported-sex table is empty.")

    canonical = {_canonical_column_name(column): column for column in table.columns}
    id_column = next(
        (
            canonical[name]
            for name in ("iid", "individualid", "indid", "sample", "sampleid")
            if name in canonical
        ),
        None,
    )
    sex_column = next(
        (
            canonical[name]
            for name in ("sex", "gender", "reportedsex", "pedsex")
            if name in canonical
        ),
        None,
    )
    if id_column is None or sex_column is None:
        raise ValueError(
            "Reported-sex table must contain a sample column (IID, Individual ID, or sample) "
            "and a sex column (SEX or Gender)."
        )

    raw_sample_ids = table[id_column]
    sample_ids = raw_sample_ids.astype(str).str.strip()
    if raw_sample_ids.isna().any() or sample_ids.eq("").any() or sample_ids.duplicated().any():
        raise ValueError("Reported-sex sample IDs must be non-empty and unique.")
    return dict(zip(sample_ids, table[sex_column]))


def _write_results(results: pd.DataFrame, results_path: Union[str, Path]) -> Path:
    output = Path(results_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, sep="\t", index=False, na_rep="NA", compression="infer")
    return output


def run_sex_check(
    snp_source: Union[str, Path, SNPObject],
    reported_sex: Optional[Union[Mapping[str, Any], Sequence[Any], np.ndarray]] = None,
    *,
    results_path: Optional[Union[str, Path]] = None,
    assume_x: bool = False,
    low_information_threshold: int = 500,
    pass_only: bool = False,
) -> pd.DataFrame:
    """Run sex checking from a genotype path or an in-memory SNPObject.

    File-backed input uses snputils readers and loads chromosome-X genotypes only
    at eligible non-PAR SNPs. For VCF and BCF, ``pass_only=True`` keeps records
    with FILTER equal to PASS or ".". PLINK files are selected by site only.
    """
    if isinstance(snp_source, SNPObject):
        snpobj = snp_source
    else:
        snpobj = _read_zigo_snps(snp_source, assume_x=assume_x, pass_only=pass_only)
        # The file reader has already selected sites using the source metadata.
        assume_x = True
        pass_only = False

    results = sex_check(
        snpobj,
        reported_sex=reported_sex,
        assume_x=assume_x,
        pass_only=pass_only,
        low_information_threshold=low_information_threshold,
    )
    if results_path is not None:
        output = _write_results(results, results_path)
        log.info("Sex-check results written to %s", output)
    return results


def run_sex_check_command(args) -> int:
    reported = read_reported_sex(args.sex_path) if args.sex_path is not None else None
    run_sex_check(
        args.snp_path,
        reported_sex=reported,
        results_path=args.results_path,
        assume_x=args.assume_x,
        pass_only=args.pass_only,
        low_information_threshold=args.low_information_threshold,
    )
    return 0


__all__ = ["read_reported_sex", "run_sex_check"]
