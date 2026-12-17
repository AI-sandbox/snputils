import csv
import gzip
import warnings
from itertools import chain
from pathlib import Path
from typing import Optional, TextIO, Union

import pandas as pd

from .base import PhenotypeBaseReader
from snputils.phenotype.genobj import PhenotypeObject


_COMPRESSION_SUFFIXES = (".gz", ".zst")


def _open_text(file_path: Path) -> TextIO:
    suffix = file_path.suffix.lower()
    if suffix == ".gz":
        return gzip.open(file_path, "rt", encoding="utf-8-sig")
    if suffix == ".zst":
        import zstandard as zstd

        return zstd.open(file_path, "rt", encoding="utf-8-sig")
    return open(file_path, "rt", encoding="utf-8-sig")


def _format_suffix(file_path: Path) -> str:
    suffixes = [suffix.lower() for suffix in file_path.suffixes]
    if not suffixes:
        return ""
    if suffixes[-1] in _COMPRESSION_SUFFIXES and len(suffixes) >= 2:
        return suffixes[-2]
    return suffixes[-1]


def _space_fields(line: str):
    if '"' not in line:
        return line.split()
    return next(csv.reader([line.strip().replace("\t", " ")], delimiter=" ", skipinitialspace=True))


def _table_layout(path: Path, sep: Optional[str] = None):
    """Validate row widths and return the delimiter and optional IID header."""
    with _open_text(path) as handle:
        first = next((line for line in handle if line.strip()), None)
        if first is None:
            raise ValueError("Empty phenotype or covariate file.")
        if sep is None:
            sep = "\t" if "\t" in first.strip() else r"\s+"
        lines = chain([first], handle)
        if len(sep) == 1:
            rows = csv.reader(lines, delimiter=sep)
        else:
            rows = map(_space_fields, lines)
        fields = next(rows)
        iid_count = sum(field.lstrip("#").upper() == "IID" for field in fields)
        # Check before pandas disambiguates repeated names with numeric suffixes.
        if iid_count and (iid_count > 1 or len(set(fields)) != len(fields)):
            raise ValueError("Table header contains duplicate column names or IID columns.")
        for number, row in enumerate(rows, start=2):
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if len(row) != len(fields):
                hint = " Use NA for missing values in space-separated tables." if sep == r"\s+" else ""
                raise ValueError(
                    f"Inconsistent column count at row {number}: expected {len(fields)}, got {len(row)}.{hint}"
                )
        return sep, fields if iid_count else None


class PhenotypeReader(PhenotypeBaseReader):
    """
    Reader for phenotype files (any extension; common: .txt, .phe, .pheno),
    optionally compressed with gzip (``.gz``) or Zstandard (``.zst``).

    Expected format (headered, whitespace-delimited):
      - Must include `IID` (optionally preceded by `FID`)
      - Must include one or more phenotype columns after `IID`
      - If multiple phenotype columns are present, select one explicitly
      - For binary traits, -9 marks a missing phenotype. Automatic detection
        recognizes this code when the other values use a supported binary encoding.
        Explicit quantitative mode preserves numeric measurements of -9.
    """

    def __init__(self, file: Union[str, Path]) -> None:
        super().__init__(file)

    @property
    def file(self) -> Path:
        return Path(self._file)

    @staticmethod
    def _resolve_column(columns, normalized_columns, requested: str) -> Optional[str]:
        if requested in columns:
            return requested
        requested_norm = str(requested).lstrip("#").upper()
        matches = [col for col, norm in zip(columns, normalized_columns) if norm == requested_norm]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous phenotype column {requested!r}. Use an exact name from {matches}.")
        return matches[0] if matches else None

    def read(
        self,
        phenotype_col: Optional[str] = None,
        quantitative: Optional[bool] = None,
    ) -> PhenotypeObject:
        file_path = self.file
        if not file_path.exists():
            raise FileNotFoundError(f"Phenotype file not found: '{file_path}'")

        sep, header = _table_layout(file_path)
        columns = header if header is not None else ["FID", "IID", "PHENO"]
        normalized_columns = [col.lstrip("#").upper() for col in columns]
        iid_idx = normalized_columns.index("IID")
        iid_col = columns[iid_idx]
        phenotype_candidates = [
            col for col in columns[iid_idx + 1:] if col.lstrip("#").upper() != "FID"
        ]
        if not phenotype_candidates:
            raise ValueError("Phenotype file must include at least one phenotype column after IID.")

        if phenotype_col is not None:
            candidate_normalized = [col.lstrip("#").upper() for col in phenotype_candidates]
            resolved = self._resolve_column(
                phenotype_candidates,
                candidate_normalized,
                phenotype_col,
            )
            if resolved is None:
                raise ValueError(
                    f"Phenotype column '{phenotype_col}' not found in phenotype columns: "
                    f"{phenotype_candidates}"
                )
            target_col = resolved
        else:
            if len(phenotype_candidates) != 1:
                raise ValueError(
                    "Phenotype file contains multiple phenotype columns after IID. "
                    "Select one explicitly."
                )
            target_col = phenotype_candidates[0]

        if header is not None:
            with _open_text(file_path) as handle:
                phen_df = pd.read_csv(handle, sep=sep, usecols=[iid_col, target_col], dtype=str)
        else:
            warnings.warn(
                (
                    "Phenotype file has no header/IID column. Legacy 3-column parsing "
                    "(FID IID PHENO) is deprecated; please switch to a headered format."
                ),
                UserWarning,
                stacklevel=2,
            )
            with _open_text(file_path) as handle:
                legacy = pd.read_csv(handle, header=None, sep=sep, dtype=str)
            if legacy.shape[1] < 3:
                raise ValueError(
                    "Legacy phenotype parsing expects at least 3 columns: FID IID PHENO."
                )
            phen_df = legacy.iloc[:, :3].copy()
            phen_df.columns = ["FID", "IID", "PHENO"]

        if phen_df.empty:
            raise ValueError("Empty phenotype file.")

        iid_series = phen_df[iid_col].astype(str).str.strip()
        if phen_df[iid_col].isna().any() or iid_series.eq("").any():
            raise ValueError("Phenotype IID column contains empty values.")
        if iid_series.duplicated().any():
            raise ValueError("Phenotype IID values must be unique.")

        raw_series = phen_df[target_col]
        values = pd.to_numeric(raw_series, errors="coerce")
        token_missing = values.isna()
        if token_missing.any():
            missing_tokens = {"", ".", "NA", "NAN", "NONE", "NULL"}
            unresolved = raw_series.loc[token_missing].dropna().astype(str)
            invalid = unresolved[~unresolved.str.strip().str.upper().isin(missing_tokens)]
            if not invalid.empty:
                raise ValueError(
                    f"Phenotype column '{target_col}' contains non-numeric or missing values: "
                    f"{invalid.astype(str).head(5).tolist()}"
                )
            iid_series = iid_series[~token_missing]
            values = values[~token_missing]
        if values.empty:
            raise ValueError(f"Phenotype column '{target_col}' has no non-missing observations.")

        observed = values != -9
        if quantitative is False:
            if not observed.all():
                iid_series = iid_series[observed]
                values = values[observed]
                if values.empty:
                    raise ValueError(f"Phenotype column '{target_col}' has no non-missing observations.")
            levels = set(values.tolist())
            if 2 in levels and 0 in levels and levels <= {0, 1, 2}:
                keep = values != 0
                iid_series = iid_series[keep]
                values = values[keep]
                if values.empty:
                    raise ValueError(f"Phenotype column '{target_col}' has no non-missing observations.")
        elif quantitative is None and not observed.all():
            levels = set(values[observed].tolist())
            if levels <= {0, 1} or levels <= {1, 2}:
                iid_series = iid_series[observed]
                values = values[observed]
                if values.empty:
                    raise ValueError(f"Phenotype column '{target_col}' has no non-missing observations.")
                quantitative = False

        phenotype_name = str(target_col).lstrip("#")
        return PhenotypeObject(
            samples=iid_series.tolist(),
            values=values.to_numpy(),
            phenotype_name=phenotype_name,
            quantitative=quantitative,
        )


PhenotypeBaseReader.register(PhenotypeReader)
