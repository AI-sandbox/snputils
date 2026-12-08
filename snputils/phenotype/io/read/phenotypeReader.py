import gzip
import warnings
from pathlib import Path
from typing import Optional, TextIO, Union

import pandas as pd

from .base import PhenotypeBaseReader
from snputils.phenotype.genobj import PhenotypeObject


_COMPRESSION_SUFFIXES = (".gz", ".zst")


def _open_text(file_path: Path) -> TextIO:
    suffix = file_path.suffix.lower()
    if suffix == ".gz":
        return gzip.open(file_path, "rt", encoding="utf-8")
    if suffix == ".zst":
        import zstandard as zstd

        return zstd.open(file_path, "rt", encoding="utf-8")
    return open(file_path, "rt", encoding="utf-8")


def _format_suffix(file_path: Path) -> str:
    suffixes = [suffix.lower() for suffix in file_path.suffixes]
    if not suffixes:
        return ""
    if suffixes[-1] in _COMPRESSION_SUFFIXES and len(suffixes) >= 2:
        return suffixes[-2]
    return suffixes[-1]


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
    def _has_header_with_iid(file_path: Path) -> bool:
        with _open_text(file_path) as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                tokens = line.split()
                return any(token.lstrip("#").upper() == "IID" for token in tokens)
        raise ValueError("Empty phenotype file.")

    @staticmethod
    def _resolve_column(columns, normalized_columns, requested: str) -> Optional[str]:
        requested_norm = str(requested).lstrip("#").upper()
        for col, col_norm in zip(columns, normalized_columns):
            if str(col) == str(requested) or col_norm == requested_norm:
                return str(col)
        return None

    def read(
        self,
        phenotype_col: Optional[str] = None,
        quantitative: Optional[bool] = None,
    ) -> PhenotypeObject:
        file_path = self.file
        if not file_path.exists():
            raise FileNotFoundError(f"Phenotype file not found: '{file_path}'")

        has_iid_header = self._has_header_with_iid(file_path)
        if has_iid_header:
            with _open_text(file_path) as handle:
                phen_df = pd.read_csv(handle, sep=r"\s+", dtype=str)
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
                legacy = pd.read_csv(handle, header=None, sep=r"\s+", dtype=str)
            if legacy.shape[1] < 3:
                raise ValueError(
                    "Legacy phenotype parsing expects at least 3 columns: FID IID PHENO."
                )
            phen_df = legacy.iloc[:, :3].copy()
            phen_df.columns = ["FID", "IID", "PHENO"]

        if phen_df.empty:
            raise ValueError("Empty phenotype file.")

        columns = [str(col) for col in phen_df.columns]
        normalized_columns = [col.lstrip("#").upper() for col in columns]
        if "IID" not in normalized_columns:
            raise ValueError("Phenotype file must include an IID column in the header.")
        iid_idx = normalized_columns.index("IID")
        iid_col = columns[iid_idx]
        phenotype_candidates = [
            col
            for col, norm in zip(columns[iid_idx + 1 :], normalized_columns[iid_idx + 1 :])
            if norm != "FID"
        ]
        if not phenotype_candidates:
            raise ValueError(
                "Phenotype file must include at least one phenotype column after IID."
            )

        iid_series = phen_df[iid_col].astype(str).str.strip()
        if iid_series.eq("").any():
            raise ValueError("Phenotype IID column contains empty values.")
        if iid_series.duplicated().any():
            raise ValueError("Phenotype IID values must be unique.")

        if phenotype_col is not None:
            candidate_columns = [str(col) for col in phenotype_candidates]
            candidate_normalized = [col.lstrip("#").upper() for col in candidate_columns]
            resolved = self._resolve_column(
                candidate_columns,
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

        raw_series = phen_df[target_col]
        missing_tokens = {"", ".", "NA", "NAN", "NONE", "NULL"}
        token_missing = raw_series.isna() | raw_series.astype(str).str.strip().str.upper().isin(missing_tokens)
        values = pd.to_numeric(raw_series.where(~token_missing), errors="coerce")
        invalid_mask = values.isna() & ~token_missing
        if invalid_mask.any():
            bad_examples = raw_series.loc[invalid_mask].astype(str).head(5).tolist()
            raise ValueError(
                f"Phenotype column '{target_col}' contains non-numeric or missing values: "
                f"{bad_examples}"
            )
        if token_missing.any():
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
