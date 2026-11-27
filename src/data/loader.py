from pathlib import Path
from typing import IO

import pandas as pd

from src.utils.config import SAMPLE_DATA_DIR


MAX_UPLOAD_BYTES = 20 * 1024 * 1024
SUPPORTED_SUFFIXES = (".csv", ".xlsx")


def available_sample_files() -> list[Path]:
    if not SAMPLE_DATA_DIR.is_dir():
        return []
    return sorted(
        (
            path
            for path in SAMPLE_DATA_DIR.iterdir()
            if path.is_file() and path.suffix.lower() == ".csv"
        ),
        key=lambda path: path.name.casefold(),
    )


def load_sample_csv(filename: str) -> pd.DataFrame:
    if (
        not isinstance(filename, str)
        or "/" in filename
        or "\\" in filename
        or Path(filename).name != filename
        or Path(filename).suffix.lower() != ".csv"
    ):
        raise ValueError("Select a CSV filename located directly in data/sample/.")
    return load_table(SAMPLE_DATA_DIR / filename)


def validate_source(source: str | Path | IO[bytes]) -> str | Path | IO[bytes]:
    if not isinstance(source, (str, Path)):
        name = getattr(source, "name", "upload.csv")
        if Path(str(name)).suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError("Only CSV and XLSX files are supported.")
        source.seek(0, 2)
        size = source.tell()
        source.seek(0)
        if size > MAX_UPLOAD_BYTES:
            raise ValueError("File exceeds the 20 MB upload limit.")
        return source

    path = Path(source)
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError("Only CSV and XLSX files are supported.")
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError("File exceeds the 20 MB upload limit.")
    return path


def _suffix(source: str | Path | IO[bytes]) -> str:
    name = source if isinstance(source, (str, Path)) else getattr(source, "name", "")
    return Path(str(name)).suffix.lower()


def _read(source: str | Path | IO[bytes]) -> pd.DataFrame:
    if _suffix(source) == ".xlsx":
        return pd.read_excel(source, engine="openpyxl")
    try:
        return pd.read_csv(source)
    except UnicodeDecodeError:
        # Excel-exported CSVs are often Windows-1252 rather than UTF-8.
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source, encoding="latin-1")


def _has_duplicate_headers(source: str | Path | IO[bytes]) -> bool:
    """pandas silently renames duplicate headers (a, a.1), so check the raw row."""
    if hasattr(source, "seek"):
        source.seek(0)
    try:
        if _suffix(source) == ".xlsx":
            header = pd.read_excel(source, engine="openpyxl", header=None, nrows=1)
        else:
            try:
                header = pd.read_csv(source, header=None, nrows=1)
            except UnicodeDecodeError:
                if hasattr(source, "seek"):
                    source.seek(0)
                header = pd.read_csv(source, header=None, nrows=1, encoding="latin-1")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError):
        return False
    finally:
        if hasattr(source, "seek"):
            source.seek(0)
    names = [str(value).strip() for value in header.iloc[0].tolist()] if len(header) else []
    return len(names) != len(set(names))


def load_table(source: str | Path | IO[bytes]) -> pd.DataFrame:
    """Load a CSV or XLSX file and apply basic structural checks."""
    validated = validate_source(source)
    if _has_duplicate_headers(validated):
        raise ValueError("The file contains duplicate column names.")
    try:
        data = _read(validated)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The file is empty.") from exc
    except (pd.errors.ParserError, ValueError) as exc:
        raise ValueError(f"The file could not be parsed: {exc}") from exc

    if data.empty:
        raise ValueError("The file contains no data rows.")
    if len(data.columns) == 0:
        raise ValueError("The file contains no columns.")
    data.columns = [str(column).strip() for column in data.columns]
    if data.columns.duplicated().any():
        raise ValueError("The file contains duplicate column names.")
    return data


# Backwards-compatible name used by existing tests and callers.
load_csv = load_table
