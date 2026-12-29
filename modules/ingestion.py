"""Safe dataset parsing and immutable raw-file storage."""

from __future__ import annotations

import hashlib
import io
import os
import re
import json
import time
import logging
import uuid
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
import zipfile

import pandas as pd

from database import db

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
SAMPLE_DIR = BASE_DIR / "data" / "sample"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
logger = logging.getLogger(__name__)
_INTEGER = re.compile(r"^[+-]?\d+$")
_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _identifier_column(name: str) -> bool:
    """Recognize common identifier headers without treating every number as text."""
    separated = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    words = re.findall(r"[a-z0-9]+", separated.casefold())
    return bool(set(words) & {"id", "identifier", "key", "phone", "mobile", "contact", "zip", "postcode"}) or (
        len(words) > 1 and words[-1] in {"code", "number", "no"}
    )


def _infer_csv_column(raw: pd.Series, name: str) -> pd.Series:
    """Infer safe numeric types from text without passing integers through floats."""
    values = raw.mask(raw.eq(""), pd.NA)
    present = values.dropna()
    if present.empty or _identifier_column(name):
        return values
    stripped = present.str.strip()
    # Leading zeros can carry meaning even in columns with unfamiliar names.
    if stripped.str.match(r"^[+-]?0\d+").any():
        return values
    if stripped.str.casefold().isin(["true", "false"]).all():
        return values.str.strip().str.casefold().map({"true": True, "false": False}).astype("boolean")
    if stripped.str.match(_INTEGER).all():
        # Avoid Python's integer digit limit and retain values outside uint64.
        if stripped.str.lstrip("+-").str.len().gt(20).any():
            return values
        integers = [int(value) if pd.notna(value) else pd.NA for value in values]
        low, high = min(map(int, stripped)), max(map(int, stripped))
        dtype = "Int64" if -(2**63) <= low and high < 2**63 else "UInt64" if low >= 0 and high < 2**64 else None
        return pd.Series(integers, index=raw.index, dtype=dtype) if dtype else values
    if stripped.str.match(_NUMBER).all():
        # Large decimal or scientific values can also lose identifier precision.
        try:
            too_large = any(Decimal(value).copy_abs() > 2**53 for value in stripped)
        except InvalidOperation:
            return values
        if too_large:
            return values
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.notna().sum() == len(present) and numeric.abs().lt(float("inf")).fillna(False).sum() == len(present):
            return numeric.astype("Float64")
    return values


def _read_csv(payload: bytes) -> pd.DataFrame:
    # Read lexical values first. Pandas' default inference can round large IDs
    # before a subsequent conversion to text has a chance to preserve them.
    frame = pd.read_csv(io.BytesIO(payload), dtype="string", keep_default_na=False,
                        na_filter=False, on_bad_lines="error")
    for position, name in enumerate(frame.columns):
        frame.isetitem(position, _infer_csv_column(frame.iloc[:, position], str(name)))
    return frame


class IngestionError(ValueError):
    """A user-correctable file or data validation error."""


def safe_filename(filename: str) -> str:
    """Return a display-safe basename; never use a client-supplied path on disk."""
    name = str(filename).replace("\\", "/").split("/")[-1].strip()
    return "".join(ch for ch in name if ch.isprintable() and ch not in "<>:\"|?*") or "unnamed"


def _check_signature(extension: str, payload: bytes) -> None:
    if extension == ".xlsx" and not zipfile.is_zipfile(io.BytesIO(payload)):
        raise IngestionError("This file does not have a valid XLSX workbook signature.")
    if extension == ".xls" and not payload.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
        raise IngestionError("This file does not have a valid XLS workbook signature.")
    if extension == ".csv" and (payload.startswith(b"PK\x03\x04") or payload.startswith(bytes.fromhex("D0CF11E0A1B11AE1"))):
        raise IngestionError("The file contents look like an Excel workbook. Save it as CSV or use its Excel extension.")


def parse_dataset(filename: str, payload: bytes) -> pd.DataFrame:
    """Parse an uploaded CSV/XLSX/XLS file with format and size checks."""
    display_name = safe_filename(filename)
    extension = Path(display_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise IngestionError(f"Unsupported file type '{extension or '(no extension)'}'. Supported formats: {supported}.")
    if not payload:
        raise IngestionError("The uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise IngestionError("The file exceeds the 100 MB upload limit.")
    _check_signature(extension, payload)

    try:
        if extension == ".csv":
            frame = _read_csv(payload)
        else:
            engine = "openpyxl" if extension == ".xlsx" else "xlrd"
            frame = pd.read_excel(io.BytesIO(payload), engine=engine)
    except ImportError as exc:
        package = "openpyxl" if extension == ".xlsx" else "xlrd"
        raise IngestionError(f"Excel support is unavailable because '{package}' is not installed.") from exc
    except pd.errors.EmptyDataError as exc:
        raise IngestionError("The file contains no header row or records.") from exc
    except (UnicodeDecodeError, zipfile.BadZipFile, OSError, ValueError, pd.errors.ParserError) as exc:
        raise IngestionError(f"Could not read this {extension[1:].upper()} file. Check that it is valid and not password-protected.") from exc
    except Exception as exc:
        # Excel engines raise several format-specific exceptions; give a safe, actionable message.
        raise IngestionError(f"Could not read this file. Check its format and try again ({type(exc).__name__}).") from exc

    if len(frame.columns) == 0:
        raise IngestionError("The file does not contain any columns.")
    frame.columns = [str(column).strip() or f"column_{i + 1}" for i, column in enumerate(frame.columns)]
    if frame.columns.duplicated().any():
        seen: dict[str, int] = {}
        unique_names = []
        for name in frame.columns:
            count = seen.get(name, 0)
            unique_names.append(name if count == 0 else f"{name}.{count}")
            seen[name] = count + 1
        frame.columns = unique_names
    return frame


def _field_records(dataset_id: str, frame: pd.DataFrame) -> list[dict[str, object]]:
    return [
        {"dataset_id": dataset_id, "field_name": str(name), "ordinal_position": index,
         "inferred_type": str(dtype)}
        for index, (name, dtype) in enumerate(zip(frame.columns, frame.dtypes), start=1)
    ]


def register_dataset(filename: str, payload: bytes, *, source_kind: str = "upload",
                     raw_dir: Path | None = None, db_path: Path | None = None) -> dict[str, object]:
    """Validate, persist the original bytes under an opaque name, and store metadata."""
    if source_kind not in {"upload", "sample"}:
        raise ValueError("source_kind must be 'upload' or 'sample'")
    display_name = safe_filename(filename)
    frame = parse_dataset(display_name, payload)
    extension = Path(display_name).suffix.lower()
    dataset_id = str(uuid.uuid4())
    stored_filename = f"{dataset_id}{extension}"
    destination_dir = Path(raw_dir) if raw_dir else RAW_DIR
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / stored_filename
    temporary = destination.with_suffix(destination.suffix + ".part")
    marker = destination_dir / f".{dataset_id}.upload.json"
    if destination.exists() or temporary.exists():
        raise FileExistsError("The generated dataset identifier is already in use.")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record = {
        "dataset_id": dataset_id,
        "original_filename": display_name,
        "stored_filename": stored_filename,
        "file_type": extension[1:].upper(),
        "source_kind": source_kind,
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "uploaded_at": now,
    }
    marker_handle = marker.open("x", encoding="utf-8")
    try:
        with marker_handle as handle:
            json.dump({"dataset_id": dataset_id}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        with temporary.open("wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
        db.insert_dataset(record, _field_records(dataset_id, frame), db_path=db_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
        raise
    try:
        marker.unlink(missing_ok=True)
    except OSError:
        logger.warning("Committed upload recovery marker could not be removed.")
    return {**record, "frame": frame}


def load_dataset(dataset_id: str, *, raw_dir: Path | None = None,
                 db_path: Path | None = None) -> pd.DataFrame:
    """Load a fresh DataFrame from the saved original bytes."""
    record = db.get_dataset(dataset_id, db_path=db_path)
    if record is None:
        raise IngestionError("This dataset is no longer available. Refresh the dataset list.")
    directory = Path(raw_dir) if raw_dir else RAW_DIR
    if str(record["stored_filename"]) != f"{dataset_id}.{str(record['file_type']).lower()}":
        raise IngestionError("The stored dataset reference is invalid.")
    file_path = directory / str(record["stored_filename"])
    if not file_path.is_file():
        raise IngestionError("The stored dataset file is missing. Remove it and upload the source again.")
    return parse_dataset(str(record["original_filename"]), file_path.read_bytes())


def remove_dataset(dataset_id: str, *, raw_dir: Path | None = None,
                   db_path: Path | None = None, processed_dir: Path | None = None) -> bool:
    """Permanently delete the source and all dependent versions."""
    from modules.deletion import delete_source
    from modules.storage import PROCESSED_DIR

    directory = Path(raw_dir) if raw_dir else RAW_DIR
    outputs = Path(processed_dir) if processed_dir else (directory.parent / "processed" if raw_dir else PROCESSED_DIR)
    return delete_source(dataset_id, directory, outputs, db_path)


def recover_uploads(raw_dir: Path | None = None, db_path=None, min_age: float = 86400) -> int:
    directory = Path(raw_dir) if raw_dir else RAW_DIR
    recovered = 0
    for marker in directory.glob(".*.upload.json"):
        if time.time() - marker.stat().st_mtime < min_age:
            continue
        dataset_id = marker.name[1:].removesuffix(".upload.json")
        try:
            if str(uuid.UUID(dataset_id)) != dataset_id:
                continue
        except ValueError:
            continue
        if db.get_dataset(dataset_id, db_path) is None:
            for extension in SUPPORTED_EXTENSIONS:
                for suffix in ("", ".part"):
                    (directory / f"{dataset_id}{extension}{suffix}").unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
        recovered += 1
    return recovered


def import_sample_datasets(*, sample_dir: Path | None = None, raw_dir: Path | None = None,
                           db_path: Path | None = None) -> list[dict[str, object]]:
    """Import the bundled sample CSVs once per source file hash."""
    source_dir = Path(sample_dir) if sample_dir else SAMPLE_DIR
    existing = db.list_datasets(db_path=db_path)
    known_hashes = {str(row["sha256"]) for row in existing if row["source_kind"] == "sample"}
    imported: list[dict[str, object]] = []
    if not source_dir.exists():
        return imported
    for path in sorted(source_dir.glob("*.csv")):
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest in known_hashes:
            continue
        imported.append(register_dataset(path.name, payload, source_kind="sample", raw_dir=raw_dir, db_path=db_path))
        known_hashes.add(digest)
    return imported
