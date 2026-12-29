"""Storage helpers for derived datasets."""

from __future__ import annotations

import os
import json
import uuid
import time
import logging
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
logger = logging.getLogger(__name__)


def _run_path(directory: Path, run_id: str) -> Path:
    path = directory / f"{run_id}.csv"
    if path.parent.resolve() != directory.resolve():
        raise ValueError("Invalid processing run identifier.")
    return path


def persist_processed_frame(frame: pd.DataFrame, run_id: str,
                           processed_dir: Path | None = None) -> Path:
    """Store a run's CSV and its types so identifiers survive subsequent reads."""
    directory = Path(processed_dir) if processed_dir else PROCESSED_DIR
    directory.mkdir(parents=True, exist_ok=True)
    destination = _run_path(directory, run_id)
    if destination.exists() or destination.with_suffix(".types.json").exists():
        raise FileExistsError("This processing output already exists.")
    temporary = destination.with_suffix(".csv.part")
    metadata_path = destination.with_suffix(".types.json")
    metadata_temp = metadata_path.with_suffix(".json.part")
    null_token = f"__ATLAS_NULL_{uuid.uuid4().hex}__"
    metadata = {"null_token": null_token, "dtypes": {str(name): str(dtype) for name, dtype in frame.dtypes.items()}}
    try:
        frame.to_csv(temporary, index=False, na_rep=null_token)
        metadata_temp.write_text(json.dumps(metadata), encoding="utf-8")
        for path in (temporary, metadata_temp):
            with path.open("rb+") as handle:
                os.fsync(handle.fileno())
        os.replace(metadata_temp, metadata_path)
        os.replace(temporary, destination)
    except Exception:
        destination.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)
        metadata_temp.unlink(missing_ok=True)
    return destination


def save_output_run(frame: pd.DataFrame, run_id: str, operation: str, dataset_id: str,
                    records_affected: int, details: dict, *, inputs: list[dict],
                    processed_dir: Path | None = None, db_path=None, **related) -> None:
    """Publish files before committing their metadata, with a crash-recovery marker."""
    from database import db

    if str(uuid.UUID(run_id)) != run_id:
        raise ValueError("Invalid processing run identifier.")
    if not inputs:
        raise ValueError("A processing output requires at least one input.")
    directory = Path(processed_dir) if processed_dir else PROCESSED_DIR
    directory.mkdir(parents=True, exist_ok=True)
    destination = _run_path(directory, run_id)
    if destination.exists() or destination.with_suffix(".types.json").exists():
        raise FileExistsError("This processing output already exists.")
    marker = destination.with_suffix(".pending.json")
    with marker.open("x", encoding="utf-8") as handle:
        json.dump({"run_id": run_id}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        path = persist_processed_frame(frame, run_id, directory)
        db.record_processing_run(operation, dataset_id, records_affected, "success",
                                 {**details, "output_file": path.name, "storage_format": "csv_types_v1"}, run_id=run_id,
                                 inputs=inputs, db_path=db_path, **related)
    except Exception as exc:
        db.record_failed_operation(operation, dataset_id, exc, db_path)
        for path in (destination, destination.with_suffix(".types.json"),
                     destination.with_suffix(".csv.part"), destination.with_suffix(".types.json.part")):
            path.unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
        raise
    try:
        marker.unlink(missing_ok=True)
    except OSError:
        logger.warning("Committed output recovery marker could not be removed.")


def recover_pending_outputs(processed_dir: Path | None = None, db_path=None, min_age: float = 86400) -> int:
    """Clean abandoned writes after a grace period, retaining committed outputs."""
    from database import db

    directory = Path(processed_dir) if processed_dir else PROCESSED_DIR
    recovered = 0
    for marker in directory.glob("*.pending.json"):
        if time.time() - marker.stat().st_mtime < min_age:
            continue
        run_id = marker.name.removesuffix(".pending.json")
        try:
            if str(uuid.UUID(run_id)) != run_id:
                continue
        except ValueError:
            continue
        path = _run_path(directory, run_id)
        if db.get_processing_run(run_id, db_path) is None:
            for candidate in (path, path.with_suffix(".types.json"), path.with_suffix(".csv.part"),
                              path.with_suffix(".types.json.part")):
                candidate.unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
        recovered += 1
    return recovered


def load_processed_frame(run_id: str, processed_dir: Path | None = None, *, require_metadata: bool = True) -> pd.DataFrame:
    directory = Path(processed_dir) if processed_dir else PROCESSED_DIR
    path = _run_path(directory, run_id)
    if not path.is_file():
        raise FileNotFoundError("The processed dataset for this run is unavailable.")
    metadata_path = path.with_suffix(".types.json")
    if not metadata_path.exists():
        if require_metadata:
            raise FileNotFoundError("The processed dataset's type metadata is unavailable.")
        return pd.read_csv(path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    dtypes = metadata["dtypes"]
    datetime_columns = [name for name, dtype in dtypes.items() if dtype.startswith("datetime64")]
    read_types = {name: ("string" if name in datetime_columns else dtype) for name, dtype in dtypes.items()}
    frame = pd.read_csv(path, dtype=read_types, keep_default_na=False,
                        na_values=[metadata["null_token"]], skip_blank_lines=False, float_precision="round_trip")
    for name in datetime_columns:
        frame[name] = pd.to_datetime(frame[name])
    return frame
