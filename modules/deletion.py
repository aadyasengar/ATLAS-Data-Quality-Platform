"""Recoverable deletion of a source and its dependent outputs."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path

from database import db


class CleanupPendingError(OSError):
    """The database deletion committed, but quarantined files still need cleanup."""


def _file(directory: Path, name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", name):
        raise ValueError("Unsafe stored filename; deletion stopped.")
    path = directory / name
    if path.is_symlink() or path.parent.resolve() != directory.resolve():
        raise ValueError("Unsafe stored file; deletion stopped.")
    return path


def _finish(journal: Path, entries: list[tuple[Path, Path]], committed: bool) -> None:
    errors = []
    for original, quarantine in reversed(entries):
        try:
            if committed:
                quarantine.unlink(missing_ok=True)
            elif quarantine.exists():
                if original.exists():
                    raise FileExistsError("An original file already exists.")
                os.replace(quarantine, original)
        except OSError as exc:
            errors.append(exc)
    if errors:
        raise CleanupPendingError("File cleanup needs recovery; the deletion journal was retained.") from errors[0]
    try:
        journal.unlink(missing_ok=True)
    except OSError as exc:
        raise CleanupPendingError("The deletion journal needs cleanup.") from exc


def delete_source(dataset_id: str, raw_dir: Path, processed_dir: Path, db_path=None) -> bool:
    """Quarantine only owned files, commit metadata, then permanently remove the files."""
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    job = str(uuid.uuid4())
    journal = processed_dir / f".deletion-{job}.json"
    entries = []
    committed = False
    connection = db.connect(db_path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        plan = db.deletion_plan(connection, dataset_id)
        if plan is None:
            connection.rollback()
            return False
        record = plan["dataset"]
        expected = f"{dataset_id}.{record['file_type'].lower()}"
        if record["stored_filename"] != expected:
            raise ValueError("Stored source filename does not match its dataset.")
        files = [("raw", _file(raw_dir, expected))]
        for run_id in plan["run_ids"]:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
                raise ValueError("Unsafe processing run identifier.")
            for suffix in (".csv", ".types.json"):
                files.append(("processed", _file(processed_dir, run_id + suffix)))
        files = [(kind, path) for kind, path in files if path.exists()]
        entries = [(path, path.with_name(path.name + f".delete-{job}")) for _, path in files]
        with journal.open("x", encoding="utf-8") as handle:
            json.dump({"dataset_id": dataset_id, "job": job,
                       "files": [{"kind": kind, "name": path.name} for kind, path in files]}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        for original, quarantine in entries:
            os.replace(original, quarantine)
        db.commit_dataset_deletion(connection, dataset_id, plan["run_ids"])
        connection.commit()
        committed = True
    except Exception:
        connection.rollback()
        if journal.exists():
            _finish(journal, entries, False)
        raise
    finally:
        connection.close()
    if committed:
        _finish(journal, entries, True)
    return True


def recover_deletions(raw_dir: Path, processed_dir: Path, db_path=None, min_age: float = 86400) -> int:
    """Recover abandoned jobs after a grace period, using SQLite as the commit authority."""
    recovered = 0
    for journal in Path(processed_dir).glob(".deletion-*.json"):
        if time.time() - journal.stat().st_mtime < min_age:
            continue
        payload = json.loads(journal.read_text(encoding="utf-8"))
        job = str(uuid.UUID(payload["job"]))
        if journal.name != f".deletion-{job}.json":
            raise ValueError("Invalid deletion journal.")
        entries = []
        for item in payload["files"]:
            if item["kind"] not in {"raw", "processed"}:
                raise ValueError("Invalid deletion journal.")
            directory = raw_dir if item["kind"] == "raw" else processed_dir
            original = _file(Path(directory), item["name"])
            entries.append((original, original.with_name(original.name + f".delete-{job}")))
        _finish(journal, entries, db.get_dataset(payload["dataset_id"], db_path) is None)
        recovered += 1
    return recovered
