"""SQLite persistence and schema initialization for ATLAS."""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "database" / "atlas.db"
logger = logging.getLogger(__name__)

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    original_filename TEXT NOT NULL,
    stored_filename TEXT NOT NULL UNIQUE,
    file_type TEXT NOT NULL,
    source_kind TEXT NOT NULL DEFAULT 'upload' CHECK (source_kind IN ('upload','sample')),
    row_count INTEGER NOT NULL CHECK (row_count >= 0),
    column_count INTEGER NOT NULL CHECK (column_count >= 0),
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    sha256 TEXT NOT NULL,
    uploaded_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'available'
);
CREATE TABLE IF NOT EXISTS source_fields (
    source_field_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id) ON DELETE CASCADE,
    field_name TEXT NOT NULL,
    ordinal_position INTEGER NOT NULL,
    inferred_type TEXT NOT NULL,
    UNIQUE(dataset_id, field_name),
    UNIQUE(dataset_id, ordinal_position)
);
CREATE TABLE IF NOT EXISTS target_schemas (
    schema_id INTEGER PRIMARY KEY AUTOINCREMENT,
    schema_name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS target_fields (
    target_field_id INTEGER PRIMARY KEY AUTOINCREMENT,
    schema_id INTEGER NOT NULL REFERENCES target_schemas(schema_id) ON DELETE CASCADE,
    field_name TEXT NOT NULL,
    expected_type TEXT NOT NULL,
    is_required INTEGER NOT NULL DEFAULT 0 CHECK (is_required IN (0,1)),
    default_value TEXT,
    ordinal_position INTEGER NOT NULL,
    UNIQUE(schema_id, field_name),
    UNIQUE(schema_id, ordinal_position)
);
CREATE TABLE IF NOT EXISTS mapping_templates (
    template_id INTEGER PRIMARY KEY AUTOINCREMENT,
    template_name TEXT NOT NULL UNIQUE,
    schema_id INTEGER NOT NULL REFERENCES target_schemas(schema_id) ON DELETE CASCADE,
    source_signature TEXT NOT NULL,
    mapping_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS field_mappings (
    mapping_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT REFERENCES datasets(dataset_id) ON DELETE CASCADE,
    template_id INTEGER REFERENCES mapping_templates(template_id) ON DELETE CASCADE,
    source_field_id INTEGER REFERENCES source_fields(source_field_id) ON DELETE SET NULL,
    target_field_id INTEGER NOT NULL REFERENCES target_fields(target_field_id) ON DELETE CASCADE,
    source_column_name TEXT NOT NULL,
    transformation TEXT NOT NULL DEFAULT 'none',
    configuration_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    CHECK (dataset_id IS NOT NULL OR template_id IS NOT NULL)
);
CREATE TABLE IF NOT EXISTS transformation_rules (
    transformation_rule_id INTEGER PRIMARY KEY AUTOINCREMENT,
    mapping_id INTEGER NOT NULL REFERENCES field_mappings(mapping_id) ON DELETE CASCADE,
    operation TEXT NOT NULL,
    configuration_json TEXT NOT NULL DEFAULT '{}',
    ordinal_position INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS quality_rules (
    rule_id INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_name TEXT NOT NULL,
    category TEXT NOT NULL,
    rule_type TEXT NOT NULL,
    configuration_json TEXT NOT NULL DEFAULT '{}',
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0,1)),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS app_settings (
    setting_key TEXT PRIMARY KEY,
    setting_value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS processing_runs (
    run_id TEXT PRIMARY KEY,
    dataset_id TEXT REFERENCES datasets(dataset_id) ON DELETE SET NULL,
    operation TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    status TEXT NOT NULL,
    records_affected INTEGER NOT NULL DEFAULT 0,
    details_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS validation_results (
    result_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES processing_runs(run_id) ON DELETE CASCADE,
    rule_id INTEGER REFERENCES quality_rules(rule_id) ON DELETE SET NULL,
    rule_name TEXT NOT NULL,
    category TEXT NOT NULL,
    evaluated_count INTEGER NOT NULL,
    passed_count INTEGER NOT NULL,
    failed_count INTEGER NOT NULL,
    pass_percentage REAL,
    failed_records_json TEXT NOT NULL DEFAULT '[]',
    explanation TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS cleaning_logs (
    cleaning_log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES processing_runs(run_id) ON DELETE CASCADE,
    column_name TEXT,
    operation TEXT NOT NULL,
    records_affected INTEGER NOT NULL DEFAULT 0,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS anomaly_records (
    anomaly_record_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES processing_runs(run_id) ON DELETE CASCADE,
    record_identifier TEXT,
    column_name TEXT NOT NULL,
    value_json TEXT NOT NULL,
    method TEXT NOT NULL,
    explanation TEXT NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'unreviewed',
    classification TEXT
);
CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT REFERENCES datasets(dataset_id) ON DELETE SET NULL,
    run_id TEXT REFERENCES processing_runs(run_id) ON DELETE SET NULL,
    operation TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    records_affected INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS processing_run_inputs (
    run_id TEXT NOT NULL REFERENCES processing_runs(run_id) ON DELETE CASCADE,
    ordinal_position INTEGER NOT NULL,
    dataset_id TEXT REFERENCES datasets(dataset_id) ON DELETE RESTRICT,
    input_run_id TEXT REFERENCES processing_runs(run_id) ON DELETE RESTRICT,
    PRIMARY KEY (run_id, ordinal_position),
    CHECK ((dataset_id IS NULL) != (input_run_id IS NULL)),
    CHECK (input_run_id IS NULL OR input_run_id != run_id)
);
CREATE INDEX IF NOT EXISTS idx_run_inputs_dataset ON processing_run_inputs(dataset_id);
CREATE INDEX IF NOT EXISTS idx_run_inputs_parent ON processing_run_inputs(input_run_id);
CREATE INDEX IF NOT EXISTS idx_datasets_uploaded_at ON datasets(uploaded_at DESC);
CREATE INDEX IF NOT EXISTS idx_source_fields_dataset ON source_fields(dataset_id);
CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_logs(timestamp DESC);
"""


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a short-lived SQLite connection with foreign keys enabled."""
    path = Path(db_path) if db_path else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def session(db_path: Path | str | None = None):
    """Commit or roll back a database unit of work, then always close its connection."""
    connection = connect(db_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_db(db_path: Path | str | None = None) -> None:
    """Create all application tables and indexes if they do not exist."""
    with session(db_path) as connection:
        existing = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'processing_runs'").fetchone()
        if existing:
            run_columns = {row["name"] for row in connection.execute("PRAGMA table_info(processing_runs)")}
            template_columns = {row["name"] for row in connection.execute("PRAGMA table_info(mapping_templates)")}
            needs_template_recovery = "mapping_json" in template_columns and connection.execute("""
                SELECT 1 FROM mapping_templates t JOIN field_mappings m ON m.template_id = t.template_id
                WHERE t.mapping_json IS NULL OR trim(t.mapping_json) IN ('', '{}') LIMIT 1
            """).fetchone()
            if "lineage_status" not in run_columns or "mapping_json" not in template_columns or needs_template_recovery:
                _backup_before_migration(connection, Path(db_path) if db_path else DB_PATH)
        connection.executescript(SCHEMA)
        connection.execute("BEGIN IMMEDIATE")
        template_columns = {row["name"] for row in connection.execute("PRAGMA table_info(mapping_templates)")}
        if "mapping_json" not in template_columns:
            connection.execute("ALTER TABLE mapping_templates ADD COLUMN mapping_json TEXT NOT NULL DEFAULT '{}' ")
        _recover_template_payloads(connection)
        run_columns = {row["name"] for row in connection.execute("PRAGMA table_info(processing_runs)")}
        if "lineage_status" not in run_columns:
            connection.execute("ALTER TABLE processing_runs ADD COLUMN lineage_status TEXT NOT NULL DEFAULT 'legacy_unknown'")
            _backfill_lineage(connection)


def _recover_template_payloads(connection: sqlite3.Connection) -> None:
    """Restore older template JSON from normalized mapping rows when possible."""
    templates = connection.execute("""
        SELECT DISTINCT t.template_id FROM mapping_templates t
        JOIN field_mappings m ON m.template_id = t.template_id
        WHERE t.mapping_json IS NULL OR trim(t.mapping_json) IN ('', '{}')
    """).fetchall()
    for template in templates:
        rows = connection.execute("""
            SELECT f.field_name, m.source_column_name, m.transformation, m.configuration_json
            FROM field_mappings m JOIN target_fields f ON f.target_field_id = m.target_field_id
            WHERE m.template_id = ? ORDER BY m.mapping_id
        """, (template[0],)).fetchall()
        payload = {}
        for row in rows:
            try:
                config = json.loads(row["configuration_json"] or "{}")
            except ValueError:
                continue
            if not isinstance(config, dict):
                continue
            operation = row["transformation"] or "None"
            operation = "None" if operation.casefold() == "none" else operation.upper()
            payload[row["field_name"]] = {"source_column": row["source_column_name"],
                                           "transformation": operation, "configuration": config}
        if payload:
            connection.execute("UPDATE mapping_templates SET mapping_json = ? WHERE template_id = ?",
                               (json.dumps(payload, ensure_ascii=False), template[0]))


def _backup_before_migration(source: sqlite3.Connection, path: Path) -> Path:
    directory = path.parent / "backups"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{path.stem}-before-lineage-{uuid.uuid4().hex}.db"
    temporary = destination.with_suffix(".part")
    try:
        target = sqlite3.connect(temporary)
        try:
            source.backup(target)
            if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("Database backup failed integrity verification.")
        finally:
            target.close()
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _backfill_lineage(connection: sqlite3.Connection) -> None:
    """Recover known historical edges without changing historical result payloads."""
    runs = {r["run_id"]: dict(r) for r in connection.execute("SELECT * FROM processing_runs")}
    datasets = {r[0] for r in connection.execute("SELECT dataset_id FROM datasets")}
    for run_id, run in runs.items():
        try:
            details = json.loads(run["details_json"] or "{}")
        except (ValueError, TypeError):
            continue
        if not isinstance(details, dict):
            continue
        inputs = []
        if run["operation"] == "source_integration":
            sources = details.get("source_runs", [])
            if not isinstance(sources, list) or len(sources) < 2 or not all(isinstance(item, dict) for item in sources):
                continue
            inputs = [("run", item.get("run_id")) for item in sources]
        elif run["operation"] in {"cleaning", "quality_validation", "anomaly_detection"}:
            proposal = details.get("proposal") or {}
            version = details.get("input_version_id") or (proposal.get("input_run_id") if isinstance(proposal, dict) else None)
            label = details.get("input_label") or ""
            if not isinstance(label, str) or (version is not None and not isinstance(version, str)):
                continue
            if not version and " · " in label:
                suffix = label.rsplit(" · ", 1)[-1]
                matches = [key for key in runs if key.startswith(suffix)] if len(suffix) == 8 else []
                version = matches[0] if len(matches) == 1 else None
            if version and version != "source":
                inputs = [("run", version)]
            elif (version == "source" or label.startswith("Original source")) and run["dataset_id"] in datasets:
                inputs = [("dataset", run["dataset_id"])]
        elif run["operation"] == "mapping_execution" and run["dataset_id"] in datasets:
            inputs = [("dataset", run["dataset_id"])]
        if not inputs or any(not isinstance(key, str) or (kind == "run" and (key not in runs or key == run_id)) or
                             (kind == "dataset" and key not in datasets) for kind, key in inputs):
            continue
        for index, (kind, key) in enumerate(inputs):
            connection.execute("INSERT INTO processing_run_inputs VALUES (?, ?, ?, ?)",
                               (run_id, index, key if kind == "dataset" else None,
                                key if kind == "run" else None))
        connection.execute("UPDATE processing_runs SET lineage_status = 'complete' WHERE run_id = ?", (run_id,))
    # Old records can contain cycles or point to an unrecoverable parent.
    connection.execute("""
        WITH RECURSIVE ancestors(start_id, current_id) AS (
            SELECT run_id, input_run_id FROM processing_run_inputs WHERE input_run_id IS NOT NULL
            UNION
            SELECT a.start_id, i.input_run_id FROM ancestors a
            JOIN processing_run_inputs i ON i.run_id = a.current_id WHERE i.input_run_id IS NOT NULL
        )
        UPDATE processing_runs SET lineage_status = 'legacy_unknown'
        WHERE run_id IN (SELECT start_id FROM ancestors WHERE start_id = current_id)
    """)
    while True:
        cursor = connection.execute("""
            UPDATE processing_runs SET lineage_status = 'legacy_unknown'
            WHERE lineage_status = 'complete' AND run_id IN (
                SELECT i.run_id FROM processing_run_inputs i
                JOIN processing_runs p ON p.run_id = i.input_run_id WHERE p.lineage_status != 'complete'
            )
        """)
        if cursor.rowcount == 0:
            break


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def insert_dataset(record: dict[str, Any], fields: list[dict[str, str]], db_path: Path | str | None = None) -> None:
    """Persist dataset metadata, its inferred fields, and an upload audit event atomically."""
    with session(db_path) as connection:
        connection.execute(
            """INSERT INTO datasets
            (dataset_id, original_filename, stored_filename, file_type, source_kind,
             row_count, column_count, size_bytes, sha256, uploaded_at, status)
            VALUES (:dataset_id, :original_filename, :stored_filename, :file_type, :source_kind,
                    :row_count, :column_count, :size_bytes, :sha256, :uploaded_at, 'available')""",
            record,
        )
        connection.executemany(
            """INSERT INTO source_fields(dataset_id, field_name, ordinal_position, inferred_type)
            VALUES (:dataset_id, :field_name, :ordinal_position, :inferred_type)""",
            fields,
        )
        connection.execute(
            """INSERT INTO audit_logs(dataset_id, operation, timestamp, records_affected, status, details_json)
               VALUES (?, 'dataset_upload', ?, ?, 'success', ?)""",
            (record["dataset_id"], record["uploaded_at"], record["row_count"],
             json.dumps({"filename": record["original_filename"], "source_kind": record["source_kind"]})),
        )


def list_datasets(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with session(db_path) as connection:
        rows = connection.execute("SELECT * FROM datasets ORDER BY uploaded_at DESC, rowid DESC").fetchall()
        return [dict(row) for row in rows]


def get_dataset(dataset_id: str, db_path: Path | str | None = None) -> dict[str, Any] | None:
    with session(db_path) as connection:
        row = connection.execute("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()
        return dict(row) if row else None


def get_source_fields(dataset_id: str, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with session(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM source_fields WHERE dataset_id = ? ORDER BY ordinal_position", (dataset_id,)
        ).fetchall()
        return [dict(row) for row in rows]


def get_audit_logs(limit: int = 100, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with session(db_path) as connection:
        rows = connection.execute(
            """SELECT a.*, d.original_filename FROM audit_logs a
               LEFT JOIN datasets d ON d.dataset_id = a.dataset_id
               ORDER BY a.timestamp DESC, a.audit_id DESC LIMIT ?""", (limit,)
        ).fetchall()
        return [dict(row) for row in rows]


def delete_dataset(dataset_id: str, db_path: Path | str | None = None, *,
                   raw_dir: Path | None = None, processed_dir: Path | None = None) -> dict[str, Any] | None:
    """Compatibility entry point for the coordinated workspace deletion service."""
    from modules.ingestion import remove_dataset

    if db_path is not None and Path(db_path).resolve() != DB_PATH.resolve() and raw_dir is None:
        raise ValueError("A custom database requires its raw data directory for deletion.")
    record = get_dataset(dataset_id, db_path)
    return record if record and remove_dataset(dataset_id, db_path=db_path, raw_dir=raw_dir,
                                                processed_dir=processed_dir) else None


def deletion_plan(connection: sqlite3.Connection, dataset_id: str) -> dict | None:
    """Find every downstream run, including integrations anchored to another source."""
    dataset = connection.execute("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()
    if not dataset:
        return None
    unknown = connection.execute("""SELECT run_id, dataset_id, operation FROM processing_runs
                                    WHERE lineage_status != 'complete'""").fetchall()
    if any(row["dataset_id"] == dataset_id or row["operation"] in {
            "source_integration", "cleaning", "quality_validation", "anomaly_detection", "mapping_execution"
    } for row in unknown):
        raise ValueError("Historical lineage is incomplete. Resolve the affected historical runs before deleting this dataset.")
    rows = connection.execute("""
        WITH RECURSIVE dependent(run_id) AS (
            SELECT run_id FROM processing_run_inputs WHERE dataset_id = ?
            UNION
            SELECT i.run_id FROM processing_run_inputs i JOIN dependent d ON i.input_run_id = d.run_id
        ) SELECT run_id FROM dependent
    """, (dataset_id,)).fetchall()
    return {"dataset": dict(dataset), "run_ids": [row[0] for row in rows]}


def dataset_deletion_preview(dataset_id: str, db_path=None) -> dict | None:
    with session(db_path) as connection:
        return deletion_plan(connection, dataset_id)


def commit_dataset_deletion(connection: sqlite3.Connection, dataset_id: str, run_ids: list[str]) -> None:
    """Delete dependent metadata within the caller's transaction."""
    for run_id in run_ids:
        connection.execute("DELETE FROM audit_logs WHERE run_id = ?", (run_id,))
        connection.execute("DELETE FROM processing_run_inputs WHERE run_id = ?", (run_id,))
    for run_id in run_ids:
        connection.execute("DELETE FROM processing_runs WHERE run_id = ?", (run_id,))
    for row in connection.execute("SELECT rule_id, configuration_json FROM quality_rules").fetchall():
        config = json.loads(row["configuration_json"] or "{}")
        scope = config.get("scope", {})
        if (scope.get("kind") == "dataset" and scope.get("dataset_id") == dataset_id) or config.get("reference_dataset_id") == dataset_id:
            connection.execute("DELETE FROM quality_rules WHERE rule_id = ?", (row["rule_id"],))
    connection.execute("DELETE FROM audit_logs WHERE dataset_id = ?", (dataset_id,))
    connection.execute("DELETE FROM datasets WHERE dataset_id = ?", (dataset_id,))
    connection.execute("""INSERT INTO audit_logs(operation, timestamp, records_affected, status, details_json)
                          VALUES ('dataset_remove', ?, ?, 'success', ?)""",
                       (_now(), len(run_ids), json.dumps({"dataset_id": dataset_id, "removed_runs": len(run_ids)})))


def record_audit(operation: str, status: str, records_affected: int = 0,
                 dataset_id: str | None = None, run_id: str | None = None,
                 details: dict[str, Any] | None = None, db_path: Path | str | None = None) -> None:
    with session(db_path) as connection:
        connection.execute(
            """INSERT INTO audit_logs(dataset_id, run_id, operation, timestamp,
               records_affected, status, details_json) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (dataset_id, run_id, operation, _now(), records_affected, status,
             json.dumps(details or {}, default=str)),
        )


def record_failed_operation(operation: str, dataset_id: str | None, error: Exception, db_path=None) -> None:
    """Best-effort failure event without storing potentially sensitive exception text."""
    try:
        record_audit(operation, "failed", dataset_id=dataset_id,
                     details={"error_type": type(error).__name__}, db_path=db_path)
    except sqlite3.Error:
        logger.warning("Could not record a failed operation.")


def list_target_schemas(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with session(db_path) as connection:
        schemas = connection.execute("SELECT * FROM target_schemas ORDER BY schema_name").fetchall()
        output = []
        for schema in schemas:
            fields = connection.execute(
                "SELECT * FROM target_fields WHERE schema_id = ? ORDER BY ordinal_position", (schema["schema_id"],)
            ).fetchall()
            output.append({**dict(schema), "fields": [dict(field) for field in fields]})
        return output


def create_target_schema(schema_name: str, description: str, fields: list[dict[str, Any]],
                         db_path: Path | str | None = None) -> int:
    with session(db_path) as connection:
        cursor = connection.execute(
            "INSERT INTO target_schemas(schema_name, description, created_at) VALUES (?, ?, ?)",
            (schema_name, description, _now()),
        )
        schema_id = int(cursor.lastrowid)
        connection.executemany(
            """INSERT INTO target_fields(schema_id, field_name, expected_type, is_required, default_value, ordinal_position)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [(schema_id, str(field["name"]), str(field["type"]), int(bool(field.get("required"))),
              None if field.get("default") is None else str(field.get("default")), index)
             for index, field in enumerate(fields, start=1)],
        )
        return schema_id


def delete_target_schema(schema_id: int, db_path: Path | str | None = None) -> None:
    with session(db_path) as connection:
        connection.execute("DELETE FROM target_schemas WHERE schema_id = ?", (schema_id,))


def list_mapping_templates(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with session(db_path) as connection:
        rows = connection.execute(
            """SELECT m.*, s.schema_name FROM mapping_templates m
               JOIN target_schemas s ON s.schema_id = m.schema_id ORDER BY m.updated_at DESC"""
        ).fetchall()
        return [dict(row) for row in rows]


def get_mapping_template(template_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    with session(db_path) as connection:
        row = connection.execute("SELECT * FROM mapping_templates WHERE template_id = ?", (template_id,)).fetchone()
        return dict(row) if row else None


def save_mapping_template(template_name: str, schema_id: int, source_signature: str,
                          mappings: dict[str, dict[str, Any]], db_path: Path | str | None = None) -> int:
    with session(db_path) as connection:
        now = _now()
        payload = json.dumps(mappings, ensure_ascii=False, default=str)
        existing = connection.execute(
            "SELECT template_id FROM mapping_templates WHERE template_name = ?", (template_name,)
        ).fetchone()
        if existing:
            template_id = int(existing["template_id"])
            connection.execute(
                """UPDATE mapping_templates SET schema_id = ?, source_signature = ?, mapping_json = ?, updated_at = ?
                   WHERE template_id = ?""",
                (schema_id, source_signature, payload, now, template_id),
            )
            connection.execute("DELETE FROM field_mappings WHERE template_id = ?", (template_id,))
        else:
            cursor = connection.execute(
                """INSERT INTO mapping_templates(template_name, schema_id, source_signature, mapping_json, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (template_name, schema_id, source_signature, payload, now, now),
            )
            template_id = int(cursor.lastrowid)
        target_ids = {row["field_name"]: int(row["target_field_id"]) for row in connection.execute(
            "SELECT target_field_id, field_name FROM target_fields WHERE schema_id = ?", (schema_id,)
        ).fetchall()}
        for field_name, config in mappings.items():
            source_column = config.get("source_column")
            if not source_column or field_name not in target_ids:
                continue
            cursor = connection.execute(
                """INSERT INTO field_mappings(template_id, target_field_id, source_column_name, transformation,
                   configuration_json, created_at) VALUES (?, ?, ?, ?, ?, ?)""",
                (template_id, target_ids[field_name], str(source_column), str(config.get("transformation", "None")),
                 json.dumps(config.get("configuration", {}), default=str), now),
            )
            if config.get("transformation") and config["transformation"] != "None":
                connection.execute(
                    """INSERT INTO transformation_rules(mapping_id, operation, configuration_json, ordinal_position)
                       VALUES (?, ?, ?, 1)""",
                    (int(cursor.lastrowid), str(config["transformation"]),
                     json.dumps(config.get("configuration", {}), default=str)),
                )
        return template_id


def delete_mapping_template(template_id: int, db_path: Path | str | None = None) -> None:
    with session(db_path) as connection:
        connection.execute("DELETE FROM mapping_templates WHERE template_id = ?", (template_id,))


def save_dataset_mappings(dataset_id: str, schema_id: int, mappings: dict[str, dict[str, Any]],
                          db_path: Path | str | None = None, *, _connection=None) -> None:
    """Persist the current source-to-target assignments as a dataset mapping snapshot."""
    with (nullcontext(_connection) if _connection is not None else session(db_path)) as connection:
        target_fields = {row["field_name"]: int(row["target_field_id"]) for row in connection.execute(
            "SELECT target_field_id, field_name FROM target_fields WHERE schema_id = ?", (schema_id,)
        ).fetchall()}
        source_fields = {row["field_name"]: int(row["source_field_id"]) for row in connection.execute(
            "SELECT source_field_id, field_name FROM source_fields WHERE dataset_id = ?", (dataset_id,)
        ).fetchall()}
        target_ids = list(target_fields.values())
        if target_ids:
            placeholders = ",".join("?" for _ in target_ids)
            connection.execute(
                f"DELETE FROM field_mappings WHERE dataset_id = ? AND target_field_id IN ({placeholders})",
                [dataset_id, *target_ids],
            )
        now = _now()
        for target_name, config in mappings.items():
            source_column = config.get("source_column")
            if not source_column or target_name not in target_fields:
                continue
            cursor = connection.execute(
                """INSERT INTO field_mappings(dataset_id, source_field_id, target_field_id, source_column_name,
                   transformation, configuration_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (dataset_id, source_fields.get(str(source_column)), target_fields[target_name], str(source_column),
                 str(config.get("transformation", "None")),
                 json.dumps(config.get("configuration", {}), default=str), now),
            )
            if config.get("transformation") and config["transformation"] != "None":
                connection.execute(
                    """INSERT INTO transformation_rules(mapping_id, operation, configuration_json, ordinal_position)
                       VALUES (?, ?, ?, 1)""",
                    (int(cursor.lastrowid), str(config["transformation"]),
                     json.dumps(config.get("configuration", {}), default=str)),
                )


def record_processing_run(operation: str, dataset_id: str | None, records_affected: int,
                          status: str, details: dict[str, Any] | None = None,
                          run_id: str | None = None, db_path: Path | str | None = None,
                          *, inputs: list[dict[str, str]] | None = None,
                          validation_results: list[dict[str, Any]] | None = None,
                          anomaly_records: list[dict[str, Any]] | None = None,
                          cleaning_log: dict[str, Any] | None = None,
                          mapping_snapshot: tuple[str, int, dict] | None = None) -> str:
    """Persist a completed processing run and its audit event; each run has a UUID."""
    identifier = run_id or str(uuid.uuid4())
    now = _now()
    payload = json.dumps(details or {}, ensure_ascii=False, default=str)
    with session(db_path) as connection:
        if status == "success" and operation == "source_integration" and (not inputs or len(inputs) < 2):
            raise ValueError("Integration requires all source run references.")
        if status == "success" and inputs == [] and dataset_id:
            raise ValueError("A successful processing run requires an input.")
        if inputs is not None:
            for item in inputs:
                if set(item) not in ({"dataset_id"}, {"run_id"}):
                    raise ValueError("Each processing input must identify one source or parent run.")
                if "run_id" in item:
                    parent = connection.execute("SELECT status, lineage_status FROM processing_runs WHERE run_id = ?",
                                                (item["run_id"],)).fetchone()
                    if not parent or parent["status"] != "success" or parent["lineage_status"] != "complete":
                        raise ValueError("The parent run is unavailable or has incomplete lineage.")
        connection.execute(
            """INSERT INTO processing_runs(run_id, dataset_id, operation, started_at, completed_at,
               status, records_affected, details_json, lineage_status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (identifier, dataset_id, operation, now, now, status, int(records_affected), payload,
             "complete" if inputs is not None or dataset_id else "legacy_unknown"),
        )
        if inputs is None:
            inputs = [{"dataset_id": dataset_id}] if dataset_id else []
        for index, item in enumerate(inputs):
            connection.execute("INSERT INTO processing_run_inputs VALUES (?, ?, ?, ?)",
                               (identifier, index, item.get("dataset_id"), item.get("run_id")))
        if validation_results is not None:
            save_validation_results(identifier, validation_results, _connection=connection)
        if anomaly_records is not None:
            save_anomaly_records(identifier, anomaly_records, _connection=connection)
        if cleaning_log:
            add_cleaning_log(identifier, **cleaning_log, _connection=connection)
        if mapping_snapshot:
            save_dataset_mappings(*mapping_snapshot, _connection=connection)
        connection.execute(
            """INSERT INTO audit_logs(dataset_id, run_id, operation, timestamp, records_affected, status, details_json)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (dataset_id, identifier, operation, now, int(records_affected), status, payload),
        )
    return identifier


def get_run_inputs(run_id: str, db_path: Path | str | None = None) -> list[dict[str, str]]:
    with session(db_path) as connection:
        rows = connection.execute(
            "SELECT dataset_id, input_run_id FROM processing_run_inputs WHERE run_id = ? ORDER BY ordinal_position",
            (run_id,)).fetchall()
        return [{"dataset_id": r["dataset_id"]} if r["dataset_id"] else {"run_id": r["input_run_id"]} for r in rows]


def source_ids_for_run(run_id: str, db_path: Path | str | None = None) -> set[str]:
    """Resolve all source leaves, guarding against malformed historical cycles."""
    found, visited, pending = set(), set(), [run_id]
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        for item in get_run_inputs(current, db_path):
            if "dataset_id" in item:
                found.add(item["dataset_id"])
            else:
                pending.append(item["run_id"])
    return found


def list_dataset_runs(dataset_id: str, db_path=None) -> list[dict[str, Any]]:
    """Include runs that consume this source through any number of parent runs."""
    with session(db_path) as connection:
        rows = connection.execute("""
            WITH RECURSIVE related(run_id) AS (
                SELECT run_id FROM processing_run_inputs WHERE dataset_id = ?
                UNION
                SELECT i.run_id FROM processing_run_inputs i JOIN related r ON i.input_run_id = r.run_id
            )
            SELECT r.* FROM processing_runs r JOIN related x ON x.run_id = r.run_id
            ORDER BY r.started_at DESC, r.rowid DESC
        """, (dataset_id,)).fetchall()
        return [dict(row) for row in rows]


def list_processing_runs(dataset_id: str | None = None, limit: int = 100,
                         db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with session(db_path) as connection:
        if dataset_id:
            rows = connection.execute(
                """SELECT r.*, d.original_filename FROM processing_runs r
                   LEFT JOIN datasets d ON d.dataset_id = r.dataset_id
                   WHERE r.dataset_id = ? ORDER BY r.started_at DESC LIMIT ?""", (dataset_id, limit)
            ).fetchall()
        else:
            rows = connection.execute(
                """SELECT r.*, d.original_filename FROM processing_runs r
                   LEFT JOIN datasets d ON d.dataset_id = r.dataset_id
                   ORDER BY r.started_at DESC LIMIT ?""", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]


def get_processing_run(run_id: str, db_path: Path | str | None = None) -> dict[str, Any] | None:
    with session(db_path) as connection:
        row = connection.execute("SELECT * FROM processing_runs WHERE run_id = ?", (run_id,)).fetchone()
        return dict(row) if row else None


def add_cleaning_log(run_id: str, operation: str, records_affected: int,
                     column_name: str | None = None, details: dict[str, Any] | None = None,
                     db_path: Path | str | None = None, *, _connection=None) -> None:
    with (nullcontext(_connection) if _connection is not None else session(db_path)) as connection:
        connection.execute(
            """INSERT INTO cleaning_logs(run_id, column_name, operation, records_affected, details_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (run_id, column_name, operation, int(records_affected), json.dumps(details or {}, default=str), _now()),
        )


def get_setting(setting_key: str, default: Any = None, db_path: Path | str | None = None) -> Any:
    with session(db_path) as connection:
        row = connection.execute("SELECT setting_value FROM app_settings WHERE setting_key = ?", (setting_key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["setting_value"])
        except json.JSONDecodeError:
            return row["setting_value"]


def set_setting(setting_key: str, value: Any, db_path: Path | str | None = None) -> None:
    with session(db_path) as connection:
        connection.execute(
            """INSERT INTO app_settings(setting_key, setting_value, updated_at) VALUES (?, ?, ?)
               ON CONFLICT(setting_key) DO UPDATE SET setting_value = excluded.setting_value, updated_at = excluded.updated_at""",
            (setting_key, json.dumps(value, ensure_ascii=False, default=str), _now()),
        )


def list_quality_rules(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with session(db_path) as connection:
        rows = connection.execute("SELECT * FROM quality_rules ORDER BY category, rule_name").fetchall()
        return [dict(row) for row in rows]


def create_quality_rule(rule_name: str, category: str, rule_type: str,
                        configuration: dict[str, Any], enabled: bool = True,
                        db_path: Path | str | None = None) -> int:
    with session(db_path) as connection:
        cursor = connection.execute(
            """INSERT INTO quality_rules(rule_name, category, rule_type, configuration_json, enabled, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (rule_name, category, rule_type, json.dumps(configuration, ensure_ascii=False, default=str),
             int(enabled), _now()),
        )
        return int(cursor.lastrowid)


def set_quality_rule_enabled(rule_id: int, enabled: bool, db_path: Path | str | None = None) -> None:
    with session(db_path) as connection:
        connection.execute("UPDATE quality_rules SET enabled = ? WHERE rule_id = ?", (int(enabled), rule_id))


def set_quality_rule_scope(rule_id: int, scope: dict, db_path=None) -> None:
    with session(db_path) as connection:
        row = connection.execute("SELECT configuration_json FROM quality_rules WHERE rule_id = ?", (rule_id,)).fetchone()
        if row is None:
            raise ValueError("Quality rule no longer exists.")
        config = json.loads(row[0] or "{}")
        config["scope"] = scope
        connection.execute("UPDATE quality_rules SET configuration_json = ? WHERE rule_id = ?",
                           (json.dumps(config, default=str), rule_id))


def delete_quality_rule(rule_id: int, db_path: Path | str | None = None) -> None:
    with session(db_path) as connection:
        connection.execute("DELETE FROM quality_rules WHERE rule_id = ?", (rule_id,))


def save_validation_results(run_id: str, results: list[dict[str, Any]],
                           db_path: Path | str | None = None, *, _connection=None) -> None:
    with (nullcontext(_connection) if _connection is not None else session(db_path)) as connection:
        for result in results:
            connection.execute(
                """INSERT INTO validation_results(run_id, rule_id, rule_name, category, evaluated_count,
                   passed_count, failed_count, pass_percentage, failed_records_json, explanation)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, result.get("rule_id"), result["rule_name"], result["category"],
                 result["evaluated_count"], result["passed_count"], result["failed_count"],
                 result.get("pass_percentage"), json.dumps(result.get("failed_records", []), default=str),
                 result.get("explanation", "")),
            )


def get_validation_results(run_id: str, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with session(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM validation_results WHERE run_id = ? ORDER BY result_id", (run_id,)
        ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["failed_records"] = json.loads(item.pop("failed_records_json"))
            results.append(item)
        return results


def save_anomaly_records(run_id: str, records: list[dict[str, Any]],
                         db_path: Path | str | None = None, *, _connection=None) -> None:
    with (nullcontext(_connection) if _connection is not None else session(db_path)) as connection:
        connection.executemany(
            """INSERT INTO anomaly_records(run_id, record_identifier, column_name, value_json, method, explanation)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [(run_id, str(item.get("record_identifier", "")), str(item.get("column_name", "")),
              json.dumps({"value": item.get("value"), "row_number": item.get("row_number"),
                          "details": {key: value for key, value in item.items()
                                      if key not in {"record_identifier", "column_name", "value", "method", "explanation"}}},
                         ensure_ascii=False, default=str), str(item.get("method", "")),
              str(item.get("explanation", ""))) for item in records],
        )


def list_anomaly_records(run_id: str | None = None, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with session(db_path) as connection:
        if run_id:
            rows = connection.execute(
                """SELECT a.*, r.dataset_id, r.started_at FROM anomaly_records a
                   JOIN processing_runs r ON r.run_id = a.run_id WHERE a.run_id = ?
                   ORDER BY a.anomaly_record_id""", (run_id,)
            ).fetchall()
        else:
            rows = connection.execute(
                """SELECT a.*, r.dataset_id, r.started_at FROM anomaly_records a
                   JOIN processing_runs r ON r.run_id = a.run_id ORDER BY r.started_at DESC, a.anomaly_record_id"""
            ).fetchall()
        output = []
        for row in rows:
            item = dict(row)
            item["value"] = json.loads(item.pop("value_json"))
            output.append(item)
        return output


def update_anomaly_review(anomaly_record_id: int, review_status: str,
                          classification: str | None, db_path: Path | str | None = None) -> None:
    if review_status not in {"unreviewed", "reviewed"}:
        raise ValueError("review_status must be 'unreviewed' or 'reviewed'")
    if classification not in {None, "Actual anomaly", "Acceptable unusual observation"}:
        raise ValueError("Unsupported anomaly classification")
    with session(db_path) as connection:
        connection.execute(
            "UPDATE anomaly_records SET review_status = ?, classification = ? WHERE anomaly_record_id = ?",
            (review_status, classification, anomaly_record_id),
        )
