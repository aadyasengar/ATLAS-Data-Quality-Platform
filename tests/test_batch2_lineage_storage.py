import json
import os
import sqlite3
import uuid
from pathlib import Path

import pandas as pd
import pytest

from database import db
from modules import ingestion, storage
from modules.deletion import CleanupPendingError, recover_deletions
from modules.integration import combine_target_frames
from modules.mapping import execute_mapping
from modules.workflow import aligned_originals, dataset_versions, load_version, mapping_ancestor


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    raw, processed, database = tmp_path / "raw", tmp_path / "processed", tmp_path / "atlas.db"
    monkeypatch.setattr(db, "DB_PATH", database)
    monkeypatch.setattr(ingestion, "RAW_DIR", raw)
    monkeypatch.setattr(storage, "PROCESSED_DIR", processed)
    db.initialize_db()
    return raw, processed, database


def uid():
    return str(uuid.uuid4())


def make_workflow():
    first = ingestion.register_dataset("a.csv", b"cust_id,email\n001,a@example.com\n002,bad\n")["dataset_id"]
    second = ingestion.register_dataset("b.csv", b"user_id,mail\n003,c@example.com\n")["dataset_id"]
    runs = []
    for dataset_id, column, email in [(first, "cust_id", "email"), (second, "user_id", "mail")]:
        mapping = {"customer_id": {"source_column": column}, "email_address": {"source_column": email}}
        result = execute_mapping(ingestion.load_dataset(dataset_id),
                                 [{"name": "customer_id", "type": "string"}, {"name": "email_address", "type": "string"}],
                                 mapping, require_complete=True)
        run = uid()
        storage.save_output_run(result.frame, run, "mapping_execution", dataset_id, len(result.frame),
                                {"schema_id": 1, "mapping": mapping}, inputs=[{"dataset_id": dataset_id}])
        runs.append(run)
    combined = combine_target_frames([(name, ds, storage.load_processed_frame(run))
                                      for name, ds, run in zip(["a.csv", "b.csv"], [first, second], runs)])
    integration = uid()
    storage.save_output_run(combined, integration, "source_integration", first, len(combined),
                            {"schema_id": 1, "include_provenance": True},
                            inputs=[{"run_id": run} for run in runs])
    previous = integration
    for _ in range(2):
        cleaned = uid()
        storage.save_output_run(storage.load_processed_frame(previous), cleaned, "cleaning", first, 0,
                                {"parent_run_id": previous}, inputs=[{"run_id": previous}],
                                cleaning_log={"operation": "trim", "records_affected": 0})
        previous = cleaned
    return first, second, runs, integration, previous


def test_multi_source_lineage_repeated_cleaning_and_aligned_baseline(workspace):
    first, second, runs, integration, cleaned = make_workflow()
    assert db.source_ids_for_run(cleaned) == {first, second}
    assert {v["version_id"] for v in dataset_versions(second)} >= {runs[1], integration, cleaned}
    assert len(load_version(second, cleaned)) == 3
    ancestor, details = mapping_ancestor(cleaned)
    assert ancestor["run_id"] == integration and details["schema_id"] == 1
    baseline = aligned_originals(first, cleaned)
    assert baseline["customer_id"].tolist() == ["001", "002", "003"]
    assert set(baseline["source_dataset_id"]) == {first, second}
    assert "cust_id" not in baseline
    assert len(db.get_run_inputs(integration)) == 2


def test_atomic_result_failure_rolls_back_run_and_audit(workspace, monkeypatch):
    first, _, _, _, _ = make_workflow()
    run = uid()
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("injected")
    monkeypatch.setattr(db, "save_validation_results", fail)
    with pytest.raises(sqlite3.OperationalError):
        db.record_processing_run("quality_validation", first, 1, "success", run_id=run,
                                 inputs=[{"dataset_id": first}], validation_results=[{}])
    assert db.get_processing_run(run) is None
    assert not any(row["run_id"] == run for row in db.get_audit_logs())
    assert db.get_run_inputs(run) == []


def test_file_and_database_failures_leave_no_success_or_partial_files(workspace, monkeypatch):
    _, processed, _ = workspace
    source = ingestion.register_dataset("a.csv", b"id\n001\n")["dataset_id"]
    original_replace = os.replace
    run = uid()
    def fail_publish(src, dst):
        if str(dst).endswith(".csv"):
            raise OSError("injected publish failure")
        return original_replace(src, dst)
    monkeypatch.setattr(storage.os, "replace", fail_publish)
    with pytest.raises(OSError):
        storage.save_output_run(pd.DataFrame({"id": ["001"]}), run, "mapping_execution", source, 1, {},
                                inputs=[{"dataset_id": source}])
    assert db.get_processing_run(run) is None
    assert not list(processed.glob(f"{run}*"))
    monkeypatch.setattr(storage.os, "replace", original_replace)
    def fail_db(*args, **kwargs):
        raise sqlite3.OperationalError("injected")
    monkeypatch.setattr(db, "record_processing_run", fail_db)
    with pytest.raises(sqlite3.OperationalError):
        storage.save_output_run(pd.DataFrame({"id": ["001"]}), run, "mapping_execution", source, 1, {},
                                inputs=[{"dataset_id": source}])
    assert not list(processed.glob(f"{run}*"))


def test_deleting_one_source_removes_only_dependent_runs(workspace):
    raw, processed, _ = workspace
    first, second, runs, integration, cleaned = make_workflow()
    plan = db.dataset_deletion_preview(second)
    assert {runs[1], integration, cleaned} <= set(plan["run_ids"])
    assert runs[0] not in plan["run_ids"]
    assert ingestion.remove_dataset(second)
    assert db.get_dataset(second) is None and db.get_dataset(first)
    assert db.get_processing_run(runs[0])
    assert db.get_processing_run(integration) is None
    assert (processed / f"{runs[0]}.csv").exists()
    assert not (processed / f"{cleaned}.types.json").exists()
    assert (raw / f"{first}.csv").exists()
    assert not (raw / f"{second}.csv").exists()
    assert db.get_audit_logs()[0]["operation"] == "dataset_remove"


def test_deletion_rolls_back_staged_files_on_database_failure(workspace, monkeypatch):
    raw, processed, _ = workspace
    first, _, runs, _, _ = make_workflow()
    def fail(*args):
        raise sqlite3.OperationalError("injected")
    monkeypatch.setattr(db, "commit_dataset_deletion", fail)
    with pytest.raises(sqlite3.OperationalError):
        ingestion.remove_dataset(first)
    assert db.get_dataset(first)
    assert (raw / f"{first}.csv").exists()
    assert (processed / f"{runs[0]}.csv").exists()
    assert not list(processed.glob(".deletion-*.json"))


def test_partial_quarantine_failure_restores_files(workspace, monkeypatch):
    raw, processed, _ = workspace
    first, _, runs, _, _ = make_workflow()
    replace = os.replace
    calls = 0
    def fail_second_move(src, dst):
        nonlocal calls
        if ".delete-" in str(dst):
            calls += 1
            if calls == 2:
                raise PermissionError("injected")
        return replace(src, dst)
    monkeypatch.setattr(os, "replace", fail_second_move)
    with pytest.raises(PermissionError):
        ingestion.remove_dataset(first)
    assert db.get_dataset(first)
    assert (raw / f"{first}.csv").exists()
    assert (processed / f"{runs[0]}.types.json").exists()
    assert not list(raw.glob("*.delete-*"))
    assert not list(processed.glob(".deletion-*.json"))


def test_committed_deletion_cleanup_can_be_recovered(workspace, monkeypatch):
    raw, processed, database = workspace
    first, second, _, _, _ = make_workflow()
    unlink = Path.unlink
    def fail_quarantine(self, *args, **kwargs):
        if ".delete-" in self.name:
            raise PermissionError("injected")
        return unlink(self, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", fail_quarantine)
    with pytest.raises(CleanupPendingError):
        ingestion.remove_dataset(first)
    assert db.get_dataset(first) is None and db.get_dataset(second)
    assert list(processed.glob(".deletion-*.json"))
    monkeypatch.setattr(Path, "unlink", unlink)
    assert recover_deletions(raw, processed, database, min_age=0) == 1
    assert not list(raw.glob("*.delete-*"))
    assert not list(processed.glob("*.delete-*"))


def test_upload_failure_preserves_no_orphan_files(workspace, monkeypatch):
    raw, _, _ = workspace
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("injected")
    monkeypatch.setattr(db, "insert_dataset", fail)
    with pytest.raises(sqlite3.OperationalError):
        ingestion.register_dataset("a.csv", b"id\n001\n")
    assert not list(raw.iterdir())
    assert db.list_datasets() == []


def test_abandoned_file_operations_are_recovered_without_removing_committed_data(workspace):
    raw, processed, _ = workspace
    source = ingestion.register_dataset("a.csv", b"id\n001\n")["dataset_id"]
    run = uid()
    storage.save_output_run(ingestion.load_dataset(source), run, "mapping_execution", source, 1, {},
                            inputs=[{"dataset_id": source}])
    abandoned_source, abandoned_run = uid(), uid()
    (raw / f".{abandoned_source}.upload.json").write_text("{}")
    (raw / f"{abandoned_source}.csv.part").write_text("partial")
    (raw / f".{source}.upload.json").write_text("{}")
    (processed / f"{abandoned_run}.pending.json").write_text("{}")
    (processed / f"{abandoned_run}.types.json").write_text("{}")
    (processed / f"{run}.pending.json").write_text("{}")
    assert ingestion.recover_uploads(min_age=0) == 2
    assert storage.recover_pending_outputs(min_age=0) == 2
    assert (raw / f"{source}.csv").exists()
    assert (processed / f"{run}.csv").exists()
    assert not (raw / f"{abandoned_source}.csv.part").exists()
    assert not (processed / f"{abandoned_run}.types.json").exists()


def test_new_versions_reject_missing_type_metadata(workspace):
    _, processed, _ = workspace
    source = ingestion.register_dataset("a.csv", b"id\n001\n")["dataset_id"]
    run = uid()
    storage.save_output_run(ingestion.load_dataset(source), run, "mapping_execution", source, 1, {},
                            inputs=[{"dataset_id": source}])
    (processed / f"{run}.types.json").unlink()
    with pytest.raises(FileNotFoundError, match="type metadata"):
        load_version(source, run)


def test_legacy_migration_keeps_history_and_recovers_known_inputs(tmp_path):
    path = tmp_path / "legacy.db"
    connection = sqlite3.connect(path)
    connection.executescript(db.SCHEMA)
    connection.execute("INSERT INTO target_schemas VALUES (1, 'Schema', '', 'now')")
    connection.execute("INSERT INTO target_fields VALUES (1, 1, 'customer_id', 'string', 1, NULL, 1)")
    connection.execute("INSERT INTO mapping_templates VALUES (1, 'Legacy', 1, '[]', '{}', 'now', 'now')")
    connection.execute("""INSERT INTO field_mappings(template_id, target_field_id, source_column_name,
                           transformation, configuration_json, created_at) VALUES (1, 1, 'cust_id', 'trim', '{}', 'now')""")
    connection.execute("INSERT INTO datasets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       ("source", "a.csv", "source.csv", "CSV", "upload", 1, 1, 5, "hash", "now", "available"))
    for run, operation, details in [
        ("mapped", "mapping_execution", {"mapping": {"id": {"source_column": "id"}}}),
        ("cleaned", "cleaning", {"input_label": "Mapping · mapped", "parent_run_id": None}),
        ("unknown", "source_integration", {"source_runs": [{"run_id": "missing"}]}),
        ("cycle-a", "cleaning", {"input_version_id": "cycle-b"}),
        ("cycle-b", "cleaning", {"input_version_id": "cycle-a"}),
    ]:
        connection.execute("INSERT INTO processing_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (run, "source", operation, "now", "now", "success", 1, json.dumps(details)))
    connection.commit()
    connection.close()
    db.initialize_db(path)
    db.initialize_db(path)
    assert db.get_run_inputs("mapped", path) == [{"dataset_id": "source"}]
    assert db.get_run_inputs("unknown", path) == []
    assert db.get_processing_run("unknown", path)["lineage_status"] == "legacy_unknown"
    assert db.get_processing_run("cycle-a", path)["lineage_status"] == "legacy_unknown"
    assert db.get_processing_run("cycle-b", path)["lineage_status"] == "legacy_unknown"
    assert json.loads(db.get_processing_run("mapped", path)["details_json"])["mapping"]
    template = db.get_mapping_template(1, path)
    assert json.loads(template["mapping_json"])["customer_id"]["transformation"] == "TRIM"
    assert len(list((tmp_path / "backups").glob("*.db"))) == 1
    with pytest.raises(ValueError, match="Historical lineage"):
        db.dataset_deletion_preview("source", path)
