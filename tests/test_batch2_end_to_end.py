import json
import uuid
from io import BytesIO
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from database import db
from modules import ingestion, storage
from modules.cleaning import duplicate_preview
from modules.integration import combine_target_frames
from modules.mapping import execute_mapping, suggest_source_column
from modules.quality_score import compare_quality
from modules.reporting import csv_bytes, excel_bytes
from modules.validation import evaluate_rules
from modules.workflow import aligned_originals, quality_context
from scripts.generate_sample_data import generate


def test_three_sources_through_persisted_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "atlas.db")
    monkeypatch.setattr(ingestion, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(storage, "PROCESSED_DIR", tmp_path / "processed")
    db.initialize_db()
    generate(tmp_path / "samples", seed=2026)
    sources = ingestion.import_sample_datasets(sample_dir=tmp_path / "samples")
    config = json.loads((Path(__file__).resolve().parents[1] / "config" / "target_schema.json").read_text())
    schema = db.create_target_schema(config["schema_name"], config["description"], config["fields"])
    mapped = []
    for source in sources:
        dataset_id = source["dataset_id"]
        frame = ingestion.load_dataset(dataset_id)
        mapping = {field["name"]: {"source_column": suggest_source_column(list(frame.columns), field["name"])}
                   for field in config["fields"]}
        result = execute_mapping(frame, config["fields"], mapping, require_complete=True)
        run = str(uuid.uuid4())
        storage.save_output_run(result.frame, run, "mapping_execution", dataset_id, len(frame),
                                {"schema_id": schema, "mapping": mapping},
                                inputs=[{"dataset_id": dataset_id}], mapping_snapshot=(dataset_id, schema, mapping))
        mapped.append((source["original_filename"], dataset_id, run))
    template = db.save_mapping_template("Reusable", schema, '["cust_id"]', {"customer_id": {"source_column": "cust_id"}})
    assert json.loads(db.get_mapping_template(template)["mapping_json"])["customer_id"]["source_column"] == "cust_id"
    combined = combine_target_frames([(name, ds, storage.load_processed_frame(run)) for name, ds, run in mapped])
    integration = str(uuid.uuid4())
    storage.save_output_run(combined, integration, "source_integration", mapped[0][1], len(combined),
                            {"schema_id": schema, "include_provenance": True},
                            inputs=[{"run_id": run} for _, _, run in mapped])
    proposal = duplicate_preview(combined, ["source_dataset_id", "customer_id"])
    cleaned = str(uuid.uuid4())
    storage.save_output_run(proposal.frame, cleaned, "cleaning", mapped[0][1], proposal.affected_records,
                            {"parent_run_id": integration}, inputs=[{"run_id": integration}],
                            cleaning_log={"operation": "duplicates", "records_affected": proposal.affected_records})
    db.create_quality_rule("Email valid", "Validity", "email",
                           {"column": "email_address", "scope": {"kind": "schema", "schema_id": schema}})
    rules, _ = quality_context(mapped[0][1], cleaned, db.list_quality_rules())
    baseline = aligned_originals(mapped[0][1], cleaned)
    final = storage.load_processed_frame(cleaned)
    before = evaluate_rules(baseline, rules)
    after = evaluate_rules(final, rules)
    left, right = compare_quality(before, after, len(baseline), len(final))
    assert len(baseline) == 15000 and 0 < len(final) < len(baseline)
    assert db.source_ids_for_run(cleaned) == {source["dataset_id"] for source in sources}
    assert left["comparable_overall_score"] is not None and right["evaluated_coverage_pct"] == 100
    validation = db.record_processing_run("quality_validation", mapped[0][1], 0, "success",
                                         inputs=[{"run_id": cleaned}],
                                         validation_results=[r.as_dict() for r in after])
    assert db.get_validation_results(validation)[0]["failed_count"] > 0
    assert csv_bytes(final).startswith(b"\xef\xbb\xbf")
    workbook = load_workbook(BytesIO(excel_bytes({"Cleaned_Data": final,
                                                 "Quality_Checks": pd.DataFrame([
                                                     {k: v for k, v in r.as_dict().items() if k != "failed_records"}
                                                     for r in after])})),
                             read_only=True)
    assert workbook.sheetnames == ["Cleaned_Data", "Quality_Checks"]
