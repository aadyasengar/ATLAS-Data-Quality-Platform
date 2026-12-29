import json
from pathlib import Path

import pandas as pd

from database import db
from modules.anomaly import detect_iqr
from modules.cleaning import duplicate_preview
from modules.ingestion import import_sample_datasets, load_dataset
from modules.mapping import execute_mapping, suggest_source_column
from modules.quality_score import calculate_quality_score
from modules.reporting import excel_bytes
from modules.validation import evaluate_rules
from scripts.generate_sample_data import generate


def test_three_customer_sources_map_validate_and_export_to_one_target(tmp_path):
    sample_dir, raw_dir = tmp_path / "samples", tmp_path / "raw"
    database_path = tmp_path / "atlas.db"
    db.initialize_db(database_path)
    generate(sample_dir, seed=2026)
    imported = import_sample_datasets(sample_dir=sample_dir, raw_dir=raw_dir, db_path=database_path)
    schema_config = json.loads((Path(__file__).resolve().parents[1] / "config" / "target_schema.json").read_text(encoding="utf-8"))
    db.create_target_schema(schema_config["schema_name"], schema_config["description"], schema_config["fields"], database_path)

    targets = schema_config["fields"]
    mapped = []
    for dataset in imported:
        source = load_dataset(dataset["dataset_id"], raw_dir=raw_dir, db_path=database_path)
        chosen = {}
        for field in targets:
            column = suggest_source_column([str(name) for name in source.columns], field["name"])
            transform = {
                "full_name": "PROPER CASE", "email_address": "LOWERCASE",
                "city": "CITY STANDARDIZATION", "created_date": "DATE STANDARDIZATION",
                "lifetime_value": "FLOAT CONVERSION",
            }.get(field["name"], "None")
            chosen[field["name"]] = {"source_column": column, "transformation": transform, "configuration": {}}
        result = execute_mapping(source, targets, chosen)
        assert list(result.frame.columns) == [field["name"] for field in targets]
        assert result.mapping_success_rate == 100
        assert result.unmapped_required == []
        assert len(result.failures) > 0
        assert result.frame["city"].dropna().str.istitle().all()
        assert result.frame["created_date"].dropna().str.match(r"^\d{4}-\d{2}-\d{2}$").all()
        mapped.append(result.frame)

    # Shared identifiers from the three incompatible source schemas land on the same target field.
    shared = set(mapped[0]["customer_id"]) & set(mapped[1]["customer_id"]) & set(mapped[2]["customer_id"])
    assert len(shared) >= 4490
    assert all(frame.shape == (5000, 7) for frame in mapped)

    target = mapped[0]
    deduplicated = duplicate_preview(target, ["customer_id"], "first")
    assert deduplicated.affected_records > 0
    rules = [
        {"rule_name": "Customer ID required", "category": "Completeness", "rule_type": "not_null",
         "configuration": {"column": "customer_id"}},
        {"rule_name": "Customer ID unique", "category": "Uniqueness", "rule_type": "unique",
         "configuration": {"column": "customer_id"}},
        {"rule_name": "Email valid", "category": "Validity", "rule_type": "email",
         "configuration": {"column": "email_address"}},
        {"rule_name": "City approved", "category": "Consistency", "rule_type": "allowed_values",
         "configuration": {"column": "city", "values": ["Chennai", "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Pune", "Kolkata", "Jaipur", "Kochi", "Ahmedabad"]}},
    ]
    results = evaluate_rules(target, rules)
    quality = calculate_quality_score(results, len(target))
    assert quality["overall_score"] is not None
    assert quality["dimensions"]["Completeness"] == 100
    assert quality["dimensions"]["Validity"] < 100
    assert detect_iqr(target, ["lifetime_value"])

    report = excel_bytes({"Cleaned_Data": deduplicated.frame, "Data_Profile": pd.DataFrame(),
                          "Field_Mapping": pd.DataFrame([{"Source": "cust_id", "Target": "customer_id"}]),
                          "Quality_Checks": pd.DataFrame([{
                              "rule_name": item.rule_name, "category": item.category,
                              "passed": item.passed_count, "failed": item.failed_count,
                          } for item in results]),
                          "Anomalies": pd.DataFrame(detect_iqr(target, ["lifetime_value"])),
                          "Audit_Summary": pd.DataFrame(db.get_audit_logs(db_path=database_path))})
    assert report[:2] == b"PK"
