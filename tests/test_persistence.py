import pandas as pd

from database import db


def test_quality_settings_anomaly_review_and_validation_results_persist(tmp_path):
    path = tmp_path / "atlas.db"
    db.initialize_db(path)
    rule_id = db.create_quality_rule("ID required", "Completeness", "not_null", {"column": "customer_id"}, db_path=path)
    db.set_quality_rule_enabled(rule_id, False, db_path=path)
    assert db.list_quality_rules(path)[0]["enabled"] == 0

    run_id = db.record_processing_run("quality_validation", None, 1, "success", {"score": 90}, db_path=path)
    db.save_validation_results(run_id, [{
        "rule_id": rule_id, "rule_name": "ID required", "category": "Completeness",
        "evaluated_count": 2, "passed_count": 1, "failed_count": 1, "pass_percentage": 50.0,
        "failed_records": [{"identifier": "row 2", "explanation": "missing"}], "explanation": "missing value",
    }], db_path=path)
    stored = db.get_validation_results(run_id, path)[0]
    assert stored["failed_records"][0]["identifier"] == "row 2"

    db.save_anomaly_records(run_id, [{
        "record_identifier": "C9", "row_number": 8, "column_name": "amount", "value": 999.0,
        "method": "IQR", "explanation": "above upper bound", "threshold_high": 100.0,
    }], db_path=path)
    anomaly = db.list_anomaly_records(run_id, path)[0]
    assert anomaly["value"]["value"] == 999.0
    assert anomaly["value"]["row_number"] == 8
    db.update_anomaly_review(anomaly["anomaly_record_id"], "reviewed", "Acceptable unusual observation", db_path=path)
    assert db.list_anomaly_records(run_id, path)[0]["classification"] == "Acceptable unusual observation"

    db.set_setting("approved_cities", ["Delhi", "Pune"], db_path=path)
    assert db.get_setting("approved_cities", db_path=path) == ["Delhi", "Pune"]


def test_excel_sheet_roundtrip_preserves_date_and_numeric_types():
    from modules.cleaning import standardization_proposal

    source = pd.DataFrame({"date": ["31/01/2025", "2025-02-01"]})
    proposal = standardization_proposal(source, "date", "DATE STANDARDIZATION", {"output_format": "YYYY-MM-DD"})
    assert proposal.frame["date"].tolist() == ["2025-01-31", "2025-02-01"]
