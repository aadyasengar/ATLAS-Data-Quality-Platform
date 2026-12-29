import pytest
from streamlit.testing.v1 import AppTest

from database import db
from modules import ingestion, storage
from modules.mapping import seed_default_target_schema


def render_page(module_name):
    import importlib
    importlib.import_module("pages." + module_name).render()


@pytest.mark.parametrize("page", [
    "overview", "ingestion", "profiler", "mapping_center", "cleaning_studio",
    "quality_rules", "anomaly_detection", "validation_reports", "audit_history", "settings",
])
def test_existing_pages_render_with_synthetic_data(tmp_path, monkeypatch, page):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "atlas.db")
    monkeypatch.setattr(ingestion, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(storage, "PROCESSED_DIR", tmp_path / "processed")
    db.initialize_db()
    seed_default_target_schema()
    ingestion.register_dataset("customers.csv", b"cust_id,email,amount\n001,a@example.com,12\n002,bad,99\n003,c@example.com,18\n")
    app = AppTest.from_function(render_page, args=(page,), default_timeout=30).run()
    assert not app.exception, [item.message for item in app.exception]


def widget(items, label):
    return next(item for item in items if item.label == label)


def test_mapping_cleaning_and_scoped_validation_via_ui(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "atlas.db")
    monkeypatch.setattr(ingestion, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(storage, "PROCESSED_DIR", tmp_path / "processed")
    db.initialize_db()
    db.create_target_schema("A Test", "", [
        {"name": "customer_id", "type": "string", "required": True},
        {"name": "email_address", "type": "string", "required": True},
    ])
    source = ingestion.register_dataset("customers.csv", b"cust_id,email\n001,a@example.com\n001,bad\n")["dataset_id"]
    mapping = AppTest.from_function(render_page, args=("mapping_center",), default_timeout=30).run()
    widget(mapping.button, "Generate mapped dataset").click().run()
    assert not mapping.exception
    mapped = next(r["run_id"] for r in db.list_dataset_runs(source) if r["operation"] == "mapping_execution")
    cleaning = AppTest.from_function(render_page, args=("cleaning_studio",), default_timeout=30).run()
    widget(cleaning.selectbox, "Dataset to clean").select(mapped).run()
    widget(cleaning.multiselect, "Business key columns (leave empty to detect fully duplicate rows)").set_value(["customer_id"]).run()
    widget(cleaning.checkbox, "I reviewed and approve these proposed changes").check().run()
    widget(cleaning.button, "Apply and save as a new dataset").click().run()
    assert not cleaning.exception
    cleaned = next(r["run_id"] for r in db.list_dataset_runs(source) if r["operation"] == "cleaning")
    assert db.get_run_inputs(cleaned) == [{"run_id": mapped}]
    quality = AppTest.from_function(render_page, args=("quality_rules",), default_timeout=30).run()
    widget(quality.selectbox, "Dataset version").select(cleaned).run()
    widget(quality.text_input, "Rule name").set_value("ID required").run()
    widget(quality.button, "Save rule").click().run()
    widget(quality.button, "Run enabled quality checks").click().run()
    assert not quality.exception
    validation = next(r for r in db.list_dataset_runs(source) if r["operation"] == "quality_validation")
    assert db.get_validation_results(validation["run_id"])[0]["passed_count"] == 1
    assert db.list_quality_rules()[0]["configuration_json"].find('"schema"') >= 0
