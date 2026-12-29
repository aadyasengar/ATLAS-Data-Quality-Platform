import pandas as pd
import pytest

from database import db
from modules.mapping import _parse_date, execute_mapping, suggest_source_column


def test_mapping_builds_a_new_target_dataframe_and_applies_transformations():
    source = pd.DataFrame({
        "cust_id": ["C-1", "C-2"],
        "cust_name": ["  ADA LOVELACE  ", "grace hopper"],
        "email": [" ADA@EXAMPLE.COM ", "grace@example.com"],
        "city_name": ["CHENNAI", " madras "],
        "signup_date": ["31/01/2024", "2024-02-01"],
        "total_spend": ["120.5", "unknown"],
    })
    before = source.copy(deep=True)
    schema = [
        {"name": "customer_id", "type": "string", "required": True, "default": None},
        {"name": "full_name", "type": "string", "required": True, "default": None},
        {"name": "email_address", "type": "string", "required": False, "default": None},
        {"name": "city", "type": "string", "required": False, "default": None},
        {"name": "created_date", "type": "date", "required": False, "default": None},
        {"name": "lifetime_value", "type": "float", "required": False, "default": None},
    ]
    mappings = {
        "customer_id": {"source_column": "cust_id", "transformation": "None", "configuration": {}},
        "full_name": {"source_column": "cust_name", "transformation": "PROPER CASE", "configuration": {}},
        "email_address": {"source_column": "email", "transformation": "LOWERCASE", "configuration": {}},
        "city": {"source_column": "city_name", "transformation": "CITY STANDARDIZATION", "configuration": {}},
        "created_date": {"source_column": "signup_date", "transformation": "DATE STANDARDIZATION", "configuration": {"output_format": "YYYY-MM-DD"}},
        "lifetime_value": {"source_column": "total_spend", "transformation": "FLOAT CONVERSION", "configuration": {}},
    }

    result = execute_mapping(source, schema, mappings)

    assert list(result.frame.columns) == [field["name"] for field in schema]
    assert result.frame.loc[0, "full_name"] == "Ada Lovelace"
    assert result.frame.loc[0, "email_address"] == " ada@example.com "
    assert result.frame.loc[0, "city"] == "Chennai"
    assert result.frame.loc[0, "created_date"] == "2024-01-31"
    assert pd.isna(result.frame.loc[1, "lifetime_value"])
    assert len(result.failures) == 1
    pd.testing.assert_frame_equal(source, before)


def test_unmapped_required_fields_and_integer_conversion_failures_are_reported():
    source = pd.DataFrame({"amount": ["1", "not-a-number", "2.5"]})
    schema = [
        {"name": "amount", "type": "integer", "required": False, "default": None},
        {"name": "customer_id", "type": "string", "required": True, "default": None},
    ]
    result = execute_mapping(source, schema, {
        "amount": {"source_column": "amount", "transformation": "INTEGER CONVERSION", "configuration": {}},
    })

    assert result.frame["amount"].iloc[0] == 1
    assert pd.isna(result.frame["amount"].iloc[1])
    assert pd.isna(result.frame["amount"].iloc[2])
    assert result.unmapped_required == ["customer_id"]
    assert set(result.failures["row_number"]) == {2, 3}


def test_date_standardization_reports_invalid_values_and_respects_output_format():
    source = pd.DataFrame({"date": ["31/01/2024", "invalid", None]}, index=["a", "b", "c"])
    schema = [
        {"name": "date_field", "type": "date", "required": False},
        {"name": "date_text", "type": "string", "required": False},
    ]
    mapping = {"source_column": "date", "transformation": "DATE STANDARDIZATION",
               "configuration": {"date_format": "%d/%m/%Y", "output_format": "YYYY-MM-DD"}}
    result = execute_mapping(source, schema, {"date_field": mapping, "date_text": mapping})
    assert result.frame.loc[0, "date_field"] == "2024-01-31"
    assert result.frame.loc[0, "date_text"] == "2024-01-31"
    assert pd.isna(result.frame.loc[1, "date_field"])
    assert set(result.failures["target_field"]) == {"date_field", "date_text"}
    assert set(result.failures["row_number"]) == {2}
    assert set(result.failures["stage"]) == {"date standardization"}


@pytest.mark.parametrize(("fmt", "expected"), [
    ("DD/MM/YYYY", "2024-05-04"), ("MM/DD/YYYY", "2024-04-05"),
    ("%d/%m/%Y", "2024-05-04"),
])
def test_explicit_date_formats_resolve_ambiguous_values(fmt, expected):
    parsed = _parse_date(pd.Series(["04/05/2024"]), fmt)
    assert parsed.dt.strftime("%Y-%m-%d").iloc[0] == expected


def test_automatic_dates_report_ambiguity_invalid_and_numeric_values():
    source = pd.DataFrame({"date": ["2024-05-04", "04/05/2024", "31/01/2024", "2024-02-30", 1700000000, None]})
    result = execute_mapping(source, [{"name": "created", "type": "date"}], {
        "created": {"source_column": "date", "transformation": "DATE STANDARDIZATION", "configuration": {}},
    })
    assert result.frame["created"].iloc[[0, 2]].tolist() == ["2024-05-04", "2024-01-31"]
    assert result.frame["created"].iloc[[1, 3, 4, 5]].isna().all()
    failures = result.failures.set_index("row_number")
    assert set(failures.index) == {2, 4, 5}
    assert "Ambiguous" in failures.loc[2, "explanation"]
    assert "Invalid" in failures.loc[5, "explanation"]


def test_direct_date_conversion_rejects_ambiguous_and_numeric_values():
    result = execute_mapping(pd.DataFrame({"date": ["04/05/2024", 123, "2024-01-31"]}),
                             [{"name": "created", "type": "date"}],
                             {"created": {"source_column": "date"}})
    assert result.frame["created"].iloc[:2].isna().all()
    assert result.frame["created"].iloc[2] == "2024-01-31"
    assert set(result.failures["row_number"]) == {1, 2}
    assert "Ambiguous" in result.failures.set_index("row_number").loc[1, "explanation"]


def test_compact_numeric_dates_require_an_explicit_format():
    values = pd.Series([20240131, 2024111, 123, None], dtype="float64")
    assert _parse_date(values).isna().all()
    parsed = _parse_date(values, "%Y%m%d")
    assert parsed.dt.strftime("%Y-%m-%d").iloc[0] == "2024-01-31"
    assert parsed.iloc[1:].isna().all()


def test_mapping_suggestions_use_aliases_and_name_similarity():
    assert suggest_source_column(["cust_id", "email", "location"], "customer_id") == "cust_id"
    assert suggest_source_column(["customer_full_name", "phone"], "full_name") == "customer_full_name"
    assert suggest_source_column(["foo", "bar"], "created_date") is None


def test_mapping_templates_persist_in_sqlite(tmp_path):
    database_path = tmp_path / "atlas.db"
    db.initialize_db(database_path)
    schema_id = db.create_target_schema("Test Customer", "test", [
        {"name": "customer_id", "type": "string", "required": True, "default": None},
    ], db_path=database_path)
    template_id = db.save_mapping_template(
        "CRM customer", schema_id, '["customer_id"]',
        {"customer_id": {"source_column": "customer_id", "transformation": "TRIM", "configuration": {}}},
        db_path=database_path,
    )

    template = db.get_mapping_template(template_id, database_path)
    assert template["template_name"] == "CRM customer"
    assert '"customer_id"' in template["mapping_json"]
    with db.session(database_path) as connection:
        row = connection.execute("SELECT source_column_name, transformation FROM field_mappings WHERE template_id = ?", (template_id,)).fetchone()
        transformation = connection.execute("SELECT operation FROM transformation_rules WHERE mapping_id = (SELECT mapping_id FROM field_mappings WHERE template_id = ?)", (template_id,)).fetchone()
    assert tuple(row) == ("customer_id", "TRIM")
    assert transformation["operation"] == "TRIM"
