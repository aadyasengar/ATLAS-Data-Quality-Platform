from io import BytesIO

import pandas as pd
import pytest
from openpyxl import load_workbook

from modules.integration import combine_target_frames
from modules.mapping import execute_mapping, MappingConfigurationError
from modules.reporting import csv_bytes, excel_bytes


def test_mapping_rejects_conflicting_types_and_unknown_fields():
    source = pd.DataFrame({"amount": ["12"]})
    fields = [{"name": "amount", "type": "string"}]
    with pytest.raises(MappingConfigurationError, match="conflicts"):
        execute_mapping(source, fields, {"amount": {"source_column": "amount", "transformation": "INTEGER CONVERSION"}})
    with pytest.raises(MappingConfigurationError, match="Unknown target"):
        execute_mapping(source, fields, {"other": {"source_column": "amount"}})
    with pytest.raises(MappingConfigurationError, match="unavailable"):
        execute_mapping(source, fields, {"amount": {"source_column": "missing"}})


def test_defaults_required_fields_and_conversion_failures():
    source = pd.DataFrame({"n": ["9007199254740993", "bad", None]})
    untouched = source.copy(deep=True)
    fields = [{"name": "n", "type": "integer"}, {"name": "region", "type": "string", "required": True},
              {"name": "level", "type": "integer", "required": True, "default": "7"}]
    mapping = {"n": {"source_column": "n"}, "region": {
        "source_column": None, "transformation": "DEFAULT VALUE", "configuration": {"default_value": "North"}}}
    result = execute_mapping(source, fields, mapping, require_complete=True)
    assert result.frame["n"].iloc[0] == 9007199254740993
    assert result.frame["region"].tolist() == ["North"] * 3
    assert result.frame["level"].tolist() == [7] * 3
    assert result.failures["row_number"].tolist() == [2]
    pd.testing.assert_frame_equal(source, untouched)
    with pytest.raises(MappingConfigurationError, match="Required"):
        execute_mapping(source, fields, {"n": {"source_column": "n"}}, require_complete=True)
    invalid = execute_mapping(source, [{"name": "x", "type": "integer", "required": True, "default": "bad"}], {})
    assert invalid.unmapped_required == ["x"]
    assert invalid.failures["stage"].eq("default conversion").all()


def test_numeric_overflow_is_reported():
    result = execute_mapping(pd.DataFrame({"x": ["9223372036854775808", "1e999999", "-2"]}),
                             [{"name": "x", "type": "integer"}], {"x": {"source_column": "x"}})
    assert result.failures["row_number"].tolist() == [1, 2]
    assert result.frame["x"].iloc[2] == -2


def test_provenance_never_overwrites_target_fields():
    frames = [("A", "a", pd.DataFrame({"source_dataset": ["original"]})),
              ("B", "b", pd.DataFrame({"source_dataset": ["other"]}))]
    with pytest.raises(ValueError, match="conflict"):
        combine_target_frames(frames)
    assert combine_target_frames(frames, include_provenance=False)["source_dataset"].tolist() == ["original", "other"]


@pytest.mark.parametrize("prefix", ["", " ", "\t", "\n", "\x00", "\ufeff", "\u200b"])
@pytest.mark.parametrize("formula", ["=1+1", "+SUM(A1)", "-1+2", "@SUM(A1)"])
def test_spreadsheet_formula_text_is_escaped(prefix, formula):
    value = prefix + formula
    frame = pd.DataFrame({"=header": [value], "number": [-42]})
    csv = csv_bytes(frame).decode("utf-8-sig")
    assert "'=header" in csv and "'" + value in csv
    workbook = load_workbook(BytesIO(excel_bytes({"Report": frame})))
    sheet = workbook.active
    assert sheet["A1"].value == "'=header"
    assert sheet["A2"].data_type == "s"
    assert sheet["A2"].value.startswith("'")
    assert sheet["B2"].value == -42
    assert frame.iloc[0, 0] == value


def test_excel_escapes_illegal_xml_controls_in_non_formula_text():
    sheet = load_workbook(BytesIO(excel_bytes({"Report": pd.DataFrame({"text": ["a\x01b"]})}))).active
    assert sheet["A2"].value == "a\\u0001b"
