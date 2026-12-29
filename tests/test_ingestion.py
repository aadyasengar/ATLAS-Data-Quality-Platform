from __future__ import annotations

import io

import pandas as pd
import pytest

from database.db import get_audit_logs, get_dataset, get_source_fields, initialize_db, list_datasets
from modules import ingestion
from modules.ingestion import IngestionError, load_dataset, parse_dataset, register_dataset, remove_dataset


def _csv_bytes() -> bytes:
    return b"customer_id,name\nC-1,Ada\nC-2,Lin\n"


def test_csv_upload_registers_metadata_and_preserves_source(tmp_path):
    database_path = tmp_path / "atlas.db"
    raw_dir = tmp_path / "raw"
    initialize_db(database_path)
    payload = _csv_bytes()

    saved = register_dataset("customers.csv", payload, raw_dir=raw_dir, db_path=database_path)

    assert saved["row_count"] == 2
    assert saved["column_count"] == 2
    assert (raw_dir / saved["stored_filename"]).read_bytes() == payload
    metadata = get_dataset(saved["dataset_id"], database_path)
    assert metadata["original_filename"] == "customers.csv"
    assert [field["field_name"] for field in get_source_fields(saved["dataset_id"], database_path)] == ["customer_id", "name"]
    assert get_audit_logs(db_path=database_path)[0]["operation"] == "dataset_upload"


def test_load_returns_a_fresh_frame_without_changing_raw_bytes(tmp_path):
    database_path = tmp_path / "atlas.db"
    raw_dir = tmp_path / "raw"
    initialize_db(database_path)
    saved = register_dataset("customers.csv", _csv_bytes(), raw_dir=raw_dir, db_path=database_path)
    original = (raw_dir / saved["stored_filename"]).read_bytes()

    frame = load_dataset(saved["dataset_id"], raw_dir=raw_dir, db_path=database_path)
    frame.loc[0, "name"] = "changed in memory"
    reread = load_dataset(saved["dataset_id"], raw_dir=raw_dir, db_path=database_path)

    assert reread.loc[0, "name"] == "Ada"
    assert (raw_dir / saved["stored_filename"]).read_bytes() == original


def test_excel_xlsx_parsing(tmp_path):
    workbook = io.BytesIO()
    pd.DataFrame({"id": [1, 2], "city": ["Delhi", "Pune"]}).to_excel(workbook, index=False, engine="openpyxl")

    frame = parse_dataset("source.xlsx", workbook.getvalue())

    assert frame.shape == (2, 2)
    assert list(frame.columns) == ["id", "city"]


def test_csv_preserves_leading_zeros_and_literal_na():
    frame = parse_dataset("identifiers.csv", b"id,code,amount\n00123,NA,12.5\n00456,IN,20\n")
    assert frame["id"].tolist() == ["00123", "00456"]
    assert frame["code"].tolist() == ["NA", "IN"]
    assert pd.api.types.is_numeric_dtype(frame["amount"])


def test_csv_preserves_large_and_missing_identifiers_without_losing_numeric_analysis(tmp_path):
    payload = (
        b"customer_id,external_id,region,amount,quantity,serial\n"
        b"00123,9007199254740993,NA,12.5,2,9007199254740993\n"
        b",,IN,20.0,,\n"
        b"00456,18446744073709551616,NA,3.25,4,9007199254740995\n"
    )
    database_path = tmp_path / "atlas.db"
    initialize_db(database_path)
    saved = register_dataset("ids.csv", payload, raw_dir=tmp_path / "raw", db_path=database_path)
    frame = load_dataset(saved["dataset_id"], raw_dir=tmp_path / "raw", db_path=database_path)
    assert frame["customer_id"].dropna().tolist() == ["00123", "00456"]
    assert frame["external_id"].dropna().tolist() == ["9007199254740993", "18446744073709551616"]
    assert pd.isna(frame.loc[1, "external_id"])
    assert frame["region"].tolist() == ["NA", "IN", "NA"]
    assert str(frame["serial"].dtype) == "Int64"
    assert frame["serial"].dropna().tolist() == [9007199254740993, 9007199254740995]
    assert pd.api.types.is_numeric_dtype(frame["amount"])
    assert pd.api.types.is_integer_dtype(frame["quantity"])
    assert frame["amount"].sum() == pytest.approx(35.75)
    assert (tmp_path / "raw" / saved["stored_filename"]).read_bytes() == payload


def test_csv_preserves_unsigned_and_out_of_range_numeric_values():
    frame = parse_dataset("large.csv", b"unsigned,overflow,decimal\n18446744073709551615,18446744073709551616,9007199254740993.0\n,,1.25\n")
    assert str(frame["unsigned"].dtype) == "UInt64"
    assert int(frame.loc[0, "unsigned"]) == 18446744073709551615
    assert frame.loc[0, "overflow"] == "18446744073709551616"
    assert frame.loc[0, "decimal"] == "9007199254740993.0"


def test_legacy_xls_parsing():
    from pathlib import Path

    payload = (Path(__file__).parent / "fixtures" / "tiny_source.xls").read_bytes()
    frame = parse_dataset("legacy.xls", payload)
    assert frame.to_dict("records") == [
        {"customer_id": "C1", "city": "Delhi"},
        {"customer_id": "C2", "city": "Pune"},
    ]


@pytest.mark.parametrize("filename,payload,message", [
    ("data.json", b"{}", "Unsupported file type"),
    ("empty.csv", b"", "file is empty"),
    ("broken.xlsx", b"not an excel workbook", "signature"),
    ("empty.csv", b"\n", "no header row"),
])
def test_invalid_or_empty_files_are_reported(filename, payload, message):
    with pytest.raises(IngestionError, match=message):
        parse_dataset(filename, payload)


def test_header_only_csv_is_registered_as_zero_record_dataset(tmp_path):
    database_path = tmp_path / "atlas.db"
    initialize_db(database_path)

    saved = register_dataset("header_only.csv", b"id,name\n", raw_dir=tmp_path / "raw", db_path=database_path)

    assert saved["row_count"] == 0
    assert saved["column_count"] == 2


def test_upload_size_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(ingestion, "MAX_UPLOAD_BYTES", 4)
    with pytest.raises(IngestionError, match="100 MB upload limit"):
        parse_dataset("large.csv", b"id\n123")


def test_remove_dataset_deletes_metadata_and_generated_file(tmp_path):
    database_path = tmp_path / "atlas.db"
    raw_dir = tmp_path / "raw"
    initialize_db(database_path)
    saved = register_dataset("customers.csv", _csv_bytes(), raw_dir=raw_dir, db_path=database_path)
    stored = raw_dir / saved["stored_filename"]
    assert stored.exists()

    assert remove_dataset(saved["dataset_id"], raw_dir=raw_dir, db_path=database_path)
    assert get_dataset(saved["dataset_id"], database_path) is None
    assert not stored.exists()
    assert len(list_datasets(database_path)) == 0
