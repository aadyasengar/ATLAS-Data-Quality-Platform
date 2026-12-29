from io import BytesIO

import pandas as pd

from modules.reporting import csv_bytes, excel_bytes


def test_csv_export_and_excel_report_contain_actual_data():
    frame = pd.DataFrame({"customer_id": ["C1", "C2"], "amount": [10.0, 20.0]})
    csv = csv_bytes(frame)
    assert b"customer_id" in csv
    assert b"C2" in csv

    workbook_bytes = excel_bytes({"Cleaned_Data": frame, "Quality_Checks": pd.DataFrame({"passed": [2]})})
    workbook = pd.ExcelFile(BytesIO(workbook_bytes), engine="openpyxl")
    assert workbook.sheet_names == ["Cleaned_Data", "Quality_Checks"]
    loaded = pd.read_excel(BytesIO(workbook_bytes), sheet_name="Cleaned_Data")
    assert loaded["amount"].tolist() == [10, 20]


def test_excel_export_sanitizes_and_deduplicates_sheet_names():
    result = excel_bytes({"bad/name": pd.DataFrame(), "bad?name": pd.DataFrame({"x": [1]})})
    names = pd.ExcelFile(BytesIO(result)).sheet_names
    assert names == ["badname", "badname_1"]
