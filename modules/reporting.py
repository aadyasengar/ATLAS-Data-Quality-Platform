"""Data export and workbook generation for the local ATLAS workspace."""

from __future__ import annotations

from io import BytesIO
from typing import Mapping
import unicodedata
import re

import pandas as pd


def _safe_cell(value):
    """Escape spreadsheet formulas in text while leaving native numbers unchanged."""
    if not isinstance(value, str):
        return value
    stripped = value.lstrip()
    while stripped and (stripped[0].isspace() or unicodedata.category(stripped[0]) in {"Cc", "Cf"}):
        stripped = stripped[1:]
    return "'" + value if stripped.startswith(("=", "+", "-", "@")) else value


def spreadsheet_safe(frame: pd.DataFrame, *, excel: bool = False) -> pd.DataFrame:
    def protect(value):
        value = _safe_cell(value)
        if excel and isinstance(value, str):
            # XML cannot represent these characters in an XLSX cell.
            value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]",
                           lambda match: "\\u%04x" % ord(match.group()), value)
        return value

    safe = frame.copy()
    safe.columns = [protect(column) for column in safe.columns]
    for position in range(len(safe.columns)):
        series = safe.iloc[:, position]
        if (pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype)
                or isinstance(series.dtype, pd.CategoricalDtype)):
            safe.isetitem(position, pd.Series([protect(value) for value in series], index=series.index, dtype=object))
    return safe


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return spreadsheet_safe(frame).to_csv(index=False).encode("utf-8-sig")


def excel_bytes(sheets: Mapping[str, pd.DataFrame]) -> bytes:
    """Build an Excel workbook in memory with sanitized, unique sheet names."""
    output = BytesIO()
    used: set[str] = set()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for requested_name, frame in sheets.items():
            name = "".join(character for character in str(requested_name) if character not in "[]:*?/\\")[:31] or "Sheet"
            base = name
            suffix = 1
            while name in used:
                ending = f"_{suffix}"
                name = base[:31 - len(ending)] + ending
                suffix += 1
            used.add(name)
            spreadsheet_safe(frame, excel=True).to_excel(writer, sheet_name=name, index=False)
    output.seek(0)
    return output.getvalue()
