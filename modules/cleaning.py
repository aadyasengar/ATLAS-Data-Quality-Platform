"""Previewable, opt-in cleaning operations that always create new frames."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from modules.mapping import DATE_FORMATS, _parse_date
from modules.profiler import missing_mask


@dataclass
class CleaningProposal:
    frame: pd.DataFrame
    preview: pd.DataFrame
    affected_records: int
    failed_records: int = 0
    detail: dict[str, Any] | None = None


def duplicate_preview(frame: pd.DataFrame, key_columns: list[str] | None = None,
                      keep: str = "first") -> CleaningProposal:
    if keep not in {"first", "last"}:
        raise ValueError("keep must be 'first' or 'last'")
    columns = key_columns or list(frame.columns)
    if not columns or any(column not in frame.columns for column in columns):
        raise ValueError("Select at least one valid duplicate key column")
    duplicate_mask = frame.duplicated(subset=columns, keep=keep)
    rows = frame.loc[duplicate_mask].copy()
    preview = rows.head(500).copy()
    preview.insert(0, "Source row", [int(index) + 1 for index in rows.head(500).index])
    preview.insert(1, "Action", f"Remove duplicate · keep {keep}")
    cleaned = frame.loc[~duplicate_mask].reset_index(drop=True)
    return CleaningProposal(cleaned, preview.reset_index(drop=True), int(duplicate_mask.sum()),
                            detail={"key_columns": columns, "keep": keep, "duplicate_rows": int(duplicate_mask.sum())})


def _changed_mask(before: pd.Series, after: pd.Series) -> pd.Series:
    before_text = before.astype("string").fillna("<ATLAS-NULL>")
    after_text = after.astype("string").fillna("<ATLAS-NULL>")
    return before_text.ne(after_text)


def _value_preview(before: pd.Series, after: pd.Series, column: str, changed: pd.Series,
                   failure: pd.Series | None = None) -> pd.DataFrame:
    indices = changed[changed].index[:500]
    rows = pd.DataFrame({
        "Source row": [int(index) + 1 for index in indices],
        "Column": column,
        "Original value": [None if pd.isna(before.loc[index]) else str(before.loc[index]) for index in indices],
        "Proposed value": [None if pd.isna(after.loc[index]) else str(after.loc[index]) for index in indices],
    })
    if failure is not None:
        rows["Conversion failed"] = [bool(failure.loc[index]) for index in indices]
    return rows


def missing_value_proposal(frame: pd.DataFrame, column: str, strategy: str,
                           custom_value: Any = None) -> CleaningProposal:
    if column not in frame.columns:
        raise KeyError(f"Column '{column}' does not exist")
    before = frame[column].copy()
    missing = missing_mask(before)
    cleaned = frame.copy(deep=True)
    detail: dict[str, Any] = {"column": column, "strategy": strategy}
    if strategy == "Leave unchanged":
        after = before.copy()
    elif strategy == "Replace with value":
        after = before.mask(missing, custom_value)
        detail["replacement"] = custom_value
    elif strategy in {"Mean", "Median"}:
        numeric = pd.to_numeric(before, errors="coerce")
        fill_value = numeric.mean() if strategy == "Mean" else numeric.median()
        if pd.isna(fill_value):
            raise ValueError("No numeric values are available to calculate a fill value")
        after = numeric.mask(missing, fill_value)
        detail["replacement"] = float(fill_value)
    elif strategy == "Mode":
        mode = before.loc[~missing].mode(dropna=True)
        if mode.empty:
            raise ValueError("No non-missing values are available to calculate a mode")
        after = before.mask(missing, mode.iloc[0])
        detail["replacement"] = str(mode.iloc[0])
    elif strategy == "Drop rows":
        indices = missing[missing].index[:500]
        preview = pd.DataFrame({
            "Source row": [int(index) + 1 for index in indices],
            "Column": column,
            "Original value": [None if pd.isna(before.loc[index]) else str(before.loc[index]) for index in indices],
            "Proposed value": "<row removed>",
        })
        cleaned = frame.loc[~missing].reset_index(drop=True)
        return CleaningProposal(cleaned, preview, int(missing.sum()),
                                detail={**detail, "dropped_rows": int(missing.sum())})
    else:
        raise ValueError("Unsupported missing-value strategy")
    cleaned[column] = after
    changed = _changed_mask(before, after)
    return CleaningProposal(cleaned, _value_preview(before, after, column, changed), int(changed.sum()), detail=detail)


def standardization_proposal(frame: pd.DataFrame, column: str, operation: str,
                             options: dict[str, Any] | None = None) -> CleaningProposal:
    if column not in frame.columns:
        raise KeyError(f"Column '{column}' does not exist")
    options = options or {}
    before = frame[column].copy()
    values = before.astype("string")
    failed = pd.Series(False, index=before.index)
    if operation == "TRIM":
        after = values.str.strip()
    elif operation == "PROPER CASE":
        after = values.str.strip().str.title()
    elif operation == "UPPERCASE":
        after = values.str.upper()
    elif operation == "LOWERCASE":
        after = values.str.lower()
    elif operation == "WHITESPACE CLEANUP":
        after = values.str.replace(r"\s+", " ", regex=True).str.strip()
    elif operation == "EMAIL NORMALIZATION":
        after = values.str.strip().str.lower()
    elif operation == "PHONE NORMALIZATION":
        def normalize_phone(value: Any) -> Any:
            if pd.isna(value):
                return pd.NA
            text = str(value).strip()
            digits = re.sub(r"\D", "", text)
            if len(digits) < 7 or len(digits) > 15:
                return text
            return ("+" if text.startswith("+") else "") + digits
        after = values.map(normalize_phone)
    elif operation == "DATE STANDARDIZATION":
        parsed = _parse_date(before, options.get("input_format"))
        failed = ~missing_mask(before) & parsed.isna()
        output_format = DATE_FORMATS.get(options.get("output_format", "YYYY-MM-DD"), "%Y-%m-%d")
        after = parsed.dt.strftime(output_format)
    else:
        raise ValueError(f"Unsupported format operation '{operation}'")
    cleaned = frame.copy(deep=True)
    cleaned[column] = after
    changed = _changed_mask(before, after)
    detail = {"column": column, "operation": operation, **options}
    return CleaningProposal(cleaned, _value_preview(before, after, column, changed, failed),
                            int(changed.sum()), int(failed.sum()), detail)


def value_mapping_proposal(frame: pd.DataFrame, column: str,
                           value_mapping: dict[str, Any]) -> CleaningProposal:
    if column not in frame.columns:
        raise KeyError(f"Column '{column}' does not exist")
    before = frame[column].copy()
    normalized = {str(key).strip().casefold(): value for key, value in value_mapping.items()}
    def map_value(value: Any) -> Any:
        if pd.isna(value):
            return value
        return normalized.get(str(value).strip().casefold(), value)
    after = before.map(map_value)
    changed = _changed_mask(before, after)
    cleaned = frame.copy(deep=True)
    cleaned[column] = after
    return CleaningProposal(cleaned, _value_preview(before, after, column, changed),
                            int(changed.sum()), detail={"column": column, "mapping": value_mapping})
