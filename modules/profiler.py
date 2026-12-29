"""Pandas-based dataset profiling with explicit, reproducible statistics."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def missing_mask(series: pd.Series) -> pd.Series:
    """Treat nulls and whitespace-only strings as missing for profiling."""
    nulls = series.isna()
    if pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype):
        return nulls | series.astype("string").str.strip().eq("").fillna(False)
    return nulls


def _potential_invalid(series: pd.Series, column_name: str) -> int:
    valid_values = series.loc[~missing_mask(series)]
    if valid_values.empty:
        return 0
    name = column_name.casefold()
    if "email" in name or name in {"mail", "e_mail"}:
        return int((~valid_values.astype(str).str.match(EMAIL_PATTERN)).sum())
    if "phone" in name or "mobile" in name or "contact" in name:
        digits = valid_values.astype(str).str.replace(r"\D", "", regex=True)
        return int(((digits.str.len() < 7) | (digits.str.len() > 15)).sum())
    if any(token in name for token in ("date", "time", "created", "signup", "seen")):
        parsed = pd.to_datetime(valid_values, errors="coerce", format="mixed", dayfirst=False)
        fallback = pd.to_datetime(valid_values, errors="coerce", format="mixed", dayfirst=True)
        parsed = parsed.fillna(fallback)
        return int(parsed.isna().sum())
    numeric = pd.to_numeric(valid_values, errors="coerce")
    if len(valid_values) and numeric.notna().mean() >= 0.8:
        return int(numeric.isna().sum())
    return 0


def profile_dataframe(frame: pd.DataFrame, *, top_n: int = 5) -> dict[str, Any]:
    """Return dataset-level and column-level profile values for any DataFrame."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    row_count, column_count = frame.shape
    columns: list[dict[str, Any]] = []
    distributions: dict[str, list[dict[str, Any]]] = {}
    numeric_stats: dict[str, dict[str, float | None]] = {}
    dtype_counts: dict[str, int] = {}

    for column in frame.columns:
        series = frame[column]
        name = str(column)
        missing_count = int(missing_mask(series).sum())
        nonmissing = series.loc[~missing_mask(series)]
        dtype = str(series.dtype)
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        unique_count = int(nonmissing.nunique(dropna=True))
        record: dict[str, Any] = {
            "column": name,
            "dtype": dtype,
            "missing": missing_count,
            "missing_pct": (missing_count / row_count * 100) if row_count else 0.0,
            "unique": unique_count,
            "distinct_pct": (unique_count / row_count * 100) if row_count else 0.0,
            "potential_invalid": _potential_invalid(series, name),
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "top_values": [],
        }
        numeric_candidate = pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype)
        if not numeric_candidate and len(nonmissing):
            parsed_numeric = pd.to_numeric(nonmissing, errors="coerce")
            numeric_candidate = bool(parsed_numeric.notna().mean() >= 0.8)
        if numeric_candidate:
            numeric = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if not numeric.empty:
                record["min"] = float(numeric.min())
                record["max"] = float(numeric.max())
                record["mean"] = float(numeric.mean())
                record["median"] = float(numeric.median())
                numeric_stats[name] = {key: record[key] for key in ("min", "max", "mean", "median")}
        if not nonmissing.empty:
            counts = nonmissing.astype("string").value_counts(dropna=True).head(top_n)
            record["top_values"] = [{"value": str(value), "count": int(count)} for value, count in counts.items()]
            distributions[name] = record["top_values"]
        columns.append(record)

    return {
        "row_count": int(row_count),
        "column_count": int(column_count),
        "duplicate_rows": int(frame.duplicated().sum()) if row_count else 0,
        "missing_values": int(sum(item["missing"] for item in columns)),
        "columns": columns,
        "dtype_counts": dtype_counts,
        "numeric_stats": numeric_stats,
        "distributions": distributions,
    }


def column_profile(frame: pd.DataFrame, column_name: str, *, top_n: int = 20) -> dict[str, Any]:
    """Return a focused profile for a selected field, including its most common values."""
    if column_name not in frame.columns:
        raise KeyError(f"Column '{column_name}' does not exist")
    series = frame[column_name]
    values = series.loc[~missing_mask(series)]
    counts = values.astype("string").value_counts().head(top_n)
    profile = next(item for item in profile_dataframe(frame, top_n=top_n)["columns"] if item["column"] == column_name)
    profile["value_counts"] = [{"value": str(value), "count": int(count)} for value, count in counts.items()]
    if pd.api.types.is_numeric_dtype(series.dtype):
        q1, q3 = series.quantile([0.25, 0.75]).tolist() if not series.dropna().empty else (None, None)
        profile["q1"] = float(q1) if q1 is not None and pd.notna(q1) else None
        profile["q3"] = float(q3) if q3 is not None and pd.notna(q3) else None
    return profile
