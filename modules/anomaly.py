"""Statistical anomaly detection with human review metadata."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


IDENTIFIER_CANDIDATES = ["customer_id", "cust_id", "user_id", "transaction_id", "id"]


def _identifier(frame: pd.DataFrame, position: int) -> str:
    column = next((name for name in IDENTIFIER_CANDIDATES if name in frame.columns), None)
    if column:
        value = frame.iloc[position][column]
        if pd.notna(value):
            return str(value)
    return f"row {position + 1}"


def _numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        raise KeyError(f"Column '{column}' does not exist")
    return pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)


def detect_iqr(frame: pd.DataFrame, columns: list[str], multiplier: float = 1.5) -> list[dict[str, Any]]:
    if multiplier <= 0:
        raise ValueError("IQR multiplier must be positive")
    anomalies = []
    for column in columns:
        values = _numeric_series(frame, column)
        clean = values.dropna()
        if clean.empty:
            continue
        q1, q3 = clean.quantile([0.25, 0.75])
        spread = float(q3 - q1)
        low, high = float(q1 - multiplier * spread), float(q3 + multiplier * spread)
        flagged = values.lt(low) | values.gt(high)
        for position in np.flatnonzero(flagged.fillna(False).to_numpy()):
            value = float(values.iloc[position])
            direction = "below" if value < low else "above"
            anomalies.append({
                "record_identifier": _identifier(frame, int(position)),
                "row_number": int(position) + 1,
                "column_name": column,
                "value": value,
                "method": "IQR",
                "explanation": f"{value:g} is {direction} the IQR bounds [{low:g}, {high:g}] (Q1={q1:g}, Q3={q3:g}, multiplier={multiplier:g}).",
                "threshold_low": low,
                "threshold_high": high,
            })
    return sorted(anomalies, key=lambda item: (item["row_number"], item["column_name"]))


def detect_zscore(frame: pd.DataFrame, columns: list[str], threshold: float = 3.0) -> list[dict[str, Any]]:
    if threshold <= 0:
        raise ValueError("Z-score threshold must be positive")
    anomalies = []
    for column in columns:
        values = _numeric_series(frame, column)
        clean = values.dropna()
        if len(clean) < 2:
            continue
        mean = float(clean.mean())
        standard_deviation = float(clean.std(ddof=0))
        if standard_deviation == 0 or not np.isfinite(standard_deviation):
            continue
        scores = (values - mean) / standard_deviation
        flagged = scores.abs().gt(threshold)
        for position in np.flatnonzero(flagged.fillna(False).to_numpy()):
            value, score = float(values.iloc[position]), float(scores.iloc[position])
            anomalies.append({
                "record_identifier": _identifier(frame, int(position)),
                "row_number": int(position) + 1,
                "column_name": column,
                "value": value,
                "method": "Z-Score",
                "explanation": f"Z-score {score:.2f} exceeds the configured absolute threshold {threshold:g} (mean={mean:g}, std={standard_deviation:g}).",
                "z_score": score,
            })
    return sorted(anomalies, key=lambda item: (item["row_number"], item["column_name"]))


def detect_isolation_forest(frame: pd.DataFrame, columns: list[str], contamination: float = 0.02,
                            random_state: int = 42, n_estimators: int = 200) -> list[dict[str, Any]]:
    if not 0.001 <= contamination <= 0.5:
        raise ValueError("Contamination must be between 0.001 and 0.5")
    if not columns:
        raise ValueError("Select at least one numeric column")
    numeric = pd.DataFrame({column: _numeric_series(frame, column) for column in columns}, index=frame.index)
    valid_rows = numeric.notna().all(axis=1)
    training = numeric.loc[valid_rows]
    if len(training) < 3:
        return []
    model = IsolationForest(contamination=contamination, random_state=random_state,
                            n_estimators=int(n_estimators), n_jobs=1)
    labels = model.fit_predict(training)
    scores = model.decision_function(training)
    anomalies = []
    positions = np.flatnonzero(valid_rows.to_numpy())
    for position, label, score in zip(positions, labels, scores):
        if label != -1:
            continue
        values = {column: float(numeric.iloc[position][column]) for column in columns}
        anomalies.append({
            "record_identifier": _identifier(frame, int(position)),
            "row_number": int(position) + 1,
            "column_name": ", ".join(columns),
            "value": values,
            "method": "Isolation Forest",
            "explanation": f"Isolation Forest marked this row unusual (decision score={float(score):.4f}, contamination={contamination:.3f}).",
            "anomaly_score": float(score),
        })
    return sorted(anomalies, key=lambda item: item["row_number"])


def detect_anomalies(frame: pd.DataFrame, method: str, columns: list[str],
                     parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    parameters = parameters or {}
    if method == "IQR":
        return detect_iqr(frame, columns, float(parameters.get("multiplier", 1.5)))
    if method == "Z-Score":
        return detect_zscore(frame, columns, float(parameters.get("threshold", 3.0)))
    if method == "Isolation Forest":
        return detect_isolation_forest(frame, columns, float(parameters.get("contamination", 0.02)),
                                       int(parameters.get("random_state", 42)), int(parameters.get("n_estimators", 200)))
    raise ValueError(f"Unsupported anomaly detection method '{method}'")
