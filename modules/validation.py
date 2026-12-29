"""Explicit, safe data quality rule evaluation (no dynamic code execution)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from modules.mapping import _parse_date_with_issues
from modules.profiler import EMAIL_PATTERN, missing_mask


RULE_TYPES = {
    "not_null": "Column is not null",
    "unique": "Column is unique",
    "email": "Email format",
    "phone_format": "Phone digit range",
    "numeric": "Numeric value",
    "non_negative": "Non-negative value",
    "date_format": "Date format",
    "allowed_values": "Approved values",
    "greater_than": "Greater than threshold",
    "range": "Within numeric range",
    "referential_integrity": "Reference value exists",
    "expected_type": "Expected data type",
}
QUALITY_CATEGORIES = ["Completeness", "Uniqueness", "Validity", "Consistency", "Referential Integrity", "Custom"]


def rule_configuration(rule: dict) -> dict:
    raw = rule.get("configuration", rule.get("configuration_json", {}))
    return json.loads(raw) if isinstance(raw, str) else (raw or {})


def rules_for_context(rules: list[dict], dataset_ids: set[str], schema_id=None) -> list[dict]:
    """Only explicitly scoped rules apply; legacy unscoped rules require assignment."""
    selected = []
    for rule in rules:
        scope = rule_configuration(rule).get("scope", {})
        kind = scope.get("kind")
        if (kind == "dataset" and dataset_ids == {str(scope.get("dataset_id"))}) or (
                kind == "schema" and schema_id is not None and str(scope.get("schema_id")) == str(schema_id)):
            selected.append(rule)
    return selected


def align_dataset_rules(rules: list[dict], mapping: dict) -> list[dict]:
    """Translate source-scoped field names to the mapped target names."""
    names = {config.get("source_column"): target for target, config in mapping.items()
             if config.get("source_column") is not None}
    aligned = []
    for rule in rules:
        config = dict(rule_configuration(rule))
        if config.get("scope", {}).get("kind") == "dataset":
            config["column"] = names.get(config.get("column"), config.get("column"))
        aligned.append({**rule, "configuration": config})
    return aligned


@dataclass
class RuleEvaluation:
    rule_id: int | None
    rule_name: str
    category: str
    rule_type: str
    evaluated_count: int
    passed_count: int
    failed_count: int
    pass_percentage: float | None
    failed_records: list[dict[str, Any]]
    explanation: str
    pass_mask: pd.Series | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id, "rule_name": self.rule_name, "category": self.category,
            "rule_type": self.rule_type, "evaluated_count": self.evaluated_count,
            "passed_count": self.passed_count, "failed_count": self.failed_count,
            "pass_percentage": self.pass_percentage, "failed_records": self.failed_records,
            "explanation": self.explanation,
        }


def _failed_records(frame: pd.DataFrame, mask: pd.Series, column: str,
                    explanation: str, identifier_column: str | None = None) -> list[dict[str, Any]]:
    candidates = [identifier_column] if identifier_column else []
    candidates += ["customer_id", "cust_id", "user_id", "id", "transaction_id"]
    identifier = next((name for name in candidates if name and name in frame.columns), None)
    output = []
    for index in mask[mask].index:
        value = frame.at[index, column] if column in frame.columns else None
        row_id = frame.at[index, identifier] if identifier else int(index) + 1
        output.append({
            "identifier": None if pd.isna(row_id) else str(row_id),
            "row_number": int(index) + 1,
            "observed_value": None if value is None or pd.isna(value) else str(value),
            "explanation": explanation,
        })
    return output


def evaluate_rule(frame: pd.DataFrame, rule: dict[str, Any],
                  reference_frame: pd.DataFrame | None = None) -> RuleEvaluation:
    config = rule.get("configuration")
    if config is None:
        raw = rule.get("configuration_json", "{}")
        config = json.loads(raw) if isinstance(raw, str) else raw
    config = config or {}
    rule_type = str(rule.get("rule_type", rule.get("type", "")))
    column = str(config.get("column", ""))
    name = str(rule.get("rule_name", rule.get("name", RULE_TYPES.get(rule_type, rule_type))))
    category = str(rule.get("category", "Custom"))
    rule_id = rule.get("rule_id")
    count = len(frame)
    if column not in frame.columns:
        return RuleEvaluation(rule_id, name, category, rule_type, 0, 0, 0, None, [],
                              f"Not evaluated: column '{column or '(not set)'}' is unavailable.", None)
    series = frame[column]
    missing = missing_mask(series)
    explanation = ""
    date_ambiguous = None
    if rule_type == "not_null":
        passed = ~missing
        explanation = "Value is missing or blank."
    elif rule_type == "unique":
        passed = ~missing & ~series.duplicated(keep=False)
        explanation = "Value is missing or duplicated in the selected column."
    elif rule_type == "email":
        passed = ~missing & series.astype("string").str.strip().str.match(EMAIL_PATTERN).fillna(False)
        explanation = "Value is missing or does not match the expected email pattern."
    elif rule_type == "phone_format":
        digits = series.astype("string").str.replace(r"\D", "", regex=True)
        minimum = int(config.get("min_digits", 7))
        maximum = int(config.get("max_digits", 15))
        passed = ~missing & digits.str.len().between(minimum, maximum).fillna(False)
        explanation = f"Value must contain between {minimum} and {maximum} digits."
    elif rule_type in {"numeric", "non_negative", "greater_than", "range"}:
        numeric = pd.to_numeric(series, errors="coerce")
        valid_numeric = ~missing & numeric.notna() & np.isfinite(numeric.astype("float64").fillna(0))
        if rule_type == "numeric":
            passed = valid_numeric
            explanation = "Value is missing or cannot be parsed as a finite number."
        elif rule_type == "non_negative":
            passed = valid_numeric & numeric.ge(0)
            explanation = "Value is missing, non-numeric, or negative."
        elif rule_type == "greater_than":
            threshold = float(config.get("value", 0))
            passed = valid_numeric & numeric.gt(threshold)
            explanation = f"Value must be greater than {threshold:g}."
        else:
            low, high = float(config["minimum"]), float(config["maximum"])
            passed = valid_numeric & numeric.between(low, high, inclusive="both")
            explanation = f"Value must be between {low:g} and {high:g}, inclusive."
    elif rule_type == "date_format":
        date_format = config.get("format")
        parsed, date_ambiguous = _parse_date_with_issues(series, date_format)
        passed = ~missing & parsed.notna()
        explanation = (f"Value is missing, invalid, or ambiguous for date format {date_format or 'auto-detect'}. "
                       "Specify an input format to resolve ambiguous dates.")
    elif rule_type == "allowed_values":
        approved = {str(value).strip().casefold() for value in config.get("values", [])}
        normalized = series.astype("string").str.strip().str.casefold()
        passed = ~missing & normalized.isin(approved)
        explanation = "Value is missing or is not in the approved value set."
    elif rule_type == "referential_integrity":
        reference_column = str(config.get("reference_column", ""))
        if reference_frame is None or reference_column not in reference_frame.columns:
            return RuleEvaluation(rule_id, name, category, rule_type, 0, 0, 0, None, [],
                                  "Not evaluated: reference dataset or field is unavailable.", None)
        reference = set(reference_frame[reference_column].dropna().astype(str).str.strip())
        passed = ~missing & series.astype("string").str.strip().isin(reference)
        explanation = "Value is missing from the reference dataset."
    elif rule_type == "expected_type":
        expected = str(config.get("expected_type", "string")).casefold()
        if expected in {"integer", "int", "float", "number", "numeric"}:
            numeric = pd.to_numeric(series, errors="coerce")
            passed = ~missing & numeric.notna()
            if expected in {"integer", "int"}:
                passed &= numeric.mod(1).eq(0)
        elif expected in {"date", "datetime"}:
            parsed, date_ambiguous = _parse_date_with_issues(series, config.get("date_format"))
            passed = ~missing & parsed.notna()
        elif expected in {"boolean", "bool"}:
            passed = ~missing & series.astype("string").str.casefold().isin({"true", "false", "yes", "no", "1", "0"})
        else:
            passed = ~missing
        explanation = f"Value does not match expected type {expected}."
    else:
        return RuleEvaluation(rule_id, name, category, rule_type, 0, 0, 0, None, [],
                              f"Not evaluated: unsupported rule type '{rule_type}'.", None)

    passed = passed.fillna(False).astype(bool)
    failed = ~passed
    passed_count = int(passed.sum())
    failed_count = int(failed.sum())
    rate = (passed_count / count * 100) if count else None
    failed_rows = _failed_records(frame, failed, column, explanation, config.get("identifier_column"))
    if date_ambiguous is not None:
        for record, ambiguous in zip(failed_rows, date_ambiguous.loc[failed]):
            if ambiguous:
                record["explanation"] = "Ambiguous date. Specify the input date format."
    return RuleEvaluation(rule_id, name, category, rule_type, count, passed_count, failed_count,
                          rate, failed_rows, explanation, passed)


def evaluate_rules(frame: pd.DataFrame, rules: list[dict[str, Any]],
                   reference_frames: dict[str, pd.DataFrame] | None = None) -> list[RuleEvaluation]:
    reference_frames = reference_frames or {}
    results = []
    for rule in rules:
        if not bool(rule.get("enabled", 1)):
            continue
        config = rule.get("configuration")
        if config is None:
            raw = rule.get("configuration_json", "{}")
            config = json.loads(raw) if isinstance(raw, str) else raw
        ref_id = (config or {}).get("reference_dataset_id")
        try:
            results.append(evaluate_rule(frame, rule, reference_frames.get(str(ref_id))))
        except (ValueError, TypeError, KeyError, OverflowError):
            results.append(RuleEvaluation(rule.get("rule_id"), str(rule.get("rule_name", rule.get("name", "Rule"))),
                                          str(rule.get("category", "Custom")), str(rule.get("rule_type", "")),
                                          0, 0, 0, None, [], "Not evaluated: invalid rule configuration.", None))
    return results
