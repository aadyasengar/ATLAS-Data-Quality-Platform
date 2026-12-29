"""Actual source-to-target mapping, transformations, type conversion, and previews."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import json
from numbers import Number
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from modules.profiler import missing_mask

TRANSFORMATIONS = [
    "None", "TRIM", "LOWERCASE", "UPPERCASE", "PROPER CASE",
    "DATE STANDARDIZATION", "INTEGER CONVERSION", "FLOAT CONVERSION",
    "CITY STANDARDIZATION", "DEFAULT VALUE",
]
DATE_FORMATS = {"YYYY-MM-DD": "%Y-%m-%d", "DD/MM/YYYY": "%d/%m/%Y", "MM/DD/YYYY": "%m/%d/%Y"}
CITY_NAMES = {
    "chennai": "Chennai", "madras": "Chennai", "mumbai": "Mumbai", "bombay": "Mumbai",
    "delhi": "Delhi", "new delhi": "Delhi", "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad", "pune": "Pune", "kolkata": "Kolkata", "calcutta": "Kolkata",
    "jaipur": "Jaipur", "kochi": "Kochi", "ahmedabad": "Ahmedabad",
}


@dataclass
class MappingResult:
    frame: pd.DataFrame
    failures: pd.DataFrame
    mappings: dict[str, dict[str, Any]]
    mapped_fields: int
    total_fields: int
    mapping_success_rate: float
    unmapped_required: list[str]
    unused_source_columns: list[str]


def normalize_name(name: str) -> str:
    return "".join(character for character in str(name).casefold() if character.isalnum())


def seed_default_target_schema() -> int:
    """Create the configured customer target schema in SQLite on first application use."""
    from database import db

    schemas = db.list_target_schemas()
    existing = next((item for item in schemas if item["schema_name"] == "Customer Standard"), None)
    if existing:
        return int(existing["schema_id"])
    config_path = Path(__file__).resolve().parents[1] / "config" / "target_schema.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return db.create_target_schema(config["schema_name"], config.get("description", ""), config["fields"])


def suggest_source_column(source_columns: list[str], target_field: str) -> str | None:
    """Suggest a likely source field using normalized names and explicit business aliases."""
    import difflib

    target_norm = normalize_name(target_field)
    aliases = {
        "customerid": ["custid", "userid", "clientid", "customerkey"],
        "fullname": ["custname", "customername", "name", "clientname"],
        "emailaddress": ["email", "useremail", "mail", "emailid"],
        "phonenumber": ["phoneno", "phone", "mobile", "contact", "telephone"],
        "city": ["cityname", "location", "town"],
        "createddate": ["createdat", "signupdate", "firstseen", "datecreated"],
        "lifetimevalue": ["totalspend", "accountvalue", "transactionamount", "spend", "amount"],
    }
    normalized = {column: normalize_name(column) for column in source_columns}
    exact = [column for column, value in normalized.items() if value == target_norm]
    if exact:
        return exact[0]
    target_aliases = aliases.get(target_norm, [])
    alias_matches = [column for column, value in normalized.items() if value in target_aliases]
    if alias_matches:
        return alias_matches[0]
    scores = [(difflib.SequenceMatcher(None, target_norm, value).ratio(), column) for column, value in normalized.items()]
    score, column = max(scores, default=(0.0, ""))
    return column if score >= 0.58 else None


def _as_failures(mask: pd.Series, source: pd.Series, target_name: str,
                 stage: str, reason: str, output: list[dict[str, Any]]) -> None:
    for position, is_failed in enumerate(mask.fillna(False), start=1):
        if not is_failed:
            continue
        value = source.iloc[position - 1]
        output.append({
            "row_number": position,
            "target_field": target_name,
            "source_value": None if pd.isna(value) else str(value),
            "stage": stage,
            "explanation": reason,
        })


def _parse_date_value(value: Any, fmt: str | None) -> tuple[datetime | None, bool]:
    """Return a calendar date and whether an unformatted value is ambiguous."""
    if pd.isna(value):
        return None, False
    if isinstance(value, (date, pd.Timestamp, np.datetime64)):
        try:
            return datetime.combine(pd.Timestamp(value).date(), datetime.min.time()), False
        except (ValueError, OverflowError):
            return None, False
    # Numeric inputs are only accepted through an explicit textual format, such
    # as %Y%m%d. They must never be passed to Pandas as epoch nanoseconds.
    if isinstance(value, Number) and not fmt:
        return None, False
    if isinstance(value, (float, np.floating)) and fmt:
        if not np.isfinite(value) or not float(value).is_integer() or abs(value) > 2**53:
            return None, False
        text = str(int(value))
    else:
        text = str(value).strip()
    if not text:
        return None, False
    if fmt:
        try:
            parsed = datetime.strptime(text, fmt)
            # strptime accepts variable widths for adjacent numeric directives.
            # Reject compact inputs that do not round-trip to the given format.
            if text.isdigit() and parsed.strftime(fmt) != text:
                return None, False
            return datetime.combine(parsed.date(), datetime.min.time()), False
        except (ValueError, OverflowError):
            return None, False
    try:
        year_first = re.fullmatch(r"(\d{4})([-/])(\d{1,2})\2(\d{1,2})", text)
        if year_first:
            year, _, month, day = year_first.groups()
            return datetime(int(year), int(month), int(day)), False
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?", text):
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return datetime.combine(parsed.date(), datetime.min.time()), False
        regional = re.fullmatch(r"(\d{1,2})([/.-])(\d{1,2})\2(\d{4})", text)
        if regional:
            first, _, second, year = regional.groups()
            a, b, year = int(first), int(second), int(year)
            if 1 <= a <= 12 and 1 <= b <= 12 and a != b:
                return None, True
            if a > 12:
                return datetime(year, b, a), False
            return datetime(year, a, b), False
        # Month names make the ordering explicit without a numeric assumption.
        for named_format in ("%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y"):
            try:
                return datetime.strptime(text, named_format), False
            except ValueError:
                continue
    except (ValueError, OverflowError):
        pass
    return None, False


def _parse_date_with_issues(series: pd.Series, date_format: str | None = None) -> tuple[pd.Series, pd.Series]:
    """Parse dates without guessing regional order and identify ambiguous rows."""
    fmt = DATE_FORMATS.get(date_format, date_format) if date_format else None
    results = [_parse_date_value(value, fmt) for value in series]
    parsed = pd.Series(pd.to_datetime([value for value, _ in results], errors="coerce"), index=series.index)
    ambiguous = pd.Series([flag for _, flag in results], index=series.index, dtype=bool)
    return parsed, ambiguous


def _parse_date(series: pd.Series, date_format: str | None = None) -> pd.Series:
    return _parse_date_with_issues(series, date_format)[0]


def _transform(series: pd.Series, operation: str, config: dict[str, Any], default_value: Any) -> pd.Series:
    operation = operation or "None"
    if operation == "TRIM":
        return series.astype("string").str.strip()
    if operation == "LOWERCASE":
        return series.astype("string").str.lower()
    if operation == "UPPERCASE":
        return series.astype("string").str.upper()
    if operation == "PROPER CASE":
        return series.astype("string").str.strip().str.title()
    if operation == "CITY STANDARDIZATION":
        custom = config.get("city_map", {})
        lookup = {**CITY_NAMES, **{str(k).strip().casefold(): str(v).strip() for k, v in custom.items()}}
        cleaned = series.astype("string").str.strip()
        return cleaned.map(lambda value: lookup.get(value.casefold(), value.title()) if pd.notna(value) else pd.NA)
    if operation == "DEFAULT VALUE":
        value = config.get("default_value", default_value)
        return series.mask(missing_mask(series), value)
    if operation == "DATE STANDARDIZATION":
        dates = _parse_date(series, config.get("date_format"))
        return dates.dt.strftime(DATE_FORMATS.get(config.get("output_format", "YYYY-MM-DD"), "%Y-%m-%d"))
    # Integer and float conversion are applied by target type below so failures can be reported consistently.
    return series.copy()


def _convert_type(series: pd.Series, expected_type: str, config: dict[str, Any]) -> tuple[pd.Series, pd.Series, str]:
    normalized = str(expected_type).casefold()
    missing = missing_mask(series)
    if normalized in {"string", "text", "str"}:
        return series.astype("string"), pd.Series(False, index=series.index), ""
    if normalized in {"integer", "int"}:
        def integer(value):
            try:
                number = Decimal(str(value).strip())
                if not number.is_finite() or number != number.to_integral_value():
                    return pd.NA
                if not -(2**63) <= number < 2**63:
                    return pd.NA
                return int(number)
            except (InvalidOperation, ValueError, OverflowError):
                return pd.NA
        numeric = pd.Series([pd.NA if absent else integer(value) for value, absent in zip(series, missing)],
                            index=series.index, dtype="Int64")
        failures = ~missing & numeric.isna()
        return numeric, failures, "Value is not a signed 64-bit integer."
    if normalized in {"float", "number", "numeric", "decimal"}:
        numeric = pd.to_numeric(series, errors="coerce")
        failures = ~missing & (numeric.isna() | ~np.isfinite(numeric.astype("float64").fillna(0)))
        numeric = numeric.mask(failures)
        return numeric.astype("Float64"), failures, "Value could not be converted to a number."
    if normalized in {"date", "datetime"}:
        dates = _parse_date(series, config.get("date_format"))
        failures = ~missing & dates.isna()
        output_format = DATE_FORMATS.get(config.get("output_format", "YYYY-MM-DD"), "%Y-%m-%d")
        return dates.dt.strftime(output_format), failures, "Invalid or ambiguous date. Specify an input format for ambiguous dates."
    if normalized in {"boolean", "bool"}:
        truthy = {"true": True, "yes": True, "1": True, "y": True}
        falsy = {"false": False, "no": False, "0": False, "n": False}
        mapped = series.astype("string").str.strip().str.casefold().map({**truthy, **falsy})
        native_bool = series.where(series.isna(), series.astype("string").str.casefold()).map({"true": True, "false": False})
        mapped = native_bool.where(native_bool.notna(), mapped).astype("boolean")
        failures = ~missing & mapped.isna()
        return mapped, failures, "Value is not a recognized boolean (true/false, yes/no, or 1/0)."
    return series.copy(), pd.Series(False, index=series.index), ""


class MappingConfigurationError(ValueError):
    """A mapping cannot be executed safely with the supplied schema."""


def validate_mapping_config(source: pd.DataFrame, schema_fields: list[dict[str, Any]],
                            mappings: dict[str, dict[str, Any]]) -> list[str]:
    names = [str(field["name"]) for field in schema_fields]
    errors = []
    if len(set(names)) != len(names):
        errors.append("Target field names must be unique.")
    fields = {str(field["name"]): field for field in schema_fields}
    types = {"string", "text", "str", "integer", "int", "float", "number", "numeric",
             "decimal", "date", "datetime", "boolean", "bool"}
    for name, field in fields.items():
        expected = str(field.get("type", "string")).casefold()
        if expected not in types:
            errors.append(f"{name}: unsupported target type {expected}.")
    for name, config in mappings.items():
        if not isinstance(config, dict):
            errors.append(f"{name}: mapping configuration must be an object.")
            continue
        if name not in fields:
            errors.append(f"Unknown target field: {name}.")
            continue
        source_name = config.get("source_column")
        if source_name is not None and (not isinstance(source_name, str) or source_name not in source.columns):
            errors.append(f"{name}: source field is unavailable.")
        operation = config.get("transformation", "None") or "None"
        options = config.get("configuration") or {}
        if not isinstance(options, dict):
            errors.append(f"{name}: transformation options must be an object.")
            continue
        if operation == "CITY STANDARDIZATION" and not isinstance(options.get("city_map", {}), dict):
            errors.append(f"{name}: city aliases must be an object.")
        output_format = options.get("output_format", "YYYY-MM-DD")
        if not isinstance(output_format, str) or output_format not in DATE_FORMATS:
            errors.append(f"{name}: unsupported output date format.")
        if operation not in TRANSFORMATIONS:
            errors.append(f"{name}: unsupported transformation.")
        expected = str(fields[name].get("type", "string")).casefold()
        if operation == "INTEGER CONVERSION" and expected not in {"integer", "int"}:
            errors.append(f"{name}: integer conversion conflicts with target type {expected}.")
        if operation == "FLOAT CONVERSION" and expected not in {"float", "number", "numeric", "decimal"}:
            errors.append(f"{name}: float conversion conflicts with target type {expected}.")
        if operation == "DATE STANDARDIZATION" and expected not in {"date", "datetime", "string", "text", "str"}:
            errors.append(f"{name}: date standardization conflicts with target type {expected}.")
    return errors


def execute_mapping(source: pd.DataFrame, schema_fields: list[dict[str, Any]],
                    mappings: dict[str, dict[str, Any]], *, require_complete: bool = False) -> MappingResult:
    """Build a target DataFrame by selecting, transforming, and converting source columns."""
    errors = validate_mapping_config(source, schema_fields, mappings)
    if errors:
        raise MappingConfigurationError(" ".join(errors))
    target_data: dict[str, pd.Series] = {}
    failures: list[dict[str, Any]] = []
    mapped_targets = [target for target, config in mappings.items() if config.get("source_column") in source.columns]
    unmapped_required: list[str] = []

    for field in schema_fields:
        target_name = str(field["name"])
        expected_type = str(field.get("type", "string"))
        config = dict(mappings.get(target_name, {}))
        source_column = config.get("source_column")
        if source_column not in source.columns:
            default = field.get("default")
            if config.get("transformation") == "DEFAULT VALUE":
                default = (config.get("configuration") or {}).get("default_value", default)
            base = pd.Series([default] * len(source), index=source.index, dtype="object")
            default_present = default is not None and not bool(missing_mask(pd.Series([default])).iloc[0])
            if default_present:
                converted, invalid_default, message = _convert_type(
                    pd.Series([default], dtype="object"), expected_type, config.get("configuration") or {})
                output = pd.Series([converted.iloc[0]] * len(source), index=source.index, dtype=converted.dtype)
                if invalid_default.iloc[0]:
                    _as_failures(pd.Series(True, index=source.index), base, target_name, "default conversion", message, failures)
                if bool(field.get("required")) and invalid_default.iloc[0]:
                    unmapped_required.append(target_name)
            else:
                output = base
                if bool(field.get("required")):
                    unmapped_required.append(target_name)
            target_data[target_name] = output.reset_index(drop=True)
            continue

        original = source[source_column].copy()
        transformation = str(config.get("transformation", "None"))
        transformation_config = dict(config.get("configuration") or {})
        if transformation == "DATE STANDARDIZATION":
            parsed_dates, ambiguous = _parse_date_with_issues(original, transformation_config.get("date_format"))
            invalid_dates = ~missing_mask(original) & parsed_dates.isna()
            _as_failures(invalid_dates & ~ambiguous, original, target_name, "date standardization",
                         "Invalid date or unsupported date representation.", failures)
            _as_failures(ambiguous, original, target_name, "date standardization",
                         "Ambiguous date. Specify the input date format.", failures)
            output_format = DATE_FORMATS.get(transformation_config.get("output_format", "YYYY-MM-DD"), "%Y-%m-%d")
            transformed = parsed_dates.dt.strftime(output_format)
            # The transformed values now use the output format, including when the
            # target itself is a date and its conversion runs below.
            transformation_config["date_format"] = output_format
        else:
            transformed = _transform(original, transformation, transformation_config, field.get("default"))
        conversion_type = expected_type
        output, failed, message = _convert_type(transformed, conversion_type, transformation_config)
        if failed.any():
            if conversion_type.casefold() in {"date", "datetime"}:
                _, ambiguous = _parse_date_with_issues(transformed, transformation_config.get("date_format"))
                _as_failures(failed & ~ambiguous, original, target_name, "type conversion",
                             "Invalid date or unsupported date representation.", failures)
                _as_failures(failed & ambiguous, original, target_name, "type conversion",
                             "Ambiguous date. Specify the input date format.", failures)
            else:
                _as_failures(failed, original, target_name, "type conversion", message, failures)
        target_data[target_name] = output.reset_index(drop=True)

    output_frame = pd.DataFrame(target_data)
    used = {str(config["source_column"]) for config in mappings.values()
            if config.get("source_column") in source.columns}
    required = sum(bool(field.get("required")) for field in schema_fields)
    field_count = len(schema_fields)
    success = (len(mapped_targets) / field_count * 100) if field_count else 0.0
    if require_complete and unmapped_required:
        raise MappingConfigurationError("Required target fields are unmapped: " + ", ".join(unmapped_required))
    return MappingResult(
        frame=output_frame,
        failures=pd.DataFrame(failures, columns=["row_number", "target_field", "source_value", "stage", "explanation"]),
        mappings=mappings,
        mapped_fields=len(set(mapped_targets)),
        total_fields=field_count,
        mapping_success_rate=success,
        unmapped_required=unmapped_required,
        unused_source_columns=[str(column) for column in source.columns if str(column) not in used],
    )
