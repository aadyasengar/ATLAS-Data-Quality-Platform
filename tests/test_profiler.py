import pandas as pd

from modules.profiler import column_profile, profile_dataframe


def test_profile_reports_missing_duplicates_numeric_and_invalid_values():
    frame = pd.DataFrame({
        "email_address": ["a@example.com", "bad-address", None, "a@example.com"],
        "amount": [10.0, 20.0, None, 20.0],
        "city": ["Delhi", "", "Pune", "Delhi"],
    })

    result = profile_dataframe(frame)
    columns = {item["column"]: item for item in result["columns"]}

    assert result["row_count"] == 4
    assert result["column_count"] == 3
    assert result["duplicate_rows"] == 0
    assert result["missing_values"] == 3
    assert columns["email_address"]["potential_invalid"] == 1
    assert columns["amount"]["mean"] == 50 / 3
    assert columns["amount"]["median"] == 20
    assert columns["city"]["missing"] == 1


def test_profile_counts_exact_duplicate_records_and_handles_empty_frames():
    duplicated = pd.DataFrame({"id": [1, 1], "label": ["x", "x"]})
    assert profile_dataframe(duplicated)["duplicate_rows"] == 1

    empty = profile_dataframe(pd.DataFrame({"id": pd.Series(dtype="int64")}))
    assert empty["row_count"] == 0
    assert empty["columns"][0]["missing_pct"] == 0


def test_column_profile_returns_top_values_and_numeric_quartiles():
    frame = pd.DataFrame({"score": [1, 2, 2, 3, None]})
    profile = column_profile(frame, "score")
    assert profile["value_counts"][0] == {"value": "2.0", "count": 2}
    assert profile["q1"] == 1.75
    assert profile["q3"] == 2.25
