import pandas as pd
import pytest

from modules.quality_score import calculate_quality_score
from modules.validation import evaluate_rule, evaluate_rules


def _rule(name, category, kind, config):
    return {"rule_name": name, "category": category, "rule_type": kind, "configuration": config}


def test_quality_rules_return_counts_identifiers_and_explanations():
    frame = pd.DataFrame({
        "customer_id": ["C1", "C1", None, "C4"],
        "email": ["a@example.com", "bad", "c@example.org", None],
        "amount": [10, -2, "unknown", 5],
    })
    results = evaluate_rules(frame, [
        _rule("ID required", "Completeness", "not_null", {"column": "customer_id"}),
        _rule("ID unique", "Uniqueness", "unique", {"column": "customer_id"}),
        _rule("Email format", "Validity", "email", {"column": "email"}),
        _rule("Amount non-negative", "Validity", "non_negative", {"column": "amount"}),
    ])
    assert results[0].failed_count == 1
    assert results[0].failed_records[0]["identifier"] == "C4" or results[0].failed_records[0]["row_number"] == 3
    assert results[1].failed_count == 3
    assert results[2].failed_count == 2
    assert "negative" in results[3].explanation


def test_referential_integrity_and_not_evaluated_rules():
    source = pd.DataFrame({"account_id": ["A1", "A2", None]})
    reference = pd.DataFrame({"id": ["A1"]})
    rule = _rule("Account exists", "Referential Integrity", "referential_integrity",
                 {"column": "account_id", "reference_dataset_id": "ref", "reference_column": "id"})
    result = evaluate_rules(source, [rule], {"ref": reference})[0]
    assert result.failed_count == 2
    missing_column = evaluate_rule(source, _rule("Missing field", "Validity", "email", {"column": "email"}))
    assert missing_column.pass_percentage is None
    assert missing_column.explanation.startswith("Not evaluated")


def test_quality_score_uses_only_evaluated_dimensions_and_record_intersections():
    frame = pd.DataFrame({"email": ["a@example.com", "bad", "c@example.com"], "id": [1, 2, 3]})
    results = evaluate_rules(frame, [
        _rule("Required email", "Completeness", "not_null", {"column": "email"}),
        _rule("Valid email", "Validity", "email", {"column": "email"}),
        _rule("Unique id", "Uniqueness", "unique", {"column": "id"}),
        _rule("Unknown column", "Consistency", "allowed_values", {"column": "nope", "values": ["x"]}),
    ])
    score = calculate_quality_score(results, len(frame))
    assert score["dimensions"]["Completeness"] == 100
    assert score["dimensions"]["Validity"] == pytest.approx(200 / 3)
    assert score["dimensions"]["Uniqueness"] == 100
    assert score["dimensions"]["Consistency"] is None
    assert score["overall_score"] == pytest.approx((100 + 100 + 200 / 3) / 3)
    assert score["records_failing_at_least_one_rule"] == 1


@pytest.mark.parametrize("rule_type, config", [
    ("date_format", {}), ("expected_type", {"expected_type": "date"}),
])
def test_date_validation_uses_same_unambiguous_policy(rule_type, config):
    frame = pd.DataFrame({"date": ["2024-05-04", "04/05/2024", "31/01/2024", "2024-02-30", 1700000000, None]})
    result = evaluate_rule(frame, _rule("Date check", "Validity", rule_type, {"column": "date", **config}))
    assert result.pass_mask.tolist() == [True, False, True, False, False, False]
    failures = {row["row_number"]: row for row in result.failed_records}
    assert "Ambiguous" in failures[2]["explanation"]
    assert set(failures) == {2, 4, 5, 6}


@pytest.mark.parametrize(("fmt", "valid"), [("DD/MM/YYYY", "31/01/2024"), ("MM/DD/YYYY", "01/31/2024")])
def test_explicit_date_validation_respects_format(fmt, valid):
    frame = pd.DataFrame({"date": ["04/05/2024", valid, "2024-02-30", 123]})
    result = evaluate_rule(frame, _rule("Date", "Validity", "date_format", {"column": "date", "format": fmt}))
    assert result.pass_mask.tolist() == [True, True, False, False]
