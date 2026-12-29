import pandas as pd

from modules.quality_score import calculate_quality_score, compare_quality
from modules.validation import align_dataset_rules, evaluate_rules, rules_for_context


def rule(name, column, scope, category="Validity", kind="email"):
    return {"rule_id": len(name), "rule_name": name, "category": category, "rule_type": kind,
            "configuration": {"column": column, "scope": scope}}


def test_rules_do_not_leak_to_other_datasets_or_schemas():
    rules = [
        rule("source", "email", {"kind": "dataset", "dataset_id": "a"}),
        rule("schema", "email_address", {"kind": "schema", "schema_id": 3}),
        rule("legacy", "email", {}),
    ]
    assert rules_for_context(rules, {"b"}) == []
    assert [r["rule_name"] for r in rules_for_context(rules, {"a"}, 3)] == ["source", "schema"]
    assert [r["rule_name"] for r in rules_for_context(rules, {"a", "b"}, 3)] == ["schema"]


def test_renamed_columns_are_evaluated_on_the_same_values_before_and_after():
    rules = [rule("Email check", "email", {"kind": "dataset", "dataset_id": "a"})]
    aligned = align_dataset_rules(rules, {"email_address": {"source_column": "email"}})
    original = pd.DataFrame({"email_address": ["bad", "a@example.com"]})
    final = pd.DataFrame({"email_address": ["a@example.com", "a@example.com"]})
    before, after = compare_quality(evaluate_rules(original, aligned), evaluate_rules(final, aligned), 2, 2)
    assert before["comparable_overall_score"] == 50
    assert after["comparable_overall_score"] == 100
    assert before["evaluated_coverage_pct"] == after["evaluated_coverage_pct"] == 100
    assert rules[0]["configuration"]["column"] == "email"


def test_missing_checks_and_empty_data_do_not_produce_comparable_scores():
    rules = [rule("Email check", "email", {}), rule("Missing check", "missing", {})]
    before = evaluate_rules(pd.DataFrame({"email": ["bad"]}), rules)
    after = evaluate_rules(pd.DataFrame({"email": ["a@example.com"], "missing": ["a@example.com"]}), rules)
    left, right = compare_quality(before, after, 1, 1)
    assert left["comparable_overall_score"] is right["comparable_overall_score"] is None
    assert left["evaluated_coverage_pct"] == 50 and right["evaluated_coverage_pct"] == 100
    assert left["dimensions"]["Validity"] is None
    empty = calculate_quality_score(evaluate_rules(pd.DataFrame({"email": []}), rules), 0)
    assert empty["comparable_overall_score"] is None and empty["evaluated_coverage_pct"] is None


def test_invalid_rule_configuration_is_visible_as_not_evaluated():
    malformed = {"rule_name": "Bad range", "rule_type": "range", "category": "Validity",
                 "configuration": {"column": "amount"}}
    result = evaluate_rules(pd.DataFrame({"amount": [1]}), [malformed])[0]
    assert result.evaluated_count == 0
    assert "invalid rule configuration" in result.explanation
