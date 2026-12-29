"""Evidence-based quality dimensions derived from executed record-level rules."""

from __future__ import annotations

from typing import Any

import pandas as pd


DIMENSION_CATEGORIES = {
    "Completeness": {"completeness"},
    "Uniqueness": {"uniqueness"},
    "Validity": {"validity"},
    "Consistency": {"consistency", "referential integrity"},
}


def calculate_quality_score(results: list[Any], row_count: int) -> dict[str, Any]:
    """Combine applicable rules within each dimension by record-level intersection."""
    dimensions: dict[str, float | None] = {}
    dimension_masks: dict[str, pd.Series] = {}
    for dimension, categories in DIMENSION_CATEGORIES.items():
        applicable = [result for result in results
                      if str(result.category).casefold() in categories
                      and result.pass_mask is not None and result.evaluated_count > 0]
        configured = [result for result in results if str(result.category).casefold() in categories]
        if not applicable or row_count == 0 or len(applicable) != len(configured):
            dimensions[dimension] = None
            continue
        combined = applicable[0].pass_mask.copy().astype(bool)
        for result in applicable[1:]:
            combined &= result.pass_mask.astype(bool)
        dimension_masks[dimension] = combined
        dimensions[dimension] = float(combined.sum() / row_count * 100)

    applicable_dimensions = [value for value in dimensions.values() if value is not None]
    overall = sum(applicable_dimensions) / len(applicable_dimensions) if applicable_dimensions else None
    evaluated_rules = [result for result in results if result.evaluated_count > 0]
    total_evaluations = sum(result.evaluated_count for result in evaluated_rules)
    total_passed = sum(result.passed_count for result in evaluated_rules)
    rule_pass_percentage = total_passed / total_evaluations * 100 if total_evaluations else None
    possible = len(results) * row_count
    coverage = 100 * total_evaluations / possible if possible else None
    complete = bool(possible and total_evaluations == possible)
    if evaluated_rules and row_count:
        passing_all = pd.Series(True, index=evaluated_rules[0].pass_mask.index)
        for result in evaluated_rules:
            passing_all &= result.pass_mask.astype(bool)
        records_passing_all = int(passing_all.sum())
        failed_records = int((~passing_all).sum())
    else:
        records_passing_all = 0
        failed_records = 0
    return {
        "overall_score": overall,
        "comparable_overall_score": overall if complete else None,
        "evaluated_coverage_pct": coverage,
        "complete": complete,
        "dimensions": dimensions,
        "rule_pass_percentage": rule_pass_percentage,
        "records_passing_all_rules": records_passing_all if complete else None,
        "records_failing_at_least_one_rule": failed_records,
        "evaluated_rule_count": len(evaluated_rules),
        "not_evaluated_rule_count": sum(result.evaluated_count == 0 for result in results),
    }


def compare_quality(before: list[Any], after: list[Any], before_count: int, after_count: int) -> tuple[dict, dict]:
    """Suppress comparable scores when either side lacks a configured check."""
    left = calculate_quality_score(before, before_count)
    right = calculate_quality_score(after, after_count)
    def key(result):
        return (result.rule_id, result.rule_name, result.category, result.rule_type)
    if [key(r) for r in before] != [key(r) for r in after] or not (left["complete"] and right["complete"]):
        left["comparable_overall_score"] = right["comparable_overall_score"] = None
        for name in DIMENSION_CATEGORIES:
            left["dimensions"][name] = right["dimensions"][name] = None
    return left, right
