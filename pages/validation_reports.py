"""Before/after validation, investigation, and report export."""

from __future__ import annotations

import json
import re
import uuid

import pandas as pd
import plotly.express as px
import streamlit as st

from database import db
from modules.profiler import profile_dataframe
from modules.quality_score import calculate_quality_score, compare_quality
from modules.reporting import csv_bytes, excel_bytes
from modules.validation import evaluate_rules
from modules.workflow import dataset_versions, load_version, aligned_originals, mapping_ancestor, quality_context, input_reference


def _business_duplicate_count(frame: pd.DataFrame) -> int:
    key = next((name for name in ["customer_id", "cust_id", "user_id", "id", "transaction_id"] if name in frame.columns), None)
    return int(frame[key].duplicated(keep="first").sum()) if key else int(frame.duplicated().sum())


def _reference_frames(rules: list[dict]) -> dict[str, pd.DataFrame]:
    output = {}
    for rule in rules:
        config = json.loads(rule["configuration_json"] or "{}")
        reference_id = config.get("reference_dataset_id")
        if reference_id and str(reference_id) not in output:
            try:
                output[str(reference_id)] = load_version(str(reference_id), "source")
            except Exception:
                pass
    return output


def _evaluate(frame: pd.DataFrame, rules: list[dict], references: dict[str, pd.DataFrame]):
    results = evaluate_rules(frame, rules, references)
    score = calculate_quality_score(results, len(frame))
    all_failures = set()
    validity_failures = set()
    for result in results:
        if result.pass_mask is None:
            continue
        failed = set(result.pass_mask.index[~result.pass_mask].tolist())
        all_failures.update(failed)
        if result.category.casefold() == "validity":
            validity_failures.update(failed)
    return results, score, all_failures, validity_failures


def _find_mapping_run(dataset_id: str, version_id: str):
    return mapping_ancestor(version_id)


def _latest_anomalies(dataset_id: str, version_id: str):
    for run in db.list_dataset_runs(dataset_id):
        if run["operation"] != "anomaly_detection":
            continue
        details = json.loads(run["details_json"] or "{}")
        if details.get("input_version_id") == version_id:
            return run, db.list_anomaly_records(run["run_id"])
    return None, []


def _profile_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = profile_dataframe(frame)
    return pd.DataFrame([{
        "Column": item["column"], "Type": item["dtype"], "Missing": item["missing"],
        "Missing %": item["missing_pct"], "Distinct": item["unique"],
        "Potential invalid": item["potential_invalid"], "Minimum": item["min"], "Maximum": item["max"],
        "Mean": item["mean"], "Median": item["median"],
    } for item in result["columns"]])


def render() -> None:
    st.markdown('<div class="eyebrow">OUTCOMES & EVIDENCE</div>', unsafe_allow_html=True)
    st.title("Validation & reports")
    st.caption("Compare the untouched source with a selected processed version, inspect unresolved checks, and export evidence from actual runs.")
    datasets = db.list_datasets()
    if not datasets:
        st.info("Upload a dataset in **Data Ingestion** to begin validation.")
        return
    ids = [str(row["dataset_id"]) for row in datasets]
    current = st.session_state.get("selected_dataset_id")
    if current not in ids:
        current = ids[0]
        st.session_state.selected_dataset_id = current
    dataset_id = st.selectbox("Source dataset", ids, index=ids.index(current),
                              format_func=lambda key: next(row["original_filename"] for row in datasets if row["dataset_id"] == key),
                              key="selected_dataset_id")
    versions = dataset_versions(dataset_id)
    choices = {item["version_id"]: item for item in versions}
    final_key = f"validation_final_version_{dataset_id}"
    if st.session_state.get(final_key) not in choices:
        st.session_state[final_key] = versions[1]["version_id"] if len(versions) > 1 else "source"
    final_version_id = st.selectbox("Final processed version", list(choices),
                                    format_func=lambda key: choices[key]["label"], key=final_key)
    try:
        original = aligned_originals(dataset_id, final_version_id)
        final = load_version(dataset_id, final_version_id)
    except Exception as exc:
        st.error(f"Could not load the selected source version ({type(exc).__name__}).")
        return

    rules, _ = quality_context(dataset_id, final_version_id,
                               [rule for rule in db.list_quality_rules() if bool(rule["enabled"])])
    references = _reference_frames(rules)
    before_results, before_score, before_failures, before_invalid = _evaluate(original, rules, references)
    after_results, after_score, after_failures, after_invalid = _evaluate(final, rules, references)
    before_score, after_score = compare_quality(before_results, after_results, len(original), len(final))
    before_profile = profile_dataframe(original)
    after_profile = profile_dataframe(final)
    mapping_run, mapping_details = _find_mapping_run(dataset_id, final_version_id)
    anomaly_run, anomalies = _latest_anomalies(dataset_id, final_version_id)

    if final_version_id == "source":
        st.warning("No processed output is selected. The comparison below shows the source state; process a mapped or cleaned output to compare before and after.")
    dimensions = ["Completeness", "Uniqueness", "Validity", "Consistency"]
    st.subheader("Before and after")
    st.caption("Original fields are aligned to target names without applying transformations. Combined outputs include all source datasets.")
    count_chart_rows = []
    for name, profile, score, duplicate_count, failed_count in [
        ("Original", before_profile, before_score, _business_duplicate_count(original), len(before_failures)),
        ("Final", after_profile, after_score, _business_duplicate_count(final), len(after_failures)),
    ]:
        count_chart_rows.extend([
            {"State": name, "Measure": "Records", "Value": len(original) if name == "Original" else len(final)},
            {"State": name, "Measure": "Duplicate records", "Value": duplicate_count},
            {"State": name, "Measure": "Missing values", "Value": profile["missing_values"]},
        ])

    before_cols = st.columns(2)
    for col, label, frame, profile, score, duplicates, invalids, failed in [
        (before_cols[0], "Original source", original, before_profile, before_score,
         _business_duplicate_count(original), before_invalid, before_failures),
        (before_cols[1], "Final processed", final, after_profile, after_score,
         _business_duplicate_count(final), after_invalid, after_failures),
    ]:
        with col:
            st.markdown(f"#### {label}")
            metrics = st.columns(3)
            metrics[0].metric("Records", f"{len(frame):,}")
            metrics[1].metric("Duplicates", f"{duplicates:,}")
            metrics[2].metric("Missing values", f"{profile['missing_values']:,}")
            metrics2 = st.columns(3)
            metrics2[0].metric("Quality score", "Not evaluated" if score["comparable_overall_score"] is None else f"{score['comparable_overall_score']:.1f}%")
            metrics2[1].metric("Invalid records", "Not evaluated" if not any(r.category.casefold() == "validity" and r.pass_mask is not None for r in (before_results if label == "Original source" else after_results)) else f"{len(invalids):,}")
            metrics2[2].metric("Records with rule failures", "Not evaluated" if not score["evaluated_rule_count"] else f"{len(failed):,}")
            coverage = score["evaluated_coverage_pct"]
            st.caption("Evaluated coverage · " + ("Not evaluated" if coverage is None else f"{coverage:.1f}%"))

    if len(count_chart_rows) >= 2:
        chart = px.bar(pd.DataFrame(count_chart_rows), x="Measure", y="Value", color="State", barmode="group",
                       color_discrete_map={"Original": "#8b98a9", "Final": "#2878d0"})
        chart.update_layout(height=360, margin=dict(l=10, r=10, t=15, b=10), paper_bgcolor="white", plot_bgcolor="white")
        st.plotly_chart(chart, use_container_width=True)
    quality_chart_rows = []
    for state, score in [("Original", before_score), ("Final", after_score)]:
        quality_chart_rows.extend({"State": state, "Dimension": name, "Score": value}
                                  for name, value in score["dimensions"].items() if value is not None)
    if quality_chart_rows:
        quality_chart = px.bar(pd.DataFrame(quality_chart_rows), x="Dimension", y="Score", color="State", barmode="group",
                               color_discrete_map={"Original": "#8b98a9", "Final": "#2878d0"}, range_y=[0, 100])
        quality_chart.update_layout(height=330, margin=dict(l=10, r=10, t=15, b=10), paper_bgcolor="white", plot_bgcolor="white",
                                   yaxis_title="Data quality score (%)")
        st.plotly_chart(quality_chart, use_container_width=True)

    st.subheader("Validation status")
    if not rules:
        st.info("No enabled quality rules are configured. Add and enable rules in **Quality Rules**; quality scores remain not evaluated until checks run.")
    else:
        status_rows = []
        for result in after_results:
            status_rows.append({
                "Rule": result.rule_name, "Category": result.category, "Evaluated": result.evaluated_count,
                "Passed": result.passed_count, "Failed": result.failed_count,
                "Pass %": None if result.pass_percentage is None else round(result.pass_percentage, 2),
                "Status": "Not evaluated" if result.evaluated_count == 0 else ("Passed" if result.failed_count == 0 else "Failed"),
                "Explanation": result.explanation,
            })
        st.dataframe(pd.DataFrame(status_rows), hide_index=True, use_container_width=True)

    mapping_rate = mapping_details.get("mapping_success_rate")
    failed_transformations = mapping_details.get("conversion_failure_count")
    pass_count = after_score.get("records_passing_all_rules")
    investigation_rows = set(after_failures)
    for anomaly in anomalies:
        row_number = anomaly["value"].get("row_number")
        if row_number is not None:
            investigation_rows.add(int(row_number) - 1)
    investigation_count = len(investigation_rows)
    summary_cols = st.columns(5)
    summary_cols[0].metric("Mapping coverage", "Not evaluated" if mapping_rate is None else f"{mapping_rate:.1f}%")
    summary_cols[1].metric("Failed transformations", "Not evaluated" if failed_transformations is None else f"{failed_transformations:,}")
    summary_cols[2].metric("Passing records", "Not evaluated" if pass_count is None else f"{pass_count:,}")
    summary_cols[3].metric("Needs investigation", "Not evaluated" if not rules and not anomaly_run else f"{investigation_count:,}")
    summary_cols[4].metric("Flagged anomalies", "Not evaluated" if anomaly_run is None else f"{anomaly_run['records_affected']:,}")

    if after_failures:
        st.markdown("#### Records requiring investigation")
        failure_rows = []
        for result in after_results:
            for failure in result.failed_records:
                failure_rows.append({"Rule": result.rule_name, **failure})
        st.dataframe(pd.DataFrame(failure_rows), hide_index=True, use_container_width=True, height=300)
    if anomalies:
        with st.expander("Anomaly review records", expanded=False):
            st.dataframe(pd.DataFrame([{
                "Record": item["record_identifier"], "Column": item["column_name"],
                "Value": json.dumps(item["value"].get("value")), "Method": item["method"],
                "Review": item["review_status"].title(), "Classification": item["classification"] or "—",
                "Explanation": item["explanation"],
            } for item in anomalies]), hide_index=True, use_container_width=True)

    if rules and st.button("Save validation run", type="primary", key=f"save_validation_{dataset_id}_{final_version_id}"):
        run_id = str(uuid.uuid4())
        serialized = [result.as_dict() for result in after_results]
        details = {
            "input_version_id": final_version_id,
            "quality_score": after_score,
            "records_passing_all_rules": after_score["records_passing_all_rules"],
            "records_failing_at_least_one_rule": len(after_failures),
            "rule_results": [{key: value for key, value in result.items() if key != "failed_records"} for result in serialized],
        }
        try:
            db.record_processing_run("quality_validation", dataset_id, len(after_failures), "success", details,
                                     run_id=run_id, inputs=[input_reference(final_version_id, dataset_id)],
                                     validation_results=serialized)
            st.success(f"Validation run saved: {run_id}")
        except Exception as exc:
            st.error(f"Could not save validation results ({type(exc).__name__}).")

    with st.expander("Export reports", expanded=True):
        dataset_name = next(row["original_filename"] for row in datasets if row["dataset_id"] == dataset_id)
        base_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", dataset_name.rsplit(".", 1)[0]).strip("_") or "atlas_dataset"
        profile_report = _profile_frame(final)
        mapping_rows = []
        if mapping_details.get("source_mappings"):
            for source_mapping in mapping_details["source_mappings"]:
                for target_name, config in source_mapping.get("mapping", {}).items():
                    mapping_rows.append({"Source dataset": source_mapping["dataset_name"],
                                         "Source field": config.get("source_column"), "Target field": target_name,
                                         "Transformation": config.get("transformation"),
                                         "Configuration": json.dumps(config.get("configuration", {}), ensure_ascii=False)})
        else:
            for target_name, config in mapping_details.get("mapping", {}).items():
                mapping_rows.append({"Source dataset": "", "Source field": config.get("source_column"), "Target field": target_name,
                                     "Transformation": config.get("transformation"),
                                     "Configuration": json.dumps(config.get("configuration", {}), ensure_ascii=False)})
        quality_report = pd.DataFrame([{
            "State": state, "Rule": result.rule_name, "Category": result.category,
            "Evaluated": result.evaluated_count, "Passed": result.passed_count, "Failed": result.failed_count,
            "Pass %": result.pass_percentage, "Status": "Not evaluated" if result.evaluated_count == 0 else ("Passed" if not result.failed_count else "Failed"),
            "Explanation": result.explanation,
        } for state, collection in [("Original", before_results), ("Final", after_results)] for result in collection])
        failed_report = pd.DataFrame([
            {"State": state, "Rule": result.rule_name, "Category": result.category, **failure}
            for state, collection in [("Original", before_results), ("Final", after_results)]
            for result in collection for failure in result.failed_records
        ])
        anomaly_report = pd.DataFrame([{
            "Record identifier": item["record_identifier"],
            "Row": item["value"].get("row_number"), "Column": item["column_name"],
            "Value": json.dumps(item["value"].get("value"), ensure_ascii=False), "Method": item["method"],
            "Review status": item["review_status"], "Classification": item["classification"],
            "Explanation": item["explanation"],
        } for item in anomalies])
        if mapping_details.get("source_mappings"):
            transformation_failures = pd.DataFrame([
                {"Source dataset": source_mapping["dataset_name"], **failure}
                for source_mapping in mapping_details["source_mappings"]
                for failure in source_mapping.get("conversion_failures", [])
            ])
        else:
            transformation_failures = pd.DataFrame(mapping_details.get("conversion_failures", []))
        audit_report = pd.DataFrame([{
            "Run ID": run["run_id"], "Operation": run["operation"], "Status": run["status"],
            "Started": run["started_at"], "Records affected": run["records_affected"],
        } for run in db.list_processing_runs(dataset_id, limit=100)])
        validation_summary = pd.DataFrame([
            {"Metric": "Records", "Original": len(original), "Final": len(final)},
            {"Metric": "Duplicate records", "Original": _business_duplicate_count(original), "Final": _business_duplicate_count(final)},
            {"Metric": "Missing values", "Original": before_profile["missing_values"], "Final": after_profile["missing_values"]},
            {"Metric": "Invalid records", "Original": len(before_invalid) if any(r.category.casefold() == "validity" and r.pass_mask is not None for r in before_results) else None,
             "Final": len(after_invalid) if any(r.category.casefold() == "validity" and r.pass_mask is not None for r in after_results) else None},
            {"Metric": "Data quality score (%)", "Original": before_score["comparable_overall_score"], "Final": after_score["comparable_overall_score"]},
            {"Metric": "Evaluated coverage (%)", "Original": before_score["evaluated_coverage_pct"], "Final": after_score["evaluated_coverage_pct"]},
            {"Metric": "Mapping success rate (%)", "Original": None, "Final": mapping_rate},
            {"Metric": "Failed transformations", "Original": None, "Final": failed_transformations},
            {"Metric": "Records passing all enabled rules", "Original": before_score["records_passing_all_rules"],
             "Final": after_score["records_passing_all_rules"]},
            {"Metric": "Flagged anomaly records", "Original": None, "Final": anomaly_run["records_affected"] if anomaly_run else None},
        ])
        workbook = excel_bytes({
            "Cleaned_Data": final,
            "Data_Profile": profile_report,
            "Field_Mapping": pd.DataFrame(mapping_rows),
            "Quality_Checks": quality_report,
            "Failed_Records": failed_report,
            "Anomalies": anomaly_report,
            "Audit_Summary": audit_report,
            "Validation_Summary": validation_summary,
            "Transformation_Failures": transformation_failures,
        })
        profile_bytes = csv_bytes(profile_report)
        quality_csv = csv_bytes(quality_report)
        anomaly_csv = csv_bytes(anomaly_report)
        audit_csv = csv_bytes(audit_report)
        btn1, btn2, btn3, btn4 = st.columns(4)
        with btn1:
            if st.download_button("Download CSV dataset", csv_bytes(final), f"{base_name}_processed.csv", "text/csv", key=f"download_csv_{dataset_id}_{final_version_id}"):
                db.record_audit("processed_dataset_export", "success", len(final), dataset_id=dataset_id,
                                details={"format": "CSV", "version_id": final_version_id})
        with btn2:
            if st.download_button("Download Excel dataset", excel_bytes({"Processed_Data": final}), f"{base_name}_processed.xlsx",
                                  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"download_xlsx_{dataset_id}_{final_version_id}"):
                db.record_audit("processed_dataset_export", "success", len(final), dataset_id=dataset_id,
                                details={"format": "XLSX", "version_id": final_version_id})
        with btn3:
            if st.download_button("Download quality checks CSV", quality_csv, f"{base_name}_quality_checks.csv", "text/csv", key=f"download_quality_csv_{dataset_id}_{final_version_id}"):
                db.record_audit("quality_checks_export", "success", len(quality_report), dataset_id=dataset_id,
                                details={"format": "CSV", "version_id": final_version_id})
        with btn4:
            if st.download_button("Download quality workbook", workbook, f"{base_name}_atlas_quality_report.xlsx",
                                  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"download_report_{dataset_id}_{final_version_id}"):
                db.record_audit("quality_report_export", "success", len(final), dataset_id=dataset_id,
                                details={"format": "XLSX", "version_id": final_version_id})
        additional = st.columns(3)
        with additional[0]:
            if st.download_button("Download data profile CSV", profile_bytes, f"{base_name}_data_profile.csv", "text/csv", key=f"download_profile_{dataset_id}_{final_version_id}"):
                db.record_audit("data_profile_export", "success", len(profile_report), dataset_id=dataset_id,
                                details={"format": "CSV", "version_id": final_version_id})
        with additional[1]:
            if st.download_button("Download anomaly report CSV", anomaly_csv, f"{base_name}_anomalies.csv", "text/csv", key=f"download_anomalies_{dataset_id}_{final_version_id}"):
                db.record_audit("anomaly_report_export", "success", len(anomaly_report), dataset_id=dataset_id,
                                details={"format": "CSV", "version_id": final_version_id})
        with additional[2]:
            if st.download_button("Download processing summary CSV", audit_csv, f"{base_name}_processing_summary.csv", "text/csv", key=f"download_audit_{dataset_id}_{final_version_id}"):
                db.record_audit("processing_summary_export", "success", len(audit_report), dataset_id=dataset_id,
                                details={"format": "CSV", "version_id": final_version_id})
