"""Anomaly detection and human review workflows."""

from __future__ import annotations

import json
import uuid

import pandas as pd
import plotly.express as px
import streamlit as st

from database import db
from modules.anomaly import detect_anomalies
from modules.ingestion import IngestionError
from modules.reporting import csv_bytes
from modules.workflow import dataset_versions, load_version, input_reference


def render() -> None:
    st.markdown('<div class="eyebrow">STATISTICAL REVIEW</div>', unsafe_allow_html=True)
    st.title("Anomaly detection")
    st.caption("Flag unusual numerical patterns for review. An anomaly is an investigation signal, not an automatic data error.")
    datasets = db.list_datasets()
    if not datasets:
        st.info("Upload a dataset in **Data Ingestion** before running anomaly detection.")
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
    choices = {row["version_id"]: row for row in versions}
    version_key = f"anomaly_input_{dataset_id}"
    if st.session_state.get(version_key) not in choices:
        st.session_state[version_key] = "source"
    version_id = st.selectbox("Dataset version", list(choices), format_func=lambda key: choices[key]["label"], key=version_key)
    try:
        frame = load_version(dataset_id, version_id)
    except (IngestionError, OSError, pd.errors.ParserError) as exc:
        st.error(str(exc))
        return
    numeric_columns = [column for column in frame.columns
                       if pd.to_numeric(frame[column], errors="coerce").notna().sum() >= 3]
    if not numeric_columns:
        st.warning("No columns contain enough numeric values for anomaly detection.")
        return

    method = st.selectbox("Detection method", ["IQR", "Z-Score", "Isolation Forest"], key="anomaly_method")
    columns = st.multiselect("Numerical columns", numeric_columns, default=numeric_columns[:1], key=f"anomaly_columns_{dataset_id}_{version_id}")
    parameters: dict = {}
    if method == "IQR":
        parameters["multiplier"] = st.slider("IQR multiplier", 0.5, 5.0, 1.5, 0.1, key="iqr_multiplier")
    elif method == "Z-Score":
        parameters["threshold"] = st.slider("Absolute Z-score threshold", 1.0, 6.0, 3.0, 0.1, key="zscore_threshold")
    else:
        parameters["contamination"] = st.slider("Expected outlier proportion", 0.001, 0.25, 0.02, 0.001, format="%.3f", key="iforest_contamination")
        parameters["n_estimators"] = st.slider("Isolation trees", 50, 500, 200, 25, key="iforest_trees")
        parameters["random_state"] = 42
        if len(columns) < 2:
            st.info("Isolation Forest can run with one field, but multiple numerical fields provide a more useful multivariate signal.")

    if st.button("Run anomaly detection", type="primary", disabled=not columns,
                 key=f"run_anomaly_{dataset_id}_{version_id}"):
        try:
            records = detect_anomalies(frame, method, columns, parameters)
            run_id = str(uuid.uuid4())
            unique_rows = len({record["row_number"] for record in records})
            db.record_processing_run(
                "anomaly_detection", dataset_id, unique_rows, "success",
                {"input_version_id": version_id, "method": method, "columns": columns,
                 "parameters": parameters, "anomaly_count": len(records), "flagged_rows": unique_rows}, run_id=run_id,
                inputs=[input_reference(version_id, dataset_id)], anomaly_records=records,
            )
            st.session_state.last_anomaly_run_id = run_id
            st.success(f"Flagged {len(records):,} unusual value(s) across {unique_rows:,} record(s). Run ID: {run_id}")
        except Exception as exc:
            st.error(f"Could not complete anomaly detection ({type(exc).__name__}).")

    last_run_id = st.session_state.get("last_anomaly_run_id")
    last_run = db.get_processing_run(last_run_id) if last_run_id else None
    if last_run and last_run["dataset_id"] == dataset_id:
        latest_details = json.loads(last_run["details_json"] or "{}")
        if latest_details.get("input_version_id") != version_id:
            st.info("The most recent anomaly run was performed on a different dataset version. Run detection for this version to review its findings.")
            return
        stored = db.list_anomaly_records(last_run_id)
        st.divider()
        st.subheader("Flagged records")
        details = latest_details
        metrics = st.columns(3)
        metrics[0].metric("Flagged values", f"{len(stored):,}")
        metrics[1].metric("Distinct records", f"{last_run['records_affected']:,}")
        metrics[2].metric("Method", details.get("method", "—"))
        if not stored:
            st.success("No records crossed the selected anomaly thresholds.")
        else:
            table = pd.DataFrame([{
                "Record identifier": item["record_identifier"],
                "Source row": item["value"].get("row_number"),
                "Column": item["column_name"],
                "Observed value": json.dumps(item["value"].get("value"), ensure_ascii=False),
                "Method": item["method"],
                "Review": item["review_status"].title(),
                "Classification": item["classification"] or "—",
                "Explanation": item["explanation"],
            } for item in stored])
            st.dataframe(table, hide_index=True, use_container_width=True, height=320)
            if st.download_button("Download anomaly report CSV", csv_bytes(table), "atlas_anomaly_report.csv", "text/csv",
                                  key=f"download_anomaly_report_{last_run_id}"):
                db.record_audit("anomaly_report_export", "success", len(table), dataset_id=dataset_id,
                                run_id=last_run_id, details={"format": "CSV"})

            plot_column = st.selectbox("Distribution field", details.get("columns", columns), key=f"anomaly_plot_column_{last_run_id}")
            numeric_values = pd.to_numeric(frame[plot_column], errors="coerce")
            flagged_rows = {int(item["value"].get("row_number")) for item in stored
                            if plot_column in item["column_name"].split(", ")}
            chart_frame = pd.DataFrame({
                "Record": range(1, len(frame) + 1),
                "Value": numeric_values,
                "Status": ["Flagged" if position in flagged_rows else "Within selected range" for position in range(1, len(frame) + 1)],
            }).dropna(subset=["Value"])
            chart = px.scatter(chart_frame, x="Record", y="Value", color="Status", color_discrete_map={
                "Flagged": "#e45756", "Within selected range": "#2878d0",
            }, hover_data=["Record", "Value", "Status"])
            chart.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="white", plot_bgcolor="white")
            st.plotly_chart(chart, use_container_width=True)

            st.markdown("#### Review a flagged record")
            pending = [item for item in stored if item["review_status"] != "reviewed"]
            if pending:
                anomaly_id = st.selectbox("Flagged item", [int(item["anomaly_record_id"]) for item in pending],
                                          format_func=lambda value: next(
                                              f"{item['record_identifier']} · {item['column_name']} · row {item['value'].get('row_number')}"
                                              for item in pending if item["anomaly_record_id"] == value),
                                          key=f"review_item_{last_run_id}")
                classification = st.radio("Classification", ["Actual anomaly", "Acceptable unusual observation"],
                                           horizontal=True, key=f"review_classification_{anomaly_id}")
                if st.button("Save review", key=f"save_review_{anomaly_id}"):
                    db.update_anomaly_review(anomaly_id, "reviewed", classification)
                    db.record_audit("anomaly_review", "success", 1, dataset_id=dataset_id,
                                    run_id=last_run_id, details={"anomaly_record_id": anomaly_id, "classification": classification})
                    st.rerun()
            else:
                st.success("All flagged records in this run have been reviewed.")
