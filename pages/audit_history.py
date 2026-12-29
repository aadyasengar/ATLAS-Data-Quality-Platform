"""SQLite-backed processing and audit history."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from database import db
from modules.reporting import csv_bytes


def render() -> None:
    st.markdown('<div class="eyebrow">TRACEABILITY</div>', unsafe_allow_html=True)
    st.title("Audit history")
    st.caption("Inspect uploads, processing runs, reviews, and exports recorded in the local SQLite workspace.")
    datasets = db.list_datasets()
    audits = db.get_audit_logs(limit=1000)
    runs = db.list_processing_runs(limit=1000)
    metrics = st.columns(4)
    metrics[0].metric("Audit events", f"{len(audits):,}")
    metrics[1].metric("Processing runs", f"{len(runs):,}")
    metrics[2].metric("Successful runs", f"{sum(row['status'] == 'success' for row in runs):,}")
    metrics[3].metric("Registered datasets", f"{len(datasets):,}")

    event_frame = pd.DataFrame([{
        "Timestamp (UTC)": row["timestamp"],
        "Operation": row["operation"].replace("_", " ").title(),
        "Dataset": row["original_filename"] or json.loads(row["details_json"] or "{}").get("filename") or (row["dataset_id"] or "—"),
        "Run ID": row["run_id"] or "—",
        "Records affected": row["records_affected"],
        "Status": row["status"].title(),
    } for row in audits])
    if event_frame.empty:
        st.info("No audit events yet. Upload a dataset or run a workflow to create history.")
    else:
        filter_cols = st.columns(3)
        operation_filter = filter_cols[0].selectbox("Operation", ["All"] + sorted(event_frame["Operation"].unique().tolist()), key="audit_operation_filter")
        status_filter = filter_cols[1].selectbox("Status", ["All"] + sorted(event_frame["Status"].unique().tolist()), key="audit_status_filter")
        dataset_options = ["All"] + sorted(event_frame["Dataset"].astype(str).unique().tolist())
        dataset_filter = filter_cols[2].selectbox("Dataset", dataset_options, key="audit_dataset_filter")
        filtered = event_frame
        if operation_filter != "All":
            filtered = filtered.loc[filtered["Operation"] == operation_filter]
        if status_filter != "All":
            filtered = filtered.loc[filtered["Status"] == status_filter]
        if dataset_filter != "All":
            filtered = filtered.loc[filtered["Dataset"].astype(str) == dataset_filter]
        st.dataframe(filtered, hide_index=True, use_container_width=True, height=380)
        if st.download_button("Download audit history CSV", csv_bytes(filtered), "atlas_audit_history.csv", "text/csv", key="download_audit_history"):
            db.record_audit("audit_history_export", "success", len(filtered), details={"format": "CSV"})

    st.divider()
    st.subheader("Processing runs")
    if not runs:
        st.info("Processing runs appear here after mapping, cleaning, validation, or anomaly detection.")
        return
    run_frame = pd.DataFrame([{
        "Run ID": row["run_id"],
        "Dataset": row["original_filename"] or row["dataset_id"] or "—",
        "Operation": row["operation"].replace("_", " ").title(),
        "Started (UTC)": row["started_at"],
        "Status": row["status"].title(),
        "Records affected": row["records_affected"],
    } for row in runs])
    st.dataframe(run_frame, hide_index=True, use_container_width=True, height=300)
    run_ids = [row["run_id"] for row in runs]
    selected_run_id = st.selectbox("Inspect run details", run_ids,
                                   format_func=lambda key: next(f"{row['operation'].replace('_', ' ').title()} · {row['run_id']}" for row in runs if row["run_id"] == key),
                                   key="audit_run_detail_picker")
    selected = next(row for row in runs if row["run_id"] == selected_run_id)
    try:
        st.json(json.loads(selected["details_json"] or "{}"), expanded=False)
    except json.JSONDecodeError:
        st.code(selected["details_json"])
