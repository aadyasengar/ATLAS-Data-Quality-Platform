"""Interactive data profiling view."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from database.db import list_datasets
from modules.ingestion import IngestionError, load_dataset
from modules.profiler import column_profile, profile_dataframe
from modules.reporting import csv_bytes, excel_bytes
from database.db import record_audit


def render() -> None:
    st.markdown('<div class="eyebrow">DATA UNDERSTANDING</div>', unsafe_allow_html=True)
    st.title("Data profiler")
    st.caption("Inspect structure, missingness, duplicates, type distributions, and column-level patterns from the selected source.")
    datasets = list_datasets()
    if not datasets:
        st.info("Upload a dataset in **Data Ingestion** to start profiling.")
        return
    ids = [str(row["dataset_id"]) for row in datasets]
    labels = {str(row["dataset_id"]): f"{row['original_filename']} · {int(row['row_count']):,} rows" for row in datasets}
    current = st.session_state.get("selected_dataset_id")
    if current not in ids:
        current = ids[0]
        st.session_state.selected_dataset_id = current
    dataset_id = st.selectbox("Dataset to profile", ids, index=ids.index(current),
                              format_func=lambda key: labels[key], key="profiler_dataset_picker")
    record = next(row for row in datasets if row["dataset_id"] == dataset_id)
    try:
        frame = load_dataset(dataset_id)
    except IngestionError as exc:
        st.error(str(exc))
        return

    result = profile_dataframe(frame)
    metrics = st.columns(4)
    metrics[0].metric("Records", f"{result['row_count']:,}")
    metrics[1].metric("Columns", f"{result['column_count']:,}")
    metrics[2].metric("Missing values", f"{result['missing_values']:,}")
    metrics[3].metric("Duplicate rows", f"{result['duplicate_rows']:,}")
    st.caption(f"Source: **{record['original_filename']}** · Profile computed on demand; the saved original is unchanged.")
    profile_table = pd.DataFrame([{
        "Column": item["column"], "Type": item["dtype"], "Missing": item["missing"],
        "Missing %": round(item["missing_pct"], 2), "Distinct": item["unique"],
        "Invalid candidates": item["potential_invalid"],
        "Min": item["min"], "Max": item["max"], "Mean": item["mean"], "Median": item["median"],
    } for item in result["columns"]])

    left, right = st.columns([1.45, 1], gap="large")
    with left:
        st.subheader("Column profile")
        st.dataframe(profile_table, hide_index=True, use_container_width=True)

    with right:
        st.subheader("Missing values by column")
        missing = pd.DataFrame([{"Column": item["column"], "Missing": item["missing"]} for item in result["columns"]])
        missing = missing.sort_values("Missing", ascending=True)
        fig = px.bar(missing, x="Missing", y="Column", orientation="h", color="Missing",
                     color_continuous_scale=["#74c69d", "#f6bd60", "#e76f51"])
        fig.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False,
                          plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns([1, 1], gap="large")
    with col_a:
        st.subheader("Data type distribution")
        dtype_frame = pd.DataFrame([{"Type": key, "Columns": value} for key, value in result["dtype_counts"].items()])
        if not dtype_frame.empty:
            chart = px.pie(dtype_frame, names="Type", values="Columns", hole=0.62,
                           color_discrete_sequence=["#2878d0", "#2a9d8f", "#f4a261", "#778da9", "#c77dff"])
            chart.update_layout(height=310, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="white")
            st.plotly_chart(chart, use_container_width=True)
        else:
            st.info("No columns are available in this dataset.")
    with col_b:
        st.subheader("Inspect a column")
        if frame.columns.empty:
            st.info("No fields are available to inspect.")
        else:
            selected_column = st.selectbox("Column", list(frame.columns), key=f"profile_column_{dataset_id}")
            focused = column_profile(frame, selected_column)
            st.write(f"**{focused['column']}** · `{focused['dtype']}`")
            detail = st.columns(3)
            detail[0].metric("Unique values", f"{focused['unique']:,}")
            detail[1].metric("Missing", f"{focused['missing']:,} ({focused['missing_pct']:.1f}%)")
            detail[2].metric("Invalid candidates", f"{focused['potential_invalid']:,}")
            if focused["value_counts"]:
                values = pd.DataFrame(focused["value_counts"])
                values.columns = ["Value", "Count"]
                st.dataframe(values, hide_index=True, use_container_width=True, height=230)
            elif focused["mean"] is not None:
                st.caption(f"Range {focused['min']:,.4g} to {focused['max']:,.4g} · median {focused['median']:,.4g}")

    export_col1, export_col2 = st.columns(2)
    with export_col1:
        if st.download_button("Download profile CSV", csv_bytes(profile_table), "atlas_data_profile.csv", "text/csv",
                              key=f"profile_csv_{dataset_id}"):
            record_audit("data_profile_export", "success", len(profile_table), dataset_id=dataset_id,
                         details={"format": "CSV"})
    with export_col2:
        if st.download_button("Download profile Excel", excel_bytes({"Data_Profile": profile_table}),
                              "atlas_data_profile.xlsx",
                              "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                              key=f"profile_xlsx_{dataset_id}"):
            record_audit("data_profile_export", "success", len(profile_table), dataset_id=dataset_id,
                         details={"format": "XLSX"})
