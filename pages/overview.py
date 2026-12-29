"""ATLAS operational overview."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.db import list_datasets


def render() -> None:
    datasets = list_datasets()
    total_records = sum(int(row["row_count"]) for row in datasets)
    total_fields = sum(int(row["column_count"]) for row in datasets)
    last_upload = datasets[0]["uploaded_at"] if datasets else "—"

    st.markdown('<div class="eyebrow">WORKSPACE OVERVIEW</div>', unsafe_allow_html=True)
    st.title("Data operations, in one place")
    st.caption("Bring source files into ATLAS, inspect their structure, and prepare them for a governed integration workflow.")

    first, second, third, fourth = st.columns(4)
    first.metric("Datasets", f"{len(datasets):,}", help="Source files currently registered in this local workspace.")
    second.metric("Source records", f"{total_records:,}")
    third.metric("Source fields", f"{total_fields:,}")
    fourth.metric("Latest upload", last_upload[:10] if datasets else "—")

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.subheader("Recent datasets")
        if datasets:
            table = pd.DataFrame([{
                "Dataset": row["original_filename"],
                "Source": "Sample" if row["source_kind"] == "sample" else "Uploaded",
                "Records": f"{int(row['row_count']):,}",
                "Fields": int(row["column_count"]),
                "Format": row["file_type"],
                "Added": row["uploaded_at"][:16].replace("T", " "),
            } for row in datasets[:8]])
            st.dataframe(table, hide_index=True, use_container_width=True)
        else:
            st.info("No datasets are registered yet. Open **Data Ingestion** to upload files or load the synthetic demo sources.")

    with right:
        st.subheader("Workflow")
        steps = [
            ("01", "Ingest", "Upload independent source files and preserve their originals."),
            ("02", "Profile", "Review schema, types, missing values, and duplicates."),
            ("03", "Map & clean", "Standardize source fields into a shared target structure."),
            ("04", "Validate", "Run explicit quality checks and inspect exceptions."),
        ]
        for number, name, detail in steps:
            st.markdown(
                f'<div class="workflow-step"><span class="step-number">{number}</span>'
                f'<div><strong>{name}</strong><div class="muted-text">{detail}</div></div></div>',
                unsafe_allow_html=True,
            )

