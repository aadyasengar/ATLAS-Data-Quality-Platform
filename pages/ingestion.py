"""Local dataset upload, sample import, and source preview."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from database.db import get_source_fields, list_datasets
from database import db
from modules.deletion import CleanupPendingError
from modules.ingestion import IngestionError, import_sample_datasets, load_dataset, register_dataset, remove_dataset


def _dataset_table(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame([{
        "File name": row["original_filename"],
        "Type": "Sample" if row["source_kind"] == "sample" else "Upload",
        "Format": row["file_type"],
        "Records": int(row["row_count"]),
        "Columns": int(row["column_count"]),
        "Size": f"{int(row['size_bytes']) / (1024 * 1024):.2f} MB",
        "Uploaded": str(row["uploaded_at"])[:16].replace("T", " "),
    } for row in rows])


def render() -> None:
    st.markdown('<div class="eyebrow">SOURCE MANAGEMENT</div>', unsafe_allow_html=True)
    st.title("Data ingestion")
    st.caption("Upload CSV or Excel files as independent source datasets. ATLAS stores an untouched copy of every accepted file.")

    upload_col, sample_col = st.columns([1.4, 1], gap="large")
    with upload_col:
        st.subheader("Upload source files")
        st.caption("CSV, XLSX, and XLS · up to 100 MB per file")
        if "upload_widget_version" not in st.session_state:
            st.session_state.upload_widget_version = 0
        uploaded = st.file_uploader(
            "Choose one or more files", type=["csv", "xlsx", "xls"], accept_multiple_files=True,
            key=f"atlas_upload_{st.session_state.upload_widget_version}",
        )
        for message in st.session_state.pop("upload_errors", []):
            st.error(message)
        if st.button("Add selected files", type="primary", disabled=not uploaded, key="add_uploaded_datasets"):
            successes = 0
            errors = []
            for file in uploaded or []:
                try:
                    register_dataset(file.name, file.getvalue())
                    successes += 1
                except IngestionError as exc:
                    errors.append(f"{file.name}: {exc}")
                except Exception as exc:
                    errors.append(f"{file.name}: The dataset could not be saved ({type(exc).__name__}).")
            for message in errors:
                st.error(message)
            if successes:
                st.session_state.upload_errors = errors
                st.success(f"Added {successes} dataset{'s' if successes != 1 else ''}. Original source files are preserved.")
                st.session_state.upload_widget_version += 1
                st.rerun()

    with sample_col:
        st.subheader("Demo sources")
        st.markdown("Load three reproducible 5,000-record customer datasets with shared identifiers and intentional quality issues.")
        if st.button("Load sample datasets", key="load_sample_datasets"):
            try:
                loaded = import_sample_datasets()
                if loaded:
                    st.success(f"Added {len(loaded)} sample dataset{'s' if len(loaded) != 1 else ''}.")
                    st.rerun()
                else:
                    st.info("The bundled sample datasets are already loaded.")
            except Exception as exc:
                st.error(f"Could not load the sample datasets ({type(exc).__name__}).")

    datasets = list_datasets()
    st.divider()
    st.subheader("Registered datasets")
    if not datasets:
        st.info("No source datasets yet. Upload files above or load the synthetic sample set.")
        return

    st.dataframe(_dataset_table(datasets), hide_index=True, use_container_width=True)
    labels = {
        row["dataset_id"]: f"{row['original_filename']} · {int(row['row_count']):,} rows × {int(row['column_count'])} cols · {row['file_type']}"
        for row in datasets
    }
    valid_ids = [str(row["dataset_id"]) for row in datasets]
    selected_id = st.session_state.get("selected_dataset_id")
    if selected_id not in valid_ids:
        selected_id = valid_ids[0]
        st.session_state.selected_dataset_id = selected_id
    selected_id = st.selectbox(
        "Active source dataset", options=valid_ids, index=valid_ids.index(selected_id),
        format_func=lambda dataset_id: labels[dataset_id], key="selected_dataset_id",
        help="This is the shared active dataset selection for downstream ATLAS workflows.",
    )
    record = next(row for row in datasets if row["dataset_id"] == selected_id)

    summary = st.columns(4)
    summary[0].metric("Records", f"{int(record['row_count']):,}")
    summary[1].metric("Columns", f"{int(record['column_count']):,}")
    summary[2].metric("File type", str(record["file_type"]))
    summary[3].metric("File size", f"{int(record['size_bytes']) / (1024 * 1024):.2f} MB")
    st.caption(f"Dataset ID: `{selected_id}`")

    try:
        frame = load_dataset(selected_id)
        st.markdown("#### Source preview · first 100 records")
        if frame.empty:
            st.warning("This file has column headers but no data records.")
        st.dataframe(frame.head(100), hide_index=True, use_container_width=True, height=360)
        fields = get_source_fields(selected_id)
        with st.expander("Column names and inferred types", expanded=False):
            st.dataframe(pd.DataFrame([{
                "Position": int(field["ordinal_position"]),
                "Column": field["field_name"],
                "Inferred type": field["inferred_type"],
            } for field in fields]), hide_index=True, use_container_width=True)
    except IngestionError as exc:
        st.error(str(exc))

    st.divider()
    st.markdown("#### Remove dataset")
    try:
        plan = db.dataset_deletion_preview(selected_id)
    except ValueError as exc:
        st.warning(str(exc))
        return
    st.caption(f"Permanently removes this source and {len(plan['run_ids']) if plan else 0} dependent run(s), including combined outputs. Other source files are retained. A minimal deletion audit entry remains.")
    confirm_key = f"confirm_remove_{selected_id}"
    confirmed = st.checkbox("I confirm permanent deletion of this source and all dependent runs", key=confirm_key)
    if st.button("Remove selected dataset", disabled=not confirmed, key=f"remove_{selected_id}"):
        try:
            remove_dataset(selected_id)
            st.success("Dataset removed.")
            st.rerun()
        except CleanupPendingError:
            st.warning("Deletion or restoration requires file cleanup. The recovery journal has been retained.")
        except Exception as exc:
            st.error(f"Could not remove the dataset ({type(exc).__name__}).")
