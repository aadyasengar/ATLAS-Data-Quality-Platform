"""Preview-first data cleaning operations."""

from __future__ import annotations

import hashlib
import json
import uuid

import pandas as pd
import streamlit as st

from database import db
from modules.cleaning import duplicate_preview, missing_value_proposal, standardization_proposal, value_mapping_proposal
from modules.ingestion import IngestionError
from modules.storage import save_output_run
from modules.workflow import dataset_versions, load_version, input_reference


STANDARDIZATIONS = ["TRIM", "PROPER CASE", "UPPERCASE", "LOWERCASE", "WHITESPACE CLEANUP",
                    "EMAIL NORMALIZATION", "PHONE NORMALIZATION", "DATE STANDARDIZATION"]


def _read_mapping(text: str) -> dict:
    data = json.loads(text or "{}")
    if not isinstance(data, dict):
        raise ValueError("The mapping table must be a JSON object of source values to standard values.")
    return data


def render() -> None:
    st.markdown('<div class="eyebrow">CONTROLLED TRANSFORMATIONS</div>', unsafe_allow_html=True)
    st.title("Cleaning studio")
    st.caption("Every operation starts with a before/after preview. Source files stay unchanged; approved results are saved as new processing runs.")

    message = st.session_state.pop("last_cleaning_message", None)
    if message:
        st.success(message)
    datasets = db.list_datasets()
    if not datasets:
        st.info("Upload a dataset in **Data Ingestion** before creating a cleaned output.")
        return
    ids = [str(row["dataset_id"]) for row in datasets]
    current = st.session_state.get("selected_dataset_id")
    if current not in ids:
        current = ids[0]
        st.session_state.selected_dataset_id = current
    dataset_id = st.selectbox("Source dataset", ids, index=ids.index(current),
                              format_func=lambda key: next(row["original_filename"] for row in datasets if row["dataset_id"] == key),
                              key="selected_dataset_id")
    dataset = next(row for row in datasets if row["dataset_id"] == dataset_id)
    try:
        versions = dataset_versions(dataset_id)
    except IngestionError as exc:
        st.error(str(exc))
        return
    choices = {item["version_id"]: item for item in versions}
    input_key = f"cleaning_input_{dataset_id}"
    if st.session_state.get(input_key) not in choices:
        st.session_state[input_key] = "source"
    input_run = st.selectbox("Dataset to clean", list(choices),
                             format_func=lambda key: choices[key]["label"], key=input_key)
    label = choices[input_run]["label"]
    parent_run_id = choices[input_run]["parent_run_id"]
    try:
        frame = load_version(dataset_id, input_run)
    except (IngestionError, OSError, pd.errors.ParserError) as exc:
        st.error(str(exc))
        return
    st.caption(f"Working copy: **{label}** · {len(frame):,} rows × {len(frame.columns)} columns")

    operation = st.selectbox("Cleaning operation", [
        "Duplicate detection", "Missing value management", "Format standardization", "Value mapping",
    ], key="cleaning_operation")
    config: dict = {"operation": operation, "input_run_id": input_run}

    try:
        if operation == "Duplicate detection":
            key_columns = st.multiselect("Business key columns (leave empty to detect fully duplicate rows)", list(frame.columns), key="duplicate_keys")
            keep = st.radio("Retain record", ["first", "last"], horizontal=True, key="duplicate_keep")
            proposal = duplicate_preview(frame, key_columns or None, keep)
            config.update({"key_columns": key_columns, "keep": keep})
            st.caption("Duplicate rows are identified but are only removed after you approve this preview.")
        elif operation == "Missing value management":
            column = st.selectbox("Column", list(frame.columns), key="missing_column")
            is_numeric = pd.api.types.is_numeric_dtype(frame[column])
            strategies = ["Leave unchanged", "Replace with value", "Mode", "Drop rows"]
            if is_numeric:
                strategies[2:2] = ["Mean", "Median"]
            strategy = st.selectbox("Action", strategies, key="missing_strategy")
            custom_value = None
            if strategy == "Replace with value":
                custom_value = st.text_input("Replacement value", key="missing_replacement")
            proposal = missing_value_proposal(frame, column, strategy, custom_value)
            config.update({"column": column, "strategy": strategy, "custom_value": custom_value})
        elif operation == "Format standardization":
            column = st.selectbox("Column", list(frame.columns), key="format_column")
            standardization = st.selectbox("Standardization", STANDARDIZATIONS, key="standardization_operation")
            options: dict = {}
            if standardization == "DATE STANDARDIZATION":
                input_format = st.selectbox("Input format", ["Auto-detect", "YYYY-MM-DD", "DD/MM/YYYY", "MM/DD/YYYY"], key="clean_date_input")
                formats = ["YYYY-MM-DD", "DD/MM/YYYY", "MM/DD/YYYY"]
                preferred = db.get_setting("default_date_format", "YYYY-MM-DD")
                output_format = st.selectbox("Output format", formats,
                                             index=formats.index(preferred) if preferred in formats else 0,
                                             key="clean_date_output")
                options["input_format"] = None if input_format == "Auto-detect" else input_format
                options["output_format"] = output_format
            proposal = standardization_proposal(frame, column, standardization, options)
            config.update({"column": column, "standardization": standardization, **options})
        else:
            column = st.selectbox("Column", list(frame.columns), key="value_map_column")
            setting_key = f"cleaning_value_map:{column}"
            saved_mapping = db.get_setting(setting_key, {})
            text = st.text_area("Value mapping table (JSON)", value=json.dumps(saved_mapping, ensure_ascii=False, indent=2),
                                key=f"value_map_text_{column}", height=130,
                                help='Example: {"CHENNAI": "Chennai", "delhi": "Delhi"}')
            save_col, apply_col = st.columns([1, 2])
            with save_col:
                if st.button("Save mapping table", key=f"save_value_map_{column}"):
                    try:
                        db.set_setting(setting_key, _read_mapping(text))
                        db.record_audit("cleaning_value_map_saved", "success", len(_read_mapping(text)),
                                        dataset_id=dataset_id, details={"column": column})
                        st.success("Value mapping saved to SQLite.")
                    except (json.JSONDecodeError, ValueError) as exc:
                        st.error(str(exc))
            mapping = _read_mapping(text)
            proposal = value_mapping_proposal(frame, column, mapping)
            config.update({"column": column, "value_mapping": mapping})

        st.markdown("#### Proposed changes")
        summary = st.columns(3)
        summary[0].metric("Affected records", f"{proposal.affected_records:,}")
        summary[1].metric("Output records", f"{len(proposal.frame):,}")
        summary[2].metric("Conversion failures", f"{proposal.failed_records:,}")
        if proposal.preview.empty:
            st.info("This operation proposes no changes for the selected data and settings.")
        else:
            st.dataframe(proposal.preview.head(100), hide_index=True, use_container_width=True)
            if len(proposal.preview) > 100:
                st.caption(f"Showing 100 of {len(proposal.preview):,} affected preview rows.")
        signature = hashlib.sha256(json.dumps({**config, "dataset_id": dataset_id}, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
        approved = st.checkbox("I reviewed and approve these proposed changes", key=f"approve_cleaning_{signature}")
        apply_clicked = st.button("Apply and save as a new dataset", type="primary", disabled=not approved,
                                  key=f"apply_cleaning_{signature}")
        if apply_clicked:
            run_id = str(uuid.uuid4())
            try:
                details = {
                    "parent_run_id": None if input_run == "source" else input_run,
                    "input_label": label,
                    "cleaning_operation": operation,
                    "affected_records": proposal.affected_records,
                    "failed_records": proposal.failed_records,
                    "proposal": proposal.detail or config,
                    "preview_records": proposal.preview.head(500).to_dict("records"),
                }
                save_output_run(proposal.frame, run_id, "cleaning", dataset_id,
                                proposal.affected_records, details,
                                inputs=[input_reference(input_run, dataset_id)],
                                cleaning_log={"operation": operation, "records_affected": proposal.affected_records,
                                              "column_name": config.get("column"), "details": details})
                st.session_state.last_cleaning_message = f"Saved a new cleaned dataset ({len(proposal.frame):,} rows). Run ID: {run_id}"
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save the cleaning run ({type(exc).__name__}).")
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        st.error(f"Review the selected cleaning settings: {exc}")
