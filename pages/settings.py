"""Workspace preferences backed by SQLite."""

from __future__ import annotations

import json
import platform

import pandas as pd
import streamlit as st

from database import db
from modules.mapping import DATE_FORMATS


def render() -> None:
    st.markdown('<div class="eyebrow">WORKSPACE CONFIGURATION</div>', unsafe_allow_html=True)
    st.title("Settings")
    st.caption("Manage local validation defaults. Preferences are saved in SQLite and stay on this machine.")

    saved_cities = db.get_setting("approved_cities", ["Chennai", "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Pune", "Kolkata", "Jaipur", "Kochi", "Ahmedabad"])
    city_text = st.text_area("Approved city values", value=", ".join(saved_cities), key="settings_approved_cities", height=90,
                             help="Used as the starting list when you create approved-value consistency rules.")
    saved_format = db.get_setting("default_date_format", "YYYY-MM-DD")
    date_format = st.selectbox("Default standardized date format", list(DATE_FORMATS),
                               index=list(DATE_FORMATS).index(saved_format) if saved_format in DATE_FORMATS else 0,
                               key="settings_date_format")
    if st.button("Save workspace preferences", type="primary", key="save_settings"):
        cities = list(dict.fromkeys(value.strip() for value in city_text.split(",") if value.strip()))
        if not cities:
            st.error("Keep at least one approved city value.")
        else:
            db.set_setting("approved_cities", cities)
            db.set_setting("default_date_format", date_format)
            db.record_audit("workspace_settings_updated", "success", 0,
                            details={"approved_city_count": len(cities), "default_date_format": date_format})
            st.success("Workspace preferences saved.")

    st.divider()
    st.subheader("Local workspace")
    datasets = db.list_datasets()
    runs = db.list_processing_runs(limit=1000)
    audit = db.get_audit_logs(limit=1000)
    metrics = st.columns(4)
    metrics[0].metric("Runtime", platform.python_version())
    metrics[1].metric("Datasets", f"{len(datasets):,}")
    metrics[2].metric("Processing runs", f"{len(runs):,}")
    metrics[3].metric("Audit events", f"{len(audit):,}")
    st.markdown("ATLAS stores source files and derived results locally. Uploaded filenames are stored as metadata; disk copies use generated dataset IDs. No paths are shown in the workspace UI.")
    with st.expander("Configured target schemas", expanded=False):
        schemas = db.list_target_schemas()
        if schemas:
            st.dataframe(pd.DataFrame([{
                "Schema": schema["schema_name"],
                "Description": schema["description"],
                "Fields": len(schema["fields"]),
                "Required fields": sum(bool(field["is_required"]) for field in schema["fields"]),
            } for schema in schemas]), hide_index=True, use_container_width=True)
        else:
            st.info("No target schemas are configured.")
    with st.expander("Database tables", expanded=False):
        st.markdown("Datasets · Source fields · Target schemas/fields · Field mappings · Mapping templates · Transformation rules · Quality rules · Processing runs · Validation results · Cleaning logs · Anomaly records · Audit logs · Workspace settings")
