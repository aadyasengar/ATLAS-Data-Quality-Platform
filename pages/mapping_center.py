"""Source-to-target mapping and reusable transformation templates."""

from __future__ import annotations

import json
import uuid

import pandas as pd
import streamlit as st

from database import db
from database.db import list_datasets
from modules.ingestion import IngestionError, load_dataset
from modules.mapping import (
    DATE_FORMATS,
    TRANSFORMATIONS,
    execute_mapping,
    seed_default_target_schema,
    suggest_source_column,
)
from modules.storage import save_output_run
from modules.workflow import load_version
from modules.reporting import csv_bytes, excel_bytes
from modules.integration import combine_target_frames


UNMAPPED = "— Unmapped —"
DATA_TYPES = ["string", "integer", "float", "date", "boolean"]


def _schema_fields(schema: dict) -> list[dict]:
    return [{
        "name": field["field_name"], "type": field["expected_type"],
        "required": bool(field["is_required"]), "default": field["default_value"],
        "target_field_id": field["target_field_id"],
    } for field in schema["fields"]]


def _make_schema() -> None:
    st.markdown("#### Create a target schema")
    with st.form("create_target_schema_form", clear_on_submit=True):
        name = st.text_input("Schema name", placeholder="Customer Standard v2")
        description = st.text_input("Description", placeholder="Shared structure for customer master data")
        fields = st.data_editor(
            pd.DataFrame([{"Field name": "", "Data type": "string", "Required": False, "Default value": ""}]),
            num_rows="dynamic", hide_index=True, use_container_width=True, key="new_schema_fields",
            column_config={
                "Field name": st.column_config.TextColumn(required=True),
                "Data type": st.column_config.SelectboxColumn(options=DATA_TYPES, required=True),
                "Required": st.column_config.CheckboxColumn(),
                "Default value": st.column_config.TextColumn(),
            },
        )
        submitted = st.form_submit_button("Save target schema", type="primary")
    if submitted:
        cleaned = []
        seen = set()
        for _, row in fields.iterrows():
            field_name = str(row.get("Field name", "")).strip()
            if not field_name:
                continue
            if field_name.casefold() in seen:
                st.error(f"Target field '{field_name}' is duplicated.")
                return
            seen.add(field_name.casefold())
            data_type = str(row.get("Data type", "string"))
            if data_type not in DATA_TYPES:
                st.error(f"Unsupported data type '{data_type}'.")
                return
            default_value = str(row.get("Default value", "")).strip() or None
            cleaned.append({"name": field_name, "type": data_type,
                            "required": bool(row.get("Required", False)), "default": default_value})
        if not name.strip() or not cleaned:
            st.error("Enter a schema name and at least one target field.")
            return
        try:
            db.create_target_schema(name.strip(), description.strip(), cleaned)
            db.record_audit("target_schema_created", "success", len(cleaned),
                            details={"schema_name": name.strip(), "field_count": len(cleaned)})
            st.success(f"Target schema '{name.strip()}' saved.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save schema ({type(exc).__name__}). Choose a unique schema name.")


def _template_signature(columns: list[str]) -> str:
    return json.dumps(sorted(columns, key=str.casefold), ensure_ascii=False, separators=(",", ":"))


def render() -> None:
    st.markdown('<div class="eyebrow">INTEGRATION DESIGN</div>', unsafe_allow_html=True)
    st.title("Mapping center")
    st.caption("Select source fields, apply transformations, validate conversions, and build a new target DataFrame.")
    seed_default_target_schema()
    with st.expander("Target schema management", expanded=False):
        schemas = db.list_target_schemas()
        if schemas:
            chosen = st.selectbox("Inspect schema", schemas, format_func=lambda item: item["schema_name"], key="schema_inspector")
            st.dataframe(pd.DataFrame([{
                "Target field": field["field_name"], "Expected type": field["expected_type"],
                "Required": bool(field["is_required"]), "Default": field["default_value"],
            } for field in chosen["fields"]]), hide_index=True, use_container_width=True)
        _make_schema()

    datasets = list_datasets()
    schemas = db.list_target_schemas()
    if not datasets:
        st.info("Upload a source dataset in **Data Ingestion** to configure mappings.")
        return
    if not schemas:
        st.warning("Create a target schema before mapping source fields.")
        return

    ids = [str(row["dataset_id"]) for row in datasets]
    current = st.session_state.get("selected_dataset_id")
    if current not in ids:
        current = ids[0]
        st.session_state.selected_dataset_id = current
    dataset_id = st.selectbox("Source dataset", ids, index=ids.index(current),
                              format_func=lambda key: next(row["original_filename"] for row in datasets if row["dataset_id"] == key),
                              key="selected_dataset_id")
    schema_id = st.selectbox("Target schema", [int(schema["schema_id"]) for schema in schemas],
                             format_func=lambda value: next(schema["schema_name"] for schema in schemas if schema["schema_id"] == value),
                             key="mapping_schema_picker")
    schema = next(item for item in schemas if int(item["schema_id"]) == schema_id)
    target_fields = _schema_fields(schema)
    try:
        source = load_dataset(dataset_id)
    except IngestionError as exc:
        st.error(str(exc))
        return
    source_columns = [str(column) for column in source.columns]
    signature = _template_signature(source_columns)
    mapping_key_prefix = f"mapping_{dataset_id}_{schema_id}_"

    templates = [template for template in db.list_mapping_templates() if int(template["schema_id"]) == schema_id]
    selected_template = None
    if templates:
        options = [int(template["template_id"]) for template in templates]
        st.markdown("#### Reusable mapping templates")
        template_id = st.selectbox("Saved template", options,
                                   format_func=lambda value: next(item["template_name"] for item in templates if item["template_id"] == value),
                                   key=f"template_picker_{dataset_id}_{schema_id}")
        selected_template = next(item for item in templates if int(item["template_id"]) == template_id)
        if selected_template["source_signature"] == signature:
            if st.button("Load template into mapping", key=f"load_template_{template_id}_{dataset_id}"):
                template_mapping = json.loads(selected_template["mapping_json"] or "{}")
                for target_name, config in template_mapping.items():
                    st.session_state[mapping_key_prefix + target_name + "_source"] = config.get("source_column") or UNMAPPED
                    st.session_state[mapping_key_prefix + target_name + "_transform"] = config.get("transformation", "None")
                    transform = config.get("transformation")
                    saved_config = config.get("configuration", {})
                    if transform == "CITY STANDARDIZATION":
                        st.session_state[mapping_key_prefix + target_name + "_config"] = json.dumps(saved_config.get("city_map", {}), ensure_ascii=False)
                    elif transform == "DEFAULT VALUE":
                        st.session_state[mapping_key_prefix + target_name + "_config"] = str(saved_config.get("default_value", ""))
                    elif transform == "DATE STANDARDIZATION" or next((field["type"] for field in target_fields if field["name"] == target_name), None) == "date":
                        fmt = saved_config.get("date_format")
                        st.session_state[mapping_key_prefix + target_name + "_config_in"] = "Auto-detect" if fmt is None else next((label for label, value in DATE_FORMATS.items() if value == fmt), "Auto-detect")
                        st.session_state[mapping_key_prefix + target_name + "_config_out"] = saved_config.get("output_format", "YYYY-MM-DD")
                st.success("Template loaded. Review the selected fields and transformations before running.")
                st.rerun()
        else:
            st.warning("This template was saved for a different source structure. The column names must match to load it.")
        confirm_delete = st.checkbox("Confirm template deletion", key=f"confirm_delete_template_{template_id}")
        if st.button("Delete selected template", disabled=not confirm_delete, key=f"delete_template_{template_id}"):
            db.delete_mapping_template(template_id)
            db.record_audit("mapping_template_deleted", "success", 0, dataset_id=dataset_id,
                            details={"template_name": selected_template["template_name"]})
            st.success("Mapping template deleted.")
            st.rerun()

    st.markdown("#### Map source fields to target fields")
    st.caption("Automatic suggestions use field-name aliases and name similarity. Review every assignment before executing.")
    mappings: dict[str, dict] = {}
    assigned: dict[str, list[str]] = {}
    config_errors = []
    options = [UNMAPPED] + source_columns
    for field in target_fields:
        target_name = field["name"]
        select_key = mapping_key_prefix + target_name + "_source"
        transform_key = mapping_key_prefix + target_name + "_transform"
        config_key = mapping_key_prefix + target_name + "_config"
        if select_key not in st.session_state:
            suggestion = suggest_source_column(source_columns, target_name)
            st.session_state[select_key] = suggestion if suggestion in options else UNMAPPED
        if transform_key not in st.session_state:
            st.session_state[transform_key] = "None"
        left, middle, right = st.columns([1.05, 1.1, 1.2], gap="medium")
        with left:
            st.markdown(f"**{target_name}**{'  · Required' if field['required'] else ''}")
            st.caption(f"Expected: {field['type']}")
        with middle:
            source_column = st.selectbox("Source field", options, key=select_key, label_visibility="collapsed")
        with right:
            transformation = st.selectbox("Transformation", TRANSFORMATIONS, key=transform_key, label_visibility="collapsed")
        configuration: dict = {}
        if transformation == "CITY STANDARDIZATION":
            aliases_text = st.text_input(
                f"Custom city aliases for {target_name} (JSON)",
                value=st.session_state.get(config_key, "{}"), key=config_key,
                placeholder='{"chennai city": "Chennai"}',
            )
            try:
                configuration["city_map"] = json.loads(aliases_text or "{}")
                if not isinstance(configuration["city_map"], dict):
                    raise ValueError("JSON must be an object")
            except (json.JSONDecodeError, ValueError):
                config_errors.append(f"{target_name}: custom city aliases must be a JSON object")
        elif transformation in {"DATE STANDARDIZATION"} or field["type"] == "date":
            date_columns = st.columns(2)
            with date_columns[0]:
                source_format = st.selectbox("Input date format", ["Auto-detect", *DATE_FORMATS], key=config_key + "_in")
            with date_columns[1]:
                preferred = db.get_setting("default_date_format", "YYYY-MM-DD")
                output_format = st.selectbox("Output date format", list(DATE_FORMATS),
                                             index=list(DATE_FORMATS).index(preferred) if preferred in DATE_FORMATS else 0,
                                             key=config_key + "_out")
            configuration["date_format"] = None if source_format == "Auto-detect" else DATE_FORMATS[source_format]
            configuration["output_format"] = output_format
        elif transformation == "DEFAULT VALUE":
            default_value = st.text_input(f"Default value for {target_name}", value=field["default"] or "", key=config_key)
            configuration["default_value"] = default_value
        if source_column != UNMAPPED:
            assigned.setdefault(source_column, []).append(target_name)
        mappings[target_name] = {
            "source_column": None if source_column == UNMAPPED else source_column,
            "transformation": transformation,
            "configuration": configuration,
        }

    duplicates = {source_name: targets for source_name, targets in assigned.items() if len(targets) > 1}
    if duplicates:
        st.error("A source field can be mapped to only one target field. Duplicate assignments: " +
                 "; ".join(f"{source_name} → {', '.join(targets)}" for source_name, targets in duplicates.items()))
    for error in config_errors:
        st.error(error)

    template_col, action_col = st.columns([1, 1], gap="large")
    with template_col:
        template_name = st.text_input("Save current configuration as template", key=f"template_name_{dataset_id}_{schema_id}")
        if st.button("Save mapping template", key=f"save_template_{dataset_id}_{schema_id}", disabled=not template_name.strip() or bool(duplicates) or bool(config_errors)):
            try:
                db.save_mapping_template(template_name.strip(), schema_id, signature, mappings)
                db.record_audit("mapping_template_saved", "success", len(mappings), dataset_id=dataset_id,
                                details={"template_name": template_name.strip(), "schema_name": schema["schema_name"]})
                st.success("Mapping template saved to SQLite.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save this template ({type(exc).__name__}).")
        if selected_template and st.button(
            f"Update template: {selected_template['template_name']}",
            key=f"update_template_{selected_template['template_id']}_{dataset_id}",
            disabled=bool(duplicates) or bool(config_errors),
        ):
            try:
                db.save_mapping_template(selected_template["template_name"], schema_id, signature, mappings)
                db.record_audit("mapping_template_updated", "success", len(mappings), dataset_id=dataset_id,
                                details={"template_name": selected_template["template_name"]})
                st.success("Selected template updated with the current configuration.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not update this template ({type(exc).__name__}).")
    try:
        result = execute_mapping(source, target_fields, mappings)
    except ValueError as exc:
        st.error(f"Invalid mapping configuration: {exc}")
        return
    with action_col:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        run_clicked = st.button("Generate mapped dataset", type="primary", key=f"run_mapping_{dataset_id}_{schema_id}", disabled=bool(duplicates) or bool(config_errors) or bool(result.unmapped_required))
    st.markdown("#### Mapping preview")
    preview_left, preview_right = st.columns(2, gap="large")
    with preview_left:
        st.caption("Source records")
        st.dataframe(source.head(25), hide_index=True, use_container_width=True, height=300)
    with preview_right:
        st.caption("Expected target records")
        st.dataframe(result.frame.head(25), hide_index=True, use_container_width=True, height=300)

    mapping_rows = [{
        "Source field": config["source_column"] or "—",
        "Target field": target_name,
        "Transformation": config["transformation"],
        "Expected type": next(field["type"] for field in target_fields if field["name"] == target_name),
    } for target_name, config in mappings.items()]
    with st.expander("Applied field mapping", expanded=False):
        st.dataframe(pd.DataFrame(mapping_rows), hide_index=True, use_container_width=True)
    if result.unmapped_required:
        st.error("Required target fields need a valid mapping or default: " + ", ".join(result.unmapped_required))
    if result.unused_source_columns:
        st.caption("Unused source columns: " + ", ".join(result.unused_source_columns))

    if run_clicked:
        run_id = str(uuid.uuid4())
        try:
            execute_mapping(source, target_fields, mappings, require_complete=True)
            save_output_run(
                result.frame, run_id, "mapping_execution", dataset_id, len(result.frame),
                {"schema_id": schema_id, "schema_name": schema["schema_name"],
                 "mapping_success_rate": result.mapping_success_rate,
                 "mapped_fields": result.mapped_fields, "total_fields": result.total_fields,
                 "conversion_failure_count": len(result.failures),
                 "conversion_failures": result.failures.head(500).to_dict("records"),
                 "unmapped_required": result.unmapped_required,
                 "mapping": mappings}, inputs=[{"dataset_id": dataset_id}],
                mapping_snapshot=(dataset_id, schema_id, mappings),
            )
            st.session_state.last_mapping_run_id = run_id
            st.success(f"Generated {len(result.frame):,} standardized records. Run ID: {run_id}")
        except Exception as exc:
            st.error(f"Mapping could not be saved ({type(exc).__name__}).")

    if result.failures.empty:
        st.success(f"Mapping coverage: {result.mapping_success_rate:.1f}% · No type conversion failures in the current preview configuration.")
    else:
        st.warning(f"{len(result.failures):,} value conversion failure(s) will be set to missing in the target output.")
        st.dataframe(result.failures.head(100), hide_index=True, use_container_width=True)

    last_run_id = st.session_state.get("last_mapping_run_id")
    if last_run_id:
        run = db.get_processing_run(last_run_id)
        if run and run["dataset_id"] == dataset_id:
            try:
                details = json.loads(run["details_json"])
                if int(details.get("schema_id", -1)) != schema_id:
                    raise FileNotFoundError("Mapping run uses another target schema")
                mapped = load_version(dataset_id, last_run_id)
                if st.download_button("Download mapped CSV", csv_bytes(mapped),
                                   file_name=f"{schema['schema_name'].lower().replace(' ', '_')}_mapped.csv",
                                   mime="text/csv", key=f"download_mapped_{last_run_id}"):
                    db.record_audit("mapped_dataset_export", "success", len(mapped), dataset_id=dataset_id,
                                    run_id=last_run_id, details={"format": "CSV"})
                if st.download_button("Download mapped Excel", excel_bytes({"Mapped_Data": mapped}),
                                      file_name=f"{schema['schema_name'].lower().replace(' ', '_')}_mapped.xlsx",
                                      mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                      key=f"download_mapped_xlsx_{last_run_id}"):
                    db.record_audit("mapped_dataset_export", "success", len(mapped), dataset_id=dataset_id,
                                    run_id=last_run_id, details={"format": "XLSX"})
            except Exception:
                st.caption("Mapped output is stored for this processing run; regenerate it if the file was removed.")

    st.divider()
    st.subheader("Combine standardized sources")
    st.caption("Append mapped runs that use this target schema. Optional source columns preserve row-level provenance for downstream review.")
    mapped_runs = []
    for source_record in db.list_datasets():
        for candidate in db.list_processing_runs(str(source_record["dataset_id"])):
            if candidate["operation"] != "mapping_execution":
                continue
            try:
                candidate_details = json.loads(candidate["details_json"] or "{}")
            except json.JSONDecodeError:
                continue
            if int(candidate_details.get("schema_id", -1)) == schema_id and candidate_details.get("output_file"):
                mapped_runs.append({
                    "run_id": str(candidate["run_id"]), "dataset_id": str(source_record["dataset_id"]),
                    "dataset_name": str(source_record["original_filename"]), "details": candidate_details,
                })
                break
    if len(mapped_runs) < 2:
        st.info("Map and generate target outputs for at least two sources with this schema to combine them.")
    else:
        run_options = [item["run_id"] for item in mapped_runs]
        selected_runs = st.multiselect(
            "Mapped source runs", run_options,
            default=run_options if len(run_options) <= 3 else [],
            format_func=lambda run_id: next(f"{item['dataset_name']} · {run_id[:8]}" for item in mapped_runs if item["run_id"] == run_id),
            key=f"integration_sources_{schema_id}",
        )
        include_provenance = st.checkbox("Include source_dataset and source_dataset_id fields", value=True,
                                         key=f"integration_provenance_{schema_id}")
        if st.button("Generate combined target dataset", type="primary", disabled=len(selected_runs) < 2,
                     key=f"run_integration_{schema_id}"):
            sources = []
            selected_metadata = []
            try:
                for source_run_id in selected_runs:
                    item = next(row for row in mapped_runs if row["run_id"] == source_run_id)
                    sources.append((item["dataset_name"], item["dataset_id"], load_version(item["dataset_id"], source_run_id)))
                    selected_metadata.append(item)
                combined = combine_target_frames(sources, include_provenance=include_provenance)
                run_id = str(uuid.uuid4())
                total_rows = sum(len(source[2]) for source in sources)
                mapping_rate = sum(float(item["details"].get("mapping_success_rate", 0)) for item in selected_metadata) / len(selected_metadata)
                failure_count = sum(int(item["details"].get("conversion_failure_count", 0)) for item in selected_metadata)
                source_summary = [{
                    "dataset_id": item["dataset_id"], "dataset_name": item["dataset_name"],
                    "run_id": item["run_id"], "row_count": len(source[2]),
                    "conversion_failure_count": int(item["details"].get("conversion_failure_count", 0)),
                } for item, source in zip(selected_metadata, sources)]
                save_output_run(
                    combined, run_id, "source_integration", selected_metadata[0]["dataset_id"], total_rows,
                    {"schema_id": schema_id, "schema_name": schema["schema_name"],
                     "mapping_success_rate": mapping_rate, "conversion_failure_count": failure_count,
                     "source_runs": source_summary,
                     "source_mappings": [{"dataset_name": item["dataset_name"],
                                          "mapping": item["details"].get("mapping", {}),
                                          "conversion_failures": item["details"].get("conversion_failures", [])}
                                         for item in selected_metadata],
                     "include_provenance": include_provenance},
                    inputs=[{"run_id": item["run_id"]} for item in selected_metadata],
                )
                st.session_state.last_integration_run_id = run_id
                st.success(f"Combined {len(selected_metadata)} source runs into {len(combined):,} target records. Run ID: {run_id}")
            except Exception as exc:
                st.error(f"Could not combine the mapped runs ({type(exc).__name__}).")

    integration_run_id = st.session_state.get("last_integration_run_id")
    integration_run = db.get_processing_run(integration_run_id) if integration_run_id else None
    if integration_run and integration_run["dataset_id"] in {item["dataset_id"] for item in mapped_runs}:
        try:
            integrated = load_version(integration_run["dataset_id"], integration_run_id)
            st.dataframe(integrated.head(25), hide_index=True, use_container_width=True)
            if st.download_button("Download combined target CSV", csv_bytes(integrated),
                                  file_name=f"{schema['schema_name'].lower().replace(' ', '_')}_integrated.csv",
                                  mime="text/csv", key=f"download_integration_{integration_run_id}"):
                db.record_audit("integrated_dataset_export", "success", len(integrated),
                                dataset_id=integration_run["dataset_id"], run_id=integration_run_id,
                                details={"format": "CSV", "source_count": len(json.loads(integration_run["details_json"]).get("source_runs", []))})
        except OSError:
            st.warning("The integrated output file is unavailable. Generate the combined target dataset again.")
