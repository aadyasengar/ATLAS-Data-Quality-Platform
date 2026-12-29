"""Manage configurable quality rules and execute them against dataset versions."""

from __future__ import annotations

import json
import uuid

import pandas as pd
import streamlit as st

from database import db
from modules.ingestion import IngestionError, load_dataset
from modules.quality_score import calculate_quality_score
from modules.validation import QUALITY_CATEGORIES, RULE_TYPES, evaluate_rules
from modules.workflow import dataset_versions, load_version, input_reference, quality_context


LABEL_TO_TYPE = {label: key for key, label in RULE_TYPES.items()}


def _select_data_source() -> tuple[str, str, pd.DataFrame] | None:
    datasets = db.list_datasets()
    if not datasets:
        st.info("Upload a dataset in **Data Ingestion** before configuring column-level rules.")
        return None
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
    version_key = f"quality_input_{dataset_id}"
    if st.session_state.get(version_key) not in choices:
        st.session_state[version_key] = "source"
    version_id = st.selectbox("Dataset version", list(choices), format_func=lambda key: choices[key]["label"], key=version_key)
    try:
        frame = load_version(dataset_id, version_id)
    except (IngestionError, OSError, pd.errors.ParserError) as exc:
        st.error(str(exc))
        return None
    st.caption(f"Evaluating **{choices[version_id]['label']}** · {len(frame):,} records")
    return dataset_id, version_id, frame


def render() -> None:
    st.markdown('<div class="eyebrow">RULES & CONTROLS</div>', unsafe_allow_html=True)
    st.title("Quality rules")
    st.caption("Define explicit, reviewable checks. Rule pass rates and overall quality scores are calculated from actual evaluated records.")
    selected = _select_data_source()
    if selected is None:
        return
    dataset_id, version_id, frame = selected
    _, scope = quality_context(dataset_id, version_id, [])
    if frame.columns.empty:
        st.warning("The selected dataset has no columns to validate.")
        return

    with st.expander("Create a quality rule", expanded=True):
        rule_name = st.text_input("Rule name", placeholder="Customer email is valid", key="new_quality_rule_name")
        cols = st.columns(3)
        with cols[0]:
            category = st.selectbox("Category", QUALITY_CATEGORIES, key="new_quality_rule_category")
        with cols[1]:
            rule_label = st.selectbox("Rule type", list(LABEL_TO_TYPE), key="new_quality_rule_type")
        with cols[2]:
            column = st.selectbox("Column", list(frame.columns), key="new_quality_rule_column")
        rule_type = LABEL_TO_TYPE[rule_label]
        configuration: dict = {"column": column, "scope": scope}
        if rule_type == "phone_format":
            a, b = st.columns(2)
            minimum = a.number_input("Minimum digits", 1, 30, 7, key="new_phone_min")
            maximum = b.number_input("Maximum digits", 1, 30, 15, key="new_phone_max")
            configuration.update({"min_digits": minimum, "max_digits": maximum})
        elif rule_type == "date_format":
            date_format = st.selectbox("Expected date format", ["Auto-detect", "YYYY-MM-DD", "DD/MM/YYYY", "MM/DD/YYYY"], key="new_rule_date_format")
            configuration["format"] = None if date_format == "Auto-detect" else date_format
        elif rule_type == "allowed_values":
            city_defaults = db.get_setting("approved_cities", []) if "city" in column.casefold() else []
            approved_text = st.text_input("Approved values (comma-separated)", value=", ".join(city_defaults),
                                          key="new_rule_approved_values")
            configuration["values"] = [value.strip() for value in approved_text.split(",") if value.strip()]
        elif rule_type == "greater_than":
            configuration["value"] = st.number_input("Threshold", value=0.0, key="new_rule_threshold")
        elif rule_type == "range":
            a, b = st.columns(2)
            minimum = a.number_input("Minimum inclusive", value=0.0, key="new_rule_range_min")
            maximum = b.number_input("Maximum inclusive", value=100.0, key="new_rule_range_max")
            configuration.update({"minimum": minimum, "maximum": maximum})
        elif rule_type == "referential_integrity":
            candidates = [row for row in db.list_datasets() if row["dataset_id"] != dataset_id]
            if candidates:
                reference_id = st.selectbox("Reference dataset", [row["dataset_id"] for row in candidates],
                                            format_func=lambda key: next(row["original_filename"] for row in candidates if row["dataset_id"] == key),
                                            key="new_rule_reference_dataset")
                try:
                    reference_frame = load_dataset(reference_id)
                    reference_column = st.selectbox("Reference field", list(reference_frame.columns), key="new_rule_reference_field")
                    configuration.update({"reference_dataset_id": reference_id, "reference_column": reference_column})
                except (IngestionError, OSError) as exc:
                    st.error(str(exc))
            else:
                st.info("Upload a second dataset to configure a reference check.")
        elif rule_type == "expected_type":
            configuration["expected_type"] = st.selectbox("Expected type", ["string", "integer", "float", "date", "boolean"], key="new_expected_type")

        if st.button("Save rule", type="primary", key="save_new_quality_rule"):
            if not rule_name.strip():
                st.error("Enter a rule name.")
            elif rule_type == "phone_format" and configuration["min_digits"] > configuration["max_digits"]:
                st.error("Minimum digits must be less than or equal to maximum digits.")
            elif rule_type == "range" and configuration["minimum"] > configuration["maximum"]:
                st.error("Minimum must be less than or equal to maximum.")
            elif rule_type == "allowed_values" and not configuration["values"]:
                st.error("Enter at least one approved value.")
            elif rule_type == "referential_integrity" and not configuration.get("reference_dataset_id"):
                st.error("Select a reference dataset and field.")
            else:
                try:
                    db.create_quality_rule(rule_name.strip(), category, rule_type, configuration)
                    db.record_audit("quality_rule_created", "success", 0, dataset_id=dataset_id,
                                    details={"rule_name": rule_name.strip(), "category": category, "rule_type": rule_type})
                    st.success("Quality rule saved to SQLite.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not save rule ({type(exc).__name__}).")

    rules = db.list_quality_rules()
    st.subheader("Configured rules")
    if st.button("Add suggested customer checks for this dataset", key=f"add_suggested_rules_{dataset_id}"):
        applicable, _ = quality_context(dataset_id, version_id, rules)
        existing_names = {rule["rule_name"] for rule in applicable}
        suggested = []
        id_column = next((name for name in ["customer_id", "cust_id", "user_id", "id"] if name in frame.columns), None)
        email_column = next((str(name) for name in frame.columns if "email" in str(name).casefold()), None)
        phone_column = next((str(name) for name in frame.columns if any(token in str(name).casefold() for token in ["phone", "mobile", "contact"])), None)
        city_column = next((str(name) for name in frame.columns if str(name).casefold() in {"city", "city_name", "location"}), None)
        amount_column = next((str(name) for name in frame.columns if any(token in str(name).casefold() for token in ["amount", "spend", "value"])), None)
        if id_column:
            suggested.extend([
                (f"{id_column} is required", "Completeness", "not_null", {"column": id_column}),
                (f"{id_column} is unique", "Uniqueness", "unique", {"column": id_column}),
            ])
        if email_column:
            suggested.extend([
                (f"{email_column} is required", "Completeness", "not_null", {"column": email_column}),
                (f"{email_column} format", "Validity", "email", {"column": email_column}),
            ])
        if phone_column:
            suggested.append((f"{phone_column} format", "Validity", "phone_format", {"column": phone_column, "min_digits": 7, "max_digits": 15}))
        if city_column:
            suggested.append((f"{city_column} approved values", "Consistency", "allowed_values",
                              {"column": city_column, "values": db.get_setting("approved_cities", [])}))
        if amount_column:
            suggested.extend([
                (f"{amount_column} is numeric", "Validity", "numeric", {"column": amount_column}),
                (f"{amount_column} is non-negative", "Validity", "non_negative", {"column": amount_column}),
            ])
        created = 0
        for name, rule_category, rule_type, configuration in suggested:
            if name not in existing_names:
                db.create_quality_rule(name, rule_category, rule_type, {**configuration, "scope": scope})
                created += 1
        db.record_audit("suggested_quality_rules_created", "success", created, dataset_id=dataset_id,
                        details={"rule_count": created})
        if created:
            st.success(f"Added {created} suggested rule(s). Review and enable them below.")
            st.rerun()
        else:
            st.info("No new suggested rules were available for these source columns.")
    if not rules:
        st.info("No quality rules are configured. Add at least one rule above to enable a rule execution.")
        return
    for rule in rules:
        rule_cols = st.columns([2.2, 1.1, 1.6, 1.2, 0.8])
        config = json.loads(rule["configuration_json"] or "{}")
        rule_cols[0].caption("Scope · " + (str(config.get("scope")) if config.get("scope") else "Unassigned"))
        if not config.get("scope") and rule_cols[2].button("Assign to selected scope", key=f"assign_scope_{rule['rule_id']}"):
            db.set_quality_rule_scope(rule["rule_id"], scope)
            st.rerun()
        rule_cols[0].markdown(f"**{rule['rule_name']}**  \n`{config.get('column', 'no column')}`")
        rule_cols[1].write(rule["category"])
        rule_cols[2].write(RULE_TYPES.get(rule["rule_type"], rule["rule_type"]))
        enabled_key = f"quality_rule_enabled_{rule['rule_id']}"
        if enabled_key not in st.session_state:
            st.session_state[enabled_key] = bool(rule["enabled"])
        enabled = rule_cols[3].checkbox("Enabled", key=enabled_key, label_visibility="collapsed")
        if enabled != bool(rule["enabled"]):
            db.set_quality_rule_enabled(int(rule["rule_id"]), enabled)
            db.record_audit("quality_rule_toggled", "success", 0, dataset_id=dataset_id,
                            details={"rule_name": rule["rule_name"], "enabled": enabled})
        if rule_cols[4].button("Delete", key=f"delete_quality_rule_{rule['rule_id']}"):
            db.delete_quality_rule(int(rule["rule_id"]))
            db.record_audit("quality_rule_deleted", "success", 0, dataset_id=dataset_id,
                            details={"rule_name": rule["rule_name"]})
            st.rerun()

    applicable, _ = quality_context(dataset_id, version_id, rules)
    enabled_rules = [rule for rule in applicable if bool(rule["enabled"])]
    st.caption("Checks apply only to the selected source or target schema. Unassigned legacy rules require scope assignment.")
    if st.button("Run enabled quality checks", type="primary", disabled=not enabled_rules,
                 key=f"run_quality_checks_{dataset_id}_{version_id}"):
        reference_frames = {}
        for rule in enabled_rules:
            config = json.loads(rule["configuration_json"] or "{}")
            reference_id = config.get("reference_dataset_id")
            if reference_id:
                try:
                    reference_frames[str(reference_id)] = load_dataset(str(reference_id))
                except (IngestionError, OSError):
                    pass
        results = evaluate_rules(frame, enabled_rules, reference_frames)
        score = calculate_quality_score(results, len(frame))
        failing_rows = set()
        for result in results:
            if result.pass_mask is not None:
                failing_rows.update(result.pass_mask.index[~result.pass_mask].tolist())
        run_id = str(uuid.uuid4())
        serialized = [result.as_dict() for result in results]
        details = {
            "input_version_id": version_id,
            "quality_score": score,
            "evaluated_rules": len([result for result in results if result.evaluated_count]),
            "failed_records": len(failing_rows),
            "rule_results": [{key: value for key, value in row.items() if key != "failed_records"} for row in serialized],
        }
        try:
            db.record_processing_run("quality_validation", dataset_id, len(failing_rows), "success", details,
                                     run_id=run_id, inputs=[input_reference(version_id, dataset_id)],
                                     validation_results=serialized)
        except Exception as exc:
            st.error(f"Could not save validation results ({type(exc).__name__}).")
            return
        st.session_state.last_quality_run_id = run_id
        st.success(f"Quality checks completed. Run ID: {run_id}")

    last_run_id = st.session_state.get("last_quality_run_id")
    last_run = db.get_processing_run(last_run_id) if last_run_id else None
    if last_run and last_run["dataset_id"] == dataset_id:
        stored = db.get_validation_results(last_run_id)
        score = json.loads(last_run["details_json"]).get("quality_score", {})
        st.divider()
        st.subheader("Latest execution summary")
        metric_cols = st.columns(4)
        overall = score.get("comparable_overall_score")
        metric_cols[0].metric("Data quality score", "Not evaluated" if overall is None else f"{overall:.1f}%")
        metric_cols[1].metric("Rules evaluated", f"{sum(row['evaluated_count'] > 0 for row in stored):,}")
        metric_cols[2].metric("Failed records", f"{last_run['records_affected']:,}")
        metric_cols[3].metric("Rule pass rate", "Not evaluated" if score.get("rule_pass_percentage") is None else f"{score['rule_pass_percentage']:.1f}%")
        st.caption("Evaluated coverage · " + ("Not evaluated" if score.get("evaluated_coverage_pct") is None else f"{score['evaluated_coverage_pct']:.1f}%"))
        results_frame = pd.DataFrame([{
            "Rule": row["rule_name"], "Category": row["category"], "Evaluated": row["evaluated_count"],
            "Passed": row["passed_count"], "Failed": row["failed_count"],
            "Pass %": None if row["pass_percentage"] is None else round(row["pass_percentage"], 2),
            "Status": "Not evaluated" if row["evaluated_count"] == 0 else ("Passed" if row["failed_count"] == 0 else "Failed"),
        } for row in stored])
        st.dataframe(results_frame, hide_index=True, use_container_width=True)
        dimensions = score.get("dimensions", {})
        dim_cols = st.columns(4)
        for col, name in zip(dim_cols, ["Completeness", "Uniqueness", "Validity", "Consistency"]):
            value = dimensions.get(name)
            col.metric(name, "Not evaluated" if value is None else f"{value:.1f}%")
        names = [row["rule_name"] for row in stored if row["failed_records"]]
        if names:
            selected_rule = st.selectbox("Inspect failed records", names, key=f"failed_rule_{last_run_id}")
            selected_result = next(row for row in stored if row["rule_name"] == selected_rule)
            failures = pd.DataFrame(selected_result["failed_records"])
            st.dataframe(failures, hide_index=True, use_container_width=True, height=300)
        else:
            not_evaluated = [row["rule_name"] for row in stored if row["evaluated_count"] == 0]
            if not_evaluated:
                st.warning("No failures were returned by the evaluated rules. These checks were not evaluated: " + ", ".join(not_evaluated))
            else:
                st.success("All evaluated rules passed for this run.")
