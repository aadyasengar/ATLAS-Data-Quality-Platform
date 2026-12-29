"""Helpers for selecting source and derived dataset versions across workflow pages."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from database import db
from modules.ingestion import IngestionError, load_dataset
from modules.storage import load_processed_frame


def dataset_versions(dataset_id: str) -> list[dict[str, Any]]:
    dataset = db.get_dataset(dataset_id)
    if dataset is None:
        return []
    versions = [{"version_id": "source", "label": f"Original source · {dataset['original_filename']}",
                 "operation": "source", "parent_run_id": None}]
    for run in db.list_dataset_runs(dataset_id):
        details = json.loads(run["details_json"] or "{}")
        if details.get("output_file") and run["status"] == "success" and run.get("lineage_status") == "complete":
            versions.append({
                "version_id": str(run["run_id"]),
                "label": f"{run['operation'].replace('_', ' ').title()} · {run['started_at'][:16].replace('T', ' ')} · {run['run_id'][:8]}",
                "operation": run["operation"], "parent_run_id": details.get("parent_run_id"),
            })
    return versions


def load_version(dataset_id: str, version_id: str) -> pd.DataFrame:
    if version_id == "source":
        return load_dataset(dataset_id)
    run = db.get_processing_run(version_id)
    if (run is None or run.get("lineage_status") != "complete" or
            dataset_id not in db.source_ids_for_run(version_id) or run["status"] != "success"):
        raise IngestionError("The selected processed version is unavailable for this source dataset.")
    details = json.loads(run["details_json"] or "{}")
    return load_processed_frame(version_id, require_metadata=details.get("storage_format") == "csv_types_v1")


def input_reference(version_id: str, dataset_id: str) -> dict[str, str]:
    return {"dataset_id": dataset_id} if version_id == "source" else {"run_id": version_id}


def quality_context(dataset_id: str, version_id: str, rules: list[dict]) -> tuple[list[dict], dict]:
    from modules.validation import align_dataset_rules, rules_for_context

    ids = {dataset_id} if version_id == "source" else db.source_ids_for_run(version_id)
    run, details = mapping_ancestor(version_id)
    schema_id = details.get("schema_id") if run else None
    selected = rules_for_context(rules, ids, schema_id)
    if run and run["operation"] == "mapping_execution":
        selected = align_dataset_rules(selected, details.get("mapping", {}))
    return selected, {"kind": "schema", "schema_id": schema_id} if schema_id is not None else {
        "kind": "dataset", "dataset_id": dataset_id}


def mapping_ancestor(version_id: str) -> tuple[dict | None, dict]:
    """Find the closest mapping or integration through the actual input edges."""
    seen = set()
    current = version_id
    while current != "source" and current not in seen:
        seen.add(current)
        run = db.get_processing_run(current)
        if not run:
            break
        details = json.loads(run["details_json"] or "{}")
        if run["operation"] in {"mapping_execution", "source_integration"}:
            return run, details
        parents = db.get_run_inputs(current)
        if len(parents) != 1 or "run_id" not in parents[0]:
            break
        current = parents[0]["run_id"]
    return None, {}


def aligned_originals(dataset_id: str, version_id: str) -> pd.DataFrame:
    """Align original columns without applying transformations or defaults."""
    def visit(reference: dict[str, str], mapping: dict | None = None, provenance: bool = False,
              ancestors: frozenset[str] = frozenset()):
        if "dataset_id" in reference:
            source_id = reference["dataset_id"]
            frame = load_dataset(source_id)
            if mapping is not None:
                aligned = pd.DataFrame(index=frame.index)
                for target, config in mapping.items():
                    column = config.get("source_column")
                    aligned[target] = frame[column] if column in frame.columns else pd.NA
                frame = aligned
            if provenance:
                record = db.get_dataset(source_id)
                for name, value in (("source_dataset", record["original_filename"]), ("source_dataset_id", source_id)):
                    if name in frame.columns:
                        raise IngestionError("Source provenance conflicts with a target field.")
                    frame[name] = value
            return [frame]
        run_id = reference["run_id"]
        if run_id in ancestors:
            raise IngestionError("Historical source lineage contains a cycle.")
        run = db.get_processing_run(run_id)
        if not run or run.get("lineage_status") != "complete":
            raise IngestionError("Historical source lineage is incomplete; a reliable comparison is unavailable.")
        details = json.loads(run["details_json"] or "{}")
        if run["operation"] == "mapping_execution":
            mapping = details.get("mapping", {})
        if run["operation"] == "source_integration":
            provenance = bool(details.get("include_provenance"))
        frames = []
        for parent in db.get_run_inputs(run_id):
            frames.extend(visit(parent, mapping, provenance, ancestors | {run_id}))
        return frames

    reference = input_reference(version_id, dataset_id)
    frames = visit(reference)
    if not frames:
        raise IngestionError("No source lineage is available for this version.")
    return pd.concat(frames, ignore_index=True, sort=False)
