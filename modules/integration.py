"""Combine compatible standardized outputs from multiple source systems."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def combine_target_frames(sources: Sequence[tuple[str, str, pd.DataFrame]],
                          include_provenance: bool = True) -> pd.DataFrame:
    """Append mapped target frames after verifying that their target schemas align."""
    if len(sources) < 2:
        raise ValueError("Select at least two mapped source outputs to integrate")
    expected_columns = [str(column) for column in sources[0][2].columns]
    if not expected_columns:
        raise ValueError("Mapped source outputs must contain target fields")
    if include_provenance and {"source_dataset", "source_dataset_id"}.intersection(expected_columns):
        raise ValueError("Provenance fields conflict with target fields. Disable provenance or rename the target fields.")
    frames = []
    for source_name, dataset_id, frame in sources:
        actual_columns = [str(column) for column in frame.columns]
        if actual_columns != expected_columns:
            raise ValueError(f"Mapped output '{source_name}' does not match the selected target schema")
        output = frame.copy(deep=True)
        if include_provenance:
            output["source_dataset"] = source_name
            output["source_dataset_id"] = dataset_id
        frames.append(output)
    return pd.concat(frames, ignore_index=True, sort=False)
