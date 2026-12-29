import pandas as pd

from modules.cleaning import duplicate_preview, missing_value_proposal, standardization_proposal, value_mapping_proposal


def test_duplicate_preview_retains_selected_record_and_preserves_source():
    source = pd.DataFrame({"id": [1, 1, 2], "value": ["a", "b", "c"]})
    before = source.copy(deep=True)
    result = duplicate_preview(source, ["id"], keep="last")
    assert len(result.frame) == 2
    assert result.frame.loc[0, "value"] == "b"
    assert result.affected_records == 1
    assert result.preview.loc[0, "Action"] == "Remove duplicate · keep last"
    pd.testing.assert_frame_equal(source, before)


def test_missing_value_preview_supports_mean_mode_custom_and_explicit_drop():
    source = pd.DataFrame({"amount": [2.0, None, 4.0], "city": ["Delhi", None, "Delhi"]})
    mean = missing_value_proposal(source, "amount", "Mean")
    assert mean.frame.loc[1, "amount"] == 3
    assert mean.preview.loc[0, "Proposed value"] == "3.0"
    mode = missing_value_proposal(source, "city", "Mode")
    assert mode.frame.loc[1, "city"] == "Delhi"
    custom = missing_value_proposal(source, "city", "Replace with value", "Unknown")
    assert custom.frame.loc[1, "city"] == "Unknown"
    dropped = missing_value_proposal(source, "city", "Drop rows")
    assert len(dropped.frame) == 2
    assert dropped.preview.loc[0, "Proposed value"] == "<row removed>"


def test_standardization_and_value_mapping_show_original_and_proposed_values():
    source = pd.DataFrame({"name": ["  ADA LOVELACE  ", "grace hopper"], "email": [" X@Y.COM ", None]})
    trimmed = standardization_proposal(source, "name", "PROPER CASE")
    assert trimmed.frame.loc[0, "name"] == "Ada Lovelace"
    assert trimmed.preview.loc[0, "Original value"] == "  ADA LOVELACE  "
    email = standardization_proposal(source, "email", "EMAIL NORMALIZATION")
    assert email.frame.loc[0, "email"] == "x@y.com"
    mapped = value_mapping_proposal(pd.DataFrame({"city": ["CHENNAI", "Delhi"]}), "city", {"chennai": "Chennai"})
    assert mapped.frame.loc[0, "city"] == "Chennai"
    assert mapped.affected_records == 1
