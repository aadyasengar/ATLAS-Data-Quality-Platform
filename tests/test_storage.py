import pandas as pd
import pytest

from modules.storage import load_processed_frame, persist_processed_frame


def test_processed_run_preserves_identifiers_literals_and_nullable_types(tmp_path):
    original = pd.DataFrame({
        "id": pd.Series(["00123", "00456", pd.NA], dtype="string"),
        "code": pd.Series(["NA", "", "NULL"], dtype="string"),
        "amount": pd.Series([1.25, pd.NA, 3.5], dtype="Float64"),
        "active": pd.Series([True, False, pd.NA], dtype="boolean"),
    })
    persist_processed_frame(original, "run-1", tmp_path)
    restored = load_processed_frame("run-1", tmp_path)
    pd.testing.assert_frame_equal(restored, original)


def test_processed_run_rejects_path_traversal(tmp_path):
    with pytest.raises(ValueError, match="Invalid processing run"):
        load_processed_frame("../outside", tmp_path)
