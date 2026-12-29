import pandas as pd
import pytest

from modules.integration import combine_target_frames


def test_combines_compatible_target_outputs_with_source_provenance():
    first = pd.DataFrame({"customer_id": ["C1"], "full_name": ["Ada"]})
    second = pd.DataFrame({"customer_id": ["C2"], "full_name": ["Grace"]})
    result = combine_target_frames([("E-commerce", "D1", first), ("CRM", "D2", second)])
    assert result.to_dict("records") == [
        {"customer_id": "C1", "full_name": "Ada", "source_dataset": "E-commerce", "source_dataset_id": "D1"},
        {"customer_id": "C2", "full_name": "Grace", "source_dataset": "CRM", "source_dataset_id": "D2"},
    ]
    assert list(first.columns) == ["customer_id", "full_name"]


def test_rejects_incompatible_target_schemas_and_single_source():
    with pytest.raises(ValueError, match="at least two"):
        combine_target_frames([("E-commerce", "D1", pd.DataFrame({"id": [1]}))])
    with pytest.raises(ValueError, match="does not match"):
        combine_target_frames([("E-commerce", "D1", pd.DataFrame({"id": [1]})),
                               ("CRM", "D2", pd.DataFrame({"customer_id": ["C2"]}))])
