import numpy as np
import pandas as pd

from modules.anomaly import detect_anomalies, detect_iqr, detect_isolation_forest, detect_zscore


def test_iqr_and_zscore_flag_real_outlier_values_with_reasons():
    frame = pd.DataFrame({"customer_id": [f"C{i}" for i in range(25)],
                          "amount": [10, 11, 9, 12, 10, 8, 11, 10, 9, 12, 10, 11, 9, 10, 12, 8, 11, 9, 10, 12, 10, 11, 9, -50, 100]})
    iqr = detect_iqr(frame, ["amount"], multiplier=1.5)
    zscore = detect_zscore(frame, ["amount"], threshold=2.0)
    assert {row["value"] for row in iqr} == {-50.0, 100.0}
    assert any(row["record_identifier"] == "C23" for row in iqr)
    assert zscore
    assert all("threshold" in row["explanation"] for row in zscore)


def test_isolation_forest_is_seeded_and_detects_multivariate_outlier():
    rng = np.random.default_rng(7)
    normal = rng.normal(0, 0.5, size=(80, 2))
    values = np.vstack([normal, [8.0, 9.0]])
    frame = pd.DataFrame(values, columns=["x", "y"])
    first = detect_isolation_forest(frame, ["x", "y"], contamination=0.03, random_state=42, n_estimators=100)
    second = detect_isolation_forest(frame, ["x", "y"], contamination=0.03, random_state=42, n_estimators=100)
    assert first == second
    assert first
    assert first[-1]["value"] == {"x": 8.0, "y": 9.0}
    assert first[-1]["method"] == "Isolation Forest"


def test_detection_handles_no_numeric_data_and_invalid_parameters():
    assert detect_iqr(pd.DataFrame({"x": ["bad", None]}), ["x"]) == []
    assert detect_anomalies(pd.DataFrame({"x": [1, 2]}), "IQR", ["x"], {"multiplier": 1.5}) == []
