import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from revisit import add_features, best_cost_threshold, expected_cost, psi


def sample():
    return pd.DataFrame({
        "credit_amount": [1000, 5000], "duration_in_month": [10, 50],
        "age": [30, 60]})


def test_add_features_ratios_and_bins():
    out = add_features(sample())
    assert out["monthly_debt_payments"].tolist() == [100.0, 100.0]
    assert out["age_cat"].tolist() == ["young", "elder"]
    assert np.allclose(out["log_credit_amount"], np.log([1000, 5000]))


def test_expected_cost_weights_missed_defaults():
    y = np.array([1, 1, 0, 0])
    pred = np.array([0, 1, 1, 0])  # one FN, one FP
    assert expected_cost(y, pred) == (5.0 + 1.0) / 4


def test_cost_threshold_prefers_recall_when_fn_expensive():
    y = np.array([1, 1, 1, 0, 0, 0])
    proba = np.array([0.4, 0.35, 0.3, 0.25, 0.2, 0.1])
    assert best_cost_threshold(y, proba) <= 0.3


def test_psi_zero_for_identical_distributions():
    x = np.linspace(0, 1, 500)
    assert psi(x, x) < 1e-6
