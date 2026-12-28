import numpy as np

from credit_risk.metrics import gini, ks_statistic


def test_perfect_model():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert gini(y, s) == 1.0
    assert ks_statistic(y, s) == 1.0
