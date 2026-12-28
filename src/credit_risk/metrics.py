"""Metrics used by banks for PD models."""
import numpy as np
from sklearn.metrics import roc_auc_score


def gini(y_true, y_score) -> float:
    """Gini = 2 * AUC - 1."""
    return 2 * roc_auc_score(y_true, y_score) - 1


def ks_statistic(y_true, y_score) -> float:
    """Max distance between the cumulative score distributions of bads and goods."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    order = np.argsort(y_score)
    y_sorted = y_true[order]
    cum_bad = np.cumsum(y_sorted) / max(y_sorted.sum(), 1)
    cum_good = np.cumsum(1 - y_sorted) / max((1 - y_sorted).sum(), 1)
    return float(np.max(np.abs(cum_bad - cum_good)))
