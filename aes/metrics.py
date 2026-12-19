"""Scoring metrics. QWK is the main one, as in the original competition."""
import numpy as np
from sklearn.metrics import cohen_kappa_score

from .config import SCORE_RANGE
from .data import unscale


def to_scores(values, sets):
    return np.array([unscale(v, p) for v, p in zip(values, sets)])


def qwk(true, pred, set_id):
    """Quadratic weighted kappa: 1 = perfect agreement, 0 = chance level."""
    low, high = SCORE_RANGE[int(set_id)]
    return cohen_kappa_score(true, pred, weights="quadratic", labels=range(low, high + 1))


def per_topic(true, pred, sets):
    true, pred, sets = map(np.asarray, (true, pred, sets))
    rows = {}
    for p in np.unique(sets):
        t, y = true[sets == p], pred[sets == p]
        low, high = SCORE_RANGE[int(p)]
        rows[int(p)] = {"qwk": qwk(t, y, p), "accuracy": float((t == y).mean()),
                        "within_1": float((abs(t - y) <= 1).mean()),
                        "mae": float(abs(t - y).mean()),
                        "mae_scaled": float(abs(t - y).mean() / (high - low))}
    return rows


def mean_qwk(true, pred, sets):
    return float(np.mean([r["qwk"] for r in per_topic(true, pred, sets).values()]))
