"""Evaluation metrics used in the C-MAPSS / PHM08 literature."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _errors(y_true: ArrayLike, y_pred: ArrayLike) -> np.ndarray:
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if true.shape != pred.shape:
        raise ValueError(f"shape mismatch: {true.shape} vs {pred.shape}")
    if true.size == 0:
        raise ValueError("cannot score an empty prediction set")
    return pred - true


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root-mean-square error in cycles."""
    d = _errors(y_true, y_pred)
    return float(np.sqrt(np.mean(d**2)))


def nasa_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Asymmetric PHM08 scoring function (Saxena et al., 2008). Lower is better.

    With ``d = predicted - true``: ``exp(-d/13) - 1`` when the model is early (d < 0) and
    ``exp(d/10) - 1`` when it is late (d >= 0), summed over units. Late predictions are
    penalised harder because they mean maintenance after failure. Being a sum, it grows with
    the number of test units, so compare it only within one subset.
    """
    d = _errors(y_true, y_pred)
    per_unit = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(per_unit))
