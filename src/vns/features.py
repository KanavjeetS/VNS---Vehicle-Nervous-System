"""Hand-crafted summary statistics of a window, for the tree baseline."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

STAT_NAMES = ("last", "mean", "std", "min", "max", "slope")


def window_statistics(windows: np.ndarray) -> np.ndarray:
    """Per-feature statistics of each window.

    ``windows`` has shape ``(n, window, n_features)``; the result has shape
    ``(n, n_features * 6)`` ordered as ``STAT_NAMES`` blocks. ``slope`` is the least-squares
    slope against the time index inside the window (0 for a one-step window).
    """
    if windows.ndim != 3:
        raise ValueError("expected windows of shape (n, window, n_features)")
    n, length, _ = windows.shape
    x = windows.astype(np.float64)
    t = np.arange(length, dtype=np.float64)
    t_centered = t - t.mean()
    denom = float(np.sum(t_centered**2))
    if denom > 0:
        slope = np.einsum("t,ntf->nf", t_centered, x - x.mean(axis=1, keepdims=True)) / denom
    else:
        slope = np.zeros((n, x.shape[2]))
    stats = [x[:, -1, :], x.mean(axis=1), x.std(axis=1), x.min(axis=1), x.max(axis=1), slope]
    return np.concatenate(stats, axis=1)


def statistic_names(features: Sequence[str]) -> list[str]:
    """Column names matching :func:`window_statistics` output."""
    return [f"{feature}_{stat}" for stat in STAT_NAMES for feature in features]
