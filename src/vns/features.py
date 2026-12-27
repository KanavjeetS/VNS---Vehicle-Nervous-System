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
    n, length, n_features = windows.shape
    if length < 1 or n_features < 1:
        raise ValueError("window length and feature count must be positive")
    # C-MAPSS can contain tens of thousands of overlapping windows. Converting every
    # training window to float64 at once, then centering it, creates multiple huge
    # temporary arrays. Keep the existing arithmetic and reduce in bounded batches.
    output = np.empty((n, n_features * len(STAT_NAMES)), dtype=np.float64)
    batch_size = max(1, (4 * 1024 * 1024) // (8 * length * n_features))
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        output[start:stop] = _window_statistics_batch(windows[start:stop])
    return output


def _window_statistics_batch(windows: np.ndarray) -> np.ndarray:
    n, length, _ = windows.shape
    x = windows.astype(np.float64, copy=False)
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
