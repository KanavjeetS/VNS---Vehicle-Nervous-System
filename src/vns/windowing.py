"""Turning per-unit time series into fixed-length windows."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def _left_pad(values: np.ndarray, window: int) -> np.ndarray:
    """Repeat the first row so a series shorter than ``window`` becomes exactly ``window`` long."""
    missing = window - len(values)
    if missing <= 0:
        return values
    return np.concatenate([np.repeat(values[:1], missing, axis=0), values], axis=0)


def _units(frame: pd.DataFrame) -> list[pd.DataFrame]:
    ordered = frame.sort_values(["unit", "cycle"])
    return [group for _, group in ordered.groupby("unit", sort=True)]


def make_training_windows(
    frame: pd.DataFrame,
    features: Sequence[str],
    window: int,
    target: str = "rul",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every full-length window of every unit, labelled with the target at its last cycle.

    Returns ``(X, y, unit_ids)`` with ``X`` of shape ``(n_windows, window, n_features)``.
    A unit with ``T`` cycles yields ``T - window + 1`` windows (the final window, which ends on
    the failure cycle, is included). Units shorter than ``window`` yield none.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ids: list[np.ndarray] = []
    for group in _units(frame):
        if len(group) < window:
            continue
        values = group[list(features)].to_numpy(dtype=np.float32)
        # sliding_window_view puts the window axis last: (n, F, window) -> (n, window, F)
        xs.append(sliding_window_view(values, window, axis=0).transpose(0, 2, 1))
        ys.append(group[target].to_numpy(dtype=np.float32)[window - 1 :])
        ids.append(np.full(len(group) - window + 1, int(group["unit"].iloc[0]), dtype=np.int64))
    if not xs:
        empty = np.empty((0, window, len(features)), dtype=np.float32)
        return empty, np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)


def make_last_windows(
    frame: pd.DataFrame, features: Sequence[str], window: int
) -> tuple[np.ndarray, np.ndarray]:
    """The window ending at each unit's last observed cycle, in ascending unit order.

    This is what the official test protocol scores: one prediction per test unit. Units shorter
    than ``window`` (several in FD002/FD004) are left-padded by repeating their first cycle.
    Returns ``(X, unit_ids)``.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    xs: list[np.ndarray] = []
    ids: list[int] = []
    for group in _units(frame):
        values = group[list(features)].to_numpy(dtype=np.float32)
        xs.append(_left_pad(values, window)[-window:])
        ids.append(int(group["unit"].iloc[0]))
    if not xs:
        return np.empty((0, window, len(features)), dtype=np.float32), np.empty(0, dtype=np.int64)
    return np.stack(xs), np.asarray(ids, dtype=np.int64)
