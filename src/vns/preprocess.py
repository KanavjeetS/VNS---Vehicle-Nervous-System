"""RUL labelling and operating-condition-aware normalisation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from vns.data import SETTING_COLUMNS

DEFAULT_RUL_CAP = 125


def add_rul_labels(frame: pd.DataFrame, cap: int | None = DEFAULT_RUL_CAP) -> pd.DataFrame:
    """Return a copy of a run-to-failure frame with an ``rul`` column.

    RUL at a cycle is ``last_cycle_of_unit - cycle``, so the final recorded cycle has RUL 0.
    With ``cap`` set, labels are clipped to a piece-wise linear target: early in life the
    engine is treated as healthy (RUL = cap) because no degradation is observable yet.
    """
    if cap is not None and cap <= 0:
        raise ValueError("cap must be positive")
    out = frame.copy()
    last_cycle = out.groupby("unit")["cycle"].transform("max")
    rul = (last_cycle - out["cycle"]).astype(np.float64)
    out["rul"] = rul.clip(upper=cap) if cap is not None else rul
    return out


class ConditionNormalizer:
    """Standardise sensors separately inside each operating condition.

    FD002 and FD004 mix six flight conditions whose sensor levels differ far more than the
    degradation signal does. The conditions form tight clusters in the three setting columns,
    so they are found with k-means fitted on the training data only, and each sensor is
    z-scored with the mean and standard deviation of its own condition. With
    ``n_conditions=1`` this is ordinary global standardisation.
    """

    def __init__(self, features: Sequence[str], n_conditions: int = 1, seed: int = 0) -> None:
        if n_conditions < 1:
            raise ValueError("n_conditions must be >= 1")
        self.features = list(features)
        self.n_conditions = n_conditions
        self.seed = seed
        self._kmeans: KMeans | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def assign_conditions(self, frame: pd.DataFrame) -> np.ndarray:
        """Return the operating-condition index (0..n_conditions-1) of every row."""
        if self.n_conditions == 1:
            return np.zeros(len(frame), dtype=np.int64)
        if self._kmeans is None:
            raise RuntimeError("ConditionNormalizer is not fitted")
        settings = frame[SETTING_COLUMNS].to_numpy(dtype=np.float64)
        return np.asarray(self._kmeans.predict(settings), dtype=np.int64)

    def fit(self, frame: pd.DataFrame) -> ConditionNormalizer:
        if self.n_conditions > 1:
            settings = frame[SETTING_COLUMNS].to_numpy(dtype=np.float64)
            self._kmeans = KMeans(n_clusters=self.n_conditions, n_init=10, random_state=self.seed)
            self._kmeans.fit(settings)
        conditions = self.assign_conditions(frame)
        values = frame[self.features].to_numpy(dtype=np.float64)
        mean = np.zeros((self.n_conditions, len(self.features)))
        std = np.ones((self.n_conditions, len(self.features)))
        for c in range(self.n_conditions):
            rows = values[conditions == c]
            if len(rows) == 0:
                raise ValueError(f"operating condition {c} has no training rows")
            mean[c] = rows.mean(axis=0)
            sd = rows.std(axis=0)
            # A sensor that is constant inside a condition carries no information there;
            # dividing by 1 keeps it at 0 instead of producing inf/NaN.
            std[c] = np.where(sd > 1e-8, sd, 1.0)
        self._mean, self._std = mean, std
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self._mean is None or self._std is None:
            raise RuntimeError("ConditionNormalizer is not fitted")
        conditions = self.assign_conditions(frame)
        values = frame[self.features].to_numpy(dtype=np.float64)
        out = frame.copy()
        out[self.features] = (values - self._mean[conditions]) / self._std[conditions]
        return out

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(frame).transform(frame)
