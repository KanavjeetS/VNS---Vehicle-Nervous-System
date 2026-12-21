"""Classical baselines: ridge regression on the last cycle and gradient boosting on window stats."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from vns.features import window_statistics


@dataclass(frozen=True)
class GbmConfig:
    max_iter: int = 400
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 40
    l2_regularization: float = 1.0


class LastCycleRidge:
    """Linear model on the normalised sensors of the most recent cycle only."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.model = Ridge(alpha=alpha)

    def fit(self, windows: np.ndarray, y: np.ndarray) -> LastCycleRidge:
        self.model.fit(windows[:, -1, :], y)
        return self

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(windows[:, -1, :]), dtype=np.float64)


class WindowStatsGbm:
    """Histogram gradient boosting on per-sensor window statistics (last/mean/std/min/max/slope)."""

    def __init__(self, config: GbmConfig | None = None, seed: int = 0) -> None:
        cfg = config or GbmConfig()
        self.model = HistGradientBoostingRegressor(
            max_iter=cfg.max_iter,
            learning_rate=cfg.learning_rate,
            max_leaf_nodes=cfg.max_leaf_nodes,
            min_samples_leaf=cfg.min_samples_leaf,
            l2_regularization=cfg.l2_regularization,
            early_stopping=False,
            random_state=seed,
        )

    def fit(self, windows: np.ndarray, y: np.ndarray) -> WindowStatsGbm:
        self.model.fit(window_statistics(windows), y)
        return self

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(window_statistics(windows)), dtype=np.float64)
