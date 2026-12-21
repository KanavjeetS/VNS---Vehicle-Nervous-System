from __future__ import annotations

import numpy as np
import pytest

from vns.models.baselines import GbmConfig, LastCycleRidge, WindowStatsGbm
from vns.models.cnn import CnnConfig, CnnRegressor

TINY = CnnConfig(
    channels=(4, 1), kernel_sizes=(3, 3), hidden=8, dropout=0.0, batch_size=32,
    max_epochs=40, patience=40, rul_cap=125.0,
)  # fmt: skip


def _windows(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """RUL is a deterministic function of the window's level, plus a little noise."""
    rng = np.random.default_rng(seed)
    level = rng.uniform(0, 1, n)
    x = level[:, None, None] + rng.normal(0, 0.05, (n, 10, 2))
    return x.astype(np.float32), (125.0 * (1 - level)).astype(np.float32)


def test_cnn_learns_a_simple_mapping_and_is_deterministic() -> None:
    x, y = _windows(600, seed=0)
    xv, yv = _windows(200, seed=1)
    a = CnnRegressor(TINY, seed=3).fit(x, y, xv, yv)
    b = CnnRegressor(TINY, seed=3).fit(x, y, xv, yv)
    pred = a.predict(xv)
    baseline = float(np.sqrt(np.mean((yv - y.mean()) ** 2)))
    assert a.result is not None
    assert a.result.best_val_rmse < 0.5 * baseline
    assert np.allclose(pred, b.predict(xv))
    assert pred.min() >= 0.0
    assert pred.max() <= TINY.rul_cap


def test_cnn_validation_and_unfitted_errors() -> None:
    model = CnnRegressor(TINY)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict(np.zeros((1, 10, 2), dtype=np.float32))
    empty = np.zeros((0, 10, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="non-empty"):
        model.fit(empty, np.zeros(0), empty, np.zeros(0))


def test_cnn_rejects_bad_architecture() -> None:
    x, y = _windows(64, seed=0)
    with pytest.raises(ValueError, match="same length"):
        CnnRegressor(CnnConfig(channels=(4,), kernel_sizes=(3, 3))).fit(x, y, x, y)
    with pytest.raises(ValueError, match="activation"):
        CnnRegressor(CnnConfig(activation="gelu")).fit(x, y, x, y)


def test_baselines_fit_and_predict_shapes() -> None:
    x, y = _windows(300, seed=0)
    ridge = LastCycleRidge().fit(x, y)
    gbm = WindowStatsGbm(GbmConfig(max_iter=50)).fit(x, y)
    for model in (ridge, gbm):
        pred = model.predict(x[:7])
        assert pred.shape == (7,)
        assert np.isfinite(pred).all()
    assert np.sqrt(np.mean((gbm.predict(x) - y) ** 2)) < 15
