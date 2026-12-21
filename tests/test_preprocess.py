from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vns.preprocess import ConditionNormalizer, add_rul_labels


def _frame(units: list[int], cycles: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"unit": units, "cycle": cycles})


def test_rul_counts_down_to_zero_at_last_cycle() -> None:
    out = add_rul_labels(_frame([1] * 5, [1, 2, 3, 4, 5]), cap=None)
    assert out["rul"].tolist() == [4, 3, 2, 1, 0]


def test_rul_cap_gives_piecewise_linear_target() -> None:
    out = add_rul_labels(_frame([1] * 5, [1, 2, 3, 4, 5]), cap=2)
    assert out["rul"].tolist() == [2, 2, 2, 1, 0]


def test_rul_is_computed_per_unit_and_input_is_not_mutated() -> None:
    frame = _frame([1, 1, 1, 2, 2], [1, 2, 3, 1, 2])
    out = add_rul_labels(frame, cap=125)
    assert out["rul"].tolist() == [2, 1, 0, 1, 0]
    assert "rul" not in frame.columns


def test_rul_cap_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        add_rul_labels(_frame([1], [1]), cap=0)


def _two_condition_frame(rng: np.random.Generator, n: int = 400) -> pd.DataFrame:
    condition = rng.integers(0, 2, n)
    settings = np.where(condition[:, None] == 0, [0.0, 0.0, 100.0], [42.0, 0.84, 60.0])
    settings = settings + rng.normal(0, 0.001, settings.shape)
    s2 = np.where(condition == 0, 600.0, 550.0) + rng.normal(0, np.where(condition == 0, 2, 5))
    return pd.DataFrame(
        {
            "setting_1": settings[:, 0],
            "setting_2": settings[:, 1],
            "setting_3": settings[:, 2],
            "s2": s2,
            "s5": np.where(condition == 0, 14.62, 10.0),  # constant inside each condition
            "true_condition": condition,
        }
    )


def test_condition_normalizer_standardises_within_each_condition() -> None:
    rng = np.random.default_rng(0)
    frame = _two_condition_frame(rng)
    out = ConditionNormalizer(["s2", "s5"], n_conditions=2).fit_transform(frame)
    for c in (0, 1):
        rows = out[frame["true_condition"] == c]
        assert rows["s2"].mean() == pytest.approx(0.0, abs=1e-9)
        assert rows["s2"].std(ddof=0) == pytest.approx(1.0, rel=1e-9)
        # constant sensor: no division by zero, maps to exactly 0
        assert np.allclose(rows["s5"], 0.0)


def test_condition_normalizer_applies_training_statistics_to_new_data() -> None:
    rng = np.random.default_rng(1)
    train, test = _two_condition_frame(rng), _two_condition_frame(rng, n=50)
    norm = ConditionNormalizer(["s2"], n_conditions=2).fit(train)
    assigned = norm.assign_conditions(test)
    # cluster ids are arbitrary, but they must partition rows exactly like the true conditions
    assert len(set(zip(assigned, test["true_condition"], strict=True))) == 2
    out = norm.transform(test)
    assert np.isfinite(out["s2"]).all()
    assert out["s2"].abs().max() < 6


def test_global_normalisation_when_single_condition() -> None:
    frame = pd.DataFrame(
        {"setting_1": 0.0, "setting_2": 0.0, "setting_3": 100.0, "s2": [1.0, 2.0, 3.0]}
    )
    out = ConditionNormalizer(["s2"]).fit_transform(frame)
    expected = (np.array([1.0, 2.0, 3.0]) - 2.0) / np.std([1.0, 2.0, 3.0])
    assert np.allclose(out["s2"], expected)


def test_normalizer_must_be_fitted() -> None:
    norm = ConditionNormalizer(["s2"], n_conditions=6)
    with pytest.raises(RuntimeError, match="not fitted"):
        norm.transform(pd.DataFrame({"s2": [1.0]}))
    with pytest.raises(ValueError, match="n_conditions"):
        ConditionNormalizer(["s2"], n_conditions=0)
