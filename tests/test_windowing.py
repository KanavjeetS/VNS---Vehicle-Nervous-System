from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vns.features import statistic_names, window_statistics
from vns.windowing import make_last_windows, make_training_windows


def _frame() -> pd.DataFrame:
    # unit 2 has 5 cycles, unit 1 has 3; rows deliberately out of order
    rows = [(2, c, float(10 * 2 + c)) for c in (5, 1, 2, 3, 4)] + [
        (1, c, float(c)) for c in (1, 2, 3)
    ]
    frame = pd.DataFrame(rows, columns=["unit", "cycle", "s2"])
    frame["rul"] = frame.groupby("unit")["cycle"].transform("max") - frame["cycle"]
    return frame


def test_training_windows_count_order_and_labels() -> None:
    x, y, units = make_training_windows(_frame(), ["s2"], window=3)
    # unit 1: 3 - 3 + 1 = 1 window; unit 2: 5 - 3 + 1 = 3 windows; final (failure) window included
    assert x.shape == (4, 3, 1)
    assert units.tolist() == [1, 2, 2, 2]
    assert y.tolist() == [0, 2, 1, 0]
    assert x[0, :, 0].tolist() == [1, 2, 3]
    assert x[-1, :, 0].tolist() == [23, 24, 25]  # sorted by cycle despite shuffled input


def test_units_shorter_than_window_are_skipped_for_training() -> None:
    x, y, units = make_training_windows(_frame(), ["s2"], window=4)
    assert set(units.tolist()) == {2}
    assert len(x) == len(y) == 2


def test_training_windows_empty_when_no_unit_is_long_enough() -> None:
    x, y, units = make_training_windows(_frame(), ["s2"], window=10)
    assert x.shape == (0, 10, 1)
    assert len(y) == len(units) == 0


def test_last_windows_left_pad_short_units_with_first_cycle() -> None:
    x, units = make_last_windows(_frame(), ["s2"], window=4)
    assert units.tolist() == [1, 2]
    assert x[0, :, 0].tolist() == [1, 1, 2, 3]  # padded by repeating cycle 1
    assert x[1, :, 0].tolist() == [22, 23, 24, 25]


def test_window_of_one_and_invalid_window() -> None:
    x, _ = make_last_windows(_frame(), ["s2"], window=1)
    assert x[:, 0, 0].tolist() == [3, 25]
    with pytest.raises(ValueError, match="window"):
        make_last_windows(_frame(), ["s2"], window=0)
    with pytest.raises(ValueError, match="window"):
        make_training_windows(_frame(), ["s2"], window=0)


def test_window_statistics_on_a_ramp() -> None:
    ramp = np.arange(5, dtype=np.float32).reshape(1, 5, 1) * 2.0  # 0, 2, 4, 6, 8
    stats = window_statistics(ramp)
    last, mean, std, lo, hi, slope = stats[0]
    assert (last, mean, lo, hi) == (8.0, 4.0, 0.0, 8.0)
    assert std == pytest.approx(np.std([0, 2, 4, 6, 8]))
    assert slope == pytest.approx(2.0)
    assert statistic_names(["s2"]) == [
        "s2_last",
        "s2_mean",
        "s2_std",
        "s2_min",
        "s2_max",
        "s2_slope",
    ]


def test_window_statistics_single_step_has_zero_slope() -> None:
    stats = window_statistics(np.ones((2, 1, 3), dtype=np.float32))
    assert stats.shape == (2, 18)
    assert np.all(stats[:, -3:] == 0.0)
    with pytest.raises(ValueError, match="shape"):
        window_statistics(np.ones((2, 3)))
