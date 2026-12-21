from __future__ import annotations

import math

import pytest

from vns.metrics import nasa_score, rmse


def test_rmse_hand_computed() -> None:
    # errors 3 and -4 -> sqrt((9 + 16) / 2)
    assert rmse([10, 10], [13, 6]) == pytest.approx(math.sqrt(12.5))
    assert rmse([5, 5], [5, 5]) == 0.0


def test_nasa_score_hand_computed() -> None:
    # d = pred - true = [-10, 0, 13]
    # early: exp(10/13) - 1 = 1.158106; exact: 0; late: exp(13/10) - 1 = 2.669297
    expected = (math.exp(10 / 13) - 1) + 0.0 + (math.exp(1.3) - 1)
    assert expected == pytest.approx(3.827402, abs=1e-6)
    assert nasa_score([10, 10, 10], [0, 10, 23]) == pytest.approx(expected, rel=1e-12)


def test_nasa_score_penalises_late_more_than_early() -> None:
    early = nasa_score([50], [40])
    late = nasa_score([50], [60])
    assert early == pytest.approx(math.exp(10 / 13) - 1)
    assert late == pytest.approx(math.e - 1)
    assert late > early


@pytest.mark.parametrize("fn", [rmse, nasa_score])
def test_metrics_reject_bad_input(fn: object) -> None:
    assert callable(fn)
    with pytest.raises(ValueError, match="shape"):
        fn([1, 2], [1])
    with pytest.raises(ValueError, match="empty"):
        fn([], [])
