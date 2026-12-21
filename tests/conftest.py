"""Shared fixtures: a tiny synthetic dataset in the exact C-MAPSS text format."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vns.data import COLUMNS


def _unit_rows(rng: np.random.Generator, unit: int, life: int, observed: int) -> np.ndarray:
    """``observed`` cycles of an engine that fails after ``life`` cycles."""
    cycles = np.arange(1, observed + 1)
    health = cycles / life  # 0 = new, 1 = failed
    rows = np.zeros((observed, len(COLUMNS)))
    rows[:, 0] = unit
    rows[:, 1] = cycles
    rows[:, 2:5] = [0.0, 0.0, 100.0]
    base = np.linspace(500, 600, 21)
    drift = np.linspace(-5, 5, 21)
    rows[:, 5:] = base + np.outer(health**2, drift) + rng.normal(0, 0.05, (observed, 21))
    return rows


def _write(path: Path, rows: np.ndarray) -> None:
    lines = [" ".join(f"{v:.4f}" if j > 1 else str(int(v)) for j, v in enumerate(r)) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def write_synthetic_cmapss(data_dir: Path, subset: str = "FD001", seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    data_dir.mkdir(parents=True, exist_ok=True)
    train = [
        _unit_rows(rng, u, life, life) for u, life in enumerate([90, 110, 130, 150, 95, 120], 1)
    ]
    test_lives = [100, 140, 115, 105]
    test_obs = [60, 40, 20, 80]  # unit 3 is shorter than the default window of 30
    test = [
        _unit_rows(rng, u, life, obs)
        for u, (life, obs) in enumerate(zip(test_lives, test_obs, strict=True), 1)
    ]
    _write(data_dir / f"train_{subset}.txt", np.concatenate(train))
    _write(data_dir / f"test_{subset}.txt", np.concatenate(test))
    rul = [life - obs for life, obs in zip(test_lives, test_obs, strict=True)]
    (data_dir / f"RUL_{subset}.txt").write_text("\n".join(str(r) for r in rul) + "\n")


@pytest.fixture
def synthetic_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / "raw"
    write_synthetic_cmapss(data_dir)
    return data_dir
