"""Loading and validating the NASA C-MAPSS turbofan text files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

SUBSETS: Final = ("FD001", "FD002", "FD003", "FD004")

SETTING_COLUMNS: Final = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLUMNS: Final = [f"s{i}" for i in range(1, 22)]
COLUMNS: Final = ["unit", "cycle", *SETTING_COLUMNS, *SENSOR_COLUMNS]

# Number of distinct operating conditions per subset (from the dataset readme).
OPERATING_CONDITIONS: Final = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}

# Sensors that carry degradation signal. The other seven (s1, s5, s6, s10, s16,
# s18, s19) are constant or near-constant within an operating condition, and
# this subset is the one used across most of the C-MAPSS literature.
INFORMATIVE_SENSORS: Final = [
    "s2", "s3", "s4", "s7", "s8", "s9", "s11",
    "s12", "s13", "s14", "s15", "s17", "s20", "s21",
]  # fmt: skip


@dataclass(frozen=True)
class CmapssSubset:
    """One C-MAPSS subset: run-to-failure training data plus the official test split."""

    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    test_rul: np.ndarray  # true RUL at the last test cycle, one value per test unit, in unit order


def _check_subset(subset: str) -> None:
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}; expected one of {SUBSETS}")


def read_cycles(path: Path) -> pd.DataFrame:
    """Read one ``train_FD00x.txt`` / ``test_FD00x.txt`` file and validate its shape and order."""
    frame = pd.read_csv(path, sep=r"\s+", header=None, engine="c")
    if frame.shape[1] != len(COLUMNS):
        raise ValueError(f"{path.name}: expected {len(COLUMNS)} columns, found {frame.shape[1]}")
    frame.columns = pd.Index(COLUMNS)
    if not all(pd.api.types.is_numeric_dtype(frame[c]) for c in COLUMNS):
        raise ValueError(f"{path.name}: non-numeric values found")
    if not np.isfinite(frame.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{path.name}: non-finite or missing values found")
    for column in ("unit", "cycle"):
        ids = frame[column].to_numpy(dtype=np.float64)
        # Exact integers avoid silently truncating identifiers or losing identity through
        # float-backed parsing. C-MAPSS identifiers are small positive integers.
        if not ((ids >= 1) & (ids < 2**53) & (ids == np.floor(ids))).all():
            raise ValueError(f"{path.name}: {column} must contain positive exact integers")

    frame["unit"] = frame["unit"].astype(np.int64)
    frame["cycle"] = frame["cycle"].astype(np.int64)
    groups = frame.groupby("unit")["cycle"]
    if (groups.first() != 1).any():
        raise ValueError(f"{path.name}: cycles must start at 1 within each unit")
    steps = groups.diff().dropna()
    if (steps != 1).any():
        raise ValueError(f"{path.name}: cycles must increase by 1 within each unit")
    return frame


def read_rul(path: Path) -> np.ndarray:
    """Read the ``RUL_FD00x.txt`` ground-truth file (one integer per test unit)."""
    values = pd.read_csv(path, sep=r"\s+", header=None, engine="c")
    if values.shape[1] != 1:
        raise ValueError(f"{path.name}: expected a single column of RUL values")
    rul = values.iloc[:, 0].to_numpy(dtype=np.float64)
    if not (np.isfinite(rul) & (rul >= 0) & (rul == np.floor(rul))).all():
        raise ValueError(f"{path.name}: RUL values must be finite non-negative integers")
    return rul


def load_subset(data_dir: Path, subset: str) -> CmapssSubset:
    """Load train, test and test ground truth for one subset from ``data_dir``."""
    _check_subset(subset)
    train = read_cycles(data_dir / f"train_{subset}.txt")
    test = read_cycles(data_dir / f"test_{subset}.txt")
    test_rul = read_rul(data_dir / f"RUL_{subset}.txt")
    n_test_units = test["unit"].nunique()
    if n_test_units != len(test_rul):
        raise ValueError(
            f"{subset}: {n_test_units} test units but {len(test_rul)} ground-truth RUL values"
        )
    # The official RUL file has no IDs: line i belongs to test unit i (one-based).
    if not np.array_equal(np.sort(test["unit"].unique()), np.arange(1, n_test_units + 1)):
        raise ValueError(f"{subset}: test engine IDs must be contiguous from 1 for RUL alignment")
    return CmapssSubset(name=subset, train=train, test=test, test_rul=test_rul)
