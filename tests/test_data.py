from __future__ import annotations

from pathlib import Path

import pytest

from vns.data import COLUMNS, load_subset, read_cycles, read_rul


def test_load_synthetic_subset(synthetic_dir: Path) -> None:
    subset = load_subset(synthetic_dir, "FD001")
    assert list(subset.train.columns) == COLUMNS
    assert subset.train["unit"].nunique() == 6
    assert subset.test["unit"].nunique() == len(subset.test_rul) == 4
    assert subset.test_rul.tolist() == [40, 100, 95, 25]


def test_unknown_subset_is_rejected(synthetic_dir: Path) -> None:
    with pytest.raises(ValueError, match="unknown subset"):
        load_subset(synthetic_dir, "FD009")


def test_wrong_column_count_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "train_FD001.txt"
    path.write_text("1 1 0.0 0.0 100.0\n")
    with pytest.raises(ValueError, match="26 columns"):
        read_cycles(path)


def test_gap_in_cycles_is_rejected(tmp_path: Path) -> None:
    row = " ".join(["0"] * 24)
    path = tmp_path / "train_FD001.txt"
    path.write_text(f"1 1 {row}\n1 3 {row}\n")
    with pytest.raises(ValueError, match="increase by 1"):
        read_cycles(path)


def test_rul_file_must_match_test_units(synthetic_dir: Path) -> None:
    (synthetic_dir / "RUL_FD001.txt").write_text("1\n2\n")
    with pytest.raises(ValueError, match="4 test units but 2"):
        load_subset(synthetic_dir, "FD001")


def test_negative_rul_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "RUL_FD001.txt"
    path.write_text("3\n-1\n")
    with pytest.raises(ValueError, match="non-negative"):
        read_rul(path)
