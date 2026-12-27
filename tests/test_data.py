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


@pytest.mark.parametrize(("column", "value"), [(0, "1.5"), (0, "0"), (1, "1.3"), (5, "inf")])
def test_inexact_ids_and_nonfinite_sensors_are_rejected(
    tmp_path: Path, column: int, value: str
) -> None:
    row = ["1", "1"] + ["0"] * 24
    row[column] = value
    path = tmp_path / "train_FD001.txt"
    path.write_text(" ".join(row) + "\n")
    with pytest.raises(ValueError, match=r"exact integers|non-finite"):
        read_cycles(path)


@pytest.mark.parametrize("value", ["inf", "2.5"])
def test_invalid_rul_is_rejected(tmp_path: Path, value: str) -> None:
    path = tmp_path / "RUL_FD001.txt"
    path.write_text(value + "\n")
    with pytest.raises(ValueError, match="finite non-negative integers"):
        read_rul(path)


def test_invalid_test_engine_alignment_is_rejected(synthetic_dir: Path) -> None:
    test_file = synthetic_dir / "test_FD001.txt"
    data = read_cycles(test_file)
    data["unit"] += 10
    data.to_csv(test_file, sep=" ", header=False, index=False)
    with pytest.raises(ValueError, match="contiguous from 1"):
        load_subset(synthetic_dir, "FD001")
