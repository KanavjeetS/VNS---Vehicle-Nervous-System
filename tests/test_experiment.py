from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vns.cli import main
from vns.experiment import ExperimentConfig, parse_subsets, run, save, split_units
from vns.models.baselines import GbmConfig
from vns.models.config import CnnConfig

FAST = ExperimentConfig(
    subsets=("FD001",),
    cnn_seeds=(0, 1),
    gbm=GbmConfig(max_iter=30),
    cnn=CnnConfig(channels=(4, 1), kernel_sizes=(3, 3), hidden=8, max_epochs=2, patience=2),
)


def test_split_units_holds_out_whole_engines() -> None:
    units = np.repeat(np.arange(1, 21), 5)
    fit, val = split_units(units, 0.2, seed=0)
    assert set(units[fit]).isdisjoint(set(units[val]))
    assert len(set(units[val])) == 4
    assert (fit | val).all()


def test_end_to_end_on_synthetic_data(synthetic_dir: Path, tmp_path: Path) -> None:
    results = run(synthetic_dir, FAST, log=lambda _: None)
    sub = results["subsets"]["FD001"]
    assert sub["n_test_units"] == 4
    assert not sub["data_provenance"]["pinned_files_match"]
    assert set(sub["data_provenance"]["sha256"]) == {
        "train_FD001.txt",
        "test_FD001.txt",
        "RUL_FD001.txt",
    }
    assert set(sub["models"]) == {"ridge_last_cycle", "gbm_window_stats", "cnn_1d"}
    assert len(sub["models"]["cnn_1d"]["seeds"]) == 2
    for name in ("ridge_last_cycle", "gbm_window_stats"):
        assert sub["models"][name]["rmse"] >= 0
    save(results, tmp_path / "out")
    reloaded = json.loads((tmp_path / "out" / "results.json").read_text())
    assert reloaded["config"]["window"] == 30
    table = (tmp_path / "out" / "RESULTS.md").read_text()
    assert "| FD001 | 4 |" in table


def test_parse_subsets() -> None:
    assert parse_subsets(["fd001", "FD004"]) == ("FD001", "FD004")
    with pytest.raises(ValueError, match="unknown subsets"):
        parse_subsets(["FD005"])


def test_cli_verify_fails_cleanly_on_missing_data(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["verify", "--data-dir", str(tmp_path)]) == 1
    assert "missing: RUL_FD001.txt" in capsys.readouterr().err


def test_cli_evaluate_on_synthetic_data(synthetic_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "results"
    code = main(
        [
            "evaluate", "--data-dir", str(synthetic_dir), "--out", str(out),
            "--subsets", "FD001", "--seeds", "0", "--max-epochs", "1", "--skip-verify",
        ]
    )  # fmt: skip
    assert code == 0
    assert json.loads((out / "results.json").read_text())["config"]["cnn_seeds"] == [0]
    (out / "RESULTS.md").unlink()
    assert main(["report", "--results", str(out / "results.json")]) == 0
    assert (out / "RESULTS.md").read_text().startswith("# C-MAPSS results")


def test_only_held_out_engines_change_validation_not_cnn_fit_or_test(synthetic_dir: Path) -> None:
    """An intervention isolates regression from mere assertions about disjoint ID lists."""
    from vns.data import INFORMATIVE_SENSORS, read_cycles
    from vns.experiment import prepare

    baseline = prepare(synthetic_dir, "FD001", FAST)
    assert set(baseline.cnn.fit_ids).isdisjoint(baseline.cnn.val_ids)
    frame = read_cycles(synthetic_dir / "train_FD001.txt")
    held_out = frame["unit"].isin(baseline.cnn.val_ids)
    frame.loc[held_out, INFORMATIVE_SENSORS] += 500.0
    frame.to_csv(synthetic_dir / "train_FD001.txt", sep=" ", header=False, index=False)
    changed = prepare(synthetic_dir, "FD001", FAST)

    np.testing.assert_array_equal(changed.cnn.x_fit, baseline.cnn.x_fit)
    np.testing.assert_array_equal(changed.cnn.y_fit, baseline.cnn.y_fit)
    np.testing.assert_array_equal(changed.cnn.x_test, baseline.cnn.x_test)
    assert not np.array_equal(changed.cnn.x_val, baseline.cnn.x_val)
    # Positive control: baseline preprocessing intentionally uses the whole training set.
    assert not np.array_equal(changed.x_test, baseline.x_test)


@pytest.mark.parametrize("fraction", [0.0, -1.0, 1.0, float("nan")])
def test_split_rejects_invalid_fraction(fraction: float) -> None:
    with pytest.raises(ValueError, match="fraction"):
        split_units(np.array([1, 2]), fraction, 0)


def test_split_requires_two_engines_and_retains_both_sides() -> None:
    with pytest.raises(ValueError, match="at least two"):
        split_units(np.array([1]), 0.5, 0)
    fit, val = split_units(np.array([1, 2]), 0.99, 0)
    assert sum(fit) == sum(val) == 1


def test_six_condition_centroids_exclude_validation_settings(synthetic_dir: Path) -> None:
    from tests.conftest import write_synthetic_cmapss
    from vns.data import INFORMATIVE_SENSORS, SETTING_COLUMNS, read_cycles
    from vns.experiment import prepare

    write_synthetic_cmapss(synthetic_dir, subset="FD002")
    path = synthetic_dir / "train_FD002.txt"
    frame = read_cycles(path)
    # Deliberately well-separated regimes spanning each engine.
    for i, col in enumerate(SETTING_COLUMNS, 1):
        frame[col] = ((frame["cycle"] - 1) % 6).astype(float) * i
    frame.to_csv(path, sep=" ", index=False, header=False)
    first = prepare(synthetic_dir, "FD002", FAST).cnn
    hold = frame["unit"].isin(first.val_ids)
    frame.loc[hold, SETTING_COLUMNS] += 1000.0
    frame.loc[hold, INFORMATIVE_SENSORS] += 500.0
    frame.to_csv(path, sep=" ", index=False, header=False)
    second = prepare(synthetic_dir, "FD002", FAST).cnn
    np.testing.assert_array_equal(first.x_fit, second.x_fit)
    np.testing.assert_array_equal(first.x_test, second.x_test)
    assert not np.array_equal(first.x_val, second.x_val)
