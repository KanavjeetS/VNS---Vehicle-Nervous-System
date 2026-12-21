from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vns.cli import main
from vns.experiment import ExperimentConfig, parse_subsets, run, save, split_units
from vns.models.baselines import GbmConfig
from vns.models.cnn import CnnConfig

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
