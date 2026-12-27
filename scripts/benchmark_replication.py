"""Reproduce the frozen FD002 simulation protocol; never writes raw data or model weights."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import shutil
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np

from vns import experiment
from vns.data import INFORMATIVE_SENSORS, OPERATING_CONDITIONS, load_subset
from vns.download import EXPECTED_SHA256, verify
from vns.features import window_statistics
from vns.metrics import nasa_score
from vns.models.baselines import LastCycleRidge, WindowStatsGbm
from vns.models.cnn import CnnRegressor
from vns.preprocess import ConditionNormalizer

NAME = "FD002"


def scores(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {
        "n": len(y),
        "rmse": float(np.mean(err**2) ** 0.5),
        "mae": float(np.mean(abs(err))),
        "bias": float(np.mean(err)),
        "mean_prediction": float(np.mean(pred)),
        "mean_truth": float(np.mean(y)),
        "nasa_sum": nasa_score(y, pred),
    }


def summarize(y: np.ndarray, pred: np.ndarray, regime: np.ndarray) -> dict[str, Any]:
    if not np.isfinite(pred).all() or pred.shape != y.shape:
        raise ValueError("invalid predictions")
    band = np.digitize(pred, (40.0, 80.0))

    def groups(group_ids: np.ndarray) -> dict[str, dict[str, float]]:
        return {
            str(v): scores(y[group_ids == v], pred[group_ids == v]) for v in np.unique(group_ids)
        }

    return {
        "pooled": scores(y, pred),
        "regime": groups(regime),
        "predicted_rul_band": groups(band),
        "prediction_sha256_le_f64": hashlib.sha256(pred.astype("<f8").tobytes()).hexdigest(),
    }


def run(args: argparse.Namespace) -> None:
    run_dir = args.output
    run_dir.mkdir(exist_ok=True, parents=True)
    path = run_dir / f"{args.arm}.json"
    if path.exists():
        raise FileExistsError(path)
    root = Path(experiment.__file__).resolve().parents[2]
    git_exe = shutil.which("git")
    if git_exe is None:
        raise RuntimeError("git not found")

    def git(*cmd: str) -> str:
        return subprocess.check_output([str(git_exe), "-C", str(root), *cmd], text=True).strip()  # noqa: S603

    if git("status", "--porcelain", "--", "src/vns"):
        raise RuntimeError("benchmark source has uncommitted package changes")
    verify(args.data)
    cfg = experiment.ExperimentConfig()
    source_files = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            root / "src/vns/experiment.py",
            root / "src/vns/data.py",
            root / "src/vns/models/cnn.py",
            root / "src/vns/models/baselines.py",
        )
    }
    receipt: dict[str, Any] = {
        "arm": args.arm,
        "source_tree": git("rev-parse", "HEAD:src/vns"),
        "checkout": git("rev-parse", "HEAD"),
        "files": source_files,
        "verified_data": dict(EXPECTED_SHA256),
        "runtime": platform.python_version(),
        "versions": {k: version(k) for k in ("numpy", "scikit-learn", "jax", "jaxlib", "pandas")},
        "subset": NAME,
        "settings": asdict(cfg),
        "actual_cnn_seeds": [0] if args.arm != "controls" else [],
        "models": {},
    }
    raw = load_subset(args.data, NAME)
    last = raw.test.sort_values(["unit", "cycle"]).groupby("unit").tail(1)
    if not np.array_equal(last.unit.to_numpy(), np.arange(1, len(last) + 1)):
        raise ValueError("test units must align with official target vector")
    cluster = ConditionNormalizer(INFORMATIVE_SENSORS, OPERATING_CONDITIONS[NAME]).fit(raw.train)
    reg = cluster.assign_conditions(last)
    receipt["last_cycle_regime_n"] = np.bincount(reg).tolist()
    del raw, last, cluster
    gc.collect()
    prepared: Any = experiment.prepare(args.data, NAME, cfg)
    y = prepared.y_test
    start = monotonic()

    def record(name: str, pred: np.ndarray) -> None:
        receipt["models"][name] = summarize(y, pred, reg)
        receipt["elapsed_seconds_since_prepare"] = round(monotonic() - start, 3)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
        print(name, receipt["models"][name]["pooled"], flush=True)

    if args.arm == "controls":
        m = LastCycleRidge(alpha=cfg.ridge_alpha).fit(prepared.x_train, prepared.y_train)
        record("ridge", m.predict(prepared.x_test))
        # Peak-memory mitigation: statistics for one engine window depend on that window only.
        # Verify chunk invariance on authentic rows before feeding the repo's own estimator.
        first = prepared.x_train[:513]
        if not np.array_equal(
            window_statistics(first),
            np.concatenate([window_statistics(first[:256]), window_statistics(first[256:])]),
        ):
            raise RuntimeError("statistic chunk invariance failed")
        xb = np.vstack(
            [
                window_statistics(prepared.x_train[i : i + 512])
                for i in range(0, len(prepared.x_train), 512)
            ]
        )
        gbm = WindowStatsGbm(cfg.gbm, seed=0)
        gbm.model.fit(xb, prepared.y_train)
        record("gbm", gbm.predict(prepared.x_test))
    else:
        if args.arm == "legacy":
            if hasattr(prepared, "cnn"):
                raise ValueError("Expected legacy preprocessing")
            f, v = experiment.split_units(prepared.train_units, cfg.val_fraction, cfg.split_seed)
            fx, fy, vx, vy, tx = (
                prepared.x_train[f],
                prepared.y_train[f],
                prepared.x_train[v],
                prepared.y_train[v],
                prepared.x_test,
            )
            fu, vu = map(np.unique, (prepared.train_units[f], prepared.train_units[v]))
        else:
            part: Any = getattr(prepared, "cnn", None)
            if part is None:
                raise ValueError("Expected grouped-only candidate")
            fx, fy, vx, vy, tx = part.x_fit, part.y_fit, part.x_val, part.y_val, part.x_test
            fu, vu = part.fit_ids, part.val_ids
        if set(fu) & set(vu):
            raise ValueError("overlapping engine groups")
        receipt["fit_ids"], receipt["validation_ids"] = fu.tolist(), vu.tolist()
        del prepared
        gc.collect()
        model = CnnRegressor(cfg.cnn, seed=0).fit(
            fx, fy, vx, vy, log=lambda msg: print(msg, flush=True)
        )
        pred = model.predict(tx)
        if model.result is None:
            raise RuntimeError("training returned no fitted checkpoint")
        receipt["cnn_training"] = {
            "best_epoch": model.result.best_epoch,
            "epochs_run": model.result.epochs_run,
            "val_rmse": model.result.best_val_rmse,
        }
        # Local per-engine residuals for the paired bootstrap: caller supplies a directory
        # outside the checkout. They are not project assets and must not be published.
        if args.private_dir:
            private = args.private_dir.resolve()
            if private == root or root in private.parents:
                raise ValueError("private residual directory cannot be inside the source checkout")
            private.mkdir(mode=0o700, exist_ok=True, parents=True)
            np.save(private / f"{args.arm}.npy", pred - y)
        record("cnn_seed0", pred)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arm", choices=["controls", "legacy", "corrected"], required=True)
    p.add_argument("--private-dir", type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
