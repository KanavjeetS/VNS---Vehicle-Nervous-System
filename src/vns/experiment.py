"""End-to-end evaluation on the official C-MAPSS test sets."""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from vns.data import INFORMATIVE_SENSORS, OPERATING_CONDITIONS, SUBSETS, load_subset
from vns.download import EXPECTED_SHA256, sha256_file
from vns.metrics import nasa_score, rmse
from vns.models.baselines import GbmConfig, LastCycleRidge, WindowStatsGbm
from vns.models.config import CnnConfig
from vns.preprocess import ConditionNormalizer, add_rul_labels
from vns.windowing import make_last_windows, make_training_windows


@dataclass(frozen=True)
class ExperimentConfig:
    subsets: tuple[str, ...] = SUBSETS
    window: int = 30
    rul_cap: int = 125
    val_fraction: float = 0.15
    split_seed: int = 0
    cnn_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    ridge_alpha: float = 1.0
    gbm: GbmConfig = field(default_factory=GbmConfig)
    cnn: CnnConfig = field(default_factory=CnnConfig)


@dataclass
class CnnPartition:
    x_fit: np.ndarray
    y_fit: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    fit_ids: np.ndarray
    val_ids: np.ndarray


@dataclass
class PreparedSubset:
    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    train_units: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    cnn: CnnPartition


def prepare(data_dir: Path, subset: str, cfg: ExperimentConfig) -> PreparedSubset:
    raw = load_subset(data_dir, subset)
    train = add_rul_labels(raw.train, cap=cfg.rul_cap)
    # Keep the fixed-hyperparameter baselines on the original full-training protocol.
    n_conditions = OPERATING_CONDITIONS[subset]
    baseline_norm = ConditionNormalizer(INFORMATIVE_SENSORS, n_conditions=n_conditions)
    x_train, y_train, units = make_training_windows(
        baseline_norm.fit_transform(train), INFORMATIVE_SENSORS, cfg.window
    )
    x_test, _ = make_last_windows(
        baseline_norm.transform(raw.test), INFORMATIVE_SENSORS, cfg.window
    )

    # Split eligible *raw* engines before fitting any CNN preprocessing. A validation engine
    # must not influence centroids, sensor scales, model updates or training windows.
    eligible = np.unique(units)
    fit_mask, val_mask = split_units(eligible, cfg.val_fraction, cfg.split_seed)
    fit_ids, val_ids = eligible[fit_mask], eligible[val_mask]
    fit_rows = train.loc[train["unit"].isin(fit_ids)]
    val_rows = train.loc[train["unit"].isin(val_ids)]
    cnn_norm = ConditionNormalizer(INFORMATIVE_SENSORS, n_conditions=n_conditions)
    x_fit, y_fit, _ = make_training_windows(
        cnn_norm.fit_transform(fit_rows), INFORMATIVE_SENSORS, cfg.window
    )
    x_val, y_val, _ = make_training_windows(
        cnn_norm.transform(val_rows), INFORMATIVE_SENSORS, cfg.window
    )
    x_cnn_test, _ = make_last_windows(cnn_norm.transform(raw.test), INFORMATIVE_SENSORS, cfg.window)
    return PreparedSubset(
        subset,
        x_train,
        y_train,
        units,
        x_test,
        raw.test_rul,
        CnnPartition(x_fit, y_fit, x_val, y_val, x_cnn_test, fit_ids, val_ids),
    )


def split_units(units: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks for disjoint, nonempty engine groups; never split individual windows."""
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be strictly between 0 and 1")
    unique = np.unique(units)
    if len(unique) < 2:
        raise ValueError("at least two engines with a complete training window are required")
    rng = np.random.default_rng(seed)
    n_val = min(len(unique) - 1, max(1, round(len(unique) * fraction)))
    val_units = rng.choice(unique, size=n_val, replace=False)
    val_mask = np.isin(units, val_units)
    return ~val_mask, val_mask


def _score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(rmse(y_true, y_pred), 3),
        "nasa_score": round(nasa_score(y_true, y_pred), 1),
    }


def run_subset(
    data: PreparedSubset, cfg: ExperimentConfig, log: Callable[[str], None] = print
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_train_windows": len(data.x_train),
        "n_train_units": len(np.unique(data.train_units)),
        "n_test_units": len(data.x_test),
        "models": {},
    }

    t0 = time.perf_counter()
    ridge = LastCycleRidge(alpha=cfg.ridge_alpha).fit(data.x_train, data.y_train)
    out["models"]["ridge_last_cycle"] = {
        **_score(data.y_test, ridge.predict(data.x_test)),
        "fit_seconds": round(time.perf_counter() - t0, 1),
    }
    log(f"[{data.name}] ridge  {out['models']['ridge_last_cycle']}")

    t0 = time.perf_counter()
    gbm = WindowStatsGbm(cfg.gbm, seed=0).fit(data.x_train, data.y_train)
    out["models"]["gbm_window_stats"] = {
        **_score(data.y_test, gbm.predict(data.x_test)),
        "fit_seconds": round(time.perf_counter() - t0, 1),
    }
    log(f"[{data.name}] gbm    {out['models']['gbm_window_stats']}")

    from vns.models.cnn import CnnRegressor

    part = data.cnn
    out["cnn_engine_split"] = {
        "preprocessing_fit": "fit_engines_only",
        "fit_ids": part.fit_ids.tolist(),
        "validation_ids": part.val_ids.tolist(),
        "n_fit_windows": len(part.x_fit),
        "n_validation_windows": len(part.x_val),
    }
    runs = []
    for seed in cfg.cnn_seeds:
        t0 = time.perf_counter()
        model = CnnRegressor(cfg.cnn, seed=seed).fit(
            part.x_fit,
            part.y_fit,
            part.x_val,
            part.y_val,
        )
        if model.result is None:  # pragma: no cover - fit always sets it
            raise RuntimeError("CNN training produced no result")
        run = {
            "seed": seed,
            **_score(data.y_test, model.predict(part.x_test)),
            "best_epoch": model.result.best_epoch,
            "epochs_run": model.result.epochs_run,
            "val_rmse": round(model.result.best_val_rmse, 3),
            "fit_seconds": round(time.perf_counter() - t0, 1),
        }
        log(f"[{data.name}] cnn    {run}")
        runs.append(run)
    rmses = np.array([r["rmse"] for r in runs])
    scores = np.array([r["nasa_score"] for r in runs])
    out["models"]["cnn_1d"] = {
        "rmse_mean": round(float(rmses.mean()), 3),
        "rmse_std": round(float(rmses.std(ddof=1)) if len(runs) > 1 else 0.0, 3),
        "nasa_score_mean": round(float(scores.mean()), 1),
        "nasa_score_std": round(float(scores.std(ddof=1)) if len(runs) > 1 else 0.0, 1),
        "seeds": runs,
    }
    return out


def environment() -> dict[str, str]:
    packages = ("numpy", "pandas", "scikit-learn", "jax", "jaxlib", "optax")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.machine(),
        "cpu_count": str(os.cpu_count()),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
        **{pkg: version(pkg) for pkg in packages},
    }


def run(
    data_dir: Path, cfg: ExperimentConfig, log: Callable[[str], None] = print
) -> dict[str, Any]:
    started = time.perf_counter()
    results: dict[str, Any] = {
        "protocol_version": "engine-isolated-v2",
        "config": asdict(cfg),
        "environment": environment(),
        "protocol": (
            "Train on train_FD00x with RUL labels capped at rul_cap; score one prediction per "
            "test engine (window ending at its last cycle) against the official uncapped "
            "RUL_FD00x ground truth. CNN preprocessing is fitted on fit engines only; "
            "validation engines are used for early stopping only."
        ),
        "subsets": {},
    }
    for subset in cfg.subsets:
        filenames = [f"{part}_{subset}.txt" for part in ("train", "test", "RUL")]
        digests = {name: sha256_file(data_dir / name) for name in filenames}
        subresult = run_subset(prepare(data_dir, subset, cfg), cfg, log)
        subresult["data_provenance"] = {
            "sha256": digests,
            "pinned_files_match": all(EXPECTED_SHA256.get(k) == v for k, v in digests.items()),
        }
        results["subsets"][subset] = subresult
    results["total_seconds"] = round(time.perf_counter() - started, 1)
    return results


def to_markdown(results: dict[str, Any]) -> str:
    cfg = results["config"]
    env = results["environment"]
    n_seeds = len(cfg["cnn_seeds"])
    lines = [
        "# C-MAPSS results",
        "",
        "Generated by `vns evaluate` from `results/results.json`; do not edit by hand.",
        "",
        "RMSE and NASA score (lower is better) on each official test set, one prediction per "
        "test engine, against the uncapped ground truth. "
        f"1D-CNN: mean ± sample std over {n_seeds} seeds.",
        "",
        "| Subset | Test engines | Ridge (last cycle) RMSE | GBM (window stats) RMSE "
        "| 1D-CNN RMSE | Ridge score | GBM score | 1D-CNN score |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, sub in results["subsets"].items():
        m = sub["models"]
        r, g, c = m["ridge_last_cycle"], m["gbm_window_stats"], m["cnn_1d"]
        lines.append(
            f"| {name} | {sub['n_test_units']} | {r['rmse']:.2f} | {g['rmse']:.2f} "
            f"| {c['rmse_mean']:.2f} ± {c['rmse_std']:.2f} | {r['nasa_score']:,.0f} "
            f"| {g['nasa_score']:,.0f} | {c['nasa_score_mean']:,.0f} ± {c['nasa_score_std']:,.0f} |"
        )
    cnn = cfg["cnn"]
    gbm = cfg["gbm"]
    lines += [
        "",
        "## Settings",
        "",
        "Protocol: "
        + results.get("protocol_version", "legacy-v1 (CNN normalizer included validation engines)"),
        "",
        f"- Window {cfg['window']} cycles; RUL labels capped at {cfg['rul_cap']}; "
        "14 informative sensors (s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21).",
        "- Normalisation: z-score per operating condition (k-means, k=6, on the three settings, "
        "fitted on training data) for FD002/FD004; global z-score for FD001/FD003.",
        "- Test engines shorter than the window are left-padded with their first cycle.",
        f"- Ridge: alpha={cfg['ridge_alpha']}, features = sensors at the last cycle.",
        f"- GBM: scikit-learn HistGradientBoostingRegressor, max_iter={gbm['max_iter']}, "
        f"learning_rate={gbm['learning_rate']}, max_leaf_nodes={gbm['max_leaf_nodes']}, "
        f"min_samples_leaf={gbm['min_samples_leaf']}, l2={gbm['l2_regularization']}; "
        "features = last/mean/std/min/max/slope of each sensor over the window.",
        f"- 1D-CNN (JAX): conv channels {cnn['channels']}, kernels {cnn['kernel_sizes']}, "
        f"{cnn['activation']} activations, dense {cnn['hidden']}, dropout {cnn['dropout']}; "
        f"Adam lr {cnn['learning_rate']}, "
        f"batch {cnn['batch_size']}, up to {cnn['max_epochs']} epochs, early stopping "
        f"(patience {cnn['patience']}) on {cfg['val_fraction']:.0%} of training engines held out "
        f"(split seed {cfg['split_seed']}); seeds {cfg['cnn_seeds']}.",
        f"- Run on CPU: Python {env['python']}, {env['platform']}; jax {env['jax']}, "
        f"scikit-learn {env['scikit-learn']}. "
        f"Total wall time {results['total_seconds'] / 60:.1f} min.",
        "",
    ]
    return "\n".join(lines)


def save(results: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (out_dir / "RESULTS.md").write_text(to_markdown(results))


def parse_subsets(values: Sequence[str]) -> tuple[str, ...]:
    chosen = tuple(v.upper() for v in values)
    unknown = [v for v in chosen if v not in SUBSETS]
    if unknown:
        raise ValueError(f"unknown subsets {unknown}; expected some of {SUBSETS}")
    return chosen
