"""Offline, group-calibrated simulation research; never alters a running predictor."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vns.data import INFORMATIVE_SENSORS, OPERATING_CONDITIONS, read_cycles, read_rul
from vns.download import EXPECTED_SHA256, verify
from vns.models.baselines import GbmConfig, WindowStatsGbm
from vns.preprocess import ConditionNormalizer, add_rul_labels
from vns.windowing import make_last_windows, make_training_windows


def key(subset: str, purpose: str, unit: int) -> bytes:
    return hashlib.sha256(f"vns-{subset.lower()}-conformal-v1/{purpose}/{unit}".encode()).digest()


def cutoff(subset: str, unit: int) -> int:
    return 30 + int.from_bytes(key(subset, "stop", unit)[:8], "big") % 91


def interval_radius(errors: np.ndarray, nominal: float = 0.90) -> tuple[float, int]:
    if errors.ndim != 1 or not (0 < nominal < 1):
        raise ValueError("expected a vector and a coverage strictly between zero and one")
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("expected finite absolute residuals")
    k = math.ceil(nominal * (len(errors) + 1))
    if k > len(errors):
        raise ValueError("insufficient engine-level residuals for a finite radius")
    return float(np.sort(errors)[k - 1]), k


def wilson(successes: int, n: int) -> list[float]:
    if n <= 0 or not (0 <= successes <= n):
        raise ValueError("invalid binomial counts")
    z = statistics.NormalDist().inv_cdf(0.975)
    p = successes / n
    divisor = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / divisor
    delta = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / divisor
    return [max(0.0, center - delta), min(1.0, center + delta)]


def signature(vector: np.ndarray) -> str:
    return hashlib.sha256(vector.astype("<f8").tobytes()).hexdigest()


def metrics(y: np.ndarray, prediction: np.ndarray, radius: float) -> dict[str, Any]:
    if len(y) == 0:
        return {"n": 0}
    if y.shape != prediction.shape or not np.isfinite(prediction).all():
        raise ValueError("invalid prediction vector")
    lo = np.maximum(0, prediction - radius)
    hi = prediction + radius
    hits = int(np.sum((lo <= y) & (y <= hi)))
    return {
        "n": len(y),
        "covered": hits,
        "coverage": hits / len(y),
        "wilson95": wilson(hits, len(y)),
        "miss_below": int(np.sum(y < lo)),
        "miss_above": int(np.sum(y > hi)),
        "mean_width_cycles": float(np.mean(hi - lo)),
        "median_width_cycles": float(np.median(hi - lo)),
        "point_rmse_cycles": float(np.mean((prediction - y) ** 2) ** 0.5),
        "point_mae_cycles": float(np.mean(np.abs(prediction - y))),
    }


def run(data: Path, output: Path, subset: str) -> None:
    if subset != "FD001":
        raise ValueError("only FD001 is authorized by the frozen study protocol")
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=False)
    # Integrity checks read bytes, not parsed labels. Numerical official test truth is read last.
    verify(data)
    raw = read_cycles(data / f"train_{subset}.txt")
    ids = sorted(map(int, raw["unit"].unique()), key=lambda u: (key(subset, "split", u), u))
    if len(ids) != 100:
        raise ValueError("protocol expects exactly 100 distinct development engines")
    cal_ids, fit_ids = sorted(ids[:20]), sorted(ids[20:])
    dev = add_rul_labels(raw[raw["unit"].isin(fit_ids)], cap=125)
    norm = ConditionNormalizer(INFORMATIVE_SENSORS, OPERATING_CONDITIONS[subset])
    x, y, actual = make_training_windows(norm.fit_transform(dev), INFORMATIVE_SENSORS, 30)
    if set(actual) != set(fit_ids):
        raise ValueError("unexpected fit-engine coverage")
    model = WindowStatsGbm(GbmConfig(), seed=0).fit(x, y)
    eligible: list[int] = []
    gold: list[float] = []
    frames: list[pd.DataFrame] = []
    for unit in cal_ids:
        frame = raw[raw["unit"] == unit]
        stop = cutoff(subset, unit)
        last = int(frame["cycle"].max())
        if last <= stop:
            continue
        eligible.append(unit)
        gold.append(last - stop)
        frames.append(frame[frame["cycle"] <= stop])
    if not frames:
        raise ValueError("no eligible calibration engines")
    xc, names = make_last_windows(norm.transform(pd.concat(frames)), INFORMATIVE_SENSORS, 30)
    if names.tolist() != eligible:
        raise ValueError("calibration engine/target alignment failed")
    cp = model.predict(xc)
    q, k = interval_radius(np.abs(cp - np.array(gold)))
    lock = {
        "study": "FD001-conformal-v1",
        "train_ids": fit_ids,
        "calibration_ids": cal_ids,
        "eligible_calibration_ids": eligible,
        "fit_windows": len(x),
        "fit_engines": len(fit_ids),
        "nominal": 0.90,
        "k": k,
        "calibration_n": len(eligible),
        "radius_cycles": q,
        "model": "WindowStatsGbm",
        "configuration": asdict(GbmConfig()),
        "model_seed": 0,
        "train_target_cap": 125,
        "window": 30,
        "calibration_predictions_sha256": signature(cp),
        "calibration_residuals_sha256": signature(cp - np.array(gold)),
        "data_sha256": dict(EXPECTED_SHA256),
        "python": platform.python_version(),
        "versions": {x: version(x) for x in ("numpy", "scikit-learn", "pandas")},
    }
    lockfile = output / "before-test.json"
    lockfile.write_text(json.dumps(lock, indent=2, allow_nan=False) + "\n")
    print(
        "pre-test model/calibration receipt",
        hashlib.sha256(lockfile.read_bytes()).hexdigest(),
        flush=True,
    )
    test = read_cycles(data / f"test_{subset}.txt")
    xt, ids_t = make_last_windows(norm.transform(test), INFORMATIVE_SENSORS, 30)
    lengths = test.groupby("unit")["cycle"].max().loc[ids_t].to_numpy()
    pred = model.predict(xt)
    prediction_commit = signature(pred)
    print("pre-label official prediction commitment", prediction_commit, flush=True)
    truth = read_rul(data / f"RUL_{subset}.txt")
    if not np.array_equal(ids_t, np.arange(1, len(truth) + 1)):
        raise ValueError("official test engine/target alignment failed")

    def by_band(bands: np.ndarray) -> dict[str, Any]:
        return {str(b): metrics(truth[bands == b], pred[bands == b], q) for b in (0, 1, 2)}

    receipt = {
        "aggregate": metrics(truth, pred, q),
        "by_observed_history_lte60_lte120_gt120": by_band(
            np.digitize(lengths, [60, 120], right=True)
        ),
        "by_predicted_rul_lt40_lt80_ge80": by_band(np.digitize(pred, [40.0, 80.0])),
        "prediction_sha256_le_f64": prediction_commit,
        "before_test_sha256": hashlib.sha256(lockfile.read_bytes()).hexdigest(),
    }
    (output / "official-test.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(receipt["aggregate"]), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--subset", default="FD001", choices=["FD001"])
    args = parser.parse_args()
    run(args.data, args.output, args.subset)


if __name__ == "__main__":
    main()
