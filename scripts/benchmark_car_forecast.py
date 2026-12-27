"""Train / freeze and separately evaluate explicit synthetic episode forecasts."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vns.car_twin import Readings
from vns.thermal_forecast import (
    HORIZONS,
    RECIPE,
    ForecastModel,
    ModelSpec,
    features,
    load_model,
    predict,
    predict_methods,
)
from vns.thermal_sim import SIM_RECIPE, simulate_episode

ORIGINS = list(range(11, 270, 30))
METHODS = ("persistence", "thermal", "ridge")
FloatArray = NDArray[np.float64]


def episodes(start: int, stop: int) -> list[list[Readings]]:
    return [simulate_episode(seed) for seed in range(start, stop)]


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def samples(ep: list[Readings]) -> tuple[list[list[Readings]], FloatArray]:
    return (
        [ep[t - 11 : t + 1] for t in ORIGINS],
        np.asarray([[ep[t + h].coolant_c for h in HORIZONS] for t in ORIGINS]),
    )


def evaluate(
    episodes_: list[list[Readings]], model: ForecastModel
) -> tuple[dict[str, FloatArray], FloatArray, FloatArray]:
    outputs: dict[str, list[list[list[float]]]] = {m: [] for m in METHODS}
    truths = []
    bounds = []
    for ep in episodes_:
        histories, y = samples(ep)
        vals = [predict_methods(h, model) for h in histories]
        for method in METHODS:
            outputs[method].append([v[method] for v in vals])
        truths.append(y)
        bounds.append([[[v.lower_c, v.upper_c] for v in predict(h, model)] for h in histories])
    return (
        {m: np.asarray(v) - np.asarray(truths) for m, v in outputs.items()},
        np.asarray(truths),
        np.asarray(bounds),
    )


def train(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.json"
    if model_path.exists():
        raise ValueError("refusing to replace frozen model; use a new output directory")
    tr = episodes(1000, 1080)
    X = np.asarray([[1, a.coolant_c, a.load_fraction, a.speed_kmh] for ep in tr for a in ep[:-1]])
    y = np.asarray([b.coolant_c - a.coolant_c for ep in tr for a, b in itertools.pairwise(ep)])
    thermal = np.linalg.lstsq(X, y, rcond=None)[0]
    if not -1 <= thermal[1] <= 0:
        raise ValueError("unstable thermal coefficient")
    rows = [samples(ep) for ep in tr]
    xrows = [features(h) for histories, _ in rows for h in histories]
    if any(row is None for row in xrows):
        raise ValueError("bad training cadence")
    X = np.asarray(xrows, dtype=np.float64)
    targets = np.vstack([y for _, y in rows]) - X[:, 0, None] * 100
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd < 1e-8] = 1
    z = (X - mu) / sd
    coef = (
        np.linalg.solve(z.T @ z + 10 * np.eye(z.shape[1]), z.T @ (targets - targets.mean(axis=0)))
        / sd[:, None]
    )
    intercept = targets.mean(axis=0) - mu @ coef
    spec = ModelSpec(
        recipe=RECIPE,
        selected="ridge",
        thermal=thermal.tolist(),
        ridge=np.vstack([intercept, coef]).T.tolist(),
        radii=[0.0, 0.0, 0.0],
    )
    initial = ForecastModel(spec, "unfrozen")
    val, _, _ = evaluate(episodes(1080, 1100), initial)
    selection = {method: float(np.abs(errors).mean()) for method, errors in val.items()}
    selected = min(selection, key=lambda m: (selection[m], m))
    chosen = ForecastModel(
        ModelSpec.model_validate({**spec.model_dump(), "selected": selected}), "unfrozen"
    )
    errors, _, _ = evaluate(episodes(2000, 2040), chosen)
    maximum = np.max(np.abs(errors[selected]), axis=1)
    rank = math.ceil((len(maximum) + 1) * 0.9)
    radii = np.sort(maximum, axis=0)[rank - 1].tolist()
    spec = ModelSpec.model_validate({**chosen.spec.model_dump(), "radii": radii})
    write_json(model_path, spec.model_dump())
    model = load_model(model_path)
    write_json(
        out / "frozen.json",
        {
            "recipe": RECIPE,
            "simulator": SIM_RECIPE,
            "model_sha256": model.model_id,
            "training": list(range(1000, 1080)),
            "selection": list(range(1080, 1100)),
            "calibration": list(range(2000, 2040)),
            "selection_mae_c": selection,
            "selected": selected,
            "calibration_rank": rank,
            "calibration_radii_c": radii,
            "origins": ORIGINS,
            "fit_episode_count": 80,
            "fit_origins": len(xrows),
            "numpy_version": np.__version__,
        },
    )


def test(out: Path) -> None:
    model = load_model(out / "model.json")
    receipt = json.loads((out / "frozen.json").read_text())
    if receipt["model_sha256"] != model.model_id:
        raise ValueError("frozen artifact digest mismatch")
    e, truth, b = evaluate(episodes(3000, 3040), model)
    good = (truth >= b[..., 0]) & (truth <= b[..., 1])
    selected = model.spec.selected
    rng = np.random.default_rng(91021)
    ix = rng.integers(0, len(truth), size=(2000, len(truth)))
    report = {}
    for j, h in enumerate(HORIZONS):
        stats = {
            m: {
                "mae_c": float(np.abs(v[..., j]).mean()),
                "rmse_c": float(np.sqrt((v[..., j] ** 2).mean())),
                "bias_c": float(v[..., j].mean()),
            }
            for m, v in e.items()
        }
        paired = {}
        for baseline in ("persistence", "thermal"):
            delta = np.abs(e[selected][..., j]).mean(axis=1) - np.abs(e[baseline][..., j]).mean(
                axis=1
            )
            paired[baseline] = {
                "delta_mae_c": float(delta.mean()),
                "bootstrap95_episode_ci_c": np.quantile(
                    delta[ix].mean(axis=1), [0.025, 0.975]
                ).tolist(),
            }
        report[str(h)] = {
            "methods": stats,
            "paired_selected_minus_baseline": paired,
            "coverage_per_origin": float(good[..., j].mean()),
            "coverage_all_origins_per_episode": float(good[..., j].all(axis=1).mean()),
            "mean_width_c": float((b[..., j, 1] - b[..., j, 0]).mean()),
        }
    write_json(
        out / "test.json",
        {
            "model_sha256": model.model_id,
            "frozen_sha256": hashlib.sha256((out / "frozen.json").read_bytes()).hexdigest(),
            "selected": selected,
            "test_seed_start": 3000,
            "test_seed_stop_exclusive": 3040,
            "episodes": 40,
            "origins_per_episode": len(ORIGINS),
            "result": report,
            "scope": "one archetype, synthetic in-generator trips only",
        },
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["train", "test"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    (train if args.phase == "train" else test)(args.out)


if __name__ == "__main__":
    main()
