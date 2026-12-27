"""Actual paced, loopback-only synthetic five-second forecast lifecycle rehearsal."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from rehearse_twin import BASE, call, server
from vns.thermal_forecast import load_model
from vns.thermal_sim import SIM_RECIPE, simulate_episode

DEMO_SEED = 90217  # deliberately disjoint from all declared fit/calibration/test seeds
SAMPLE_COUNT = 45
RESTART_AFTER = 24
HORIZON = 5


def run(model_path: Path) -> dict[str, Any]:
    model = load_model(model_path)
    # Labels reside only in the driver. The server receives only one observation at a time.
    samples = simulate_episode(DEMO_SEED, SAMPLE_COUNT)
    issued: dict[int, dict[str, Any]] = {}
    observed: dict[int, dict[str, Any]] = {}
    arrival: list[float] = []
    post_ms: list[float] = []
    origin_receipts: dict[str, Any] = {}
    old_value = os.environ.get("VNS_TWIN_FORECAST_MODEL")
    os.environ["VNS_TWIN_FORECAST_MODEL"] = str(model_path.resolve())
    start = time.monotonic()
    next_send = start
    try:
        with tempfile.TemporaryDirectory(prefix="vns-forecast-http-") as tmp:
            path = Path(tmp) / "state.sqlite3"
            restart_snapshot: list[dict[str, Any]] = []
            for part, group in enumerate(
                (samples[:RESTART_AFTER], samples[RESTART_AFTER:]), start=1
            ):
                with server(path) as port:
                    health_status, health = call(port, "GET", "/health")
                    if health_status != 200 or health["forecast_model_id"] != model.model_id:
                        raise RuntimeError("unexpected served model identity")
                    if health["forecast_policy"] != "5-second only; 15 and 30 seconds abstain":
                        raise RuntimeError("unexpected serving policy")
                    if part == 2:
                        status, ledger = call(port, "GET", BASE + "/forecasts?limit=100")
                        if status != 200 or ledger != restart_snapshot:
                            raise RuntimeError("forecast ledger changed across process restart")
                    for reading in group:
                        time.sleep(max(0, next_send - time.monotonic()))
                        sent = time.monotonic()
                        next_send = sent + 1
                        arrival.append(sent)
                        status, receipt = call(
                            port, "POST", BASE + "/telemetry", reading.model_dump()
                        )
                        post_ms.append((time.monotonic() - sent) * 1000)
                        if status != 201 or receipt["reading"] != reading.model_dump():
                            raise RuntimeError("telemetry rejected or changed")
                        status, current = call(port, "GET", BASE + "/forecasts?limit=100")
                        if status != 200 or any(
                            item["horizon_s"] != HORIZON or item["model_id"] != model.model_id
                            for item in current
                        ):
                            raise RuntimeError("ledger policy or provenance violation")
                        if reading.sequence < 12:
                            if current:
                                raise RuntimeError("issued before warmup")
                            continue
                        newest = current[0]
                        if (
                            newest["origin_sequence"] != reading.sequence
                            or newest["status"] != "pending"
                            or newest["actual_c"] is not None
                            or newest["residual_c"] is not None
                            or newest["target_sample_time_ms"] != reading.sample_time_ms + 5000
                        ):
                            raise RuntimeError("forecast was not recorded before its actual")
                        issued[reading.sequence] = newest
                        if reading.sequence == 12:
                            origin_receipts["forecast_before_target"] = dict(newest)
                        if reading.sequence == 16:
                            duplicate, _ = call(
                                port, "POST", BASE + "/telemetry", reading.model_dump()
                            )
                            _, after = call(port, "GET", BASE + "/forecasts?limit=100")
                            if duplicate != 200 or after != current:
                                raise RuntimeError("duplicate changed ledger")
                        due = reading.sequence - HORIZON
                        if due in issued:
                            mature = next(row for row in current if row["origin_sequence"] == due)
                            before = issued[due]
                            for name in (
                                "origin_sequence",
                                "origin_sample_time_ms",
                                "horizon_s",
                                "target_sample_time_ms",
                                "prediction_c",
                                "lower_c",
                                "upper_c",
                                "model_id",
                            ):
                                if mature[name] != before[name]:
                                    raise RuntimeError("frozen forecast changed during maturity")
                            if (
                                mature["status"] != "matured"
                                or mature["actual_sequence"] != reading.sequence
                                or mature["target_sample_time_ms"] != reading.sample_time_ms
                                or mature["actual_c"] != reading.coolant_c
                                or abs(
                                    mature["residual_c"]
                                    - (reading.coolant_c - before["prediction_c"])
                                )
                                > 1e-9
                            ):
                                raise RuntimeError("actual or residual not exact")
                            observed[due] = mature
                            if due == 12:
                                origin_receipts["exact_target_maturity"] = dict(mature)
                        if reading.sequence == RESTART_AFTER:
                            restart_snapshot = current
                    _, metrics = call(port, "GET", BASE + "/metrics")
            if len(issued) != 34 or len(observed) != 29:
                raise RuntimeError("unexpected pending/matured counts")
            if metrics["accepted"] != SAMPLE_COUNT or metrics["duplicates"] != 1:
                raise RuntimeError("unexpected receipt counts")
    finally:
        if old_value is None:
            os.environ.pop("VNS_TWIN_FORECAST_MODEL", None)
        else:
            os.environ["VNS_TWIN_FORECAST_MODEL"] = old_value
    intervals = [b - a for a, b in itertools.pairwise(arrival)]
    return {
        "scope": "one synthetic demonstration episode, loopback only; not an independent benchmark",
        "seed": DEMO_SEED,
        "simulator": SIM_RECIPE,
        "model_id": model.model_id,
        "selected_method": model.spec.selected,
        "served_horizons_s": [HORIZON],
        "abstained_horizons_s": [15, 30],
        "sample_count": SAMPLE_COUNT,
        "warmup_samples": 11,
        "issued": len(issued),
        "matured": len(observed),
        "pending": len(issued) - len(observed),
        "server_generations": 2,
        "restart_after_sequence": RESTART_AFTER,
        "exact_ledger_survived_restart": True,
        "duplicate_no_reissue": True,
        "all_matured_match_frozen_origin_and_exact_target": True,
        "actual_elapsed_s": round(time.monotonic() - start, 3),
        "observed_send_interval_min_s": round(min(intervals), 3),
        "observed_send_interval_max_s": round(max(intervals), 3),
        "max_http_post_latency_ms": round(max(post_ms), 3),
        "observed_single_episode_mae_c": sum(abs(row["residual_c"]) for row in observed.values())
        / len(observed),
        "observed_single_episode_interval_hits": sum(
            row["lower_c"] <= row["actual_c"] <= row["upper_c"] for row in observed.values()
        ),
        "anchor": origin_receipts,
        "metrics": metrics,
        "field_validation": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("docs/evidence/car-forecast/model.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = json.dumps(run(args.model), indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
