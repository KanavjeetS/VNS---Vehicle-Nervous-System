"""Witness for packaged, isolated virtual twin; runnable inside the actual image."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sqlite3
import time
import urllib.error
import urllib.request
from contextlib import closing
from pathlib import Path
from typing import Any

from vns.thermal_forecast import load_model, predict
from vns.thermal_sim import simulate_episode

PIN = "974247539c2d195930f559b6f81b25ff8e21b45cff497d4412a4c418d0dc6a7c"
VEHICLE = "/vehicles/container-car"
SEED = 90331  # demo only; disjoint from fit, selection, calibration and test episodes


def require(ok: bool, detail: str) -> None:
    if not ok:
        raise RuntimeError(detail)


def call(port: int, path: str, body: dict[str, Any] | None = None) -> tuple[int, Any, str]:
    target = f"http://127.0.0.1:{port}{path}"
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        target, data=data, headers={"Content-Type": "application/json"}
    )
    # No external proxy even if environment contains proxy configuration.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        response = opener.open(request, timeout=4)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        raw = response.read(65537)
        require(len(raw) <= 65536, "response exceeded cap")
        content_type = response.headers.get("Content-Type", "")
        parsed = json.loads(raw) if "application/json" in content_type else raw.decode()
        return response.status, parsed, content_type


def run(port: int, phase: str, state: Path, artifact: Path) -> dict[str, Any]:
    require(hashlib.sha256(artifact.read_bytes()).hexdigest() == PIN, "wrong mounted model bytes")
    model = load_model(artifact)
    code, health, _ = call(port, "/health")
    require(code == 200 and health["forecast_model_id"] == PIN, "health model identity")
    require(health["forecast_policy"] == "5-second only; 15 and 30 seconds abstain", "wrong policy")
    require(health["intended_use"] == "synthetic_observation_only", "wrong research scope")
    asset_hashes: dict[str, str] = {}
    for path, mime, marker in (
        ("/dashboard", "text/html", "No physical vehicle is connected"),
        ("/dashboard.js", "text/javascript", "/forecasts?limit=20"),
        ("/dashboard.css", "text/css", ".card"),
    ):
        status, contents, media = call(port, path)
        require(status == 200 and mime in media and marker in contents, f"missing packaged {path}")
        asset_hashes[path] = hashlib.sha256(contents.encode()).hexdigest()

    readings = simulate_episode(SEED, 18)
    witness = state / "witness.json"
    if phase == "before":
        _, old, _ = call(port, VEHICLE + "/forecasts")
        require(old == [], "fresh container not empty")
        frames = readings[:12]
    else:
        first = json.loads(witness.read_text())
        _, old, _ = call(port, VEHICLE + "/forecasts")
        require(old == [first["pending"]], "pending ledger failed to survive container restart")
        frames = readings[12:]

    send_times: list[float] = []
    next_send = time.monotonic()
    for frame in frames:
        time.sleep(max(0, next_send - time.monotonic()))
        now = time.monotonic()
        send_times.append(now)
        next_send = now + 1
        status, result, _ = call(port, VEHICLE + "/telemetry", frame.model_dump())
        require(
            status == 201
            and result["reading"] == frame.model_dump()
            and result["vehicle_id"] == "container-car",
            "telemetry rejected",
        )
        _, ledger, _ = call(port, VEHICLE + "/forecasts?limit=100")
        if frame.sequence < 12:
            require(ledger == [], "forecast issued before warmup")
        else:
            row = ledger[0]
            direct = predict(readings[: frame.sequence], model)[0]
            require(
                row["origin_sequence"] == frame.sequence
                and row["status"] == "pending"
                and row["actual_c"] is None,
                "prediction not frozen before future",
            )
            require(
                row["prediction_c"] == direct.prediction_c
                and row["lower_c"] == direct.lower_c
                and row["upper_c"] == direct.upper_c
                and row["model_id"] == PIN
                and row["target_sample_time_ms"] == direct.target_sample_time_ms,
                "packaged direct / HTTP mismatch",
            )
            require(all(r["horizon_s"] == 5 for r in ledger), "unexpected longer horizon")
    _, ledger, _ = call(port, VEHICLE + "/forecasts?limit=100")
    status, _, _ = call(port, VEHICLE + "/telemetry", frames[-1].model_dump())
    require(status == 200, "duplicate refused")
    status, _, _ = call(port, VEHICLE + "/telemetry", {"sequence": 999})
    require(status == 422, "malformed telemetry accepted")
    _, unchanged, _ = call(port, VEHICLE + "/forecasts?limit=100")
    require(unchanged == ledger, "duplicate/invalid request changed forecast ledger")
    report: dict[str, Any] = {
        "phase": phase,
        "model_sha256": PIN,
        "accepted_frames": len(frames),
        "min_send_spacing_seconds": min(b - a for a, b in itertools.pairwise(send_times)),
        "max_send_spacing_seconds": max(b - a for a, b in itertools.pairwise(send_times)),
        "dashboard_assets": asset_hashes,
        "duplicate_and_invalid_unchanged": True,
        "scope": (
            "one synthetic loopback trip; no physical vehicle, safety, fleet or deployment claim"
        ),
    }
    if phase == "before":
        require(
            len(ledger) == 1
            and ledger[0]["origin_sequence"] == 12
            and ledger[0]["actual_c"] is None,
            "first pending forecast missing",
        )
        report["pending"] = ledger[0]
        witness.write_text(json.dumps(report))
    else:
        require(
            [r["origin_sequence"] for r in ledger] == list(range(18, 11, -1)),
            "wrong forecast origins",
        )
        require(
            [r["origin_sequence"] for r in ledger if r["status"] == "matured"] == [13, 12],
            "wrong matured origins",
        )
        require(sum(r["status"] == "pending" for r in ledger) == 5, "wrong pending count")
        second = next(r for r in ledger if r["origin_sequence"] == 13)
        require(
            second["actual_sequence"] == 18
            and second["actual_c"] == readings[17].coolant_c
            and second["target_sample_time_ms"] == readings[17].sample_time_ms,
            "wrong second maturity",
        )
        matured = next(r for r in ledger if r["origin_sequence"] == 12)
        first = json.loads(witness.read_text())["pending"]
        for k in (
            "origin_sequence",
            "origin_sample_time_ms",
            "target_sample_time_ms",
            "prediction_c",
            "lower_c",
            "upper_c",
            "model_id",
        ):
            require(matured[k] == first[k], f"restarted prediction changed {k}")
        actual = readings[16]
        require(
            matured["status"] == "matured"
            and matured["actual_sequence"] == 17
            and matured["actual_c"] == actual.coolant_c
            and matured["target_sample_time_ms"] == actual.sample_time_ms,
            "wrong matured actual",
        )
        require(
            abs(matured["residual_c"] - (actual.coolant_c - first["prediction_c"])) < 1e-9,
            "wrong residual",
        )
        conflict = frames[-1].model_copy(update={"coolant_c": 100.0})
        status, _, _ = call(port, VEHICLE + "/telemetry", conflict.model_dump())
        require(status == 409, "conflicting duplicate not rejected")
        gap = frames[-1].model_copy(
            update={"sequence": 20, "sample_time_ms": frames[-1].sample_time_ms + 2000}
        )
        status, _, _ = call(port, VEHICLE + "/telemetry", gap.model_dump())
        require(status == 409, "gap not rejected")
        _, unchanged, _ = call(port, VEHICLE + "/forecasts?limit=100")
        require(unchanged == ledger, "conflicting/gap input mutated ledger")
        with closing(sqlite3.connect(state / "twin.sqlite3")) as db:
            require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "store integrity")
        _, metrics, _ = call(port, VEHICLE + "/metrics")
        require(
            metrics["accepted"] == 18
            and metrics["duplicates"] == 2
            and metrics["gaps"] == 1
            and metrics["conflicts"] == 1,
            "wrong durable counters",
        )
        report.update(
            {
                "restart_persisted": True,
                "matured": matured,
                "metrics": metrics,
                "pending_count": sum(r["status"] == "pending" for r in ledger),
                "matured_count": sum(r["status"] == "matured" for r in ledger),
            }
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["before", "after"])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.port, args.phase, args.state, args.artifact), indent=2))


if __name__ == "__main__":
    main()
