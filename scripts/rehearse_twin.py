"""Real loopback HTTP streaming, disconnect, gap and durable restart for one simulated car."""

from __future__ import annotations

import argparse
import http.client
import itertools
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from vns.car_twin import RECIPE, SIMULATOR, Scenario, VirtualCar

BASE = "/vehicles/car-demo"
# Authored scenario packet: not independent, field validation or trained-model evidence.
SCENARIOS: tuple[tuple[Scenario, int], ...] = (
    ("normal", 5),
    ("heating", 8),
    ("recovery", 6),
    ("voltage_sag", 4),
)


def call(
    port: int, method: str, route: str, payload: dict[str, Any] | None = None
) -> tuple[int, Any]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(
            method,
            route,
            json.dumps(payload) if payload is not None else None,
            {"Content-Type": "application/json"} if payload is not None else {},
        )
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


@contextmanager
def server(path: Path) -> Any:
    # POSIX inherited listening socket avoids an unbound-port race.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        with subprocess.Popen(  # noqa: S603
            [
                sys.executable,
                "-m",
                "uvicorn",
                "vns.twin_api:create_app",
                "--factory",
                "--fd",
                str(sock.fileno()),
                "--log-level",
                "error",
            ],
            env={**os.environ, "VNS_TWIN_DB": str(path)},
            pass_fds=(sock.fileno(),),
        ) as process:
            try:
                for _ in range(100):
                    try:
                        if call(port, "GET", "/health")[0] == 200:
                            break
                    except (OSError, http.client.HTTPException):
                        pass
                    if process.poll() is not None:
                        raise RuntimeError("local server stopped during startup")
                    time.sleep(0.05)
                else:
                    raise RuntimeError("local server not ready")
                yield port
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=10)


def rehearsal(period: float) -> dict[str, Any]:
    car = VirtualCar()
    emitted = [
        (scenario, car.tick(scenario).model_dump())
        for scenario, count in SCENARIOS
        for _ in range(count)
    ]
    receipt_states: list[dict[str, Any]] = []
    latencies: list[float] = []
    wall_arrivals: list[float] = []
    skip_checks: list[str] = []
    with tempfile.TemporaryDirectory(prefix="vns-twin-") as tmp:
        store = Path(tmp) / "one-car.sqlite3"
        next_send = time.monotonic()
        for generation, group in enumerate((emitted[:11], emitted[11:]), start=1):
            with server(store) as port:
                if generation == 2:
                    status, state = call(port, "GET", BASE + "/state")
                    if status != 200 or state != receipt_states[-1]["state"]:
                        raise RuntimeError("restart changed persisted last sample")
                for scenario, payload in group:
                    sequence = payload["sequence"]
                    delay = max(0.0, next_send - time.monotonic())
                    time.sleep(delay)
                    t = time.monotonic()
                    next_send = t + period
                    wall_arrivals.append(t)
                    status, body = call(port, "POST", BASE + "/telemetry", payload)
                    latencies.append((time.monotonic() - t) * 1000)
                    if status != 201:
                        raise RuntimeError(f"sample {sequence}: expected accepted, got {status}")
                    state = {key: value for key, value in body.items() if key != "receipt"}
                    receipt_states.append({"scenario": scenario, "state": state})
                    if sequence == 3:
                        duplicate, _ = call(port, "POST", BASE + "/telemetry", payload)
                        gap, _ = call(port, "POST", BASE + "/telemetry", emitted[4][1])
                        bad, _ = call(
                            port, "POST", BASE + "/telemetry", {**payload, "battery_v": "bad"}
                        )
                        if (duplicate, gap, bad) != (200, 409, 422):
                            raise RuntimeError("negative controls did not match contract")
                        # Disconnect mid-body; check the next valid tick.
                        with socket.create_connection(
                            ("127.0.0.1", port), timeout=3
                        ) as interrupted:
                            interrupted.sendall(
                                b"POST /vehicles/car-demo/telemetry HTTP/1.1\r\nHost: localhost\r\n"
                                b"Content-Type: application/json\r\nContent-Length: 50\r\n\r\n{"
                            )
                        skip_checks += [
                            "duplicate 200",
                            "gap 409",
                            "invalid 422",
                            "incomplete body disconnected",
                        ]
                    print(
                        sequence,
                        scenario,
                        body["diagnostic"]["outcome"],
                        flush=True,
                        file=sys.stderr,
                    )
                if generation == 2:
                    _, metrics = call(port, "GET", BASE + "/metrics")
                    _, history = call(port, "GET", BASE + "/history?limit=100")
                    if metrics != {
                        "vehicle_id": "car-demo",
                        "accepted": 23,
                        "duplicates": 1,
                        "conflicts": 0,
                        "gaps": 1,
                    }:
                        raise RuntimeError(f"receipt accounting mismatch: {metrics}")
                    if [x["reading"]["sequence"] for x in history] != list(range(1, 24)):
                        raise RuntimeError("durable sequence mismatch")
        per_scenario: dict[str, dict[str, int]] = {}
        for entry in receipt_states:
            scenario_summary = per_scenario.setdefault(entry["scenario"], {})
            outcome = entry["state"]["diagnostic"]["outcome"]
            scenario_summary[outcome] = scenario_summary.get(outcome, 0) + 1
        if per_scenario["normal"] != {"nominal": 5}:
            raise RuntimeError("normal sequence unexpected")
        if per_scenario["heating"].get("review_simulated_anomaly", 0) < 1:
            raise RuntimeError("no heat threshold emitted")
        if per_scenario["voltage_sag"] != {"review_simulated_anomaly": 4}:
            raise RuntimeError("voltage observation missing")
        intervals = [b - a for a, b in itertools.pairwise(wall_arrivals)]
        return {
            "scope": "one generic synthetic car; authored fixture; loopback only",
            "simulator": SIMULATOR,
            "recipe": RECIPE,
            "vehicle_id": "car-demo",
            "target_period_seconds": period,
            "virtual_period_ms": 1000,
            "observed_wall_interval_seconds_min": round(min(intervals), 3),
            "observed_wall_interval_seconds_max": round(max(intervals), 3),
            "observed_request_latency_ms_max": round(max(latencies), 3),
            "process_generations": 2,
            "persisted_state_equal_after_restart": True,
            "sequence_contiguous_after_retry_and_disconnect": True,
            "negative_controls": skip_checks,
            "metrics": metrics,
            "authored_scenario_observations": per_scenario,
            "field_validation": False,
            "calibrated_probability": None,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", type=float, default=1, help="wall seconds per virtual second")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0.1 <= args.period <= 2:
        parser.error("period must be 0.1-2 seconds")
    result = json.dumps(rehearsal(args.period), indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
