"""Deterministic feeder negative controls; actual loopback is exercised by the rehearsal."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from vns import twin_stream
from vns.car_twin import SIMULATOR


def test_refuses_invalid_destination_or_inputs() -> None:
    for port, vehicle, samples, period in (
        (-1, "car", 1, 1.0),
        (8766, "../car", 1, 1.0),
        (8766, "car", 0, 1.0),
        (8766, "car", 2, float("nan")),
    ):
        with pytest.raises(ValueError, match=r"port|identifier"):
            twin_stream.stream(port, vehicle, samples, period)


def test_feeder_ack_and_scenario_cycle_without_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def send(port: int, method: str, path: str, body: str | None = None) -> tuple[int, Any]:
        assert port == 8766
        if path == "/health":
            return 200, {"simulation": SIMULATOR}
        if path.endswith("/state"):
            return 404, {}
        assert method == "POST"
        assert body is not None
        seen.append(body)
        return 201, {"reading": json.loads(body)}

    monkeypatch.setattr(twin_stream, "_call", send)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    assert twin_stream.main(["--samples", "50"]) == 0
    assert [json.loads(s)["sequence"] for s in seen] == list(range(1, 51))
    assert min(json.loads(s)["battery_v"] for s in seen) < 12


@pytest.mark.parametrize("failure", ["other service", "existing ID", "missing ack", "I/O"])
def test_feeder_stops_without_replacing_data(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    def send(port: int, method: str, path: str, body: str | None = None) -> tuple[int, Any]:
        if failure == "I/O":
            raise OSError("no local server")
        if path == "/health":
            return 200, {
                "simulation": "another product" if failure == "other service" else SIMULATOR
            }
        if path.endswith("/state"):
            return (200 if failure == "existing ID" else 404), {}
        return 409, {}

    monkeypatch.setattr(twin_stream, "_call", send)
    assert twin_stream.main(["--samples", "1"]) == 1
