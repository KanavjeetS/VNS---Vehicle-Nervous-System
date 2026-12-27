"""Feed one new, explicitly simulated car to a VNS service over loopback only."""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vns.car_twin import RECIPE, SIMULATOR, Scenario, VirtualCar, validate_vehicle
from vns.twin_checkpoint import MAX_FRAMES, SCHEDULE, Checkpoint, load, persist, producer_lock


def _call(port: int, method: str, path: str, body: str | None = None) -> tuple[int, Any]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
    try:
        connection.request(method, path, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.loads(response.read(32_768))
    finally:
        connection.close()


def _scenario(tick: int) -> Scenario:
    phase = (tick - 1) % 50
    if 14 <= phase < 24:
        return "heating"
    if 24 <= phase < 34:
        return "recovery"
    if 34 <= phase < 40:
        return "voltage_sag"
    return "normal"


def _recover(
    port: int, vehicle: str, ck: Checkpoint, path: Path, health: dict[str, Any]
) -> tuple[VirtualCar, Checkpoint]:
    if (ck.vehicle, ck.port, ck.simulator, ck.recipe, ck.schedule) != (
        vehicle,
        port,
        SIMULATOR,
        RECIPE,
        SCHEDULE,
    ) or health.get("diagnostic_recipe") != ck.recipe:
        raise ValueError("checkpoint does not identify this vehicle, simulator, recipe and port")
    code, rows = _call(port, "GET", f"/vehicles/{vehicle}/history?limit=2")
    if code != 200 or not isinstance(rows, list):
        raise ValueError("cannot verify durable history; nothing resumed")
    clock = VirtualCar(epoch_ms=ck.epoch_ms)
    if not rows:
        if ck.confirmed != 0:
            raise ValueError("target database is missing the recorded stream")
        return clock, ck
    try:
        by_seq = {int(row["reading"]["sequence"]): row for row in rows}
        tip = max(by_seq)
        if tip not in (ck.confirmed, ck.confirmed + 1):
            raise ValueError("checkpoint and durable stream are out of sync")
        for tick in range(1, tip + 1):
            expected = clock.tick(_scenario(tick)).model_dump()
            if tick not in by_seq:
                continue
            r = by_seq[tick]
            if (
                r["vehicle_id"] != vehicle
                or r["diagnostic"]["recipe"] != ck.recipe
                or r["reading"] != expected
                or (tick == ck.confirmed and r["received_at"] != ck.received_at)
            ):
                raise ValueError("persisted stream differs from this producer checkpoint")
        if ck.confirmed > 0 and ck.confirmed not in by_seq:
            raise ValueError("expected confirmed frame is missing")
        if tip == ck.confirmed + 1:
            # Server committed the next event, but producer died before persisting its ack.
            ck = ck.model_copy(update={"confirmed": tip, "received_at": by_seq[tip]["received_at"]})
            persist(path, ck)
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete durable history; nothing resumed") from exc
    return clock, ck


def stream(
    port: int,
    vehicle: str,
    samples: int,
    period: float,
    checkpoint: Path | None = None,
    *,
    resume: bool = False,
) -> None:
    if resume and checkpoint is None:
        raise ValueError("resume requires an existing --checkpoint file")
    with producer_lock(checkpoint):
        _stream(port, vehicle, samples, period, checkpoint, resume=resume)


def _stream(
    port: int, vehicle: str, samples: int, period: float, checkpoint: Path | None, *, resume: bool
) -> None:
    validate_vehicle(vehicle)
    if not (1 <= port <= 65535 and 1 <= samples <= 10000 and 0.1 <= period <= 5):
        raise ValueError("port must be valid, samples 1-10000 and period 0.1-5 wall seconds")
    code, health = _call(port, "GET", "/health")
    if code != 200 or not isinstance(health, dict) or health.get("simulation") != SIMULATOR:
        raise ValueError("not the VNS virtual car service; no frames sent")
    route = f"/vehicles/{vehicle}"
    ck: Checkpoint | None = None
    if resume and checkpoint is not None:
        clock, ck = _recover(port, vehicle, load(checkpoint), checkpoint, health)
    else:
        state, _ = _call(port, "GET", route + "/state")
        if state != 404:
            raise ValueError("vehicle already has frames or is unavailable; use its checkpoint")
        clock = VirtualCar(epoch_ms=time.time_ns() // 1_000_000)
        if checkpoint is not None:
            if health.get("diagnostic_recipe") != RECIPE:
                raise ValueError("unexpected virtual diagnostic recipe")
            ck = Checkpoint(vehicle=vehicle, port=port, epoch_ms=clock.epoch_ms)
            persist(checkpoint, ck, create=True)
    stop = clock.sequence + samples
    if stop > MAX_FRAMES:
        raise ValueError("requested frames would exceed the per-car 10000 sequence limit")
    print(f"Watch http://127.0.0.1:{port}/dashboard?vehicle={vehicle}", flush=True)
    for tick in range(clock.sequence + 1, stop + 1):
        start = time.monotonic()
        reading = clock.tick(_scenario(tick))
        code, receipt = _call(port, "POST", route + "/telemetry", reading.model_dump_json())
        if (
            code != 201
            or not isinstance(receipt, dict)
            or receipt.get("reading", {}).get("sequence") != tick
        ):
            raise ValueError(f"frame {tick} not acknowledged (HTTP {code}); stream stopped")
        if ck is not None and checkpoint is not None:
            stamp = receipt.get("received_at")
            if (
                not isinstance(stamp, str)
                or receipt.get("vehicle_id") != vehicle
                or receipt.get("reading") != reading.model_dump()
            ):
                raise ValueError("acknowledgement does not match the expected durable reading")
            ck = ck.model_copy(update={"confirmed": tick, "received_at": stamp})
            persist(checkpoint, ck)
        if tick < stop:
            time.sleep(max(0.0, period - (time.monotonic() - start)))
    print(f"Completed {samples} synthetic frames for {vehicle}; readings remain in your local DB.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--vehicle", default="car-demo")
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--period", type=float, default=1, help="wall seconds per virtual second")
    parser.add_argument("--checkpoint", type=Path, help="durable local producer checkpoint")
    parser.add_argument("--resume", action="store_true", help="resume that exact checkpoint")
    args = parser.parse_args(argv)
    try:
        stream(
            args.port, args.vehicle, args.samples, args.period, args.checkpoint, resume=args.resume
        )
    except (ValueError, OSError, http.client.HTTPException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
