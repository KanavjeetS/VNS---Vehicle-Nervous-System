"""Paced virtual thermal-trip reader for the one-car local dashboard.

This is not a physical sensor connector. The bounded demo refuses a previously
used identifier; only the separate deterministic twin feeder supports resume.
"""

from __future__ import annotations

import argparse
import http.client
import json
import time

from vns.car_twin import validate_vehicle
from vns.thermal_sim import simulate_episode


def stream(port: int, vehicle: str, seed: int, samples: int) -> None:
    if not 1024 <= port <= 65535 or not 12 <= samples <= 300:
        raise ValueError("use local port 1024-65535 and 12-300 virtual samples")
    vehicle = validate_vehicle(vehicle)
    api = f"/vehicles/{vehicle}"
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request("GET", api + "/metrics")
        response = connection.getresponse()
        response.read(65536)
        if response.status != 404:
            raise ValueError("start with an unused virtual vehicle ID and disposable database")
        next_send = time.monotonic()
        for reading in simulate_episode(seed, samples):
            time.sleep(max(0, next_send - time.monotonic()))
            next_send = time.monotonic() + 1
            connection.request(
                "POST",
                api + "/telemetry",
                reading.model_dump_json(),
                {"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            payload = response.read(65536)
            if response.status != 201:
                raise ValueError(
                    f"telemetry refused at frame {reading.sequence} (HTTP {response.status})"
                )
            receipt = json.loads(payload)
            if (
                receipt.get("reading") != reading.model_dump()
                or receipt.get("vehicle_id") != vehicle
            ):
                raise ValueError("unexpected telemetry receipt")
            print(f"Virtual frame {reading.sequence}: {reading.coolant_c:.2f} °C", flush=True)
    finally:
        connection.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--vehicle", default="car-demo")
    p.add_argument("--seed", type=int, default=90217)
    p.add_argument("--samples", type=int, default=60)
    args = p.parse_args()
    stream(args.port, args.vehicle, args.seed, args.samples)


if __name__ == "__main__":
    main()
