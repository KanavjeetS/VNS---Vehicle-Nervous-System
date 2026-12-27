from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from vns.car_twin import RECIPE, VirtualCar, diagnose
from vns.twin_api import create_app

BASE = "/vehicles/car-demo"


def test_virtual_car_replay_and_descriptive_scenarios() -> None:
    left, right = VirtualCar(), VirtualCar()
    assert [left.tick() for _ in range(5)] == [right.tick() for _ in range(5)]
    assert diagnose(left.tick()).outcome == "nominal"
    for _ in range(8):
        hot = left.tick("heating")
    assert "virtual_heat_threshold" in diagnose(hot).flags
    for _ in range(8):
        recovered = left.tick("recovery")
    assert diagnose(recovered).outcome == "nominal"
    voltage = left.tick("voltage_sag")
    assert diagnose(voltage).flags == ("virtual_voltage_threshold",)
    assert diagnose(voltage).calibrated_probability is None


def test_state_receipts_restarts_and_gaps(tmp_path: Path) -> None:
    path = tmp_path / "store.db"
    car = VirtualCar()
    first = car.tick().model_dump()
    second = car.tick().model_dump()
    third = car.tick().model_dump()
    with TestClient(create_app(path)) as client:
        assert client.get(BASE + "/state").status_code == 404
        assert client.post(BASE + "/telemetry", json=first).status_code == 201
        assert client.post(BASE + "/telemetry", json=third).status_code == 409
        assert client.post(BASE + "/telemetry", json=first).status_code == 200
        assert client.post(BASE + "/telemetry", json={**first, "speed_kmh": 0}).status_code == 409
        assert (
            client.post(BASE + "/telemetry", json={**second, "sample_time_ms": 1}).status_code
            == 409
        )
        assert client.post(BASE + "/telemetry", json=second).status_code == 201
        previous = client.get(BASE + "/state").json()
    with TestClient(create_app(path)) as client:
        assert client.get(BASE + "/state").json() == previous
        assert client.post(BASE + "/telemetry", json=third).status_code == 201
        assert client.post(BASE + "/telemetry", json=first).status_code == 200
        history = client.get(BASE + "/history?limit=2").json()
        assert [x["reading"]["sequence"] for x in history] == [2, 3]
        assert history[-1]["diagnostic"]["recipe"] == RECIPE
        assert client.get(BASE + "/metrics").json() == {
            "vehicle_id": "car-demo",
            "accepted": 3,
            "duplicates": 2,
            "conflicts": 2,
            "gaps": 1,
        }


def test_strict_schema_size_and_scoped_registry(tmp_path: Path) -> None:
    first = VirtualCar().tick().model_dump()
    with TestClient(create_app(tmp_path / "store.db")) as client:
        for extra in (
            {"battery_v": True},
            {"speed_kmh": "5"},
            {"unknown": 4},
            {"sequence": 1.5},
            {"coolant_c": 200},
            {"load_fraction": -1},
        ):
            assert client.post(BASE + "/telemetry", json={**first, **extra}).status_code == 422
        assert client.post(BASE + "/telemetry", content=iter([b"x" * 3000] * 2)).status_code == 413
        assert client.post(BASE + "/telemetry", json=first).status_code == 201
        assert client.get("/vehicles/not-registered/state").status_code == 404
        assert client.get("/vehicles/BAD/state").status_code == 422


def test_atomic_duplicate_under_concurrent_posts(tmp_path: Path) -> None:
    first = VirtualCar().tick().model_dump()
    with TestClient(create_app(tmp_path / "store.db")) as client, ThreadPoolExecutor(2) as pool:
        calls = [pool.submit(client.post, BASE + "/telemetry", json=first) for _ in range(2)]
        assert sorted(call.result(timeout=4).status_code for call in calls) == [200, 201]
        assert client.get(BASE + "/metrics").json()["accepted"] == 1
        assert client.get(BASE + "/metrics").json()["duplicates"] == 1
