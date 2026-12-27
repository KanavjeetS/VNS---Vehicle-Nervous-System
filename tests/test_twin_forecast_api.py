from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vns.car_twin import Readings, VirtualCar
from vns.thermal_forecast import Forecast
from vns.twin_api import create_app

BASE = "/vehicles/car-demo"


def model_file(path: Path, *, radius: float = 2.0) -> str:
    path.write_text(
        json.dumps(
            {
                "recipe": "virtual-coolant-forecast-v1",
                "selected": "persistence",
                "thermal": [10.0, -0.1, 0.0, 0.0],
                "ridge": [[0.0] * 11 for _ in range(3)],
                "radii": [radius] * 3,
            }
        )
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def post(client: TestClient, row: Readings) -> None:
    assert client.post(BASE + "/telemetry", json=row.model_dump()).status_code == 201


def lookup(client: TestClient, origin: int, horizon: int) -> dict[str, object]:
    rows: list[dict[str, object]] = client.get(BASE + "/forecasts?limit=100").json()
    return next(
        row for row in rows if row["origin_sequence"] == origin and row["horizon_s"] == horizon
    )


def test_forecast_warmup_exact_maturity_and_duplicate(tmp_path: Path) -> None:
    model = tmp_path / "model.json"
    model_id = model_file(model)
    car = VirtualCar()
    with TestClient(create_app(tmp_path / "state.db", forecast_path=model)) as client:
        for _ in range(11):
            post(client, car.tick())
        assert client.get(BASE + "/forecasts").json() == []
        origin = car.tick("heating")
        post(client, origin)
        initial = lookup(client, 12, 5)
        assert initial["actual_c"] is None
        assert initial["residual_c"] is None
        assert initial["status"] == "pending"
        assert initial["model_id"] == model_id
        assert initial["prediction_c"] == origin.coolant_c
        assert initial["target_sample_time_ms"] == origin.sample_time_ms + 5000
        assert initial["upper_c"] == origin.coolant_c + 2
        snapshot = client.get(BASE + "/forecasts").json()
        assert client.post(BASE + "/telemetry", json=origin.model_dump()).status_code == 200
        assert client.get(BASE + "/forecasts").json() == snapshot
        for _ in range(4):
            post(client, car.tick("heating"))
        assert lookup(client, 12, 5) == initial
        actual = car.tick("recovery")
        post(client, actual)
        final = lookup(client, 12, 5)
        assert final["status"] == "matured"
        assert final["actual_sequence"] == 17
        assert final["actual_c"] == actual.coolant_c
        assert final["residual_c"] == pytest.approx(actual.coolant_c - origin.coolant_c)
        assert final["prediction_c"] == initial["prediction_c"]
        assert {r["horizon_s"] for r in client.get(BASE + "/forecasts").json()} == {5}
        assert client.get("/vehicles/unrelated/forecasts").json() == []


def test_restart_model_replacement_and_disabled_no_backfill(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    model_path = tmp_path / "model.json"
    first_id = model_file(model_path)
    car = VirtualCar()
    with TestClient(create_app(path)) as client:
        for _ in range(12):
            post(client, car.tick())
        assert client.get(BASE + "/forecasts").json() == []
    with TestClient(create_app(path, forecast_path=model_path)) as client:
        assert client.get(BASE + "/forecasts").json() == []
        post(client, car.tick())
        first = lookup(client, 13, 5)
        assert first["model_id"] == first_id
        assert len(client.get(BASE + "/forecasts").json()) == 1
    next_id = model_file(model_path, radius=4)
    with TestClient(create_app(path, forecast_path=model_path)) as client:
        post(client, car.tick())
        assert lookup(client, 14, 5)["model_id"] == next_id
        assert lookup(client, 13, 5) == first
    with TestClient(create_app(path)) as client:
        for _ in range(4):
            post(client, car.tick())
        assert lookup(client, 13, 5)["status"] == "matured"
        assert lookup(client, 13, 5)["model_id"] == first_id
        assert lookup(client, 14, 5)["status"] == "pending"
        post(client, car.tick())
        assert lookup(client, 14, 5)["status"] == "matured"
        assert len(client.get(BASE + "/forecasts").json()) == 2


def test_irregular_cadence_marks_missed_not_materialized(tmp_path: Path) -> None:
    model = tmp_path / "model.json"
    model_file(model)
    car = VirtualCar()
    with TestClient(create_app(tmp_path / "state.db", forecast_path=model)) as client:
        for _ in range(12):
            post(client, car.tick())
        # Jump one second ahead: the target timestamp will be reached one sequence early.
        for _ in range(5):
            row = car.tick()
            post(client, row.model_copy(update={"sample_time_ms": row.sample_time_ms + 1000}))
        missed = lookup(client, 12, 5)
        assert missed["status"] == "missed"
        assert missed["actual_c"] is None
        assert missed["residual_c"] is None
        assert len(client.get(BASE + "/forecasts").json()) == 1
        for _ in range(7):
            row = car.tick()
            post(client, row.model_copy(update={"sample_time_ms": row.sample_time_ms + 1000}))
        assert lookup(client, 24, 5)["status"] == "pending"
        assert lookup(client, 12, 5) == missed


def test_atomic_rollback_and_retention(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vns.twin_api as api

    model = tmp_path / "model.json"
    model_id = model_file(model)
    from vns.thermal_forecast import predict as original

    car = VirtualCar()
    with TestClient(create_app(tmp_path / "state.db", forecast_path=model)) as client:
        for _ in range(11):
            post(client, car.tick())
        row = car.tick()

        def invalid_outputs(*_: object) -> list[Forecast]:
            return [
                Forecast(5, row.sample_time_ms + 5000, 88.0, 80.0, 90.0, model_id),
                Forecast(15, row.sample_time_ms + 15000, float("nan"), 0.0, 90.0, model_id),
                Forecast(30, row.sample_time_ms + 30000, 88.0, 80.0, 90.0, model_id),
            ]

        monkeypatch.setattr(api, "predict", invalid_outputs)
        response = client.post(BASE + "/telemetry", json=row.model_dump())
        assert response.status_code == 503
        assert client.get(BASE + "/state").json()["reading"]["sequence"] == 11
        assert client.get(BASE + "/metrics").json()["accepted"] == 11
        assert client.get(BASE + "/forecasts").json() == []
        monkeypatch.setattr(api, "predict", original)
        monkeypatch.setattr(api, "MAX_HISTORY", 12)
        post(client, row)
        for _ in range(13):
            post(client, car.tick())
        rows = client.get(BASE + "/forecasts?limit=100").json()
        assert len(rows) == 12
        assert min(row["origin_sequence"] for row in rows) == 14


def test_env_model_five_second_policy_and_maturity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model.json"
    model_id = model_file(model)
    monkeypatch.setenv("VNS_TWIN_FORECAST_MODEL", str(model))
    path = tmp_path / "state.db"
    car = VirtualCar()
    with TestClient(create_app(path)) as client:
        readings = {}
        for _ in range(12):
            row = car.tick()
            readings[row.sequence] = row
            post(client, row)
        # Freeze the origin forecasts; archived ledger survives the cleared model configuration.
        original = {5: lookup(client, 12, 5)}
        assert (
            client.get("/health").json()["forecast_policy"]
            == "5-second only; 15 and 30 seconds abstain"
        )
        assert all(row["model_id"] == model_id for row in original.values())
    monkeypatch.delenv("VNS_TWIN_FORECAST_MODEL")
    with TestClient(create_app(path)) as client:
        for _ in range(30):
            row = car.tick("heating" if car.sequence < 22 else "recovery")
            readings[row.sequence] = row
            post(client, row)
        for h in (5,):
            result = lookup(client, 12, h)
            actual = readings[12 + h]
            assert result["status"] == "matured"
            assert result["actual_sequence"] == 12 + h
            assert result["actual_c"] == actual.coolant_c
            assert result["target_sample_time_ms"] == actual.sample_time_ms
            assert result["prediction_c"] == original[h]["prediction_c"]
        assert len(client.get(BASE + "/forecasts").json()) == 1
    model.write_text("{}")
    with pytest.raises(ValueError, match="validation errors"):
        create_app(path, forecast_path=model)
