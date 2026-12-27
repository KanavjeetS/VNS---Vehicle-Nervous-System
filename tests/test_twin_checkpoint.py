from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vns import twin_stream
from vns.car_twin import VirtualCar
from vns.twin_api import create_app
from vns.twin_checkpoint import Checkpoint, load, persist, producer_lock


@pytest.fixture
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    client = TestClient(create_app(tmp_path / "store.db"))

    def call(port: int, method: str, route: str, body: str | None = None) -> tuple[int, Any]:
        response = client.request(method, route, content=body)
        return response.status_code, response.json()

    monkeypatch.setattr(twin_stream, "_call", call)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    return client


def test_resume_and_reconcile_single_lost_ack(api: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "producer.json"
    twin_stream.stream(8400, "car-one", 2, 0.1, path)
    confirmed_two = load(path)
    twin_stream.stream(8400, "car-one", 1, 0.1, path, resume=True)
    # Simulate producer termination between durable append and local ack persistence:
    # same two-frame checkpoint, but frame 3 is already present on the real service.
    persist(path, confirmed_two)
    twin_stream.stream(8400, "car-one", 3, 0.1, path, resume=True)
    assert load(path).confirmed == 6
    clock = VirtualCar(epoch_ms=confirmed_two.epoch_ms)
    expected = [clock.tick(twin_stream._scenario(i)).model_dump() for i in range(1, 7)]
    rows = api.get("/vehicles/car-one/history").json()
    assert expected == [row["reading"] for row in rows]
    assert api.get("/vehicles/car-one/metrics").json() == {
        "vehicle_id": "car-one",
        "accepted": 6,
        "duplicates": 0,
        "conflicts": 0,
        "gaps": 0,
    }


def test_resume_refuses_wrong_vehicle_port_spec_and_state(api: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "producer.json"
    twin_stream.stream(8400, "car-one", 3, 0.1, path)
    original = load(path)
    for port, name in [(8401, "car-one"), (8400, "car-two")]:
        with pytest.raises(ValueError, match="does not identify"):
            twin_stream.stream(port, name, 1, 0.1, path, resume=True)
    patches: list[dict[str, Any]] = [
        {"epoch_ms": original.epoch_ms - 1000},
        {"received_at": "different"},
        {"confirmed": 1},
        {"schedule": "unknown"},
        {"recipe": "unknown"},
    ]
    for patch in patches:
        persist(path, original.model_copy(update=patch))
        with pytest.raises(ValueError, match=r"differs|out of sync|does not identify"):
            twin_stream.stream(8400, "car-one", 1, 0.1, path, resume=True)
    assert api.get("/vehicles/car-one/state").json()["reading"]["sequence"] == 3
    assert api.get("/vehicles/car-two/state").status_code == 404


def test_new_checkpoint_cannot_overwrite_existing_file(api: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "important.json"
    path.write_text("keep existing contents")
    with pytest.raises(FileExistsError):
        twin_stream.stream(8400, "car-one", 2, 0.1, path)
    assert path.read_text() == "keep existing contents"
    assert api.get("/vehicles/car-one/state").status_code == 404


def test_resume_refuses_a_missing_database(api: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "producer.json"
    ck = Checkpoint(vehicle="car-one", port=8400, epoch_ms=1800000000000, confirmed=1)
    persist(path, ck, create=True)
    with pytest.raises(ValueError, match="missing"):
        twin_stream.stream(8400, "car-one", 1, 0.1, path, resume=True)
    persist(path, ck.model_copy(update={"confirmed": 0}))
    twin_stream.stream(8400, "car-one", 1, 0.1, path, resume=True)
    assert api.get("/vehicles/car-one/state").json()["reading"]["sequence"] == 1
    with pytest.raises(ValueError, match="10000"):
        twin_stream.stream(8400, "car-one", 10000, 0.1, path, resume=True)


def test_lock_and_input_bound(tmp_path: Path) -> None:
    path = tmp_path / "producer.json"
    with (
        producer_lock(path),
        pytest.raises(ValueError, match=r"locked|already in use"),
        producer_lock(path),
    ):
        pytest.fail("a second producer acquired the same checkpoint")
    path.write_text(json.dumps({"noise": "x" * 17000}))
    with pytest.raises(ValueError, match="size limit"):
        load(path)
    with pytest.raises(ValueError, match="requires"):
        twin_stream.stream(8400, "car-one", 2, 0.1, resume=True)
