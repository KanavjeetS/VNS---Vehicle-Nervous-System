from __future__ import annotations

import http.client
import json
import time
from typing import Any

import pytest

from vns import thermal_stream


class Connection:
    active: Connection

    def __init__(self, host: str, port: int, timeout: int) -> None:
        assert (host, port, timeout) == ("127.0.0.1", 8766, 3)
        self.requests: list[tuple[str, str, str | None]] = []
        self.closed = False
        self.status = 404
        self.payload: dict[str, Any] = {}
        Connection.active = self

    def request(
        self, method: str, path: str, body: str | None = None, headers: dict[str, str] | None = None
    ) -> None:
        self.requests.append((method, path, body))
        if body is not None:
            assert headers == {"Content-Type": "application/json"}
            self.status = 201
            self.payload = {"reading": json.loads(body), "vehicle_id": "car-demo"}

    def getresponse(self) -> Connection:
        return self

    def read(self, size: int) -> bytes:
        return json.dumps(self.payload).encode()[:size]

    def close(self) -> None:
        self.closed = True


def test_thermal_stream_emits_one_virtual_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(http.client, "HTTPConnection", Connection)
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    thermal_stream.stream(8766, "car-demo", 90217, 12)
    c = Connection.active
    assert len(sleeps) == 12
    assert len(c.requests) == 13
    assert c.closed
    assert c.requests[0] == ("GET", "/vehicles/car-demo/metrics", None)
    payloads = [json.loads(r[2] or "{}") for r in c.requests[1:]]
    assert [r["sequence"] for r in payloads] == list(range(1, 13))
    assert payloads[-1]["sample_time_ms"] - payloads[0]["sample_time_ms"] == 11000


@pytest.mark.parametrize(
    ("port", "vehicle", "samples"),
    [(80, "car-demo", 12), (8766, "../other", 12), (8766, "car-demo", 301)],
)
def test_thermal_stream_rejects_bad_parameters(port: int, vehicle: str, samples: int) -> None:
    with pytest.raises(ValueError, match=r"use local port|invalid virtual vehicle"):
        thermal_stream.stream(port, vehicle, 90217, samples)
