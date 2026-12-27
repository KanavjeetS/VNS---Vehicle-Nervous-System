from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vns.api import create_app
from vns.cli import main
from vns.data import load_subset
from vns.inference import INPUT_COLUMNS, MAX_CYCLES, RulPredictor
from vns.models.baselines import GbmConfig


@pytest.fixture(scope="module")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.conftest import write_synthetic_cmapss

    data_dir = tmp_path_factory.mktemp("raw")
    write_synthetic_cmapss(data_dir)
    predictor = RulPredictor.train(
        load_subset(data_dir, "FD001").train, "FD001", gbm=GbmConfig(max_iter=30)
    )
    path = tmp_path_factory.mktemp("artifacts") / "model.joblib"
    predictor.save(path)
    return path


@pytest.fixture
def client(model_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(model_path)) as test_client:
        yield test_client


def _cycles(synthetic: Path, unit: int) -> list[dict[str, Any]]:
    test = load_subset(synthetic, "FD001").test
    rows = test[test["unit"] == unit][INPUT_COLUMNS]
    return [{str(k): float(v) for k, v in row.items()} for row in rows.to_dict("records")]


def test_health_reports_the_loaded_model(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model"]["subset"] == "FD001"
    assert body["model"]["window"] == 30


def test_predict_matches_the_predictor_directly(
    client: TestClient, model_path: Path, synthetic_dir: Path
) -> None:
    cycles = _cycles(synthetic_dir, unit=1)  # 60 cycles
    response = client.post("/predict", json={"cycles": cycles})
    assert response.status_code == 200
    body = response.json()
    assert body["cycles_received"] == 60
    assert body["cycles_used"] == 30
    assert body["padded"] is False
    assert body["trained_on"] == "FD001"
    import pandas as pd

    direct = RulPredictor.load(model_path).predict_engine(pd.DataFrame(cycles))
    assert body["rul_cycles"] == direct.rul_cycles
    assert 0 <= body["rul_cycles"] <= 200


def test_short_history_is_padded(client: TestClient, synthetic_dir: Path) -> None:
    body = client.post("/predict", json={"cycles": _cycles(synthetic_dir, unit=3)[:5]}).json()
    assert body["padded"] is True
    assert body["cycles_used"] == 5


@pytest.mark.parametrize(
    "payload",
    [
        {"cycles": []},
        {"cycles": [{"setting_1": 0.0}]},
        {"cycles": "not a list"},
        {},
    ],
)
def test_invalid_payloads_are_rejected(client: TestClient, payload: dict[str, Any]) -> None:
    assert client.post("/predict", json=payload).status_code == 422


def test_non_finite_and_unknown_fields_are_rejected(
    client: TestClient, synthetic_dir: Path
) -> None:
    cycle = _cycles(synthetic_dir, unit=1)[0]
    bad_value = client.post(
        "/predict",
        content=('{"cycles": [' + str(cycle).replace("'", '"').replace("0.0,", "NaN,", 1) + "]}"),
        headers={"content-type": "application/json"},
    )
    assert bad_value.status_code == 422
    extra = client.post("/predict", json={"cycles": [{**cycle, "s22": 1.0}]})
    assert extra.status_code == 422


def test_too_many_cycles_and_oversized_bodies_are_rejected(
    client: TestClient, synthetic_dir: Path
) -> None:
    cycle = _cycles(synthetic_dir, unit=1)[0]
    too_many = client.post("/predict", json={"cycles": [cycle] * (MAX_CYCLES + 1)})
    assert too_many.status_code in (413, 422)
    huge = client.post(
        "/predict", content=b"x" * 1_000_001, headers={"content-type": "application/json"}
    )
    assert huge.status_code == 413


def test_without_a_model_predict_returns_503() -> None:
    with TestClient(create_app(None)) as no_model:
        assert no_model.get("/health").json()["model_loaded"] is False
        cycle = dict.fromkeys(INPUT_COLUMNS, 1.0)
        assert no_model.post("/predict", json={"cycles": [cycle]}).status_code == 503


def test_tampered_model_file_is_refused(model_path: Path, tmp_path: Path) -> None:
    copy = tmp_path / "model.joblib"
    copy.write_bytes(model_path.read_bytes() + b"tampered")
    (tmp_path / "model.joblib.sha256").write_text(
        (model_path.parent / "model.joblib.sha256").read_text()
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        RulPredictor.load(copy)
    (tmp_path / "model.joblib.sha256").unlink()
    with pytest.raises(ValueError, match="unverified"):
        RulPredictor.load(copy)


def test_predictor_input_validation(model_path: Path) -> None:
    import pandas as pd

    predictor = RulPredictor.load(model_path)
    with pytest.raises(ValueError, match="missing columns"):
        predictor.predict_engine(pd.DataFrame({"s2": [1.0]}))
    with pytest.raises(ValueError, match="at least one"):
        predictor.predict_engine(pd.DataFrame(columns=INPUT_COLUMNS))


def test_cli_train_model(synthetic_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "m.joblib"
    assert main(["train-model", "--data-dir", str(synthetic_dir), "--out", str(out)]) == 0
    assert RulPredictor.load(out).card.subset == "FD001"
    assert (tmp_path / "m.joblib.json").is_file()


def test_streamed_and_misdeclared_length_cannot_bypass_byte_limit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vns.api as api

    monkeypatch.setattr(api, "MAX_BODY_BYTES", 128)
    for headers in ({}, {"content-length": "1"}):
        assert (
            client.post(
                "/predict",
                content=iter([b"x" * 64, b"x" * 65]),
                headers={"content-type": "application/json", **headers},
            ).status_code
            == 413
        )
    assert client.get("/metrics").json()["http_413"] == 2


def test_strict_reading_contract_and_compact_validation_errors(client: TestClient) -> None:
    row = dict.fromkeys(INPUT_COLUMNS, 1.0)
    for value in ("1.0", True, 1e200):
        assert client.post("/predict", json={"cycles": [{**row, "s1": value}]}).status_code == 422
    errors = client.post("/predict", json={"cycles": [{}] * 40}).json()["detail"]
    assert 0 < len(errors) <= 12
    assert all("input" not in error for error in errors)


def test_restart_and_pin(model_path: Path, tmp_path: Path) -> None:
    import hashlib

    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    row = dict.fromkeys(INPUT_COLUMNS, -1234.0)
    results = []
    for _ in range(2):
        with TestClient(create_app(model_path, pinned_sha256=digest)) as client:
            assert client.get("/metrics").json() == {}
            assert client.get("/ready").json() == {
                "ready": True,
                "digest_pinned": True,
                "artifact_sha256": digest,
            }
            prediction = client.post("/predict", json={"cycles": [row]}).json()
            assert prediction["artifact_sha256"] == digest
            assert prediction["outside_training_range"]
            assert prediction["confidence_interval"] is None
            assert prediction["intended_use"] == "research_simulation_only"
            assert client.get("/metrics").json() == {
                "http_200": 1,
                "outside_training_range": 1,
                "padded": 1,
            }
            results.append(prediction)
    assert results[0] == results[1]
    with (
        pytest.raises(ValueError, match="checksum mismatch"),
        TestClient(create_app(model_path, pinned_sha256="0" * 64)),
    ):
        pass
    with pytest.raises(ValueError, match="invalid pinned"):
        RulPredictor.load(model_path, pinned_sha256="bad")
    with TestClient(create_app(None)) as client:
        assert client.get("/ready").status_code == 503


def test_atomic_replacement_does_not_change_verified_bytes(
    model_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    from io import BytesIO
    from shutil import copyfile

    import joblib

    path = tmp_path / "snapshot.joblib"
    copyfile(model_path, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".joblib.sha256").write_text(digest)
    original_load = joblib.load

    def replace_file_then_load(snapshot: BytesIO) -> Any:
        path.write_bytes(b"new generation")
        assert hashlib.sha256(snapshot.getbuffer()).hexdigest() == digest
        return original_load(snapshot)

    monkeypatch.setattr(joblib, "load", replace_file_then_load)
    assert RulPredictor.load(path, pinned_sha256=digest).artifact_sha256 == digest


def test_legacy_unbounded_or_incompatible_artifact_refused(
    model_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    import joblib

    import vns.inference as inference

    path = tmp_path / "model.joblib"
    source = joblib.load(model_path)
    for change in ("legacy", "wrong_version", "reversed_bounds"):
        bundle = {**source, "card": {**source["card"]}}
        if change == "legacy":
            del bundle["card"]["schema_version"]
        elif change == "wrong_version":
            bundle["card"]["sklearn_version"] = "0.0"
        else:
            bundle["bounds"] = bundle["bounds"][::-1]
        joblib.dump(bundle, path)
        path.with_suffix(".joblib.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest())
        with pytest.raises(ValueError, match="incompatible model bundle"):
            RulPredictor.load(path)
    monkeypatch.setattr(inference, "MAX_ARTIFACT_BYTES", 128)
    with pytest.raises(ValueError, match="too large"):
        RulPredictor.load(path)


def test_raw_input_guards_and_nonfinite_output_abstention(
    model_path: Path, synthetic_dir: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    import pandas as pd

    from vns.models.baselines import WindowStatsGbm

    predictor = RulPredictor.load(model_path)
    rows = _cycles(synthetic_dir, 1)
    for value in (float("inf"), float("nan"), 1e100, True, "1"):
        with pytest.raises(ValueError, match="readings"):
            predictor.predict_engine(pd.DataFrame([{**rows[0], "s1": value}]))
    with pytest.raises(ValueError, match="too many"):
        predictor.predict_engine(pd.DataFrame([rows[0]] * (MAX_CYCLES + 1)))
    monkeypatch.setattr(WindowStatsGbm, "predict", lambda *_: np.array([np.nan]))
    response = client.post("/predict", json={"cycles": rows})
    assert response.status_code == 503
    assert "rul_cycles" not in response.json()
    assert client.get("/metrics").json()["abstained"] == 1


def test_busy_worker_rejects_then_recovers(
    client: TestClient, model_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import pandas as pd

    import vns.api as api
    from vns.inference import Prediction

    started, release = Event(), Event()
    original_predict = RulPredictor.predict_engine

    def blocked(self: RulPredictor, cycles: pd.DataFrame) -> Prediction:
        started.set()
        assert release.wait(5)
        return original_predict(self, cycles)

    monkeypatch.setattr(api, "MAX_IN_FLIGHT", 1)
    monkeypatch.setattr(RulPredictor, "predict_engine", blocked)
    payload = {"cycles": [dict.fromkeys(INPUT_COLUMNS, 1.0)]}
    with ThreadPoolExecutor(1) as pool:
        active = pool.submit(client.post, "/predict", json=payload)
        try:
            assert started.wait(5)
            assert client.post("/predict", json=payload).status_code == 429
            assert client.get("/ready").status_code == 200
        finally:
            release.set()
        assert active.result(timeout=5).status_code == 200
    assert client.post("/predict", json=payload).status_code == 200


def test_self_consistent_local_bundle_is_not_a_release_pin(
    model_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A matching sidecar is not approval; stop before any deserialization."""
    import hashlib

    import joblib

    selected_pin = hashlib.sha256(model_path.read_bytes()).hexdigest()
    path = tmp_path / "different.joblib"
    payload = b"different but internally consistent artifact"
    path.write_bytes(payload)
    path.with_suffix(".joblib.sha256").write_text(hashlib.sha256(payload).hexdigest())

    def must_not_decode(_: object) -> None:
        pytest.fail("unapproved local artifact was passed to the deserializer")

    monkeypatch.setattr(joblib, "load", must_not_decode)
    with pytest.raises(ValueError, match="checksum mismatch"):
        RulPredictor.load(path, pinned_sha256=selected_pin)


def test_incomplete_body_timeout_and_disconnect_release_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from starlette.types import Message, Receive, Scope, Send

    import vns.api as api

    telemetry = api._Telemetry()
    delivered: list[Message] = []

    async def unreachable(_: Scope, __: Receive, ___: Send) -> None:
        pytest.fail("incomplete body reached application")

    async def send(msg: Message) -> None:
        delivered.append(msg)

    async def disconnected() -> Message:
        return {"type": "http.disconnect"}

    async def delayed() -> Message:
        await asyncio.sleep(2)
        return {"type": "http.request", "body": b""}

    monkeypatch.setattr(api, "MAX_READ_SECONDS", 0.01)
    admission = api._Admission(unreachable, telemetry)
    scope: Scope = {"type": "http", "method": "POST", "headers": []}

    async def check() -> None:
        await admission(scope, disconnected, send)
        assert admission.in_flight == 0
        assert not delivered
        await admission(scope, delayed, send)
        assert admission.in_flight == 0
        assert delivered[0]["status"] == 408
        assert telemetry.snapshot() == {"http_408": 1, "disconnected": 1}

    asyncio.run(check())
