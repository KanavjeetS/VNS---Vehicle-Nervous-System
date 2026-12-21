from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vns.api import MAX_CYCLES, create_app
from vns.cli import main
from vns.data import load_subset
from vns.inference import INPUT_COLUMNS, RulPredictor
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
