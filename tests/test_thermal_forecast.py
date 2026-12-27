from pathlib import Path

import pytest
from pydantic import ValidationError

from vns.thermal_forecast import HORIZONS, features, load_model, predict, predict_methods
from vns.thermal_sim import simulate_episode

MODEL = Path(__file__).resolve().parents[1] / "docs/evidence/car-forecast/model.json"


def test_frozen_forecast_past_only_and_bounds() -> None:
    ep = simulate_episode(1000)
    alt = simulate_episode(1001)
    assert ep == simulate_episode(1000)
    model = load_model(MODEL)
    expected = predict(ep[:12], model)
    assert tuple(f.horizon_s for f in expected) == HORIZONS
    assert predict([*ep[:12], *alt[12:]][:12], model) == expected
    assert predict(ep[:11], model) == []
    assert predict(ep[:10] + ep[11:13], model) == []
    assert (
        features(
            [*ep[:11], ep[11].model_copy(update={"sample_time_ms": ep[11].sample_time_ms + 1})]
        )
        is None
    )
    assert set(predict_methods(ep[:12], model)) == {"persistence", "thermal", "ridge"}
    for f in expected:
        assert f.model_id == model.model_id
        assert f.target_sample_time_ms == ep[11].sample_time_ms + 1000 * f.horizon_s
        assert -20 <= f.lower_c <= f.prediction_c <= f.upper_c <= 150


def test_untrusted_artifact_rejected(tmp_path: Path) -> None:
    model = load_model(MODEL)
    dest = tmp_path / "model.json"
    dest.write_bytes(b"x" * 32769)
    with pytest.raises(ValueError, match="too large"):
        load_model(dest)
    dest.write_text("{}")
    with pytest.raises(ValidationError):
        load_model(dest)
    obj = model.spec.model_copy(update={"thermal": [0.0, 1.0, 0.0, 0.0]})
    dest.write_text(obj.model_dump_json())
    with pytest.raises(ValueError, match="dissipative"):
        load_model(dest)
