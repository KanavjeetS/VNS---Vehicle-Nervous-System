"""Past-only coolant forecasts for explicitly simulated one-second car telemetry.

No car safety claim, fault probability, NASA model, or actuation. Inference uses
only a small validated JSON coefficient artifact; no executable deserialization.
"""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from vns.car_twin import Readings

HORIZONS = (5, 15, 30)
HISTORY = 12
RECIPE: Final = "virtual-coolant-forecast-v1"
Finite = Annotated[float, Field(allow_inf_nan=False, ge=-1e5, le=1e5)]
Radius = Annotated[float, Field(allow_inf_nan=False, ge=0, le=170)]
Method = Literal["persistence", "thermal", "ridge"]
FEATURE_COUNT = 10


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    recipe: Literal["virtual-coolant-forecast-v1"]
    selected: Method
    thermal: Annotated[list[Finite], Field(min_length=4, max_length=4)]
    ridge: Annotated[
        list[
            Annotated[
                list[Finite], Field(min_length=FEATURE_COUNT + 1, max_length=FEATURE_COUNT + 1)
            ]
        ],
        Field(min_length=3, max_length=3),
    ]
    radii: Annotated[list[Radius], Field(min_length=3, max_length=3)]


@dataclass(frozen=True)
class ForecastModel:
    spec: ModelSpec
    model_id: str


@dataclass(frozen=True)
class Forecast:
    horizon_s: int
    target_sample_time_ms: int
    prediction_c: float
    lower_c: float
    upper_c: float
    model_id: str


def load_model(path: Path) -> ForecastModel:
    with path.open("rb") as source:
        raw = source.read(32769)
    if len(raw) > 32768:
        raise ValueError("forecast model too large")
    spec = ModelSpec.model_validate_json(raw)
    if not -1 <= spec.thermal[1] <= 0:
        raise ValueError("thermal model is not dissipative")
    return ForecastModel(spec, hashlib.sha256(raw).hexdigest())


def features(history: list[Readings]) -> list[float] | None:
    if len(history) < HISTORY:
        return None
    past = history[-HISTORY:]
    if any(
        b.sequence != a.sequence + 1 or b.sample_time_ms != a.sample_time_ms + 1000
        for a, b in itertools.pairwise(past)
    ):
        return None
    last = past[-1]
    return [
        last.coolant_c / 100,
        last.load_fraction,
        last.speed_kmh / 100,
        (last.coolant_c - past[-4].coolant_c) / 3,
        (last.coolant_c - past[0].coolant_c) / 11,
        sum(r.load_fraction for r in past) / HISTORY,
        sum(r.speed_kmh for r in past) / (100 * HISTORY),
        last.load_fraction - past[0].load_fraction,
        (last.speed_kmh - past[0].speed_kmh) / 100,
        last.battery_v / 15,
    ]


def clip(value: float) -> float:
    return max(-20.0, min(150.0, value))


def predict_methods(history: list[Readings], model: ForecastModel) -> dict[str, list[float]]:
    row = features(history)
    if row is None:
        return {}
    last = history[-1]
    b, thermal_t, load, speed = model.spec.thermal
    temp = last.coolant_c
    physical = []
    for t in range(1, max(HORIZONS) + 1):
        temp = clip(
            temp + b + thermal_t * temp + load * last.load_fraction + speed * last.speed_kmh
        )
        if t in HORIZONS:
            physical.append(temp)
    ridge = [
        clip(last.coolant_c + sum(a * b for a, b in zip([1.0, *row], coefs, strict=True)))
        for coefs in model.spec.ridge
    ]
    return {"persistence": [last.coolant_c] * len(HORIZONS), "thermal": physical, "ridge": ridge}


def predict(history: list[Readings], model: ForecastModel) -> list[Forecast]:
    methods = predict_methods(history, model)
    if not methods:
        return []
    return [
        Forecast(
            h,
            history[-1].sample_time_ms + 1000 * h,
            value,
            clip(value - radius),
            clip(value + radius),
            model.model_id,
        )
        for h, value, radius in zip(
            HORIZONS, methods[model.spec.selected], model.spec.radii, strict=True
        )
    ]
