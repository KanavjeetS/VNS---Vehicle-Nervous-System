"""Synthetic passenger-car telemetry and descriptive research diagnostics.

This is a transparent scenario simulator, not an OEM model, vehicle controller,
or a substitute for an automotive diagnostic system. No NASA model is used.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

RECIPE = "generic-car-virtual-rules-v1"
SIMULATOR = "generic-car-twin-v1"
VEHICLE_PATTERN = r"^[a-z][a-z0-9-]{0,31}$"
Scenario = Literal["normal", "heating", "voltage_sag", "recovery"]


class Readings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    sequence: Annotated[int, Field(ge=1, le=10_000)]
    sample_time_ms: Annotated[int, Field(ge=1, le=4_102_444_800_000)]
    speed_kmh: Annotated[float, Field(ge=0, le=140, allow_inf_nan=False)]
    load_fraction: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    coolant_c: Annotated[float, Field(ge=-20, le=150, allow_inf_nan=False)]
    battery_v: Annotated[float, Field(ge=6, le=16, allow_inf_nan=False)]
    odometer_km: Annotated[float, Field(ge=0, le=1_000_000, allow_inf_nan=False)]
    simulated_wear: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


def validate_vehicle(vehicle_id: str) -> str:
    if re.fullmatch(VEHICLE_PATTERN, vehicle_id) is None:
        raise ValueError("invalid virtual vehicle identifier")
    return vehicle_id


@dataclass(frozen=True)
class Diagnostic:
    outcome: Literal["nominal", "review_simulated_anomaly"]
    flags: tuple[str, ...]
    recipe: str = RECIPE
    intended_use: str = "synthetic_observation_only"
    calibrated_probability: None = None


def diagnose(readings: Readings) -> Diagnostic:
    """Fixed authored rules; not ML, RUL, calibrated failure probabilities or repair advice."""
    flags = []
    if readings.coolant_c >= 105:
        flags.append("virtual_heat_threshold")
    if readings.battery_v <= 11.8:
        flags.append("virtual_voltage_threshold")
    if readings.simulated_wear >= 0.8:
        flags.append("virtual_wear_threshold")
    return Diagnostic("review_simulated_anomaly" if flags else "nominal", tuple(flags))


@dataclass
class VirtualCar:
    """Generic compact passenger-car assumptions, deterministic one-second virtual steps."""

    epoch_ms: int = 1_800_000_000_000
    sequence: int = 0
    coolant_c: float = 88.0
    odometer_km: float = 20_000.0
    wear: float = 0.20

    def tick(self, scenario: Scenario = "normal") -> Readings:
        self.sequence += 1
        # Smooth repeated drive cycle; not a calibrated or homologated drive cycle.
        phase = self.sequence / 6
        speed = 35 + 20 * math.sin(phase)
        load = 0.4 + 0.15 * math.sin(phase + 0.5)
        # First-order relaxation toward a hypothetical load-dependent thermal equilibrium.
        equilibrium = 85 + 10 * load + (28 if scenario == "heating" else 0)
        self.coolant_c += (equilibrium - self.coolant_c) * 0.30
        voltage = 13.7 - 0.3 * load - (2.6 if scenario == "voltage_sag" else 0)
        self.odometer_km += speed / 3600
        self.wear = min(1.0, self.wear + 0.00005 * load)
        return Readings(
            sequence=self.sequence,
            sample_time_ms=self.epoch_ms + self.sequence * 1000,
            speed_kmh=round(speed, 4),
            load_fraction=round(load, 4),
            coolant_c=round(self.coolant_c, 4),
            battery_v=round(voltage, 4),
            odometer_km=round(self.odometer_km, 6),
            simulated_wear=round(self.wear, 6),
        )
