"""Versioned stochastic virtual episodes, not calibrated to automotive measurements."""

from __future__ import annotations

import random

from vns.car_twin import Readings

SIM_RECIPE = "generic-car-thermal-episodes-v1"


def simulate_episode(seed: int, sample_count: int = 300) -> list[Readings]:
    """One car archetype, alternative simulated trips and thermal conditions.

    Different latent thermal coefficients, ambient, trip load patterns, process
    disturbances and sensor errors. None is an input to the forecaster.
    """
    rng = random.Random(seed)  # noqa: S311 -- reproducible synthetic research only
    ambient = rng.uniform(10, 38)
    inertia = rng.uniform(0.025, 0.15)
    load_gain = rng.uniform(16, 35)
    speed_cooling = rng.uniform(0.02, 0.09)
    temp = rng.uniform(70, 92)
    load = rng.uniform(0.1, 0.7)
    speed = rng.uniform(5, 60)
    target_load = load
    target_speed = speed
    disturbance = 0.0
    odo = 20000.0
    result = []
    for t in range(sample_count):
        if t % rng.choice([19, 27, 38, 55]) == 0:
            target_load = rng.uniform(0.03, 0.95)
            target_speed = rng.uniform(0, 120)
        if rng.random() < 0.025:
            disturbance = rng.choice([-8.0, 0.0, 10.0, 18.0, 26.0])
        disturbance *= 0.99
        load = min(1, max(0, load + 0.12 * (target_load - load) + rng.gauss(0, 0.025)))
        speed = min(140, max(0, speed + 0.06 * (target_speed - speed) + rng.gauss(0, 0.7)))
        equilibrium = (
            76 + 0.35 * (ambient - 20) + load_gain * load - speed_cooling * speed + disturbance
        )
        temp += inertia * (equilibrium - temp) + rng.gauss(0, 0.12)
        odo += speed / 3600
        result.append(
            Readings(
                sequence=t + 1,
                sample_time_ms=1_800_000_000_000 + (t + 1) * 1000,
                speed_kmh=round(speed, 4),
                load_fraction=round(load, 4),
                coolant_c=round(min(150, max(-20, temp + rng.gauss(0, 0.13))), 4),
                battery_v=round(13.7 - 0.3 * load + rng.gauss(0, 0.025), 4),
                odometer_km=round(odo, 6),
                simulated_wear=0.2,
            )
        )
    return result
