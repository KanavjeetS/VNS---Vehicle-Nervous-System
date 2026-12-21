"""A trained, saveable RUL predictor for single engines (used by the HTTP API)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from vns import __version__
from vns.data import INFORMATIVE_SENSORS, OPERATING_CONDITIONS, SENSOR_COLUMNS, SETTING_COLUMNS
from vns.models.baselines import GbmConfig, WindowStatsGbm
from vns.preprocess import DEFAULT_RUL_CAP, ConditionNormalizer, add_rul_labels
from vns.windowing import make_last_windows, make_training_windows

INPUT_COLUMNS = [*SETTING_COLUMNS, *SENSOR_COLUMNS]


@dataclass(frozen=True)
class ModelCard:
    """Metadata saved next to the model so a served prediction can be traced to its training."""

    model: str
    subset: str
    window: int
    rul_cap: int
    n_train_engines: int
    package_version: str


@dataclass(frozen=True)
class Prediction:
    rul_cycles: float
    cycles_received: int
    cycles_used: int
    padded: bool


class RulPredictor:
    """Normaliser + window-statistics gradient boosting, fitted on one C-MAPSS training split."""

    def __init__(
        self,
        normalizer: ConditionNormalizer,
        model: WindowStatsGbm,
        card: ModelCard,
    ) -> None:
        self.normalizer = normalizer
        self.model = model
        self.card = card

    @classmethod
    def train(
        cls,
        train: pd.DataFrame,
        subset: str,
        window: int = 30,
        rul_cap: int = DEFAULT_RUL_CAP,
        gbm: GbmConfig | None = None,
    ) -> RulPredictor:
        labelled = add_rul_labels(train, cap=rul_cap)
        normalizer = ConditionNormalizer(
            INFORMATIVE_SENSORS, n_conditions=OPERATING_CONDITIONS[subset]
        )
        labelled = normalizer.fit_transform(labelled)
        x, y, units = make_training_windows(labelled, INFORMATIVE_SENSORS, window)
        model = WindowStatsGbm(gbm, seed=0).fit(x, y)
        card = ModelCard(
            model="gbm_window_stats",
            subset=subset,
            window=window,
            rul_cap=rul_cap,
            n_train_engines=len(np.unique(units)),
            package_version=__version__,
        )
        return cls(normalizer, model, card)

    def predict_engine(self, cycles: pd.DataFrame) -> Prediction:
        """Predict RUL after the last of ``cycles`` (one engine, oldest cycle first)."""
        missing = [c for c in INPUT_COLUMNS if c not in cycles.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        if len(cycles) == 0:
            raise ValueError("at least one cycle is required")
        frame = cycles[INPUT_COLUMNS].astype(np.float64).copy()
        frame.insert(0, "cycle", np.arange(1, len(frame) + 1))
        frame.insert(0, "unit", 1)
        normalised = self.normalizer.transform(frame)
        x, _ = make_last_windows(normalised, INFORMATIVE_SENSORS, self.card.window)
        rul = float(np.clip(self.model.predict(x)[0], 0.0, None))
        return Prediction(
            rul_cycles=round(rul, 2),
            cycles_received=len(cycles),
            cycles_used=min(len(cycles), self.card.window),
            padded=len(cycles) < self.card.window,
        )

    def save(self, path: Path) -> str:
        """Write the model with joblib; return its SHA-256 (also written to ``<path>.sha256``)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"normalizer": self.normalizer, "model": self.model, "card": asdict(self.card)}, path
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_name(path.name + ".sha256").write_text(digest + "\n")
        path.with_name(path.name + ".json").write_text(
            json.dumps(asdict(self.card), indent=2) + "\n"
        )
        return digest

    @classmethod
    def load(cls, path: Path) -> RulPredictor:
        """Load a model written by :meth:`save` after checking its SHA-256 sidecar.

        joblib files are pickles and can run code when loaded, so only load files you produced
        yourself. The checksum guards against a truncated or swapped file, not against a
        malicious one written together with a matching checksum.
        """
        sidecar = path.with_name(path.name + ".sha256")
        if not sidecar.is_file():
            raise ValueError(f"{sidecar.name} not found; refusing to load an unverified model")
        expected = sidecar.read_text().strip()
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{path.name}: checksum mismatch, refusing to load")
        bundle: dict[str, Any] = joblib.load(path)
        return cls(bundle["normalizer"], bundle["model"], ModelCard(**bundle["card"]))
