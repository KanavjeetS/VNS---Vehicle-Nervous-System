"""A trained, saveable RUL predictor for single engines (used by the HTTP API)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from importlib.metadata import version
from io import BytesIO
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
MAX_CYCLES = 1000
# Numerical transport guard only, not an engineering operating envelope.
MAX_READING = 1e12
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024


class UnavailablePredictionError(RuntimeError):
    """Cannot produce a finite prediction; never substitute an actionable estimate."""


@dataclass(frozen=True)
class ModelCard:
    """Metadata saved next to the model so a served prediction can be traced to its training."""

    model: str
    subset: str
    window: int
    rul_cap: int
    n_train_engines: int
    package_version: str
    sklearn_version: str
    schema_version: int
    training_frame_sha256: str
    training_rows: int


@dataclass(frozen=True)
class Prediction:
    rul_cycles: float
    cycles_received: int
    cycles_used: int
    padded: bool
    outside_training_range: tuple[str, ...]


class RulPredictor:
    """Normaliser + window-statistics gradient boosting, fitted on one C-MAPSS training split."""

    def __init__(
        self,
        normalizer: ConditionNormalizer,
        model: WindowStatsGbm,
        card: ModelCard,
        bounds: np.ndarray,
        artifact_sha256: str | None = None,
    ) -> None:
        self.normalizer = normalizer
        self.model = model
        self.card = card
        self.bounds = bounds
        self.artifact_sha256 = artifact_sha256

    @classmethod
    def train(
        cls,
        train: pd.DataFrame,
        subset: str,
        window: int = 30,
        rul_cap: int = DEFAULT_RUL_CAP,
        gbm: GbmConfig | None = None,
    ) -> RulPredictor:
        if not 1 <= window <= MAX_CYCLES:
            raise ValueError(f"window must be in [1, {MAX_CYCLES}]")
        inputs = train[INPUT_COLUMNS].to_numpy(dtype=np.float64)
        if not np.isfinite(inputs).all() or np.abs(inputs).max() > MAX_READING:
            raise ValueError("training frame outside numeric input contract")
        bounds = np.stack([inputs.min(axis=0), inputs.max(axis=0)])
        # Canonical little-endian ordered frame, including IDs but not generated targets.
        ordered = train[["unit", "cycle", *INPUT_COLUMNS]].to_numpy(dtype="<f8")
        frame_sha256 = hashlib.sha256(ordered.tobytes(order="C")).hexdigest()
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
            sklearn_version=version("scikit-learn"),
            schema_version=1,
            training_frame_sha256=frame_sha256,
            training_rows=len(train),
        )
        return cls(normalizer, model, card, bounds)

    def predict_engine(self, cycles: pd.DataFrame) -> Prediction:
        """Predict RUL after the last of ``cycles`` (one engine, oldest cycle first)."""
        missing = [c for c in INPUT_COLUMNS if c not in cycles.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        if len(cycles) == 0:
            raise ValueError("at least one cycle is required")
        if len(cycles) > MAX_CYCLES or cycles.columns.has_duplicates:
            raise ValueError("too many cycles or duplicate columns")
        values = cycles[INPUT_COLUMNS]
        if any(t.kind not in "iuf" for t in values.dtypes):
            raise ValueError("readings must be real numbers")
        raw = values.to_numpy(dtype=np.float64)
        if not np.isfinite(raw).all() or np.abs(raw).max() > MAX_READING:
            raise ValueError("readings exceed numeric input contract")
        used = raw[-self.card.window :]
        outside = np.any((used < self.bounds[0]) | (used > self.bounds[1]), axis=0)
        frame = pd.DataFrame(used, columns=INPUT_COLUMNS)
        frame.insert(0, "cycle", np.arange(1, len(frame) + 1))
        frame.insert(0, "unit", 1)
        normalised = self.normalizer.transform(frame)
        x, _ = make_last_windows(normalised, INFORMATIVE_SENSORS, self.card.window)
        estimate = float(self.model.predict(x)[0])
        if not np.isfinite(estimate):
            raise UnavailablePredictionError("non-finite model estimate")
        rul = max(0.0, estimate)
        return Prediction(
            rul_cycles=round(rul, 2),
            cycles_received=len(cycles),
            cycles_used=min(len(cycles), self.card.window),
            padded=len(cycles) < self.card.window,
            outside_training_range=tuple(
                name for name, flag in zip(INPUT_COLUMNS, outside, strict=True) if flag
            ),
        )

    def save(self, path: Path) -> str:
        """Write the model with joblib; return its SHA-256 (also written to ``<path>.sha256``)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "normalizer": self.normalizer,
                "model": self.model,
                "card": asdict(self.card),
                "bounds": self.bounds,
            },
            path,
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_name(path.name + ".sha256").write_text(digest + "\n")
        path.with_name(path.name + ".json").write_text(
            json.dumps(asdict(self.card), indent=2) + "\n"
        )
        return digest

    @classmethod
    def load(cls, path: Path, *, pinned_sha256: str | None = None) -> RulPredictor:
        """Load a model written by :meth:`save` after checking its SHA-256 sidecar.

        joblib files are pickles and can run code when loaded, so only load files you produced
        yourself. The checksum guards against a truncated or swapped file, not against a
        malicious one written together with a matching checksum.
        """
        sidecar = path.with_name(path.name + ".sha256")
        if not sidecar.is_file():
            raise ValueError(f"{sidecar.name} not found; refusing to load an unverified model")
        with sidecar.open("rb") as stream:
            label = stream.read(129)
        if len(label) > 128:
            raise ValueError("invalid checksum sidecar")
        expected = label.decode("ascii").strip()
        if pinned_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", pinned_sha256):
            raise ValueError("invalid pinned model digest")
        # Read once, verify, then deserialize exactly those bytes (not a reopened path).
        with path.open("rb") as stream:
            payload = stream.read(MAX_ARTIFACT_BYTES + 1)
        if len(payload) > MAX_ARTIFACT_BYTES:
            raise ValueError("artifact is too large")
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected or (pinned_sha256 is not None and actual != pinned_sha256):
            raise ValueError(f"{path.name}: checksum mismatch, refusing to load")
        bundle: dict[str, Any] = joblib.load(BytesIO(payload))
        try:
            card = ModelCard(**bundle["card"])
            bounds = np.asarray(bundle["bounds"], dtype=np.float64)
            if not (
                card.schema_version == 1
                and card.package_version == __version__
                and card.sklearn_version == version("scikit-learn")
                and card.model == "gbm_window_stats"
                and card.subset in OPERATING_CONDITIONS
                and 1 <= card.window <= MAX_CYCLES
                and card.rul_cap > 0
                and 0 < card.n_train_engines <= card.training_rows
                and re.fullmatch(r"[0-9a-f]{64}", card.training_frame_sha256)
                and bounds.shape == (2, len(INPUT_COLUMNS))
                and np.isfinite(bounds).all()
                and np.all(bounds[0] <= bounds[1])
                and isinstance(bundle["normalizer"], ConditionNormalizer)
                and isinstance(bundle["model"], WindowStatsGbm)
            ):
                raise ValueError("incompatible model bundle")
        except (KeyError, TypeError) as exc:
            raise ValueError("incompatible model bundle; retrain with this release") from exc
        return cls(bundle["normalizer"], bundle["model"], card, bounds, actual)
