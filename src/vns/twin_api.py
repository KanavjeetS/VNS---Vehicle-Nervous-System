"""Local synthetic car twin telemetry service, isolated from NASA turbofan inference."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sqlite3
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi import Path as RoutePath
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from vns.car_twin import RECIPE, SIMULATOR, VEHICLE_PATTERN, Readings, diagnose
from vns.thermal_forecast import HISTORY, HORIZONS, ForecastModel, load_model, predict
from vns.twin_dashboard import router as dashboard_router

MAX_POST_BYTES = 4096
MAX_POSTS = 4
MAX_VEHICLES = 16
MAX_HISTORY = 1000
SERVED_HORIZON_S = 5
VehicleID = Annotated[str, RoutePath(pattern=VEHICLE_PATTERN)]


class ForecastLedgerError(ValueError):
    """Model output was invalid; the ingestion transaction must not commit."""


class TwinStore:
    """SQLite transaction boundaries enforce sequence integrity across processes and restarts."""

    def __init__(self, path: Path, forecast_model: ForecastModel | None = None) -> None:
        self.path = path
        self.forecast_model = forecast_model

    def connect(self) -> sqlite3.Connection:
        cx = sqlite3.connect(self.path, timeout=1.0)
        cx.row_factory = sqlite3.Row
        return cx

    def initialize(self) -> None:
        with closing(self.connect()) as cx, cx:
            cx.execute("""
                CREATE TABLE IF NOT EXISTS telemetry (
                  vehicle_id TEXT NOT NULL, sequence INTEGER NOT NULL,
                  sample_ms INTEGER NOT NULL, received_at TEXT NOT NULL,
                  payload TEXT NOT NULL, diagnostic TEXT NOT NULL,
                  PRIMARY KEY(vehicle_id, sequence)
                )""")
            cx.execute("""
                CREATE TABLE IF NOT EXISTS receipt_counts (
                  vehicle_id TEXT PRIMARY KEY, accepted INTEGER NOT NULL,
                  duplicates INTEGER NOT NULL, conflicts INTEGER NOT NULL,
                  gaps INTEGER NOT NULL
                )""")

            cx.execute("""
                CREATE TABLE IF NOT EXISTS thermal_forecasts (
                  vehicle_id TEXT NOT NULL, origin_sequence INTEGER NOT NULL,
                  origin_sample_time_ms INTEGER NOT NULL, horizon_s INTEGER NOT NULL,
                  target_sample_time_ms INTEGER NOT NULL, prediction_c REAL NOT NULL,
                  lower_c REAL NOT NULL, upper_c REAL NOT NULL, model_id TEXT NOT NULL,
                  status TEXT NOT NULL CHECK (status IN ('pending','matured','missed')),
                  actual_c REAL, residual_c REAL, actual_sequence INTEGER,
                  PRIMARY KEY(vehicle_id, origin_sequence, horizon_s)
                )""")
            cx.execute("""
                CREATE INDEX IF NOT EXISTS thermal_forecasts_pending
                ON thermal_forecasts(vehicle_id, status, target_sample_time_ms)
                """)

    def update_forecasts(self, cx: sqlite3.Connection, vehicle_id: str, readings: Readings) -> None:
        # An existing prediction belongs to its originating model even after a restart
        # or removal of the model. Never score a forecast against a nearby substitute.
        cx.execute(
            """
            UPDATE thermal_forecasts
            SET status='matured', actual_c=?, residual_c=?-prediction_c, actual_sequence=?
            WHERE vehicle_id=? AND status='pending' AND target_sample_time_ms=?
              AND origin_sequence+horizon_s=?
            """,
            (
                readings.coolant_c,
                readings.coolant_c,
                readings.sequence,
                vehicle_id,
                readings.sample_time_ms,
                readings.sequence,
            ),
        )
        cx.execute(
            """
            UPDATE thermal_forecasts SET status='missed'
            WHERE vehicle_id=? AND status='pending'
              AND (target_sample_time_ms<=? OR origin_sequence+horizon_s<=?)
            """,
            (vehicle_id, readings.sample_time_ms, readings.sequence),
        )
        cx.execute(
            """
            DELETE FROM thermal_forecasts WHERE vehicle_id=? AND origin_sequence<=?
            """,
            (vehicle_id, readings.sequence - MAX_HISTORY),
        )
        if self.forecast_model is None:
            return
        rows = cx.execute(
            """
            SELECT payload FROM telemetry WHERE vehicle_id=? ORDER BY sequence DESC LIMIT ?
            """,
            (vehicle_id, HISTORY),
        ).fetchall()
        history = [Readings.model_validate_json(row["payload"]) for row in reversed(rows)]
        if len(history) != HISTORY or any(
            b.sequence != a.sequence + 1 or b.sample_time_ms != a.sample_time_ms + 1000
            for a, b in pairwise(history)
        ):
            return
        try:
            forecasts = predict(history, self.forecast_model)
        except (ValueError, ArithmeticError) as exc:
            raise ForecastLedgerError("model inference failed") from exc
        # Defend the storage contract separately from the model's own checks.
        if len(forecasts) != len(HORIZONS):
            raise ForecastLedgerError("incomplete model outputs")
        horizons: set[int] = set()
        for f in forecasts:
            if (
                f.horizon_s in horizons
                or f.horizon_s not in HORIZONS
                or f.target_sample_time_ms != readings.sample_time_ms + f.horizon_s * 1000
                or not all(math.isfinite(x) for x in (f.prediction_c, f.lower_c, f.upper_c))
                or not -20 <= f.lower_c <= f.prediction_c <= f.upper_c <= 150
                or f.model_id != self.forecast_model.model_id
            ):
                raise ForecastLedgerError("invalid model output")
            horizons.add(f.horizon_s)
            # Independent holdout supports only the 5-second research forecast.
            # Longer horizons remain offline research results, not served values.
            if f.horizon_s != SERVED_HORIZON_S:
                continue
            cx.execute(
                """
                INSERT INTO thermal_forecasts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending',
                                                     NULL, NULL, NULL)
                """,
                (
                    vehicle_id,
                    readings.sequence,
                    readings.sample_time_ms,
                    f.horizon_s,
                    f.target_sample_time_ms,
                    f.prediction_c,
                    f.lower_c,
                    f.upper_c,
                    f.model_id,
                ),
            )

    def forecasts(self, vehicle_id: str, limit: int) -> list[dict[str, Any]]:
        with closing(self.connect()) as cx:
            rows = cx.execute(
                """
                SELECT * FROM thermal_forecasts WHERE vehicle_id=?
                ORDER BY origin_sequence DESC, horizon_s ASC LIMIT ?
                """,
                (vehicle_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def ingest(self, vehicle_id: str, readings: Readings) -> tuple[int, dict[str, Any]]:
        payload = readings.model_dump_json()
        diagnostic = json.dumps(asdict(diagnose(readings)), separators=(",", ":"))
        with closing(self.connect()) as cx, cx:
            cx.execute("BEGIN IMMEDIATE")
            stats = cx.execute(
                "SELECT * FROM receipt_counts WHERE vehicle_id=?", (vehicle_id,)
            ).fetchone()
            if stats is None:
                if readings.sequence != 1:
                    return 409, {"detail": "first sample must have sequence 1"}
                if cx.execute("SELECT COUNT(*) FROM receipt_counts").fetchone()[0] >= MAX_VEHICLES:
                    return 429, {"detail": "virtual vehicle registry full"}
                cx.execute("INSERT INTO receipt_counts VALUES (?,0,0,0,0)", (vehicle_id,))
            latest = cx.execute(
                "SELECT * FROM telemetry WHERE vehicle_id=? ORDER BY sequence DESC LIMIT 1",
                (vehicle_id,),
            ).fetchone()
            prior = cx.execute(
                "SELECT * FROM telemetry WHERE vehicle_id=? AND sequence=?",
                (vehicle_id, readings.sequence),
            ).fetchone()
            if prior is not None:
                if prior["payload"] == payload:
                    cx.execute(
                        "UPDATE receipt_counts SET duplicates=duplicates+1 WHERE vehicle_id=?",
                        (vehicle_id,),
                    )
                    return 200, {"receipt": "duplicate", **self.decode(prior)}
                cx.execute(
                    "UPDATE receipt_counts SET conflicts=conflicts+1 WHERE vehicle_id=?",
                    (vehicle_id,),
                )
                return 409, {"detail": "conflicting duplicate sequence"}
            expected = 1 if latest is None else latest["sequence"] + 1
            if readings.sequence != expected:
                if readings.sequence > expected:
                    cx.execute(
                        "UPDATE receipt_counts SET gaps=gaps+1 WHERE vehicle_id=?", (vehicle_id,)
                    )
                    return 409, {"detail": "sequence gap", "expected": expected}
                cx.execute(
                    "UPDATE receipt_counts SET conflicts=conflicts+1 WHERE vehicle_id=?",
                    (vehicle_id,),
                )
                return 409, {"detail": "stale sequence", "expected": expected}
            if latest is not None and readings.sample_time_ms <= latest["sample_ms"]:
                cx.execute(
                    "UPDATE receipt_counts SET conflicts=conflicts+1 WHERE vehicle_id=?",
                    (vehicle_id,),
                )
                return 409, {"detail": "non-increasing sample time"}
            received = datetime.now(UTC).isoformat(timespec="milliseconds")
            cx.execute(
                "INSERT INTO telemetry VALUES (?, ?, ?, ?, ?, ?)",
                (
                    vehicle_id,
                    readings.sequence,
                    readings.sample_time_ms,
                    received,
                    payload,
                    diagnostic,
                ),
            )
            cx.execute(
                "UPDATE receipt_counts SET accepted=accepted+1 WHERE vehicle_id=?", (vehicle_id,)
            )
            # Prediction creation and target adjudication share the reading transaction.
            self.update_forecasts(cx, vehicle_id, readings)
            # Keep bounded history; old replays become stale rather than deduplicated.
            cx.execute(
                "DELETE FROM telemetry WHERE vehicle_id=? AND sequence<=?",
                (vehicle_id, readings.sequence - MAX_HISTORY),
            )
            return 201, {
                "receipt": "accepted",
                "vehicle_id": vehicle_id,
                "received_at": received,
                "reading": readings.model_dump(),
                "diagnostic": json.loads(diagnostic),
            }

    @staticmethod
    def decode(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "vehicle_id": row["vehicle_id"],
            "received_at": row["received_at"],
            "reading": json.loads(row["payload"]),
            "diagnostic": json.loads(row["diagnostic"]),
        }

    def history(self, vehicle_id: str, limit: int) -> list[dict[str, Any]]:
        with closing(self.connect()) as cx:
            rows = cx.execute(
                "SELECT * FROM telemetry WHERE vehicle_id=? ORDER BY sequence DESC LIMIT ?",
                (vehicle_id, limit),
            ).fetchall()
        return [self.decode(row) for row in reversed(rows)]

    def metrics(self, vehicle_id: str) -> dict[str, Any] | None:
        with closing(self.connect()) as cx:
            row = cx.execute(
                "SELECT * FROM receipt_counts WHERE vehicle_id=?", (vehicle_id,)
            ).fetchone()
        return dict(row) if row is not None else None


def create_app(db_path: Path | None = None, *, forecast_path: Path | None = None) -> FastAPI:
    """Factory for loopback-only research demonstrations; no authentication or real controls."""
    model_path = forecast_path or (
        Path(value) if (value := os.getenv("VNS_TWIN_FORECAST_MODEL")) else None
    )
    model = load_model(model_path) if model_path is not None else None
    store = TwinStore(db_path or Path(os.getenv("VNS_TWIN_DB", "virtual-car.sqlite3")), model)
    store.initialize()
    app = FastAPI(title="VNS synthetic car telemetry", version=RECIPE)
    app.include_router(dashboard_router)
    in_flight = 0

    @app.get("/health")
    def health() -> dict[str, str]:
        info = {
            "status": "ok",
            "simulation": SIMULATOR,
            "diagnostic_recipe": RECIPE,
            "intended_use": "synthetic_observation_only",
        }
        if model is not None:
            info["forecast_model_id"] = model.model_id
            info["forecast_policy"] = "5-second only; 15 and 30 seconds abstain"
        return info

    @app.post("/vehicles/{vehicle_id}/telemetry")
    async def ingest(vehicle_id: VehicleID, request: Request) -> Any:
        nonlocal in_flight
        if in_flight >= MAX_POSTS:
            raise HTTPException(429, "simulation service busy")
        in_flight += 1
        try:
            body = bytearray()
            try:
                async with asyncio.timeout(5):
                    async for chunk in request.stream():
                        if len(body) + len(chunk) > MAX_POST_BYTES:
                            raise HTTPException(413, "telemetry body too large")
                        body.extend(chunk)
            except ClientDisconnect as exc:
                raise HTTPException(400, "telemetry stream disconnected") from exc
            except TimeoutError as exc:
                raise HTTPException(408, "telemetry receive timeout") from exc
            try:
                readings = Readings.model_validate_json(bytes(body))
            except ValidationError as exc:
                raise HTTPException(422, "invalid synthetic telemetry schema") from exc
            try:
                status, result = await run_in_threadpool(store.ingest, vehicle_id, readings)
            except sqlite3.Error as exc:
                raise HTTPException(503, "telemetry store unavailable") from exc
            except ForecastLedgerError as exc:
                raise HTTPException(503, "forecast unavailable; reading not accepted") from exc
            from fastapi.responses import JSONResponse

            return JSONResponse(result, status_code=status)
        finally:
            in_flight -= 1

    @app.get("/vehicles/{vehicle_id}/state")
    def state(vehicle_id: VehicleID) -> dict[str, Any]:
        rows = store.history(vehicle_id, 1)
        if not rows:
            raise HTTPException(404, "virtual vehicle has no telemetry")
        return rows[-1]

    @app.get("/vehicles/{vehicle_id}/history")
    def history(
        vehicle_id: VehicleID, limit: Annotated[int, Query(ge=1, le=100)] = 20
    ) -> list[dict[str, Any]]:
        return store.history(vehicle_id, limit)

    @app.get("/vehicles/{vehicle_id}/forecasts")
    def forecasts(
        vehicle_id: VehicleID, limit: Annotated[int, Query(ge=1, le=100)] = 20
    ) -> list[dict[str, Any]]:
        """Research forecast ledger (newest origins first); history survives disabling."""
        return store.forecasts(vehicle_id, limit)

    @app.get("/vehicles/{vehicle_id}/metrics")
    def metrics(vehicle_id: VehicleID) -> dict[str, Any]:
        row = store.metrics(vehicle_id)
        if row is None:
            raise HTTPException(404, "virtual vehicle has no telemetry")
        return row

    return app
