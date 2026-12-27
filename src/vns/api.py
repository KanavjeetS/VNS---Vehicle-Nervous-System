"""HTTP inference service: POST an engine's recent cycles, get its predicted RUL back.

Read-only: the service never changes state, so it has no authentication. Run it behind your own
gateway if it is exposed beyond localhost.
"""

from __future__ import annotations

import asyncio
import os
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from vns import __version__
from vns.inference import (
    INPUT_COLUMNS,
    MAX_CYCLES,
    MAX_READING,
    RulPredictor,
    UnavailablePredictionError,
)

MAX_IN_FLIGHT = 4
MAX_READ_SECONDS = 10.0
MAX_BODY_BYTES = 1_000_000
MODEL_ENV_VAR = "VNS_MODEL_PATH"

Reading = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-MAX_READING, le=MAX_READING)]


class Cycle(BaseModel):
    """One operating cycle: the three operational settings and the 21 raw sensor readings."""

    model_config = ConfigDict(extra="forbid")

    setting_1: Reading
    setting_2: Reading
    setting_3: Reading
    s1: Reading
    s2: Reading
    s3: Reading
    s4: Reading
    s5: Reading
    s6: Reading
    s7: Reading
    s8: Reading
    s9: Reading
    s10: Reading
    s11: Reading
    s12: Reading
    s13: Reading
    s14: Reading
    s15: Reading
    s16: Reading
    s17: Reading
    s18: Reading
    s19: Reading
    s20: Reading
    s21: Reading


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cycles: list[Cycle] = Field(
        min_length=1,
        max_length=MAX_CYCLES,
        description="Cycles of one engine, oldest first. Only the last `window` cycles are used; "
        "shorter histories are left-padded with the first cycle.",
    )


class PredictResponse(BaseModel):
    rul_cycles: float = Field(description="Predicted remaining useful life after the last cycle")
    rul_cap: int
    cycles_received: int
    cycles_used: int
    padded: bool
    model: str
    trained_on: str
    artifact_sha256: str | None
    outside_training_range: tuple[str, ...]
    confidence_interval: None = None
    intended_use: Literal["research_simulation_only"] = "research_simulation_only"


class Health(BaseModel):
    status: str
    model_loaded: bool
    version: str
    model: dict[str, object] | None = None


class _Telemetry:
    """Fixed-cardinality, process-local counters; no inputs, users or identifiers retained."""

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.lock = Lock()

    def increment(self, key: str) -> None:
        with self.lock:
            self.counts[key] += 1

    def snapshot(self) -> dict[str, int]:
        with self.lock:
            return dict(self.counts)


class _Admission:
    """Bound bytes even without Content-Length, and in-flight work through final response."""

    def __init__(self, app: ASGIApp, telemetry: _Telemetry) -> None:
        self.app = app
        self.telemetry = telemetry
        self.in_flight = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return

        async def reject(code: int, message: str) -> None:
            self.telemetry.increment(f"http_{code}")
            await JSONResponse({"detail": message}, status_code=code)(scope, receive, send)

        length = Headers(scope=scope).get("content-length")
        if length is not None and (
            not length.isascii()
            or not length.isdecimal()
            or len(length) > 10
            or int(length) > MAX_BODY_BYTES
        ):
            await reject(413, "request body too large or invalid length")
            return
        # Synchronous check/increment has no await point; each ASGI worker owns its budget.
        if self.in_flight >= MAX_IN_FLIGHT:
            await reject(429, "inference capacity busy; retry later")
            return
        self.in_flight += 1
        try:
            body = bytearray()
            try:
                async with asyncio.timeout(MAX_READ_SECONDS):
                    while True:
                        item = await receive()
                        if item["type"] == "http.disconnect":
                            self.telemetry.increment("disconnected")
                            return
                        data = item.get("body", b"")
                        if len(body) + len(data) > MAX_BODY_BYTES:
                            await reject(413, "request body too large")
                            return
                        body.extend(data)
                        if not item.get("more_body", False):
                            break
            except TimeoutError:
                await reject(408, "request body read timed out")
                return

            delivered = False

            async def replay() -> Message:
                nonlocal delivered
                if delivered:
                    return await receive()
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            async def counted(message: Message) -> None:
                if message["type"] == "http.response.start":
                    self.telemetry.increment(f"http_{message['status']}")
                await send(message)

            await self.app(scope, replay, counted)
        finally:
            self.in_flight -= 1


def create_app(model_path: Path | None = None, *, pinned_sha256: str | None = None) -> FastAPI:
    """Build the app. ``model_path`` defaults to the ``VNS_MODEL_PATH`` environment variable."""
    path = model_path or (Path(p) if (p := os.environ.get(MODEL_ENV_VAR)) else None)
    pin = pinned_sha256 if pinned_sha256 is not None else os.environ.get("VNS_MODEL_SHA256")
    state: dict[str, RulPredictor] = {}
    telemetry = _Telemetry()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if path is not None:
            state["predictor"] = RulPredictor.load(path, pinned_sha256=pin)
        try:
            yield
        finally:
            state.clear()

    app = FastAPI(
        title="VNS RUL service",
        version=__version__,
        description="Remaining-useful-life prediction for C-MAPSS-style turbofan engines.",
        lifespan=lifespan,
    )

    app.add_middleware(_Admission, telemetry=telemetry)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # The default handler echoes the offending input back. A NaN or Infinity in the request
        # then makes the error response itself unserialisable (HTTP 500), so return only the
        # location, message and type of each error.
        errors = [
            {
                "loc": [str(part)[:80] for part in e.get("loc", ())[:8]],
                "msg": str(e.get("msg", ""))[:160],
                "type": e.get("type"),
            }
            for e in exc.errors()[:12]
        ]
        return JSONResponse({"detail": errors}, status_code=422)

    @app.get("/health")
    def health() -> Health:
        predictor = state.get("predictor")
        return Health(
            status="ok",
            model_loaded=predictor is not None,
            version=__version__,
            model=asdict(predictor.card) if predictor is not None else None,
        )

    @app.get("/ready")
    def ready() -> dict[str, str | bool | None]:
        predictor = state.get("predictor")
        if predictor is None:
            raise HTTPException(status_code=503, detail="no model loaded")
        return {
            "ready": True,
            "artifact_sha256": predictor.artifact_sha256,
            "digest_pinned": pin is not None,
        }

    @app.get("/metrics")
    def metrics() -> dict[str, int]:
        return telemetry.snapshot()

    @app.post("/predict")
    def predict(request: PredictRequest) -> PredictResponse:
        predictor = state.get("predictor")
        if predictor is None:
            raise HTTPException(status_code=503, detail="no model loaded; set VNS_MODEL_PATH")
        frame = pd.DataFrame([c.model_dump() for c in request.cycles], columns=INPUT_COLUMNS)
        try:
            result = predictor.predict_engine(frame)
        except UnavailablePredictionError as exc:
            telemetry.increment("abstained")
            raise HTTPException(status_code=503, detail="model output unavailable") from exc
        if result.outside_training_range:
            telemetry.increment("outside_training_range")
        if result.padded:
            telemetry.increment("padded")
        return PredictResponse(
            **asdict(result),
            rul_cap=predictor.card.rul_cap,
            model=predictor.card.model,
            trained_on=predictor.card.subset,
            artifact_sha256=predictor.artifact_sha256,
        )

    return app
