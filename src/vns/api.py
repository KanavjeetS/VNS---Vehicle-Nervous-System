"""HTTP inference service: POST an engine's recent cycles, get its predicted RUL back.

Read-only: the service never changes state, so it has no authentication. Run it behind your own
gateway if it is exposed beyond localhost.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from vns import __version__
from vns.inference import INPUT_COLUMNS, RulPredictor

MAX_CYCLES = 1000
MAX_BODY_BYTES = 1_000_000
MODEL_ENV_VAR = "VNS_MODEL_PATH"

Reading = Annotated[float, Field(allow_inf_nan=False)]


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


class Health(BaseModel):
    status: str
    model_loaded: bool
    version: str
    model: dict[str, object] | None = None


def create_app(model_path: Path | None = None) -> FastAPI:
    """Build the app. ``model_path`` defaults to the ``VNS_MODEL_PATH`` environment variable."""
    path = model_path or (Path(p) if (p := os.environ.get(MODEL_ENV_VAR)) else None)
    state: dict[str, RulPredictor] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if path is not None:
            state["predictor"] = RulPredictor.load(path)
        yield
        state.clear()

    app = FastAPI(
        title="VNS RUL service",
        version=__version__,
        description="Remaining-useful-life prediction for C-MAPSS-style turbofan engines.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def limit_body_size(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        length = request.headers.get("content-length")
        if length is not None and (not length.isdigit() or int(length) > MAX_BODY_BYTES):
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # The default handler echoes the offending input back. A NaN or Infinity in the request
        # then makes the error response itself unserialisable (HTTP 500), so return only the
        # location, message and type of each error.
        errors = [
            {"loc": list(e.get("loc", ())), "msg": str(e.get("msg", "")), "type": e.get("type")}
            for e in exc.errors()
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

    @app.post("/predict")
    def predict(request: PredictRequest) -> PredictResponse:
        predictor = state.get("predictor")
        if predictor is None:
            raise HTTPException(status_code=503, detail="no model loaded; set VNS_MODEL_PATH")
        frame = pd.DataFrame([c.model_dump() for c in request.cycles], columns=INPUT_COLUMNS)
        result = predictor.predict_engine(frame)
        return PredictResponse(
            **asdict(result),
            rul_cap=predictor.card.rul_cap,
            model=predictor.card.model,
            trained_on=predictor.card.subset,
        )

    return app
