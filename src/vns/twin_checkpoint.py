"""Small per-producer local checkpoint. Never contains hardware credentials or real telemetry."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from vns.car_twin import RECIPE, SIMULATOR, VEHICLE_PATTERN

SCHEDULE = "compact-car-50tick-v1"
MAX_FRAMES = 10000


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    version: Literal[1] = 1
    simulator: str = SIMULATOR
    recipe: str = RECIPE
    schedule: str = SCHEDULE
    vehicle: Annotated[str, Field(pattern=VEHICLE_PATTERN)]
    port: Annotated[int, Field(ge=1, le=65535)]
    epoch_ms: Annotated[int, Field(ge=1, le=4_102_434_800_000)]
    confirmed: Annotated[int, Field(ge=0, le=MAX_FRAMES)] = 0
    received_at: Annotated[str, Field(max_length=80)] = ""


def load(path: Path) -> Checkpoint:
    with path.open("rb") as source:
        raw = source.read(16385)
    if len(raw) > 16384:
        raise ValueError("checkpoint exceeds size limit")
    return Checkpoint.model_validate_json(raw)


def persist(path: Path, state: Checkpoint, *, create: bool = False) -> None:
    raw = state.model_dump_json().encode()
    if create:
        # An existing file can never silently become another virtual vehicle.
        with path.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
    else:
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
        try:
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    if os.name == "posix":
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@contextmanager
def producer_lock(path: Path | None) -> Iterator[None]:
    """OS-managed lock released on process death. Empty sidecar can remain after shutdown."""
    if path is None:
        yield
        return
    with path.with_name(path.name + ".lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":  # pragma: no cover - exercised on Windows, not Linux
                import msvcrt

                if lock.seek(0, os.SEEK_END) == 0:
                    lock.write(b"0")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("checkpoint is already in use or cannot be locked") from exc
        yield
