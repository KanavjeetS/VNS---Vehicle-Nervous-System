"""CNN training configuration; importing this module does not start the JAX runtime."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CnnConfig:
    """Architecture and optimisation settings. Defaults are the ones used for the results."""

    channels: tuple[int, ...] = (10, 10, 10, 10, 1)
    kernel_sizes: tuple[int, ...] = (10, 10, 10, 10, 3)
    activation: str = "tanh"  # conv activation: "tanh" or "relu"
    hidden: int = 100
    dropout: float = 0.5
    learning_rate: float = 1e-3
    batch_size: int = 512
    max_epochs: int = 100
    patience: int = 20
    rul_cap: float = 125.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
