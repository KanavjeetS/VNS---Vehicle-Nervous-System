"""A small 1D-CNN RUL regressor written in JAX + optax (CPU-trainable in minutes).

The default architecture follows Li, Ding and Sun, "Remaining useful life estimation in
prognostics using deep convolution neural networks", Reliability Engineering & System Safety
172 (2018): four tanh conv layers of 10 filters with kernel 10, one conv layer of 1 filter with
kernel 3, flatten, dense 100, dropout 0.5. It was chosen over a wider ReLU network on FD001
validation engines (never the test set): the ReLU variant overfitted within ~10 epochs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

Params = dict[str, jax.Array]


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


def init_params(key: jax.Array, window: int, n_features: int, cfg: CnnConfig) -> Params:
    """He-normal initialisation for conv (W, in, out) kernels and dense layers."""
    if len(cfg.channels) != len(cfg.kernel_sizes):
        raise ValueError("channels and kernel_sizes must have the same length")
    params: Params = {}
    in_ch = n_features
    keys = jax.random.split(key, len(cfg.channels) + 2)
    for i, (out_ch, k) in enumerate(zip(cfg.channels, cfg.kernel_sizes, strict=True)):
        scale = jnp.sqrt(2.0 / (k * in_ch))
        params[f"conv{i}_w"] = scale * jax.random.normal(keys[i], (k, in_ch, out_ch))
        params[f"conv{i}_b"] = jnp.zeros((out_ch,))
        in_ch = out_ch
    if cfg.activation not in ("tanh", "relu"):
        raise ValueError("activation must be 'tanh' or 'relu'")
    flat = window * in_ch
    params["dense_w"] = jnp.sqrt(2.0 / flat) * jax.random.normal(keys[-2], (flat, cfg.hidden))
    params["dense_b"] = jnp.zeros((cfg.hidden,))
    params["out_w"] = jnp.sqrt(1.0 / cfg.hidden) * jax.random.normal(keys[-1], (cfg.hidden, 1))
    params["out_b"] = jnp.zeros((1,))
    return params


def forward(
    params: Params,
    x: jax.Array,
    n_conv: int,
    dropout: float = 0.0,
    key: jax.Array | None = None,
    activation: str = "tanh",
) -> jax.Array:
    """Map windows ``(batch, window, features)`` to RUL scaled to ``[0, 1]`` units of the cap."""
    h = x
    for i in range(n_conv):
        h = jax.lax.conv_general_dilated(
            h,
            params[f"conv{i}_w"],
            window_strides=(1,),
            padding="SAME",
            dimension_numbers=("NWC", "WIO", "NWC"),
        )
        h = h + params[f"conv{i}_b"]
        h = jnp.tanh(h) if activation == "tanh" else jax.nn.relu(h)
    h = h.reshape(h.shape[0], -1)
    h = jax.nn.relu(h @ params["dense_w"] + params["dense_b"])
    if key is not None and dropout > 0.0:
        keep = jax.random.bernoulli(key, 1.0 - dropout, h.shape)
        h = jnp.where(keep, h / (1.0 - dropout), 0.0)
    return (h @ params["out_w"] + params["out_b"])[:, 0]


_forward_eval = jax.jit(forward, static_argnames=("n_conv", "activation"))


@dataclass
class TrainResult:
    params: Params
    best_epoch: int
    epochs_run: int
    best_val_rmse: float
    history: list[dict[str, float]]


class CnnRegressor:
    """Fit/predict wrapper with early stopping on a validation set of held-out units."""

    def __init__(self, cfg: CnnConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or CnnConfig()
        self.seed = seed
        self.result: TrainResult | None = None

    def _predict_scaled(self, params: Params, x: np.ndarray) -> np.ndarray:
        n_conv = len(self.cfg.channels)
        out = [
            np.asarray(
                _forward_eval(
                    params,
                    jnp.asarray(x[i : i + 4096]),
                    n_conv=n_conv,
                    activation=self.cfg.activation,
                )
            )
            for i in range(0, len(x), 4096)
        ]
        return np.concatenate(out) if out else np.empty(0)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        log: Callable[[str], None] | None = None,
    ) -> CnnRegressor:
        cfg = self.cfg
        if len(x_train) == 0 or len(x_val) == 0:
            raise ValueError("training and validation sets must be non-empty")
        n_conv = len(cfg.channels)
        rng = np.random.default_rng(self.seed)
        key = jax.random.PRNGKey(self.seed)
        key, init_key = jax.random.split(key)
        params = init_params(init_key, x_train.shape[1], x_train.shape[2], cfg)
        optimizer = optax.adam(cfg.learning_rate)
        opt_state = optimizer.init(params)
        y_scaled = (y_train / cfg.rul_cap).astype(np.float32)

        def loss_fn(p: Params, xb: jax.Array, yb: jax.Array, k: jax.Array) -> jax.Array:
            pred = forward(p, xb, n_conv, cfg.dropout, k, cfg.activation)
            return jnp.mean((pred - yb) ** 2)

        @jax.jit
        def step(
            p: Params, state: optax.OptState, xb: jax.Array, yb: jax.Array, k: jax.Array
        ) -> tuple[Params, optax.OptState, jax.Array]:
            loss, grads = jax.value_and_grad(loss_fn)(p, xb, yb, k)
            updates, state = optimizer.update(grads, state, p)
            return optax.apply_updates(p, updates), state, loss

        best = (float("inf"), 0, params)
        history: list[dict[str, float]] = []
        epoch = 0
        for epoch in range(1, cfg.max_epochs + 1):
            order = rng.permutation(len(x_train))
            losses = []
            # Drop the ragged last batch so every step has the same shape (one compilation).
            n_full = max(1, len(order) // cfg.batch_size)
            for b in range(n_full):
                idx = order[b * cfg.batch_size : (b + 1) * cfg.batch_size]
                key, sub = jax.random.split(key)
                params, opt_state, loss = step(
                    params, opt_state, jnp.asarray(x_train[idx]), jnp.asarray(y_scaled[idx]), sub
                )
                losses.append(float(loss))
            val_pred = np.clip(self._predict_scaled(params, x_val) * cfg.rul_cap, 0, cfg.rul_cap)
            val_rmse = float(np.sqrt(np.mean((val_pred - y_val) ** 2)))
            history.append(
                {"epoch": epoch, "train_mse_scaled": float(np.mean(losses)), "val_rmse": val_rmse}
            )
            if log is not None:
                log(f"epoch {epoch:3d}  val_rmse {val_rmse:7.3f}")
            if val_rmse < best[0]:
                best = (val_rmse, epoch, params)
            elif epoch - best[1] >= cfg.patience:
                break
        self.result = TrainResult(
            params=best[2],
            best_epoch=best[1],
            epochs_run=epoch,
            best_val_rmse=best[0],
            history=history,
        )
        return self

    def predict(self, windows: np.ndarray) -> np.ndarray:
        """Predicted RUL in cycles, clipped to ``[0, rul_cap]`` (the label range)."""
        if self.result is None:
            raise RuntimeError("CnnRegressor is not fitted")
        scaled = self._predict_scaled(self.result.params, windows.astype(np.float32))
        clipped = np.clip(scaled * self.cfg.rul_cap, 0.0, self.cfg.rul_cap)
        return np.asarray(clipped, dtype=np.float64)
