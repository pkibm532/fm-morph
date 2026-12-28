"""Atomic checkpointing.

A checkpoint carries the model, optimiser and scheduler state, the epoch and
step, the seed that produced the run and the metric history, so a resumed run
restores all of it. Writes go through a temporary file and an atomic replace.

Ref: Sec. 4.9 and Sec. 4.14.
"""

from __future__ import annotations

import os
import pathlib
import tempfile
from dataclasses import dataclass, field
from typing import Any

import torch

from fm_morph.utils.io import digest_tensors


@dataclass
class CheckpointState:
    """Everything a resumed run needs to restore."""

    model_state: dict[str, Any]
    optimiser_state: dict[str, Any] | None = None
    scheduler_state: dict[str, Any] | None = None
    scaler_state: dict[str, Any] | None = None
    epoch: int = 0
    step: int = 0
    seed: int = 0
    best_metric: float = float("inf")
    history: list[dict[str, float]] = field(default_factory=list)


def save_checkpoint(path: pathlib.Path, state: CheckpointState) -> str:
    """Write the checkpoint atomically and return the payload digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": state.model_state,
        "optimiser_state": state.optimiser_state,
        "scheduler_state": state.scheduler_state,
        "scaler_state": state.scaler_state,
        "epoch": state.epoch,
        "step": state.step,
        "seed": state.seed,
        "best_metric": state.best_metric,
        "history": state.history,
    }
    handle, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".pt")
    try:
        with os.fdopen(handle, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
    return payload_digest(state)


def payload_digest(state: CheckpointState) -> str:
    """Content digest of the tensor payload, independent of container metadata."""
    tensors = {
        key: value for key, value in state.model_state.items() if isinstance(value, torch.Tensor)
    }
    return digest_tensors(tensors)


def load_checkpoint(path: pathlib.Path, map_location: str = "cpu") -> CheckpointState:
    """Read a checkpoint written by :func:`save_checkpoint`."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("checkpoint payload is not a mapping")
    return CheckpointState(
        model_state=dict(payload["model_state"]),
        optimiser_state=payload.get("optimiser_state"),
        scheduler_state=payload.get("scheduler_state"),
        scaler_state=payload.get("scaler_state"),
        epoch=int(payload.get("epoch", 0)),
        step=int(payload.get("step", 0)),
        seed=int(payload.get("seed", 0)),
        best_metric=float(payload.get("best_metric", float("inf"))),
        history=list(payload.get("history", [])),
    )
