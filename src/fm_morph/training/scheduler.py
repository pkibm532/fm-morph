"""Learning-rate schedule: linear warmup into a cosine decay.

Ref: Sec. 4.9 (optimisation is not otherwise specified; the schedule horizon is
an engineering default exposed in configuration).
"""

from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def warmup_cosine_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """Multiplier of the base learning rate at a step."""
    if total_steps <= 0:
        return 1.0
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def constant_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """Flat schedule behind the same warmup, for the schedule ablation."""
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    return 1.0


def build_scheduler(
    optimizer: Optimizer,
    total_steps: int,
    warmup_fraction: float,
    kind: str = "cosine",
) -> LambdaLR:
    """LambdaLR whose multiplier is the warmup-then-decay factor."""
    warmup_steps = max(0, round(total_steps * warmup_fraction))
    if kind == "cosine":
        return LambdaLR(
            optimizer, lambda step: warmup_cosine_factor(step, total_steps, warmup_steps)
        )
    if kind == "constant":
        return LambdaLR(optimizer, lambda step: constant_factor(step, total_steps, warmup_steps))
    raise KeyError(f"unknown schedule {kind!r}")
