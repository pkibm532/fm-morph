"""AdamW with decay applied to weights only.

Ref: Algorithm 1 line 16.
"""

from __future__ import annotations

from collections.abc import Iterable

from torch import nn
from torch.optim import AdamW, Optimizer


def _no_decay(name: str) -> bool:
    return (
        name.endswith(".bias")
        or "norm" in name
        or name.endswith("_tokens")
        or name.endswith("mask_token")
    )


def build_optimizer(module: nn.Module, learning_rate: float, weight_decay: float) -> Optimizer:
    """Build AdamW with two parameter groups, splitting weights from the rest."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in module.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if _no_decay(name) else decay).append(parameter)
    groups: Iterable[dict[str, object]] = (
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    )
    return AdamW(groups, lr=learning_rate)
