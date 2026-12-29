from __future__ import annotations

from torch import Tensor
from torch.nn import functional


def weighted_binary_cross_entropy(
    logit: Tensor, target: Tensor, positive_weight: float = 1.0
) -> Tensor:
    if positive_weight <= 0.0:
        raise ValueError("positive_weight must be positive")
    weight = 1.0 + (positive_weight - 1.0) * target
    total = functional.binary_cross_entropy_with_logits(
        logit, target, weight=weight, reduction="sum"
    )
    return total / weight.sum().clamp_min(1e-09)


def class_weights(labels: Tensor, positive_weight: float = 1.0) -> dict[str, float]:
    events = float(labels.sum().item())
    total = float(labels.numel())
    return {
        "events": events,
        "controls": total - events,
        "prevalence": events / total if total else 0.0,
        "positive_weight": positive_weight,
    }
