"""Weighted binary cross-entropy on the refractoriness label.

The refractory label carries a weight so that the minority class is not
swamped; no class-imbalance probability correction is applied, because
threshold adjustment on a risk prediction is the recalibration the manuscript
records as harmful.

Ref: Sec. 4.9 and Sec. 4.15.
"""

from __future__ import annotations

from torch import Tensor
from torch.nn import functional


def weighted_binary_cross_entropy(
    logit: Tensor, target: Tensor, positive_weight: float = 1.0
) -> Tensor:
    """Binary cross-entropy with a weight on the refractory class.

    Only the refractory rows carry the weight; control rows keep unit weight, so
    the weight changes the balance between the two classes rather than scaling
    the objective as a whole.
    """
    if positive_weight <= 0.0:
        raise ValueError("positive_weight must be positive")
    weight = 1.0 + (positive_weight - 1.0) * target
    total = functional.binary_cross_entropy_with_logits(
        logit, target, weight=weight, reduction="sum"
    )
    return total / weight.sum().clamp_min(1e-9)


def class_weights(labels: Tensor, positive_weight: float = 1.0) -> dict[str, float]:
    """Population and effective weights, for the run log."""
    events = float(labels.sum().item())
    total = float(labels.numel())
    return {
        "events": events,
        "controls": total - events,
        "prevalence": events / total if total else 0.0,
        "positive_weight": positive_weight,
    }
