from __future__ import annotations

from torch import Tensor


def cross_layer_agreement_loss(agreement_divergence: Tensor, observed: Tensor) -> Tensor:
    mask = observed.to(agreement_divergence.dtype)
    total = (agreement_divergence * mask).sum()
    count = mask.sum()
    if float(count.detach()) == 0.0:
        return agreement_divergence.sum() * 0.0
    return total / count
