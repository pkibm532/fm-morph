"""Cross-layer agreement auxiliary loss.

The agreement term pushes the layers of a record towards a common programme
description. It is an auxiliary target only: the reliability gate consumes the
same quantity as a proxy, but the gate is a fixed map and is not trained by
this term.

Ref: Sec. 4.5, Algorithm 1 lines 8-9 and 15.
"""

from __future__ import annotations

from torch import Tensor


def cross_layer_agreement_loss(agreement_divergence: Tensor, observed: Tensor) -> Tensor:
    """Mean normalised divergence between each observed layer and the rest."""
    mask = observed.to(agreement_divergence.dtype)
    total = (agreement_divergence * mask).sum()
    count = mask.sum()
    if float(count.detach()) == 0.0:
        return agreement_divergence.sum() * 0.0
    return total / count
