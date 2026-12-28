"""Masked-token reconstruction loss.

The reconstruction term is the masked-token mean squared error, averaged over
the layers a record actually observed so a missing layer contributes nothing.

Ref: Sec. 4.5 and Algorithm 1 line 15.
"""

from __future__ import annotations

from torch import Tensor


def masked_reconstruction_loss(reconstruction_mse: Tensor, observed: Tensor) -> Tensor:
    """Mean masked-reconstruction error over the observed layers."""
    mask = observed.to(reconstruction_mse.dtype)
    total = (reconstruction_mse * mask).sum()
    count = mask.sum()
    if float(count.detach()) == 0.0:
        return reconstruction_mse.sum() * 0.0
    return total / count
