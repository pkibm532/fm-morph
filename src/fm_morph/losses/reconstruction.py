from __future__ import annotations

from torch import Tensor


def masked_reconstruction_loss(reconstruction_mse: Tensor, observed: Tensor) -> Tensor:
    mask = observed.to(reconstruction_mse.dtype)
    total = (reconstruction_mse * mask).sum()
    count = mask.sum()
    if float(count.detach()) == 0.0:
        return reconstruction_mse.sum() * 0.0
    return total / count
