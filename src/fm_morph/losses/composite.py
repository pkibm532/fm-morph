"""Composite objective of Algorithm 1 line 15.

``L = BCE + lambda_1 * L_reconstruction + lambda_2 * L_agreement`` with the
auxiliary weights fixed at 0.1 and 0.05.

Ref: Sec. 4.9 and Algorithm 1.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from fm_morph import registry
from fm_morph.losses.agreement import cross_layer_agreement_loss
from fm_morph.losses.bce import weighted_binary_cross_entropy
from fm_morph.losses.reconstruction import masked_reconstruction_loss


@dataclass(frozen=True)
class LossBreakdown:
    """Every term of the objective, for logging and for tests."""

    total: Tensor
    bce: Tensor
    reconstruction: Tensor
    agreement: Tensor

    def as_dict(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach()),
            "bce": float(self.bce.detach()),
            "reconstruction": float(self.reconstruction.detach()),
            "agreement": float(self.agreement.detach()),
        }


class CompositeLoss:
    """Callable composite objective."""

    def __init__(
        self,
        lambda_reconstruction: float = registry.LAMBDA_RECONSTRUCTION,
        lambda_agreement: float = registry.LAMBDA_AGREEMENT,
        positive_weight: float = 1.0,
    ) -> None:
        self.lambda_reconstruction = lambda_reconstruction
        self.lambda_agreement = lambda_agreement
        self.positive_weight = positive_weight

    def __call__(
        self,
        logit: Tensor,
        target: Tensor,
        reconstruction_mse: Tensor,
        agreement_divergence: Tensor,
        observed: Tensor,
    ) -> LossBreakdown:
        bce = weighted_binary_cross_entropy(logit, target, self.positive_weight)
        reconstruction = masked_reconstruction_loss(reconstruction_mse, observed)
        agreement = cross_layer_agreement_loss(agreement_divergence, observed)
        total = (
            bce + self.lambda_reconstruction * reconstruction + self.lambda_agreement * agreement
        )
        return LossBreakdown(
            total=total, bce=bce, reconstruction=reconstruction, agreement=agreement
        )
