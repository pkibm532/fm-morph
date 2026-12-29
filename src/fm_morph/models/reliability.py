from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from fm_morph import registry

RECONSTRUCTION_ONLY = "reconstruction"
AGREEMENT_ONLY = "agreement"
BOTH = "both"
UNIFORM = "uniform"
OUTCOME_TRAINED = "outcome_trained"
RELIABILITY_MODES: tuple[str, ...] = (
    RECONSTRUCTION_ONLY,
    AGREEMENT_ONLY,
    BOTH,
    UNIFORM,
    OUTCOME_TRAINED,
)
_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


@dataclass(frozen=True)
class ReliabilityProxies:
    reconstruction: Tensor
    agreement: Tensor
    observed: Tensor


def reconstruction_confidence(
    targets: Tensor, predictions: Tensor, positions: Tensor, scale: Tensor
) -> Tensor:
    difference = targets - predictions
    residual = (difference**2).mean(dim=-1)
    return torch.exp(-residual / scale.clamp_min(1e-06))


def program_divergence(left: Tensor, right: Tensor) -> Tensor:
    return (torch.tanh(left) - torch.tanh(right)).abs().mean(dim=-1) / 2.0


def cross_layer_agreement(programme: Tensor, observed: Tensor) -> Tensor:
    mask = observed.unsqueeze(-1)
    total = (programme * mask).sum(dim=1, keepdim=True)
    count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    others = (total - programme * mask) / (count - mask).clamp_min(1.0)
    agreement = 1.0 - program_divergence(programme, others)
    single = (count.squeeze(-1) <= 1.0).expand_as(agreement)
    return torch.where(single, torch.ones_like(agreement), agreement)


class ReliabilityGate(nn.Module):
    def __init__(self, mode: str = BOTH, hidden_dim: int = 32) -> None:
        super().__init__()
        if mode not in RELIABILITY_MODES:
            raise KeyError(f"unknown reliability mode {mode!r}")
        self.mode = mode
        self.logit_scale = nn.Parameter(torch.zeros(2))
        self.outcome_head = nn.Sequential(
            nn.Linear(2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1)
        )

    def forward(self, proxies: ReliabilityProxies) -> Tensor:
        if self.mode == UNIFORM:
            return torch.ones_like(proxies.reconstruction)
        reconstruction = proxies.reconstruction
        agreement = proxies.agreement
        if self.mode == RECONSTRUCTION_ONLY:
            combined = reconstruction
        elif self.mode == AGREEMENT_ONLY:
            combined = agreement
        elif self.mode == OUTCOME_TRAINED:
            stacked = torch.stack([reconstruction, agreement], dim=-1)
            combined = torch.sigmoid(self.outcome_head(stacked).squeeze(-1))
        else:
            logits = (
                torch.sigmoid(self.logit_scale[0]) * reconstruction
                + torch.sigmoid(self.logit_scale[1]) * agreement
            )
            combined = torch.sigmoid(logits)
        return combined.clamp(0.0, 1.0)

    def fit_logistic_map(
        self, reconstruction: Tensor, agreement: Tensor, uses_reconstruction: bool = True
    ) -> dict[str, float]:
        from fm_morph.utils.numerics import spearman_correlation

        target = reconstruction.mean(dim=0).detach().cpu().numpy()
        best = (0.0, 0.0)
        best_score = float("-inf")
        for first in _GRID:
            for second in _GRID:
                combined = torch.sigmoid(
                    torch.as_tensor(first) * reconstruction + torch.as_tensor(second) * agreement
                )
                if uses_reconstruction:
                    candidate = combined.mean(dim=0).detach().cpu().numpy()
                else:
                    candidate = agreement.mean(dim=0).detach().cpu().numpy()
                score = spearman_correlation(candidate, target)
                if score > best_score:
                    best_score = score
                    best = (first, second)
        with torch.no_grad():
            self.logit_scale.copy_(torch.logit(torch.tensor(best).clamp(0.0001, 1 - 0.0001)))
        return {
            "coefficient_reconstruction": best[0],
            "coefficient_agreement": best[1],
            "score": best_score,
        }


def aggregate_reliability(gate: Tensor, observed: Tensor) -> Tensor:
    mask = observed.to(gate.dtype)
    return (gate * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


def layer_order(gate: Tensor, observed: Tensor) -> list[tuple[str, float]]:
    mean_gate = gate.mean(dim=0).detach().cpu().tolist()
    ranked = sorted(
        (
            (registry.MODALITIES[index], float(mean_gate[index]))
            for index in range(len(registry.MODALITIES))
            if bool(observed[:, index].any())
        ),
        key=lambda item: -item[1],
    )
    return ranked
