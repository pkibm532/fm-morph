"""Train and evaluation passes.

One epoch of training reads a batch, runs the forward pass, computes the
composite objective, back-propagates, clips the gradient and steps the
optimiser under the configured precision. Evaluation accumulates scores and the
per-layer gate values the attribution paths need.

Ref: Algorithm 1 and Sec. 4.9.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from fm_morph import registry
from fm_morph.data.dataset import ModalityBatch
from fm_morph.losses.composite import CompositeLoss, LossBreakdown
from fm_morph.training.amp import precision_context


@dataclass
class Scores:
    """Scores and attribution collected over a split."""

    probability: np.ndarray
    label: np.ndarray
    gate: np.ndarray
    aggregate_reliability: np.ndarray
    abstain: np.ndarray
    layer_programmes: np.ndarray
    program_scores: np.ndarray
    sites: np.ndarray

    def __len__(self) -> int:
        return int(self.label.shape[0])


def train_epoch(
    model: nn.Module,
    loader: DataLoader[dict[str, object]],
    criterion: CompositeLoss,
    optimizer: Optimizer,
    scheduler: LambdaLR,
    device: torch.device,
    precision: str,
    grad_clip: float,
    grad_accumulation: int = 1,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """One training epoch; returns the mean objective terms."""
    model.train()
    totals = {"total": 0.0, "bce": 0.0, "reconstruction": 0.0, "agreement": 0.0}
    steps = 0
    optimizer.zero_grad(set_to_none=True)
    for index, batch in enumerate(loader):
        moved = batch.to(device)
        with precision_context(precision, device):
            output = model(moved.features, moved.mask, generator=generator)
            breakdown: LossBreakdown = criterion(
                output.logit,
                moved.label,
                output.reconstruction_mse,
                output.agreement_divergence,
                output.observed,
            )
            scaled = breakdown.total / max(1, grad_accumulation)
        scaled.backward()  # type: ignore[no-untyped-call]
        if (index + 1) % max(1, grad_accumulation) == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        for key, value in breakdown.as_dict().items():
            totals[key] += value
        steps += 1
    if steps and steps % max(1, grad_accumulation) != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
    return {key: value / max(1, steps) for key, value in totals.items()} | {"steps": float(steps)}


@torch.no_grad()
def score_split(
    model: nn.Module,
    loader: DataLoader[dict[str, object]],
    device: torch.device,
) -> Scores:
    """Score a split with the abstention rule and the layer attribution."""
    model.eval()
    probability: list[np.ndarray] = []
    label: list[np.ndarray] = []
    gate: list[np.ndarray] = []
    reliability: list[np.ndarray] = []
    programmes: list[np.ndarray] = []
    fused_programmes: list[np.ndarray] = []
    sites: list[str] = []
    for batch in loader:
        moved = batch.to(device)
        output = model(moved.features, moved.mask)
        probability.append(output.prob.detach().cpu().numpy())
        label.append(moved.label.detach().cpu().numpy())
        gate.append(output.gate.detach().cpu().numpy())
        reliability.append(output.aggregate_reliability.detach().cpu().numpy())
        programmes.append(output.layer_programmes.detach().cpu().numpy())
        fused_programmes.append(output.program_scores.detach().cpu().numpy())
        sites.extend(batch.sites)
    stacked_probability = np.concatenate(probability)
    stacked_reliability = np.concatenate(reliability)
    return Scores(
        probability=stacked_probability,
        label=np.concatenate(label),
        gate=np.concatenate(gate),
        aggregate_reliability=stacked_reliability,
        abstain=stacked_reliability < registry.ABSTENTION_THRESHOLD,
        layer_programmes=np.concatenate(programmes),
        program_scores=np.concatenate(fused_programmes),
        sites=np.asarray(sites, dtype=object),
    )


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader: DataLoader[dict[str, object]],
    criterion: CompositeLoss,
    device: torch.device,
    precision: str = "fp32",
) -> dict[str, float]:
    """Mean objective terms over a split without updating parameters."""
    model.eval()
    totals = {"total": 0.0, "bce": 0.0, "reconstruction": 0.0, "agreement": 0.0}
    steps = 0
    for batch in loader:
        moved = batch.to(device)
        with precision_context(precision, device):
            output = model(moved.features, moved.mask)
            breakdown = criterion(
                output.logit,
                moved.label,
                output.reconstruction_mse,
                output.agreement_divergence,
                output.observed,
            )
        for key, value in breakdown.as_dict().items():
            totals[key] += value
        steps += 1
    return {key: value / max(1, steps) for key, value in totals.items()} | {"steps": float(steps)}


def single_batch_overfit(
    model: nn.Module,
    batch: ModalityBatch,
    criterion: CompositeLoss,
    optimizer: Optimizer,
    device: torch.device,
    steps: int = 200,
) -> dict[str, float]:
    """Repeatedly fit one batch, the shortest check that gradients are wired."""
    moved = batch.to(device)
    model.train()
    first = float("nan")
    last = float("nan")
    for step in range(steps):
        output = model(moved.features, moved.mask)
        breakdown = criterion(
            output.logit,
            moved.label,
            output.reconstruction_mse,
            output.agreement_divergence,
            output.observed,
        )
        optimizer.zero_grad(set_to_none=True)
        breakdown.total.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        value = float(breakdown.total.detach())
        if step == 0:
            first = value
        last = value
    return {"first_loss": first, "last_loss": last}
