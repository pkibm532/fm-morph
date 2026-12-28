"""Inference with abstention and layer attribution.

Algorithm 2 scores a record, obtains the aggregate reliability, and either
returns the probability with the observed layers ranked by gate value or
abstains and names the low-reliability layers for clinician review.

Ref: Sec. 4.7 and Algorithm 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from torch import nn
from torch.utils.data import DataLoader

from fm_morph import registry
from fm_morph.training.loops import Scores, score_split


@dataclass(frozen=True)
class ScoredRecord:
    """One scored record with its attribution."""

    patient_id: str
    site: str
    probability: float
    aggregate_reliability: float
    abstained: bool
    ranked_layers: tuple[tuple[str, float], ...]


def score_with_attribution(
    model: nn.Module,
    loader: DataLoader[dict[str, object]],
    device: str = "cpu",
    threshold: float = registry.ABSTENTION_THRESHOLD,
) -> list[ScoredRecord]:
    """Score every record of a loader and attach the gate-ranked layer list."""
    import torch

    model.eval()
    scored: list[ScoredRecord] = []
    with torch.no_grad():
        for batch in loader:
            moved = batch.to(device)
            output = model(moved.features, moved.mask)
            gate = output.gate.detach().cpu().numpy()
            reliability = output.aggregate_reliability.detach().cpu().numpy()
            probability = output.prob.detach().cpu().numpy()
            for index, patient_id in enumerate(batch.patient_ids):
                observed = np.flatnonzero(moved.mask[index].detach().cpu().numpy() > 0.0)
                ranked = sorted(
                    (
                        (registry.MODALITIES[int(position)], float(gate[index, position]))
                        for position in observed
                    ),
                    key=lambda item: -item[1],
                )
                scored.append(
                    ScoredRecord(
                        patient_id=patient_id,
                        site=batch.sites[index],
                        probability=float(probability[index]),
                        aggregate_reliability=float(reliability[index]),
                        abstained=bool(reliability[index] < threshold),
                        ranked_layers=tuple(ranked),
                    )
                )
    return scored


def abstention_report(
    scores: Scores, threshold: float = registry.ABSTENTION_THRESHOLD
) -> dict[str, float]:
    """Abstention rate, retained discrimination and retained sensitivity."""
    from fm_morph.metrics.discrimination import area_under_roc, sensitivity_specificity
    from fm_morph.metrics.operating import youden_operating_point

    kept = scores.aggregate_reliability >= threshold
    rate = 1.0 - float(kept.mean()) if scores.label.shape[0] else 0.0
    if int(kept.sum()) == 0 or len(set(scores.label[kept].tolist())) < 2:
        return {
            "abstention_rate": rate,
            "retained_auroc": float("nan"),
            "retained_sensitivity": float("nan"),
        }
    point = youden_operating_point(scores.label[kept], scores.probability[kept])
    sensitivity, _ = sensitivity_specificity(
        scores.label[kept], scores.probability[kept], point["threshold"]
    )
    return {
        "abstention_rate": rate,
        "retained_auroc": area_under_roc(scores.label[kept], scores.probability[kept]),
        "retained_sensitivity": sensitivity,
    }


def score_batches(
    model: nn.Module, loader: DataLoader[dict[str, object]], device: str = "cpu"
) -> Scores:
    import torch

    return score_split(model, loader, torch.device(device))
