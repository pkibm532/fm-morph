"""Computational cost and the efficiency parity assessment.

Ref: Sec. 2.11 and Table 5.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from fm_morph import registry
from fm_morph.data.dataset import ModalityBatch


def latency_measurement(
    model: nn.Module,
    batch: ModalityBatch,
    device: str = "cpu",
    replicates: int = registry.COST_LATENCY_REPLICATES,
) -> dict[str, float]:
    """Median and dispersion of single-record latency over repeated forwards."""
    moved = batch.to(device)
    model.eval()
    single = {name: tensor[:1].contiguous() for name, tensor in moved.features.items()}
    mask = moved.mask[:1].contiguous()
    timings: list[float] = []
    with torch.no_grad():
        for _ in range(max(1, replicates)):
            start = time.perf_counter()
            model(single, mask)
            timings.append((time.perf_counter() - start) * 1000.0)
    values = np.asarray(timings, dtype=np.float64)
    return {
        "median_ms": float(np.median(values)),
        "p10_ms": float(np.quantile(values, 0.10)),
        "p90_ms": float(np.quantile(values, 0.90)),
        "records": float(replicates),
    }


def cost_row(
    model: nn.Module, latency_ms: float, auroc: float, name: str
) -> dict[str, float | str]:
    """One row of the cost table."""
    return {
        "model": name,
        "params": float(sum(p.numel() for p in model.parameters())),
        "params_millions": float(sum(p.numel() for p in model.parameters()) / 1e6),
        "latency_ms": latency_ms,
        "auroc": auroc,
    }


def parity_assessment(
    full_params: float,
    distilled_params: float,
    full_latency: float,
    distilled_latency: float,
    full_auroc: float,
    distilled_auroc: float,
    margin: float = registry.PARITY_MARGIN_AUROC,
) -> dict[str, float | bool | str]:
    """The constrained comparison that places the gain on the efficiency axis."""
    from fm_morph.models.distillation import efficiency_gain

    difference = distilled_auroc - full_auroc
    gain = efficiency_gain(full_params, distilled_params, full_latency, distilled_latency)
    inside = abs(difference) <= margin
    return {
        "difference": difference,
        "margin": margin,
        "inside_margin": inside,
        "latency_reduction": gain["latency_reduction"],
        "parameter_reduction": gain["parameter_reduction"],
        "verdict": (
            "parity on utility; gain placed on the efficiency axis"
            if inside
            else "outside the parity margin"
        ),
    }


def trainable_fraction(model: nn.Module) -> dict[str, float]:
    """Share of parameters that receive gradient under the freezing schedule."""
    trainable = float(sum(p.numel() for p in model.parameters() if p.requires_grad))
    total = float(sum(p.numel() for p in model.parameters()))
    return {
        "trainable": trainable,
        "total": total,
        "fraction": trainable / total if total else 0.0,
    }
