"""Efficiency variant and the parity assessment.

The distilled counterpart keeps the same architecture with a narrower hidden
width and fewer backbone blocks, and is trained to match the full model's
probabilities. Following the parity principle for constrained variants, it is
compared only on the primary utility metric against a pre-specified margin.

Ref: Sec. 2.11, Table 5.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor, nn

from fm_morph import registry
from fm_morph.models.fm_morph import FMMorphConfig


def distilled_config(base: FMMorphConfig, hidden_dim: int = 48, layers: int = 2) -> FMMorphConfig:
    """The efficiency variant of the same architecture."""
    return replace(
        base,
        hidden_dim=hidden_dim,
        backbone_layers=layers,
        ffn_dim=2 * hidden_dim,
        heads=min(base.heads, 4),
        head_hidden=max(16, hidden_dim),
        trainable_blocks=layers,
    )


def distillation_loss(
    student_logit: Tensor, teacher_probability: Tensor, temperature: float = 2.0
) -> Tensor:
    """Binary Kullback-Leibler divergence between softened student and teacher."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    teacher = teacher_probability.clamp(1e-6, 1.0 - 1e-6)
    softened = torch.sigmoid(student_logit / temperature)
    student = softened.clamp(1e-6, 1.0 - 1e-6)
    return nn.functional.binary_cross_entropy(student, teacher, reduction="mean") * (temperature**2)


def parity_verdict(
    full_auroc: float, distilled_auroc: float, margin: float = registry.PARITY_MARGIN_AUROC
) -> dict[str, float | bool]:
    """The constrained comparison of Table 5's parity assessment."""
    difference = distilled_auroc - full_auroc
    return {
        "difference": difference,
        "margin": margin,
        "inside_margin": abs(difference) <= margin,
    }


def efficiency_gain(
    full_params_m: float, distilled_params_m: float, full_latency: float, distilled_latency: float
) -> dict[str, float]:
    """Parameter and latency reduction of the efficiency variant."""
    return {
        "parameter_reduction": full_params_m / distilled_params_m if distilled_params_m else 0.0,
        "latency_reduction": full_latency / distilled_latency if distilled_latency else 0.0,
    }
