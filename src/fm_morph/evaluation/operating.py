"""Operating-point selection and application.

The primary operating point maximises the Youden index on the internal
validation split and is frozen before the prospective and external cohorts are
scored. The harm-aware alternative, which prices a false negative above a false
positive, is reported beside it.

Ref: Sec. 2.8, Sec. 4.7.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fm_morph.metrics.discrimination import sensitivity_specificity
from fm_morph.metrics.operating import (
    harm_aware_operating_point,
    predictive_values,
    youden_operating_point,
)
from fm_morph.training.loops import Scores


@dataclass(frozen=True)
class FrozenOperatingPoint:
    """The selected threshold and the two reported points."""

    primary_threshold: float
    primary_sensitivity: float
    primary_specificity: float
    harm_aware_threshold: float
    harm_aware_sensitivity: float
    harm_aware_specificity: float
    selection_cohort: str


def freeze_operating_point(
    selection: Scores,
    harm_aware_target_specificity: float = 0.878,
    cohort_name: str = "internal_validation",
) -> FrozenOperatingPoint:
    """Select the primary and harm-aware points on the internal validation split."""
    primary = youden_operating_point(selection.label, selection.probability)
    harm = harm_aware_operating_point(
        selection.label, selection.probability, harm_aware_target_specificity
    )
    return FrozenOperatingPoint(
        primary_threshold=primary["threshold"],
        primary_sensitivity=primary["sensitivity"],
        primary_specificity=primary["specificity"],
        harm_aware_threshold=harm["threshold"],
        harm_aware_sensitivity=harm["sensitivity"],
        harm_aware_specificity=harm["specificity"],
        selection_cohort=cohort_name,
    )


def apply_frozen_point(scores: Scores, point: FrozenOperatingPoint) -> dict[str, float]:
    """Sensitivity, specificity, predictive values and net benefit at the point."""
    from fm_morph.metrics.decision import net_benefit

    sensitivity, specificity = sensitivity_specificity(
        scores.label, scores.probability, point.primary_threshold
    )
    prevalence = float(np.mean(scores.label)) if scores.label.shape[0] else 0.0
    values = predictive_values(sensitivity, specificity, prevalence)
    values["net_benefit"] = net_benefit(scores.label, scores.probability, 0.30)
    values["threshold"] = point.primary_threshold
    return values


def apply_harm_aware_point(scores: Scores, point: FrozenOperatingPoint) -> dict[str, float]:
    sensitivity, specificity = sensitivity_specificity(
        scores.label, scores.probability, point.harm_aware_threshold
    )
    return {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "threshold": point.harm_aware_threshold,
    }
