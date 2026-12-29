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
    from fm_morph.metrics.decision import net_benefit

    sensitivity, specificity = sensitivity_specificity(
        scores.label, scores.probability, point.primary_threshold
    )
    prevalence = float(np.mean(scores.label)) if scores.label.shape[0] else 0.0
    values = predictive_values(sensitivity, specificity, prevalence)
    values["net_benefit"] = net_benefit(scores.label, scores.probability, 0.3)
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
