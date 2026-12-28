"""Calibration diagnostics for a scored cohort.

Ref: Sec. 4.10, Table 2 and Table S10.
"""

from __future__ import annotations

import numpy as np

from fm_morph.metrics.calibration import (
    brier_score,
    brier_skill_score,
    calibration_curve,
    calibration_slope_intercept,
    expected_calibration_error,
)
from fm_morph.training.loops import Scores


def calibration_diagnostics(
    scores: Scores,
    reference: np.ndarray | None = None,
    bins: int = 10,
) -> dict[str, float]:
    """Slope, intercept, Brier score, skill score, calibration error and curve."""
    slope, intercept = calibration_slope_intercept(scores.label, scores.probability)
    diagnostics = {
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "brier_score": brier_score(scores.label, scores.probability),
        "expected_calibration_error": expected_calibration_error(
            scores.label, scores.probability, bins
        ),
    }
    if reference is not None:
        diagnostics["brier_skill_score"] = brier_skill_score(
            scores.label, scores.probability, reference
        )
    predicted, observed = calibration_curve(scores.label, scores.probability, bins)
    diagnostics["curve_predicted_spread"] = (
        float(predicted.max() - predicted.min()) if predicted.size else 0.0
    )
    diagnostics["curve_observed_spread"] = (
        float(observed.max() - observed.min()) if observed.size else 0.0
    )
    return diagnostics


def calibration_by_bin(scores: Scores, bins: int = 10) -> list[dict[str, float]]:
    """Predicted against observed proportion for each calibration bin."""
    predicted, observed = calibration_curve(scores.label, scores.probability, bins)
    return [{"predicted": float(p), "observed": float(o)} for p, o in zip(predicted, observed)]
