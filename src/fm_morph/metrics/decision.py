"""Decision-curve analysis and net reclassification.

Net benefit is the standard decision-analytic formulation: the true-positive
rate minus the false-positive rate scaled by the threshold odds. Net
reclassification is reported for the primary risk stratum.

Ref: Sec. 4.10 and Table S10.
"""

from __future__ import annotations

import numpy as np

from fm_morph.metrics.discrimination import confusion_at_threshold
from fm_morph.utils.numerics import as_float_array


def net_benefit(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """Net benefit at a threshold probability."""
    target = as_float_array(labels)
    values = as_float_array(scores)
    if not 0.0 <= threshold < 1.0:
        raise ValueError("threshold probability must lie in [0, 1)")
    table = confusion_at_threshold(target, values, threshold)
    total = target.shape[0]
    if total == 0:
        return 0.0
    true_positive_rate = table["true_positive"] / total
    false_positive_rate = table["false_positive"] / total
    value = true_positive_rate - false_positive_rate * threshold / (1.0 - threshold)
    return float(value)


def treat_all_net_benefit(labels: np.ndarray, threshold: float) -> float:
    """Net benefit of treating every patient."""
    target = as_float_array(labels)
    prevalence = float(target.mean()) if target.shape[0] else 0.0
    return prevalence - (1.0 - prevalence) * threshold / (1.0 - threshold)


def decision_curve(
    labels: np.ndarray, scores: np.ndarray, thresholds: tuple[float, ...]
) -> dict[str, np.ndarray]:
    """Net benefit of the model, treat-all and treat-none across thresholds."""
    values = np.asarray(thresholds, dtype=np.float64)
    return {
        "threshold": values,
        "model": np.array([net_benefit(labels, scores, float(cut)) for cut in values]),
        "treat_all": np.array([treat_all_net_benefit(labels, float(cut)) for cut in values]),
        "treat_none": np.zeros_like(values),
    }


def net_reclassification_improvement(
    labels: np.ndarray,
    new_scores: np.ndarray,
    old_scores: np.ndarray,
    threshold: float,
) -> float:
    """Categorical net reclassification improvement at the operating point."""
    target = as_float_array(labels)
    new_values = as_float_array(new_scores)
    old_values = as_float_array(old_scores)
    new_positive = new_values >= threshold
    old_positive = old_values >= threshold
    events = target == 1
    controls = ~events
    if not events.any() or not controls.any():
        return float("nan")
    up_events = float(((new_positive == 1) & (old_positive == 0))[events].mean())
    down_events = float(((new_positive == 0) & (old_positive == 1))[events].mean())
    up_controls = float(((new_positive == 1) & (old_positive == 0))[controls].mean())
    down_controls = float(((new_positive == 0) & (old_positive == 1))[controls].mean())
    return (up_events - down_events) - (up_controls - down_controls)
