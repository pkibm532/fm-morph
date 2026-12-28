"""Decision-curve table across the models and thresholds of Table S10.

Ref: Sec. 4.10 and Table S10.
"""

from __future__ import annotations

import numpy as np

from fm_morph.metrics.decision import net_benefit, treat_all_net_benefit
from fm_morph.training.loops import Scores


def decision_table(
    scores: Scores,
    comparators: dict[str, np.ndarray],
    standard_of_care: np.ndarray,
    thresholds: tuple[float, ...],
) -> dict[str, dict[str, float]]:
    """Net benefit per threshold for the model, the comparators and the references."""
    rows: dict[str, dict[str, float]] = {}
    rows["treat_all"] = {
        f"{cut:.2f}": treat_all_net_benefit(scores.label, cut) for cut in thresholds
    }
    rows["treat_none"] = {f"{cut:.2f}": 0.0 for cut in thresholds}
    rows["standard_of_care"] = {
        f"{cut:.2f}": net_benefit(scores.label, standard_of_care, cut) for cut in thresholds
    }
    rows["fm_morph"] = {
        f"{cut:.2f}": net_benefit(scores.label, scores.probability, cut) for cut in thresholds
    }
    best_name = ""
    best_value = -np.inf
    for name, values in comparators.items():
        row = {f"{cut:.2f}": net_benefit(scores.label, values, cut) for cut in thresholds}
        rows[name] = row
        candidate = row[f"{max(thresholds):.2f}"] if thresholds else 0.0
        if candidate > best_value:
            best_value = candidate
            best_name = name
    if best_name:
        rows["best_non_foundation"] = rows[best_name]
    return rows


def net_benefit_increment(scores: Scores, baseline: np.ndarray, threshold: float) -> float:
    """Model net benefit minus a comparator's net benefit at one threshold."""
    return net_benefit(scores.label, scores.probability, threshold) - net_benefit(
        scores.label, baseline, threshold
    )
