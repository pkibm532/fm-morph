"""Discrimination metrics.

The area under the receiver-operating-characteristic curve is computed from the
rank statistic, which equals the pairwise concordance count, and the area under
the precision-recall curve from average precision.

Ref: Sec. 4.10.
"""

from __future__ import annotations

import numpy as np

from fm_morph.utils.numerics import as_float_array, rankdata_average


def area_under_roc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve via the Mann-Whitney rank statistic."""
    target = as_float_array(labels)
    values = as_float_array(scores)
    if target.shape != values.shape:
        raise ValueError("labels and scores must share a shape")
    positives = int((target == 1).sum())
    negatives = int((target == 0).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = rankdata_average(values)
    positive_rank_sum = float(ranks[target == 1].sum())
    statistic = positive_rank_sum - positives * (positives + 1) / 2.0
    return statistic / (positives * negatives)


def area_under_precision_recall(labels: np.ndarray, scores: np.ndarray) -> float:
    """Average precision, the area under the precision-recall curve."""
    target = as_float_array(labels)
    values = as_float_array(scores)
    positives = int((target == 1).sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-values, kind="mergesort")
    sorted_target = target[order]
    cumulative_positive = np.cumsum(sorted_target)
    precision = cumulative_positive / np.arange(1, sorted_target.shape[0] + 1)
    return float((precision * sorted_target).sum() / positives)


def sensitivity_specificity(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> tuple[float, float]:
    """Sensitivity and specificity at a probability threshold."""
    target = as_float_array(labels)
    values = as_float_array(scores)
    predicted = values >= threshold
    true_positive = float(((predicted == 1) & (target == 1)).sum())
    false_negative = float(((predicted == 0) & (target == 1)).sum())
    true_negative = float(((predicted == 0) & (target == 0)).sum())
    false_positive = float(((predicted == 1) & (target == 0)).sum())
    sensitivity = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative)
        else 0.0
    )
    specificity = (
        true_negative / (true_negative + false_positive)
        if (true_negative + false_positive)
        else 0.0
    )
    return sensitivity, specificity


def confusion_at_threshold(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, int]:
    """Two-by-two table at a probability threshold."""
    target = as_float_array(labels)
    values = as_float_array(scores)
    predicted = values >= threshold
    return {
        "true_positive": int(((predicted == 1) & (target == 1)).sum()),
        "false_negative": int(((predicted == 0) & (target == 1)).sum()),
        "true_negative": int(((predicted == 0) & (target == 0)).sum()),
        "false_positive": int(((predicted == 1) & (target == 0)).sum()),
    }


def roc_curve(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Operating points of the ROC curve at every distinct score."""
    target = as_float_array(labels)
    values = as_float_array(scores)
    thresholds = np.unique(values)[::-1]
    sensitivities = np.empty(thresholds.shape[0])
    specificities = np.empty(thresholds.shape[0])
    for index, cut in enumerate(thresholds):
        sensitivities[index], specificities[index] = sensitivity_specificity(
            target, values, float(cut)
        )
    return thresholds, sensitivities, specificities
