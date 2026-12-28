"""Numerical helpers shared by the metrics and evaluation stacks."""

from __future__ import annotations

import numpy as np


def as_float_array(values: object) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"expected a one-dimensional array, received shape {array.shape}")
    return array


def logistic(linear: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(linear, dtype=np.float64)))


def logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    return np.log(clipped / (1.0 - clipped))


def rankdata_average(values: np.ndarray) -> np.ndarray:
    """Average ranks with ties receiving the mean of their position block."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.shape[0], dtype=np.float64)
    sorted_values = values[order]
    position = 0
    while position < sorted_values.shape[0]:
        stop = position
        while (
            stop + 1 < sorted_values.shape[0] and sorted_values[stop + 1] == sorted_values[position]
        ):
            stop += 1
        average = 0.5 * (position + stop) + 1.0
        ranks[order[position : stop + 1]] = average
        position = stop + 1
    return ranks


def spearman_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_rank = rankdata_average(np.asarray(left, dtype=np.float64))
    right_rank = rankdata_average(np.asarray(right, dtype=np.float64))
    left_centred = left_rank - left_rank.mean()
    right_centred = right_rank - right_rank.mean()
    denominator = float(np.sqrt((left_centred**2).sum() * (right_centred**2).sum()))
    if denominator == 0.0:
        return 0.0
    return float((left_centred * right_centred).sum() / denominator)


def normalized_entropy(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0
    probabilities = counts[counts > 0] / total
    entropy = float(-(probabilities * np.log(probabilities)).sum())
    if counts.shape[0] <= 1:
        return 0.0
    return entropy / float(np.log(counts.shape[0]))


def safe_divide(numerator: float, denominator: float, fallback: float = 0.0) -> float:
    if denominator == 0.0:
        return fallback
    return numerator / denominator
