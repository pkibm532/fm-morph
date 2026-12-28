"""Calibration metrics.

Calibration is reported through the slope and intercept of a logistic
recalibration of the observed outcome on the model log-odds, the Brier score,
the Brier skill score against a reference strategy and the expected calibration
error over ten equal-count bins.

Ref: Sec. 4.10 and Table S10.
"""

from __future__ import annotations

import numpy as np

from fm_morph.utils.numerics import as_float_array, logistic, logit


def _irls_logistic(features: np.ndarray, target: np.ndarray, iterations: int = 100) -> np.ndarray:
    """Newton-Raphson fit of a binary logistic model with an intercept."""
    design = np.concatenate([np.ones((features.shape[0], 1)), features], axis=1)
    coefficients = np.zeros(design.shape[1])
    ridge = 1e-9 * np.eye(design.shape[1])
    for _ in range(iterations):
        probability = logistic(design @ coefficients)
        weights = np.clip(probability * (1.0 - probability), 1e-9, None)
        gradient = design.T @ (target - probability)
        hessian = (design * weights[:, None]).T @ design
        step = np.linalg.solve(hessian + ridge, gradient)
        coefficients = coefficients + step
        if float(np.abs(step).max()) < 1e-10:
            break
    return coefficients


def calibration_slope_intercept(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Slope and intercept of the logistic recalibration of the outcome."""
    target = as_float_array(labels)
    values = np.clip(as_float_array(scores), 1e-6, 1.0 - 1e-6)
    if target.min() == target.max():
        return float("nan"), float("nan")
    coefficients = _irls_logistic(logit(values).reshape(-1, 1), target)
    return float(coefficients[1]), float(coefficients[0])


def calibration_slope(labels: np.ndarray, scores: np.ndarray) -> float:
    return calibration_slope_intercept(labels, scores)[0]


def calibration_intercept(labels: np.ndarray, scores: np.ndarray) -> float:
    return calibration_slope_intercept(labels, scores)[1]


def brier_score(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mean squared error between the probability and the outcome."""
    target = as_float_array(labels)
    values = as_float_array(scores)
    return float(((values - target) ** 2).mean())


def brier_skill_score(labels: np.ndarray, scores: np.ndarray, reference: np.ndarray) -> float:
    """One minus the ratio of the model Brier score to the reference Brier score."""
    reference_score = brier_score(labels, reference)
    if reference_score == 0.0:
        return float("nan")
    return 1.0 - brier_score(labels, scores) / reference_score


def calibration_curve(
    labels: np.ndarray, scores: np.ndarray, bins: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Predicted proportion against observed proportion over equal-count bins."""
    target = as_float_array(labels)
    values = as_float_array(scores)
    order = np.argsort(values, kind="mergesort")
    splits = np.array_split(order, bins)
    predicted = np.array([values[chunk].mean() for chunk in splits if chunk.size])
    observed = np.array([target[chunk].mean() for chunk in splits if chunk.size])
    return predicted, observed


def expected_calibration_error(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    """Mean absolute gap between predicted and observed proportion over bins."""
    target = as_float_array(labels)
    values = as_float_array(scores)
    order = np.argsort(values, kind="mergesort")
    splits = np.array_split(order, bins)
    total = values.shape[0]
    error = 0.0
    for chunk in splits:
        if chunk.size == 0:
            continue
        weight = chunk.size / total
        error += weight * abs(float(values[chunk].mean()) - float(target[chunk].mean()))
    return error
