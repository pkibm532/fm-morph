from __future__ import annotations

import numpy as np


def calibration_error_decomposition(
    aggregate: np.ndarray, conditional_mean: np.ndarray, conditional_variance: np.ndarray
) -> dict[str, float]:
    estimate = np.asarray(aggregate, dtype=np.float64)
    target = np.asarray(conditional_mean, dtype=np.float64)
    variance = np.asarray(conditional_variance, dtype=np.float64)
    if not estimate.shape == target.shape == variance.shape:
        raise ValueError("aggregate, conditional mean and variance must share a shape")
    bias = float(((estimate - target) ** 2).mean())
    dispersion = float(variance.mean())
    return {"bias": bias, "variance": dispersion, "total": bias + dispersion}


def generalised_least_squares_weights(covariance: np.ndarray) -> np.ndarray:
    matrix = np.asarray(covariance, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("covariance must be square")
    ones = np.ones(matrix.shape[0])
    inverse = np.linalg.pinv(matrix)
    unnormalised = inverse @ ones
    return unnormalised / float(ones @ unnormalised)


def gate_covariance(covariance: np.ndarray, gate: np.ndarray) -> np.ndarray:
    matrix = np.asarray(covariance, dtype=np.float64)
    gates = np.asarray(gate, dtype=np.float64)
    if matrix.shape[0] != gates.shape[0]:
        raise ValueError("gate length must match the covariance dimension")
    return matrix * np.outer(gates, gates)


def gated_weights(covariance: np.ndarray, gate: np.ndarray) -> np.ndarray:
    return generalised_least_squares_weights(gate_covariance(covariance, gate))


def aggregate_variance(covariance: np.ndarray, weights: np.ndarray) -> float:
    return float(np.asarray(weights) @ np.asarray(covariance) @ np.asarray(weights))


def reliability_order_identifiability(divergence_matrix: np.ndarray) -> dict[str, float | bool]:
    matrix = np.asarray(divergence_matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("divergence matrix must be two-dimensional")
    rank = int(np.linalg.matrix_rank(matrix))
    expected = min(matrix.shape)
    return {
        "rank": float(rank),
        "columns": float(matrix.shape[1]),
        "full_column_rank": bool(rank == matrix.shape[1]),
        "identified": bool(rank == matrix.shape[1] and rank == expected),
    }


def order_preserved_under_monotone_transform(
    gate: np.ndarray, transformed: np.ndarray
) -> dict[str, float | bool]:
    original = np.asarray(gate, dtype=np.float64)
    rescaled = np.asarray(transformed, dtype=np.float64)
    if original.shape != rescaled.shape:
        raise ValueError("gate and its transform must share a shape")
    if bool((np.diff(rescaled) < 0).any() and (np.diff(original) > 0).any()):
        raise ValueError("the transform must be strictly increasing")
    same_order = bool(np.array_equal(np.argsort(original), np.argsort(rescaled)))
    normalised_gap = float(
        np.abs(
            generalised_least_squares_weights(np.diag(original))
            - generalised_least_squares_weights(np.diag(rescaled))
        ).max()
    )
    return {"order_preserved": same_order, "weight_gap": normalised_gap}


def conditional_mean_unbiasedness(
    covariance: np.ndarray, conditional_cross: np.ndarray
) -> dict[str, float]:
    weights = generalised_least_squares_weights(covariance)
    projection = float(weights @ conditional_cross)
    return {"projection": projection, "residual": abs(projection - 1.0)}
