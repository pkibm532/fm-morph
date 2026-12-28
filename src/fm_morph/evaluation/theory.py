"""Theorem 1: conditional optimality of gated aggregation.

Among permutation-equivariant, monotonic per-layer aggregators, the gated
aggregator attains the smallest expected calibration error, because the
calibration error decomposes into a bias term that vanishes for any unbiased
aggregator and a variance term minimised by the generalised least-squares
combination of the gated evidence. When the gate vanishes the corresponding
weight vanishes with it. The gate is identified up to a strictly increasing
monotone map, which is enough to order the layers.

Ref: Sec. 4.5-4.6 and Appendix A.
"""

from __future__ import annotations

import numpy as np


def calibration_error_decomposition(
    aggregate: np.ndarray, conditional_mean: np.ndarray, conditional_variance: np.ndarray
) -> dict[str, float]:
    """Split the expected calibration error into a bias and a variance term."""
    estimate = np.asarray(aggregate, dtype=np.float64)
    target = np.asarray(conditional_mean, dtype=np.float64)
    variance = np.asarray(conditional_variance, dtype=np.float64)
    if not (estimate.shape == target.shape == variance.shape):
        raise ValueError("aggregate, conditional mean and variance must share a shape")
    bias = float(((estimate - target) ** 2).mean())
    dispersion = float(variance.mean())
    return {"bias": bias, "variance": dispersion, "total": bias + dispersion}


def generalised_least_squares_weights(covariance: np.ndarray) -> np.ndarray:
    """Minimum-variance unbiased weights ``proportional to Sigma^{-1} 1``."""
    matrix = np.asarray(covariance, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("covariance must be square")
    ones = np.ones(matrix.shape[0])
    inverse = np.linalg.pinv(matrix)
    unnormalised = inverse @ ones
    return unnormalised / float(ones @ unnormalised)


def gate_covariance(covariance: np.ndarray, gate: np.ndarray) -> np.ndarray:
    """Covariance of the gated tokens, ``Sigma^g_kk' = g_k g_k' Sigma_kk'``."""
    matrix = np.asarray(covariance, dtype=np.float64)
    gates = np.asarray(gate, dtype=np.float64)
    if matrix.shape[0] != gates.shape[0]:
        raise ValueError("gate length must match the covariance dimension")
    return matrix * np.outer(gates, gates)


def gated_weights(covariance: np.ndarray, gate: np.ndarray) -> np.ndarray:
    """Generalised least-squares weights of the gated evidence span."""
    return generalised_least_squares_weights(gate_covariance(covariance, gate))


def aggregate_variance(covariance: np.ndarray, weights: np.ndarray) -> float:
    """Variance of a linear aggregator, ``w' Sigma w``."""
    return float(np.asarray(weights) @ np.asarray(covariance) @ np.asarray(weights))


def reliability_order_identifiability(divergence_matrix: np.ndarray) -> dict[str, float | bool]:
    """Whether the pairwise divergence statistics determine the reliability order.

    Assumption 1 requires the divergence matrix to have full column rank; under
    that condition the ordering of the reliability vector is known even though
    its scale is not.
    """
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
    """Whether a strictly increasing rescaling of the gate preserves the layer order.

    The reliability vector is identified only up to a strictly positive monotone
    map, so the ordering is the identified quantity and the weights are not.
    """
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
    """Bias of the generalised least-squares combination.

    The bias vanishes when the weights satisfy ``w' X = 1`` for the conditional
    mean direction, which is the normalisation the least-squares weights carry.
    """
    weights = generalised_least_squares_weights(covariance)
    projection = float(weights @ conditional_cross)
    return {"projection": projection, "residual": abs(projection - 1.0)}
