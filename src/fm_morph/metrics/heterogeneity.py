"""Between-collection heterogeneity and dispersion.

The source-collection consistency summary of Table 6 reports the spread of the
source-level areas and the share of variance attributable to between-source
heterogeneity.

Ref: Sec. 2.3 and Table 6.
"""

from __future__ import annotations

import numpy as np


def site_dispersion(effects: np.ndarray) -> float:
    """Maximum minus minimum of the site-level estimates."""
    values = np.asarray(effects, dtype=np.float64)
    if values.size == 0:
        return 0.0
    return float(values.max() - values.min())


def heterogeneity_i_squared(effects: np.ndarray, variances: np.ndarray) -> dict[str, float]:
    """DerSimonian-Laird I-squared from per-site effects and their variances."""
    values = np.asarray(effects, dtype=np.float64)
    within = np.asarray(variances, dtype=np.float64)
    if values.shape != within.shape:
        raise ValueError("effects and variances must share a shape")
    if values.size < 2:
        return {
            "q": 0.0,
            "i_squared": 0.0,
            "tau_squared": 0.0,
            "pooled": float(values.mean()) if values.size else 0.0,
        }
    weights = 1.0 / np.clip(within, 1e-12, None)
    pooled = float((weights * values).sum() / weights.sum())
    q = float((weights * (values - pooled) ** 2).sum())
    degrees = values.size - 1
    sum_weights = float(weights.sum())
    sum_squares = float((weights**2).sum())
    correction = sum_weights - sum_squares / sum_weights
    tau_squared = max(0.0, (q - degrees) / correction) if correction > 0.0 else 0.0
    i_squared = max(0.0, (q - degrees) / q) * 100.0 if q > 0.0 else 0.0
    return {"q": q, "i_squared": i_squared, "tau_squared": tau_squared, "pooled": pooled}


def pooled_effect(effects: np.ndarray, variances: np.ndarray) -> float:
    """Inverse-variance pooled estimate across sites."""
    values = np.asarray(effects, dtype=np.float64)
    within = np.asarray(variances, dtype=np.float64)
    weights = 1.0 / np.clip(within, 1e-12, None)
    if weights.sum() == 0.0:
        return float("nan")
    return float((weights * values).sum() / weights.sum())
