"""Patient-level bootstrap inference, stratified by site.

Confidence intervals come from 1000 patient-level resamples stratified by site;
paired comparisons resample the same patients for both models so the difference
is measured on the paired draws rather than inferred from overlapping
intervals.

Ref: Sec. 4.10.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from fm_morph.utils.numerics import as_float_array

DEFAULT_RESAMPLES = 1000
DEFAULT_ALPHA = 0.05


def stratified_bootstrap_indices(sites: np.ndarray, resamples: int, seed: int) -> list[np.ndarray]:
    """Index draws that preserve the per-site sample size."""
    site_codes = np.asarray(sites, dtype=object)
    unique = list(dict.fromkeys(site_codes.tolist()))
    members = {code: np.flatnonzero(site_codes == code) for code in unique}
    rng = np.random.default_rng(seed)
    draws: list[np.ndarray] = []
    for _ in range(resamples):
        parts = [
            rng.choice(members[code], size=members[code].shape[0], replace=True) for code in unique
        ]
        draws.append(np.concatenate(parts))
    return draws


def bootstrap_ci(
    statistic: Callable[[np.ndarray], float],
    sites: np.ndarray,
    resamples: int = DEFAULT_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 20260101,
) -> tuple[float, float]:
    """Percentile interval of a statistic whose sample axis equals the site axis."""
    values = np.array(
        [statistic(indices) for indices in stratified_bootstrap_indices(sites, resamples, seed)]
    )
    values = values[np.isfinite(values)]
    if values.shape[0] == 0:
        return float("nan"), float("nan")
    lower = float(np.quantile(values, alpha / 2.0))
    upper = float(np.quantile(values, 1.0 - alpha / 2.0))
    return lower, upper


def paired_bootstrap_difference(
    labels: np.ndarray,
    first_scores: np.ndarray,
    second_scores: np.ndarray,
    sites: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    resamples: int = DEFAULT_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 20260101,
) -> dict[str, float]:
    """Paired difference of a statistic with its percentile interval."""
    target = as_float_array(labels)
    first = as_float_array(first_scores)
    second = as_float_array(second_scores)
    observed = statistic(target, first) - statistic(target, second)
    draws: list[float] = []
    for indices in stratified_bootstrap_indices(sites, resamples, seed):
        draws.append(
            statistic(target[indices], first[indices]) - statistic(target[indices], second[indices])
        )
    values = np.asarray(draws, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.shape[0] == 0:
        return {
            "difference": observed,
            "lower": float("nan"),
            "upper": float("nan"),
            "p_value": float("nan"),
        }
    lower = float(np.quantile(values, alpha / 2.0))
    upper = float(np.quantile(values, 1.0 - alpha / 2.0))
    if observed == 0.0:
        return {"difference": observed, "lower": lower, "upper": upper, "p_value": 1.0}
    share = float((values <= 0.0).mean())
    p_value = 2.0 * min(share, 1.0 - share)
    return {"difference": observed, "lower": lower, "upper": upper, "p_value": p_value}
