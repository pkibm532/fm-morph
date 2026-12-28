"""Reader study: clinician alone, model alone, clinician with model.

Agreement is Cohen's kappa on the binary refractoriness judgement and the arms
are compared by paired bootstrap resampling over patients.

Ref: Sec. 2.7, Tables S17 and S18.
"""

from __future__ import annotations

import numpy as np

from fm_morph.metrics.bootstrap import paired_bootstrap_difference
from fm_morph.metrics.discrimination import area_under_roc
from fm_morph.utils.numerics import as_float_array


def cohens_kappa(first: np.ndarray, second: np.ndarray) -> float:
    """Cohen's kappa for two binary judgements."""
    left = as_float_array(first).astype(int)
    right = as_float_array(second).astype(int)
    if left.shape != right.shape:
        raise ValueError("judgements must share a shape")
    total = left.shape[0]
    if total == 0:
        return float("nan")
    observed = float((left == right).mean())
    expected = 0.0
    for value in (0, 1):
        expected += float((left == value).mean()) * float((right == value).mean())
    if expected >= 1.0:
        return float("nan")
    return (observed - expected) / (1.0 - expected)


def pooled_reader_agreement(readers: list[np.ndarray]) -> dict[str, float]:
    """Mean pairwise kappa and its spread across readers."""
    values: list[float] = []
    for first in range(len(readers)):
        for second in range(first + 1, len(readers)):
            values.append(cohens_kappa(readers[first], readers[second]))
    finite = np.asarray([value for value in values if np.isfinite(value)])
    if finite.shape[0] == 0:
        return {"kappa": float("nan"), "kappa_lower": float("nan"), "kappa_upper": float("nan")}
    return {
        "kappa": float(finite.mean()),
        "kappa_lower": float(finite.min()),
        "kappa_upper": float(finite.max()),
    }


def reader_study(
    labels: np.ndarray,
    reader_probabilities: list[np.ndarray],
    model_probability: np.ndarray,
    sites: np.ndarray,
    assisted_probability: np.ndarray | None = None,
) -> dict[str, float]:
    """The three arms of Table S18 with their paired comparisons."""
    target = as_float_array(labels)
    pooled_reader = np.mean(np.stack(reader_probabilities, axis=0), axis=0)
    assisted = (
        assisted_probability
        if assisted_probability is not None
        else (pooled_reader + model_probability) / 2.0
    )
    results = {
        "clinician_alone_auroc": area_under_roc(target, pooled_reader),
        "model_alone_auroc": area_under_roc(target, model_probability),
        "clinician_with_model_auroc": area_under_roc(target, assisted),
        "reader_auroc_min": min(area_under_roc(target, values) for values in reader_probabilities),
        "reader_auroc_max": max(area_under_roc(target, values) for values in reader_probabilities),
    }
    against_reader = paired_bootstrap_difference(
        target,
        assisted,
        pooled_reader,
        sites,
        lambda truth, values: area_under_roc(truth, values),
    )
    against_model = paired_bootstrap_difference(
        target,
        assisted,
        model_probability,
        sites,
        lambda truth, values: area_under_roc(truth, values),
    )
    results.update(
        {
            "team_minus_clinician": against_reader["difference"],
            "team_minus_clinician_lower": against_reader["lower"],
            "team_minus_clinician_upper": against_reader["upper"],
            "team_minus_clinician_p": against_reader["p_value"],
            "team_minus_model": against_model["difference"],
            "team_minus_model_lower": against_model["lower"],
            "team_minus_model_upper": against_model["upper"],
            "team_minus_model_p": against_model["p_value"],
        }
    )
    return results
