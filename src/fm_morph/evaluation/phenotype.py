"""Refractory phenotype: programme attribution, stratification and regimen invariance.

The phenotype is the conjunction of low angiogenic-programme activity and high
myeloid-suppressive activity, dichotomised at the pre-specified cohort medians.
Its regimen invariance is tested on the interaction term between the phenotype
and the regimen stratum.

Ref: Sec. 2.10, Tables S13, S14 and S16.
"""

from __future__ import annotations

import math

import numpy as np

from fm_morph import registry
from fm_morph.data.schema import Cohort
from fm_morph.training.loops import Scores


def programme_attribution(scores: Scores) -> dict[str, dict[str, float]]:
    """Mean programme score difference between refractory and control records.

    The scores are the model's own layer-mean programme outputs, standardised
    within cohort.
    """
    programmes = scores.program_scores
    labels = scores.label.astype(int)
    standardised = (programmes - programmes.mean(axis=0, keepdims=True)) / np.where(
        programmes.std(axis=0, keepdims=True) > 0.0, programmes.std(axis=0, keepdims=True), 1.0
    )
    table: dict[str, dict[str, float]] = {}
    for index, name in enumerate(registry.PROGRAMMES):
        values = standardised[:, index]
        if labels.sum() == 0 or (labels == 0).sum() == 0:
            difference, standard_error = 0.0, float("nan")
        else:
            events = values[labels == 1]
            controls = values[labels == 0]
            difference = float(events.mean() - controls.mean())
            standard_error = math.sqrt(
                float(events.var(ddof=1)) / max(events.shape[0], 1)
                + float(controls.var(ddof=1)) / max(controls.shape[0], 1)
            )
        table[name] = {
            "difference": difference,
            "standard_error": standard_error,
            "lower": (
                difference - 1.96 * standard_error if np.isfinite(standard_error) else float("nan")
            ),
            "upper": (
                difference + 1.96 * standard_error if np.isfinite(standard_error) else float("nan")
            ),
        }
    return table


def phenotype_mask(states: np.ndarray) -> np.ndarray:
    """Myeloid-high, angiogenic-low mask from the two programme columns."""
    myeloid = states[:, 1]
    angiogenic = states[:, 0]
    myeloid_median = float(np.median(myeloid))
    angiogenic_median = float(np.median(angiogenic))
    return np.asarray((myeloid > myeloid_median) & (angiogenic < angiogenic_median), dtype=bool)


def combined_phenotype_prevalence(scores: Scores) -> dict[str, float]:
    """Phenotype prevalence in refractory and control records."""
    mask = phenotype_mask(scores.program_scores)
    labels = scores.label.astype(int)
    events = labels == 1
    controls = labels == 0
    return {
        "refractory": float(mask[events].mean()) if int(events.sum()) else 0.0,
        "non_refractory": float(mask[controls].mean()) if int(controls.sum()) else 0.0,
        "cohort": float(mask.mean()) if mask.shape[0] else 0.0,
    }


def stratum_table(scores: Scores) -> dict[str, dict[str, float]]:
    """Event rate and discrimination of each programme stratum."""
    states = scores.program_scores
    myeloid = states[:, 1]
    angiogenic = states[:, 0]
    myeloid_high = myeloid > np.median(myeloid)
    angiogenic_low = angiogenic < np.median(angiogenic)
    cells = {
        registry.MYELOID_HIGH_ANGIOGENIC_LOW: myeloid_high & angiogenic_low,
        registry.MYELOID_HIGH_ANGIOGENIC_HIGH: myeloid_high & ~angiogenic_low,
        registry.MYELOID_LOW_ANGIOGENIC_LOW: ~myeloid_high & angiogenic_low,
        registry.MYELOID_LOW_ANGIOGENIC_HIGH: ~myeloid_high & ~angiogenic_low,
    }
    from fm_morph.metrics.discrimination import area_under_roc

    table: dict[str, dict[str, float]] = {}
    for name, mask in cells.items():
        count = int(mask.sum())
        labels = scores.label[mask]
        auroc = (
            area_under_roc(labels, scores.probability[mask])
            if count and len(set(labels.tolist())) > 1
            else float("nan")
        )
        table[name] = {
            "patients": float(count),
            "events": float(labels.sum()),
            "event_rate": float(labels.mean()) if count else 0.0,
            "auroc": auroc,
        }
    return table


def _odds_ratio(exposed: np.ndarray, outcome: np.ndarray) -> tuple[float, float, float, float]:
    """Odds ratio with a Woolf log-odds interval for a two-by-two table."""
    table = np.array(
        [
            [int((exposed & (outcome == 1)).sum()), int((exposed & (outcome == 0)).sum())],
            [int((~exposed & (outcome == 1)).sum()), int((~exposed & (outcome == 0)).sum())],
        ],
        dtype=np.float64,
    )
    adjusted = table + 0.5
    odds_ratio = float((adjusted[0, 0] * adjusted[1, 1]) / (adjusted[0, 1] * adjusted[1, 0]))
    log_odds = math.log(odds_ratio)
    standard_error = math.sqrt(float((1.0 / adjusted).sum()))
    return (
        odds_ratio,
        math.exp(log_odds - 1.96 * standard_error),
        math.exp(log_odds + 1.96 * standard_error),
        standard_error,
    )


def regimen_invariance(scores: Scores, cohort: Cohort) -> dict[str, float]:
    """Stratum-specific odds ratios, their interaction test and the verdict."""
    mask = phenotype_mask(scores.program_scores)
    outcome = scores.label.astype(int)
    regimens = np.asarray([record.regimen for record in cohort.records], dtype=object)
    results: dict[str, float] = {}
    effects: list[float] = []
    variances: list[float] = []
    for regimen in registry.REGIMENS:
        member = regimens == regimen
        if int(member.sum()) == 0:
            continue
        odds_ratio, lower, upper, standard_error = _odds_ratio(mask[member], outcome[member])
        results[f"{regimen}_odds_ratio"] = odds_ratio
        results[f"{regimen}_lower"] = lower
        results[f"{regimen}_upper"] = upper
        effects.append(math.log(odds_ratio))
        variances.append(standard_error**2)
    if len(effects) == 2:
        difference = effects[0] - effects[1]
        pooled_error = math.sqrt(variances[0] + variances[1])
        z_value = abs(difference) / pooled_error if pooled_error > 0.0 else 0.0
        results["interaction_z"] = z_value
        results["interaction_p"] = math.erfc(z_value / math.sqrt(2.0))
        results["invariance_not_rejected"] = float(results["interaction_p"] > 0.05)
    return results
