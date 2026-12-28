"""Scaling behaviour and label efficiency.

Training fractions are nested subsets of the development portion, stratified by
site and by outcome. The label-efficiency rows compare the label-free
reliability estimator against an outcome-trained reliability head at the same
low label budget.

Ref: Sec. 2.6, Table 7.
"""

from __future__ import annotations

import numpy as np

from fm_morph.data.schema import Cohort


def nested_fraction_cohort(cohort: Cohort, fraction: float, seed: int) -> Cohort:
    """A site- and outcome-stratified nested subset of the given fraction."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must lie in (0, 1]")
    rng = np.random.default_rng(seed)
    buckets: dict[tuple[str, int], list[int]] = {}
    for index, record in enumerate(cohort.records):
        buckets.setdefault((record.site, record.label), []).append(index)
    selected: list[int] = []
    for members in buckets.values():
        take = round(len(members) * fraction)
        take = max(1, min(take, len(members)))
        order = rng.permutation(len(members))[:take]
        selected.extend(members[int(position)] for position in order)
    selected.sort()
    return cohort.subset(np.isin(np.arange(len(cohort.records)), np.asarray(selected)))


def scaling_table(
    scores_by_fraction: dict[float, tuple[np.ndarray, np.ndarray]],
    comparator_by_fraction: dict[float, np.ndarray] | None = None,
) -> dict[str, dict[str, float]]:
    """AUROC, patients used and comparator gain for each training fraction."""
    from fm_morph.metrics.discrimination import area_under_roc

    table: dict[str, dict[str, float]] = {}
    for fraction, (labels, values) in sorted(scores_by_fraction.items()):
        auroc = area_under_roc(labels, values)
        row = {"patients": float(labels.shape[0]), "auroc": auroc}
        if comparator_by_fraction is not None and fraction in comparator_by_fraction:
            comparator = area_under_roc(labels, comparator_by_fraction[fraction])
            row["comparator_auroc"] = comparator
            row["gain"] = auroc - comparator
        table[f"{fraction:.2f}"] = row
    return table


def label_efficiency(
    label_free_auroc: float, label_trained_auroc: float, budget: float
) -> dict[str, float]:
    """Difference between the label-free and the outcome-trained estimator."""
    return {
        "budget": budget,
        "label_free": label_free_auroc,
        "label_trained": label_trained_auroc,
        "difference": label_free_auroc - label_trained_auroc,
    }


def freezing_schedule_table(scores: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """AUROC per backbone-freezing configuration."""
    from fm_morph.metrics.discrimination import area_under_roc

    return {name: area_under_roc(labels, values) for name, (labels, values) in scores.items()}
