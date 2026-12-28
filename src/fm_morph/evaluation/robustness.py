"""Robustness probes: modality removal, assay degradation and imputation.

Systematic modality removal is applied at the patient level to the stated
fraction of randomly selected records and the removed layer is not imputed.
Assay noise is applied at the raw measurement level before preprocessing so the
model sees the degradation the way it would in practice.

Ref: Sec. 2.6, Tables 4, S8 and S9.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from fm_morph import registry
from fm_morph.data.schema import Cohort
from fm_morph.training.loops import Scores


def remove_modalities(
    cohort: Cohort, fraction: float, seed: int, modalities: tuple[str, ...] | None = None
) -> Cohort:
    """Drop a random subset of observed layers from the stated record fraction.

    The removed layer is not imputed: the record simply carries fewer observed
    layers, which is what the fusion consumes.
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError("fraction must lie in [0, 1)")
    rng = np.random.default_rng(seed)
    targets = modalities if modalities is not None else registry.MODALITIES
    chosen = rng.random(len(cohort.records)) < fraction
    records = []
    for index, record in enumerate(cohort.records):
        droppable = tuple(modality for modality in record.observed if modality in targets)
        if not chosen[index] or len(record.observed) <= 1 or not droppable:
            records.append(record)
            continue
        dropped = droppable[int(rng.integers(0, len(droppable)))]
        kept = tuple(modality for modality in record.observed if modality != dropped)
        records.append(
            dataclasses.replace(
                record,
                observed=kept,
                layers={modality: record.layers[modality].copy() for modality in kept},
            )
        )
    return Cohort(cohort.name, tuple(records))


def drop_modality(cohort: Cohort, modalities: tuple[str, ...]) -> Cohort:
    """Remove the named layers from every record that observes them."""
    records = []
    for record in cohort.records:
        kept = tuple(modality for modality in record.observed if modality not in modalities)
        if len(kept) == len(record.observed):
            records.append(record)
            continue
        records.append(
            dataclasses.replace(
                record,
                observed=kept,
                layers={modality: record.layers[modality].copy() for modality in kept},
            )
        )
    return Cohort(cohort.name, tuple(records))


def modality_removal_sweep(
    score_by_fraction: dict[float, tuple[np.ndarray, np.ndarray]],
    abstention_by_fraction: dict[float, float],
    floor: float = registry.USEFULNESS_FLOOR,
) -> dict[str, dict[str, float]]:
    """Discrimination, abstention rate and floor verdict per missing fraction."""
    from fm_morph.metrics.discrimination import area_under_roc

    table: dict[str, dict[str, float]] = {}
    for fraction, (labels, values) in sorted(score_by_fraction.items()):
        auroc = area_under_roc(labels, values)
        table[f"{fraction:.2f}"] = {
            "auroc": auroc,
            "abstention_rate": abstention_by_fraction.get(fraction, 0.0),
            "retained_above_floor": float(auroc >= floor),
        }
    return table


def degrade_measurements(
    cohort: Cohort, relative_noise: float = 0.0, depth_fraction: float = 1.0, seed: int = 0
) -> Cohort:
    """Inject relative noise into every layer and downsample expression depth."""
    if not 0.0 < depth_fraction <= 1.0:
        raise ValueError("depth_fraction must lie in (0, 1]")
    rng = np.random.default_rng(seed)
    records = []
    for record in cohort.records:
        layers = {}
        for modality in record.observed:
            values = np.asarray(record.layers[modality], dtype=np.float64).copy()
            if modality == registry.TRANSCRIPTOME and depth_fraction < 1.0:
                binomial = rng.binomial(
                    np.maximum(values, 0).round().astype(np.int64), depth_fraction
                )
                values = binomial.astype(np.float64)
            if relative_noise > 0.0:
                scale = np.abs(values) * relative_noise
                values = values + rng.normal(0.0, 1.0, size=values.shape) * np.clip(
                    scale, 1e-6, None
                )
            layers[modality] = values
        records.append(dataclasses.replace(record, layers=layers))
    return Cohort(cohort.name, tuple(records))


def assay_noise_sweep(
    score_by_setting: dict[str, tuple[np.ndarray, np.ndarray]],
    baseline_auroc: float,
) -> dict[str, dict[str, float]]:
    """Discrimination change per perturbation setting."""
    from fm_morph.metrics.discrimination import area_under_roc

    table: dict[str, dict[str, float]] = {}
    for setting, (labels, values) in score_by_setting.items():
        auroc = area_under_roc(labels, values)
        table[setting] = {"auroc": auroc, "change": auroc - baseline_auroc}
    return table


def imputation_comparison(
    observed_auroc: dict[str, float], imputed_auroc: dict[str, float]
) -> dict[str, dict[str, float]]:
    """Observed-set use against imputation, layer by layer, with the difference."""
    table: dict[str, dict[str, float]] = {}
    for layer in observed_auroc:
        if layer not in imputed_auroc:
            continue
        table[layer] = {
            "observed": observed_auroc[layer],
            "imputed": imputed_auroc[layer],
            "difference": observed_auroc[layer] - imputed_auroc[layer],
        }
    return table


def minimum_viable_set(table: dict[str, dict[str, float]]) -> dict[str, float]:
    """Smallest layer count whose discrimination stays above the usefulness floor."""
    admissible = [
        (int(row["layers"]), row["auroc"])
        for row in table.values()
        if np.isfinite(row["auroc"]) and row["auroc"] >= registry.USEFULNESS_FLOOR
    ]
    if not admissible:
        return {"layers": 0.0, "auroc": float("nan")}
    admissible.sort(key=lambda item: item[0])
    return {"layers": float(admissible[0][0]), "auroc": admissible[0][1]}


def summarise_scores(scores: Scores) -> dict[str, float]:
    """AUROC and abstention rate of a scored split."""
    from fm_morph.metrics.discrimination import area_under_roc

    return {
        "auroc": area_under_roc(scores.label, scores.probability),
        "abstention_rate": float(scores.abstain.mean()) if scores.label.shape[0] else 0.0,
    }
