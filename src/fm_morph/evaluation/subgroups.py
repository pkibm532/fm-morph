"""Subgroup and error-slice analysis.

Subgroups are pre-specified: risk stratum, regimen class, sarcomatoid
differentiation, metastatic-site count, prior nephrectomy, site and region. The
error slices identify where harm concentrates and motivate the harm-aware
operating point.

Ref: Sec. 2.8, Sec. 4.11, Table S11.
"""

from __future__ import annotations

import numpy as np

from fm_morph import registry
from fm_morph.data.schema import Cohort
from fm_morph.metrics.discrimination import area_under_roc, confusion_at_threshold
from fm_morph.training.loops import Scores


def subgroup_masks(cohort: Cohort) -> dict[str, np.ndarray]:
    """Boolean masks for each pre-specified subgroup."""
    records = cohort.records
    imdc = np.asarray([record.imdc for record in records], dtype=object)
    regimen = np.asarray([record.regimen for record in records], dtype=object)
    sarcomatoid = np.asarray([record.sarcomatoid for record in records], dtype=bool)
    sites = np.asarray([record.metastatic_sites for record in records], dtype=int)
    nephrectomy = np.asarray([record.prior_nephrectomy for record in records], dtype=bool)
    site = np.asarray([record.site for record in records], dtype=object)
    region = np.asarray([record.region for record in records], dtype=object)
    masks: dict[str, np.ndarray] = {
        "imdc_favourable": imdc == "favourable",
        "imdc_intermediate": imdc == "intermediate",
        "imdc_poor": imdc == "poor",
        "regimen_io_tki": regimen == registry.IO_TKI,
        "regimen_io_io": regimen == registry.IO_IO,
        "sarcomatoid": sarcomatoid,
        "metastatic_sites_high": sites > registry.METASTATIC_SITE_CUT,
        "prior_nephrectomy": nephrectomy,
    }
    for code in sorted(set(site.tolist())):
        masks[f"site_{code}"] = site == code
    for code in sorted(set(region.tolist())):
        masks[f"region_{code}"] = region == code
    return masks


def subgroup_table(scores: Scores, cohort: Cohort) -> dict[str, dict[str, float]]:
    """Discrimination and event count per pre-specified subgroup."""
    table: dict[str, dict[str, float]] = {}
    for name, mask in subgroup_masks(cohort).items():
        count = int(mask.sum())
        if count == 0:
            continue
        labels = scores.label[mask]
        values = scores.probability[mask]
        auroc = float("nan") if len(set(labels.tolist())) < 2 else area_under_roc(labels, values)
        table[name] = {
            "patients": float(count),
            "events": float(labels.sum()),
            "event_rate": float(labels.mean()) if count else 0.0,
            "auroc": auroc,
            "below_usefulness_floor": (
                float(auroc < registry.USEFULNESS_FLOOR) if np.isfinite(auroc) else 1.0
            ),
        }
    return table


def error_slices(scores: Scores, cohort: Cohort, threshold: float) -> dict[str, dict[str, float]]:
    """False-negative and false-positive counts inside each slice."""
    slices: dict[str, dict[str, float]] = {}
    for name, mask in subgroup_masks(cohort).items():
        count = int(mask.sum())
        if count == 0:
            continue
        table = confusion_at_threshold(scores.label[mask], scores.probability[mask], threshold)
        slices[name] = {
            "records": float(count),
            "false_negatives": float(table["false_negative"]),
            "false_positives": float(table["false_positive"]),
        }
    overall = confusion_at_threshold(scores.label, scores.probability, threshold)
    slices["all"] = {
        "records": float(scores.label.shape[0]),
        "false_negatives": float(overall["false_negative"]),
        "false_positives": float(overall["false_positive"]),
    }
    return slices


def hazardous_collapse(
    table: dict[str, dict[str, float]], floor: float = registry.USEFULNESS_FLOOR
) -> list[str]:
    """Subgroups whose discrimination dips below the usefuless floor."""
    return [
        name for name, row in table.items() if np.isfinite(row["auroc"]) and row["auroc"] < floor
    ]
