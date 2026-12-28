"""Silent-mode implementation study.

Workflow integration, turnaround time and adoption are measured inside the
existing molecular review process while the model runs without returning its
output to the clinician.

Ref: Sec. 2.9, Sec. 4.12 and Table S15.
"""

from __future__ import annotations

from fm_morph import registry


def silent_mode_metrics(
    eligible_records: int = registry.PROSPECTIVE_PATIENTS,
    usable_output_records: int = registry.IMPLEMENTATION_USABLE_OUTPUT[0],
    retrievals: int = registry.IMPLEMENTATION_RETRIEVALS[0],
    retrievable_records: int = registry.IMPLEMENTATION_RETRIEVALS[1],
    decision_relevant: int = registry.IMPLEMENTATION_DECISION_RELEVANT[0],
    escalated: int = registry.IMPLEMENTATION_ESCALATED[0],
    abstentions: int = registry.IMPLEMENTATION_ESCALATED[1],
    turnaround_before: float = registry.IMPLEMENTATION_TURNAROUND_BEFORE_DAYS,
    turnaround_with: float = registry.IMPLEMENTATION_TURNAROUND_WITH_DAYS,
) -> dict[str, float]:
    """Adoption, retrieval, decision relevance, turnaround and escalation."""
    if retrievable_records <= 0 or retrievals > retrievable_records:
        raise ValueError("retrievals must not exceed the retrievable records")
    if abstentions <= 0 or escalated > abstentions:
        raise ValueError("escalations must not exceed the abstentions")
    return {
        "adoption_rate": usable_output_records / eligible_records if eligible_records else 0.0,
        "retrieval_rate": retrievals / retrievable_records,
        "decision_relevant_rate": decision_relevant / retrievals if retrievals else 0.0,
        "turnaround_change_days": turnaround_with - turnaround_before,
        "escalation_rate": escalated / abstentions,
        "friction_events_per_100": registry.IMPLEMENTATION_FRICTION_PER_100,
    }


def turnaround_from_series(before: list[float], with_model: list[float]) -> dict[str, float]:
    """Median and interquartile turnaround from two observed series."""
    import numpy as np

    left = np.asarray(before, dtype=np.float64)
    right = np.asarray(with_model, dtype=np.float64)
    return {
        "median_before": float(np.median(left)) if left.size else float("nan"),
        "median_with_model": float(np.median(right)) if right.size else float("nan"),
        "median_change": (
            float(np.median(right) - np.median(left)) if left.size and right.size else float("nan")
        ),
        "iqr_before": (
            float(np.quantile(left, 0.75) - np.quantile(left, 0.25)) if left.size else float("nan")
        ),
        "iqr_with_model": (
            float(np.quantile(right, 0.75) - np.quantile(right, 0.25))
            if right.size
            else float("nan")
        ),
    }
