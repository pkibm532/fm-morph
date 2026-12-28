"""Operating-point selection and predictive values.

The primary operating point maximises the Youden index on the internal
validation split and is frozen before the prospective and external cohorts are
scored. A harm-aware alternative is reported beside it so the basis of the
choice is explicit.

Ref: Sec. 2.8 and Sec. 4.7.
"""

from __future__ import annotations

import numpy as np

from fm_morph.metrics.discrimination import roc_curve, sensitivity_specificity
from fm_morph.utils.numerics import as_float_array, safe_divide


def youden_operating_point(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Threshold maximising sensitivity plus specificity minus one."""
    thresholds, sensitivities, specificities = roc_curve(labels, scores)
    index = int(np.argmax(sensitivities + specificities - 1.0))
    return {
        "threshold": float(thresholds[index]),
        "sensitivity": float(sensitivities[index]),
        "specificity": float(specificities[index]),
        "youden_index": float(sensitivities[index] + specificities[index] - 1.0),
    }


def harm_aware_operating_point(
    labels: np.ndarray, scores: np.ndarray, target_specificity: float
) -> dict[str, float]:
    """Lowest threshold whose specificity reaches the harm-aware target."""
    thresholds, sensitivities, specificities = roc_curve(labels, scores)
    admissible = np.flatnonzero(specificities >= target_specificity)
    if admissible.shape[0] == 0:
        index = int(np.argmax(specificities))
    else:
        index = int(admissible[np.argmax(sensitivities[admissible])])
    return {
        "threshold": float(thresholds[index]),
        "sensitivity": float(sensitivities[index]),
        "specificity": float(specificities[index]),
    }


def predictive_values(
    sensitivity: float, specificity: float, prevalence: float
) -> dict[str, float]:
    """Positive and negative predictive value implied by the operating point."""
    true_positive = sensitivity * prevalence
    false_negative = (1.0 - sensitivity) * prevalence
    true_negative = specificity * (1.0 - prevalence)
    false_positive = (1.0 - specificity) * (1.0 - prevalence)
    return {
        "ppv": safe_divide(true_positive, true_positive + false_positive),
        "npv": safe_divide(true_negative, true_negative + false_negative),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "prevalence": prevalence,
    }


def implied_prevalence(
    sensitivity: float, specificity: float, ppv: float, npv: float
) -> dict[str, float]:
    """Prevalence consistent with a reported sensitivity, specificity, PPV and NPV.

    Inverting the two definitions gives two independent closed forms, so the
    pair can be checked for internal consistency.
    """
    from_ppv_numerator = ppv * (1.0 - specificity)
    from_ppv = safe_divide(
        from_ppv_numerator,
        sensitivity * (1.0 - ppv) + from_ppv_numerator,
        float("nan"),
    )
    from_npv_numerator = specificity * (1.0 - npv)
    from_npv = safe_divide(
        from_npv_numerator,
        from_npv_numerator + npv * (1.0 - sensitivity),
        float("nan"),
    )
    return {"from_ppv": from_ppv, "from_npv": from_npv}


def apply_operating_point(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, float]:
    sensitivity, specificity = sensitivity_specificity(labels, scores, threshold)
    target = as_float_array(labels)
    prevalence = float(target.mean()) if target.shape[0] else 0.0
    values = predictive_values(sensitivity, specificity, prevalence)
    values["threshold"] = threshold
    return values
