from __future__ import annotations

import numpy as np

from fm_morph import registry


def ablation_change_table() -> list[dict[str, float | str]]:
    rows: tuple[tuple[str, float], ...] = (
        ("-CGA-Fuse (concatenation fusion)", registry.ABLATION_REMOVE_FUSION),
        ("-reliability gate (plain cross-layer attention)", registry.ABLATION_REMOVE_GATE),
        ("-reconstruction-confidence proxy", registry.ABLATION_REMOVE_RECONSTRUCTION),
        ("-cross-layer agreement proxy", registry.ABLATION_REMOVE_AGREEMENT),
        ("-foundation backbone (task-specific encoder)", registry.ABLATION_REMOVE_BACKBONE),
        ("-driver panel layer", registry.ABLATION_REMOVE_DRIVER),
        ("-allele-specific copy-number layer", registry.ABLATION_REMOVE_COPY_NUMBER),
        ("-methylation layer", registry.ABLATION_REMOVE_METHYLATION),
        ("-immune deconvolution layer", registry.ABLATION_REMOVE_DECONVOLUTION),
        ("-abstention mechanism", registry.ABLATION_REMOVE_ABSTENTION),
        ("+ methylation without gating", registry.ABLATION_ADD_METHYLATION_UNGATED),
    )
    return [
        {"row": name, "value": value, "change": value - registry.ABLATION_FULL}
        for name, value in rows
    ]


def interaction_ratio() -> dict[str, float]:
    fusion_gain = registry.ABLATION_FULL - registry.ABLATION_NEITHER_COMPONENT
    gate_gain = registry.ABLATION_GATE_ONLY - registry.ABLATION_NEITHER_COMPONENT
    tokenisation_gain = registry.ABLATION_TOKENISATION_ONLY - registry.ABLATION_NEITHER_COMPONENT
    computed = fusion_gain / (gate_gain + tokenisation_gain)
    return {
        "fusion_gain": fusion_gain,
        "gate_gain": gate_gain,
        "tokenisation_gain": tokenisation_gain,
        "interaction_ratio": computed,
        "reported_interaction_ratio": registry.REPORTED_INTERACTION_RATIO,
        "absolute_error": abs(computed - registry.REPORTED_INTERACTION_RATIO),
    }


def run_dispersion_arithmetic() -> dict[str, float]:
    values = np.asarray(registry.PER_RUN_AUROC, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "range": float(values.max() - values.min()),
        "reported_mean": registry.REPORTED_RUN_MEAN,
        "reported_sd": registry.REPORTED_RUN_SD,
        "mean_error": abs(float(values.mean()) - registry.REPORTED_RUN_MEAN),
        "sd_error": abs(float(values.std(ddof=1)) - registry.REPORTED_RUN_SD),
    }


def cost_reductions() -> dict[str, float]:
    latency = registry.REPORTED_FULL_LATENCY_MS / registry.REPORTED_DISTILLED_LATENCY_MS
    parameters = registry.REPORTED_FULL_PARAMS_M / registry.REPORTED_DISTILLED_PARAMS_M
    return {
        "latency_reduction": latency,
        "parameter_reduction": parameters,
        "reported_latency_reduction": registry.REPORTED_LATENCY_REDUCTION,
        "reported_parameter_reduction": registry.REPORTED_PARAM_REDUCTION,
        "latency_error": abs(latency - registry.REPORTED_LATENCY_REDUCTION),
        "parameter_error": abs(parameters - registry.REPORTED_PARAM_REDUCTION),
    }


def tokenisation_totals() -> dict[str, float]:
    from fm_morph.models.tokenizers import (
        EQUAL_TOKENS,
        INTRINSIC_PROPORTIONAL,
        RAW_PROPORTIONAL,
        SINGLE_POOLED,
        token_counts,
    )

    widths = dict(registry.RAW_DIMENSIONS)
    return {
        "raw_proportional": float(sum(token_counts(RAW_PROPORTIONAL, widths).values())),
        "equal_tokens": float(sum(token_counts(EQUAL_TOKENS, widths).values())),
        "intrinsic_proportional": float(sum(token_counts(INTRINSIC_PROPORTIONAL, widths).values())),
        "single_pooled": float(sum(token_counts(SINGLE_POOLED, widths).values())),
        "reported_raw_proportional": float(registry.TOKENS_RAW_PROPORTIONAL),
        "reported_equal_tokens": float(registry.TOKENS_EQUAL_PER_LAYER),
        "reported_intrinsic_proportional": float(registry.TOKENS_INTRINSIC_PROPORTIONAL),
        "reported_single_pooled": float(registry.TOKENS_SINGLE_POOLED),
    }


def abstention_monotonicity() -> dict[str, float | bool]:
    thresholds = np.asarray(registry.ABSTENTION_SWEEP_THRESHOLD)
    rates = np.asarray(registry.ABSTENTION_SWEEP_RATE)
    aurocs = np.asarray(registry.ABSTENTION_SWEEP_AUROC)
    return {
        "rate_monotone": bool(np.all(np.diff(rates) >= 0.0)),
        "auroc_monotone": bool(np.all(np.diff(aurocs) >= 0.0)),
        "threshold_at_operating_point": float(
            thresholds[int(np.argmin(np.abs(thresholds - registry.ABSTENTION_THRESHOLD)))]
        ),
    }


def modality_removal_monotonicity() -> dict[str, float | bool]:
    aurocs = np.asarray(registry.MODALITY_REMOVAL_AUROC)
    abstention = np.asarray(registry.MODALITY_REMOVAL_ABSTENTION)
    return {
        "auroc_monotone_decreasing": bool(np.all(np.diff(aurocs) <= 0.0)),
        "abstention_monotone_increasing": bool(np.all(np.diff(abstention) >= 0.0)),
        "above_floor_at_max_removal": bool(aurocs[-1] >= registry.USEFULNESS_FLOOR),
    }


def stratum_event_rate_ordering() -> dict[str, float | bool]:
    rates = np.asarray([registry.STRATUM_EVENT_RATE[name] for name in registry.IMMUNE_STRATA])
    return {
        "maximum_stratum": float(rates.max()),
        "maximum_is_myeloid_high_angiogenic_low": bool(
            float(rates.max()) == registry.STRATUM_EVENT_RATE[registry.MYELOID_HIGH_ANGIOGENIC_LOW]
        ),
        "mean_stratum_auroc": float(
            np.mean([registry.STRATUM_AUROC[name] for name in registry.IMMUNE_STRATA])
        ),
    }


def scaling_gain_arithmetic() -> list[dict[str, float]]:
    rows = []
    for fraction, patients, auroc, comparator in zip(
        registry.SCALING_FRACTIONS,
        registry.SCALING_PATIENTS,
        registry.SCALING_AUROC,
        registry.SCALING_COMPARATOR,
    ):
        rows.append(
            {
                "fraction": fraction,
                "patients": float(patients),
                "auroc": auroc,
                "comparator": comparator,
                "gain": auroc - comparator,
            }
        )
    return rows


def decision_curve_increments() -> dict[str, float]:
    index = list(registry.DECISION_THRESHOLDS).index(0.3)
    model = registry.DECISION_NET_BENEFIT["fm_morph"][index]
    non_foundation = registry.DECISION_NET_BENEFIT["non_foundation"][index]
    imdc = registry.DECISION_NET_BENEFIT["imdc"][index]
    return {
        "over_best_non_foundation": model - non_foundation,
        "over_standard_of_care": model - imdc,
        "reported_over_best_non_foundation": 0.038,
        "reported_over_standard_of_care": 0.074,
    }


def phenotype_prevalence_consistency() -> dict[str, float]:
    prevalence = registry.PHENOTYPE_PREVALENCE_REFRACTORY
    non_refractory = registry.PHENOTYPE_PREVALENCE_NON_REFRACTORY
    events = registry.RETROSPECTIVE_EVENTS / registry.RETROSPECTIVE_PATIENTS
    combined = events * prevalence + (1.0 - events) * non_refractory
    stratum_share = (
        registry.STRATUM_PATIENTS[registry.MYELOID_HIGH_ANGIOGENIC_LOW]
        / registry.RETROSPECTIVE_PATIENTS
    )
    return {
        "combined_prevalence": combined,
        "stratum_share": stratum_share,
        "difference": combined - stratum_share,
    }


def baseline_stage_deltas() -> dict[str, float]:
    deltas = {}
    for name, values in registry.BASELINE_AUROC:
        deltas[name] = values[-1] - values[0]
    return deltas


def calibration_slope_criterion() -> dict[str, float | bool]:
    lower, upper = registry.CRITERION_CALIBRATION_SLOPE
    slope = registry.REPORTED_CALIBRATION_SLOPE
    auroc_margin = registry.REPORTED_EXTERNAL_AUROC - registry.CRITERION_EXTERNAL_AUROC
    return {
        "slope": slope,
        "lower": lower,
        "upper": upper,
        "inside_band": bool(lower <= slope <= upper),
        "auroc_margin": auroc_margin,
        "criterion_met": bool(
            registry.REPORTED_EXTERNAL_AUROC >= registry.CRITERION_EXTERNAL_AUROC
            and lower <= slope <= upper
        ),
    }


def normal_ci_half_width() -> float:
    lower, upper = registry.REPORTED_EXTERNAL_AUROC_CI
    return (upper - lower) / 2.0


def distance_between_operating_points() -> float:
    return abs(registry.REPORTED_SENSITIVITY - registry.HARM_AWARE_SENSITIVITY)
