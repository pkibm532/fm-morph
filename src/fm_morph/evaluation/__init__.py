"""Evaluation stack: scoring, calibration, decision curves, subgroups, phenotype,
reader study, implementation study, scaling, robustness, comparators and theory.

Ref: Sec. 2.2-2.12 and Sec. 4.10-4.13.
"""

from fm_morph.evaluation.baselines import (
    BASELINE_REGISTRY,
    BaselineSpec,
    clinical_features,
    fit_and_score_baselines,
    molecular_features,
)
from fm_morph.evaluation.calibration_report import calibration_diagnostics
from fm_morph.evaluation.cost import cost_row, latency_measurement, parity_assessment
from fm_morph.evaluation.decision_curve import decision_table
from fm_morph.evaluation.ensembling import ensemble_summary, run_dispersion
from fm_morph.evaluation.implementation_study import silent_mode_metrics
from fm_morph.evaluation.operating import apply_frozen_point, freeze_operating_point
from fm_morph.evaluation.phenotype import (
    combined_phenotype_prevalence,
    programme_attribution,
    regimen_invariance,
    stratum_table,
)
from fm_morph.evaluation.predict import abstention_report, score_with_attribution
from fm_morph.evaluation.reader_study import reader_study
from fm_morph.evaluation.robustness import (
    assay_noise_sweep,
    imputation_comparison,
    modality_removal_sweep,
)
from fm_morph.evaluation.scaling import scaling_table
from fm_morph.evaluation.subgroups import error_slices, subgroup_table
from fm_morph.evaluation.theory import (
    calibration_error_decomposition,
    gate_covariance,
    generalised_least_squares_weights,
    reliability_order_identifiability,
)

__all__ = [
    "BASELINE_REGISTRY",
    "BaselineSpec",
    "abstention_report",
    "apply_frozen_point",
    "assay_noise_sweep",
    "calibration_diagnostics",
    "calibration_error_decomposition",
    "clinical_features",
    "combined_phenotype_prevalence",
    "cost_row",
    "decision_table",
    "ensemble_summary",
    "error_slices",
    "fit_and_score_baselines",
    "freeze_operating_point",
    "gate_covariance",
    "generalised_least_squares_weights",
    "imputation_comparison",
    "latency_measurement",
    "modality_removal_sweep",
    "molecular_features",
    "parity_assessment",
    "programme_attribution",
    "reader_study",
    "regimen_invariance",
    "reliability_order_identifiability",
    "run_dispersion",
    "scaling_table",
    "score_with_attribution",
    "silent_mode_metrics",
    "stratum_table",
    "subgroup_table",
]
