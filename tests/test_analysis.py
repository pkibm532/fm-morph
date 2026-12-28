"""Theory, loss, evaluation-stack and registry tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fm_morph import registry
from fm_morph.data.schema import Cohort
from fm_morph.evaluation import paper_tables
from fm_morph.evaluation.baselines import (
    BASELINE_REGISTRY,
    clinical_features,
    combined_features,
    fit_and_score_baselines,
)
from fm_morph.evaluation.calibration_report import calibration_diagnostics
from fm_morph.evaluation.cost import parity_assessment, trainable_fraction
from fm_morph.evaluation.ensembling import ensemble_summary, run_dispersion
from fm_morph.evaluation.implementation_study import silent_mode_metrics, turnaround_from_series
from fm_morph.evaluation.operating import apply_frozen_point, freeze_operating_point
from fm_morph.evaluation.phenotype import (
    combined_phenotype_prevalence,
    programme_attribution,
    regimen_invariance,
    stratum_table,
)
from fm_morph.evaluation.reader_study import cohens_kappa, pooled_reader_agreement, reader_study
from fm_morph.evaluation.robustness import (
    degrade_measurements,
    drop_modality,
    imputation_comparison,
    minimum_viable_set,
    modality_removal_sweep,
    remove_modalities,
)
from fm_morph.evaluation.scaling import nested_fraction_cohort
from fm_morph.evaluation.subgroups import error_slices, hazardous_collapse, subgroup_table
from fm_morph.evaluation.theory import (
    aggregate_variance,
    calibration_error_decomposition,
    gate_covariance,
    gated_weights,
    generalised_least_squares_weights,
    order_preserved_under_monotone_transform,
    reliability_order_identifiability,
)
from fm_morph.losses.agreement import cross_layer_agreement_loss
from fm_morph.losses.bce import weighted_binary_cross_entropy
from fm_morph.losses.composite import CompositeLoss
from fm_morph.losses.reconstruction import masked_reconstruction_loss
from fm_morph.models.fm_morph import FMMorph
from fm_morph.training.loops import score_split


def test_gls_weights_match_the_closed_form() -> None:
    covariance = np.asarray([[1.0, 0.3], [0.3, 2.0]])
    weights = generalised_least_squares_weights(covariance)
    inverse = np.linalg.inv(covariance)
    expected = inverse @ np.ones(2)
    expected = expected / expected.sum()
    assert np.allclose(weights, expected)


def test_gls_weights_minimise_the_aggregate_variance() -> None:
    covariance = np.asarray([[1.0, 0.4, 0.1], [0.4, 1.5, 0.2], [0.1, 0.2, 2.0]])
    optimal = generalised_least_squares_weights(covariance)
    reference = aggregate_variance(covariance, optimal)
    rng = np.random.default_rng(0)
    for _ in range(200):
        candidate = rng.random(3)
        candidate = candidate / candidate.sum()
        assert aggregate_variance(covariance, candidate) >= reference - 1e-12


def test_gate_covariance_scales_the_entries() -> None:
    covariance = np.ones((3, 3))
    gate = np.asarray([2.0, 0.5, 0.0])
    gated = gate_covariance(covariance, gate)
    assert gated[0, 1] == pytest.approx(1.0)
    assert gated[2, :].sum() == pytest.approx(0.0)


def test_gated_weight_vanishes_with_the_gate() -> None:
    covariance = np.asarray([[1.0, 0.2, 0.1], [0.2, 1.0, 0.3], [0.1, 0.3, 1.0]])
    weights = gated_weights(covariance, np.asarray([0.9, 0.8, 0.0]))
    assert weights[2] == pytest.approx(0.0, abs=1e-12)


def test_calibration_decomposition_sums_to_the_total() -> None:
    aggregate = np.asarray([0.2, 0.4, 0.6])
    conditional_mean = np.asarray([0.1, 0.5, 0.5])
    conditional_variance = np.asarray([0.01, 0.02, 0.03])
    parts = calibration_error_decomposition(aggregate, conditional_mean, conditional_variance)
    assert parts["total"] == pytest.approx(parts["bias"] + parts["variance"])


def test_calibration_decomposition_bias_vanishes_for_an_unbiased_aggregate() -> None:
    conditional_mean = np.asarray([0.3, 0.5, 0.7])
    parts = calibration_error_decomposition(conditional_mean, conditional_mean, np.zeros(3))
    assert parts["bias"] == pytest.approx(0.0)


def test_reliability_order_is_identified_when_the_divergence_matrix_has_full_rank() -> None:
    report = reliability_order_identifiability(np.asarray([[1.0, 0.2], [0.3, 1.0], [0.4, 0.6]]))
    assert report["full_column_rank"] is True
    assert report["identified"] is True


def test_reliability_order_is_not_identified_for_a_rank_deficient_matrix() -> None:
    report = reliability_order_identifiability(np.asarray([[1.0, 2.0], [1.0, 2.0]]))
    assert report["full_column_rank"] is False
    assert report["identified"] is False


def test_monotone_transform_preserves_the_layer_order() -> None:
    gate = np.asarray([0.2, 0.5, 0.9])
    transformed = np.exp(gate) - 1.0
    result = order_preserved_under_monotone_transform(gate, transformed)
    assert result["order_preserved"] is True
    assert float(result["weight_gap"]) >= 0.0


def test_weighted_bce_matches_a_hand_computation() -> None:
    logit = torch.tensor([0.0, 2.0])
    target = torch.tensor([0.0, 1.0])
    value = float(weighted_binary_cross_entropy(logit, target, positive_weight=3.0))
    control = float(np.log(2.0))
    event = float(np.log1p(np.exp(2.0)) - 2.0)
    manual = (control + 3.0 * event) / 4.0
    assert value == pytest.approx(manual, rel=1e-5)


def test_weighted_bce_ignores_the_weight_when_it_is_one() -> None:
    logit = torch.tensor([0.4, -1.2, 2.0])
    target = torch.tensor([0.0, 1.0, 1.0])
    plain = float(weighted_binary_cross_entropy(logit, target, positive_weight=1.0))
    reference = float(torch.nn.functional.binary_cross_entropy_with_logits(logit, target))
    assert plain == pytest.approx(reference, rel=1e-6)


def test_masked_reconstruction_loss_averages_over_observed_layers_only() -> None:
    mse = torch.tensor([[1.0, 9.0, 2.0]])
    observed = torch.tensor([[1.0, 0.0, 1.0]])
    assert float(masked_reconstruction_loss(mse, observed)) == pytest.approx(1.5)


def test_cross_layer_agreement_loss_averages_over_observed_layers() -> None:
    divergence = torch.tensor([[0.2, 0.9, 0.4]])
    observed = torch.tensor([[1.0, 1.0, 0.0]])
    assert float(cross_layer_agreement_loss(divergence, observed)) == pytest.approx(0.55)


def test_composite_loss_uses_the_published_auxiliary_weights() -> None:
    criterion = CompositeLoss()
    logit = torch.tensor([0.0])
    target = torch.tensor([1.0])
    mse = torch.tensor([[2.0, 0.0]])
    divergence = torch.tensor([[0.4, 0.0]])
    observed = torch.tensor([[1.0, 0.0]])
    breakdown = criterion(logit, target, mse, divergence, observed)
    manual = breakdown.bce + 0.1 * breakdown.reconstruction + 0.05 * breakdown.agreement
    assert float(breakdown.total) == pytest.approx(float(manual), rel=1e-6)


def test_registry_cohort_partitions_sum() -> None:
    assert (
        registry.DEVELOPMENT_PATIENTS
        + registry.INTERNAL_VALIDATION_PATIENTS
        + registry.RETROSPECTIVE_TEST_PATIENTS
        == registry.RETROSPECTIVE_PATIENTS
    )
    assert (
        registry.PROSPECTIVE_PATIENTS + registry.EXTERNAL_PATIENTS + registry.RETROSPECTIVE_PATIENTS
        == 6564
    )
    assert sum(registry.REGIMEN_STRATUM_PATIENTS.values()) == registry.RETROSPECTIVE_PATIENTS
    assert sum(registry.STRATUM_PATIENTS.values()) == registry.RETROSPECTIVE_PATIENTS
    assert sum(site.patients for site in registry.SITES) == registry.RETROSPECTIVE_PATIENTS
    assert sum(site.patients for site in registry.EXTERNAL_SITES) == registry.EXTERNAL_PATIENTS


def test_ablation_change_column_reproduces_table_three() -> None:
    rows = {row["row"]: row["change"] for row in paper_tables.ablation_change_table()}
    assert rows["-CGA-Fuse (concatenation fusion)"] == pytest.approx(-0.074)
    assert rows["-reliability gate (plain cross-layer attention)"] == pytest.approx(-0.045)
    assert rows["-immune deconvolution layer"] == pytest.approx(-0.016)
    assert rows["+ methylation without gating"] == pytest.approx(0.002)


def test_interaction_ratio_matches_table_three() -> None:
    ratio = paper_tables.interaction_ratio()
    assert ratio["interaction_ratio"] == pytest.approx(1.6087, abs=1e-3)
    assert ratio["absolute_error"] < 0.002


def test_run_dispersion_arithmetic_matches_table_three() -> None:
    arithmetic = paper_tables.run_dispersion_arithmetic()
    assert arithmetic["mean"] == pytest.approx(0.785, abs=1e-9)
    assert arithmetic["sd"] == pytest.approx(0.0046, abs=1e-4)


def test_cost_reductions_match_table_five() -> None:
    reductions = paper_tables.cost_reductions()
    assert reductions["latency_reduction"] == pytest.approx(7.1, abs=0.01)
    assert reductions["parameter_reduction"] == pytest.approx(6.4, abs=0.02)


def test_tokenisation_totals_match_table_s4() -> None:
    totals = paper_tables.tokenisation_totals()
    assert totals["raw_proportional"] == totals["reported_raw_proportional"]
    assert totals["equal_tokens"] == totals["reported_equal_tokens"]
    assert totals["intrinsic_proportional"] == totals["reported_intrinsic_proportional"]
    assert totals["single_pooled"] == totals["reported_single_pooled"]


def test_phenotype_prevalence_and_stratum_share_are_inconsistent_in_the_manuscript() -> None:
    """Table S13's combined prevalence and Table S14's stratum share cannot agree."""
    consistency = paper_tables.phenotype_prevalence_consistency()
    assert consistency["difference"] > 0.05
    assert consistency["combined_prevalence"] > consistency["stratum_share"]


def test_primary_criterion_is_met_by_the_reported_values() -> None:
    criterion = paper_tables.calibration_slope_criterion()
    assert criterion["criterion_met"] is True
    assert criterion["auroc_margin"] == pytest.approx(0.036)


def test_baseline_registry_covers_every_reported_comparator() -> None:
    names = {spec.name for spec in BASELINE_REGISTRY}
    reported = {name for name, _ in registry.BASELINE_AUROC}
    assert reported - names == {"FM-MORPH", "Transcriptome-only foundation model"}
    assert len(names) == 8
    assert all(isinstance(spec.quoted, bool) for spec in BASELINE_REGISTRY)


def test_baselines_fit_and_score_on_the_testbed(
    portions: dict[str, Cohort], cohorts: dict[str, Cohort], statistics: object
) -> None:
    scores = fit_and_score_baselines(
        portions["development"],
        cohorts["external"],
        statistics,  # type: ignore[arg-type]
        include=(
            "IMDC risk stratum",
            "Gradient-boosted trees, clinical + molecular",
            "Cox model, clinical + molecular",
        ),
    )
    for values in scores.values():
        assert values.shape[0] == len(cohorts["external"])
        assert np.isfinite(values).all()
    quoted = scores["IMDC risk stratum"]
    assert len(set(np.round(quoted, 2).tolist())) <= 3


def test_clinical_features_encode_the_strata(cohorts: dict[str, Cohort]) -> None:
    features = clinical_features(cohorts["external"].records)
    assert features.shape[0] == len(cohorts["external"])
    assert set(np.unique(features[:, :2]).tolist()) <= {0.0, 1.0}


def test_combined_features_stack_clinical_and_molecular(
    cohorts: dict[str, Cohort], statistics: object
) -> None:
    combined = combined_features(cohorts["external"].records, statistics)  # type: ignore[arg-type]
    assert combined.shape[0] == len(cohorts["external"])
    assert combined.shape[1] > 2 * len(registry.MODALITIES)


def test_reader_study_and_kappa() -> None:
    rng = np.random.default_rng(0)
    labels = (rng.random(120) < 0.35).astype(float)
    readers = [np.clip(0.3 + 0.4 * labels + rng.normal(0, 0.2, 120), 0, 1) for _ in range(3)]
    model = np.clip(0.2 + 0.5 * labels + rng.normal(0, 0.15, 120), 0, 1)
    sites = np.asarray(["A"] * 60 + ["B"] * 60, dtype=object)
    study = reader_study(labels, readers, model, sites)
    assert study["model_alone_auroc"] >= study["clinician_alone_auroc"] - 0.2
    kappa = cohens_kappa(np.asarray([1, 0, 1, 1]), np.asarray([1, 1, 1, 1]))
    assert -1.0 <= kappa <= 1.0
    agreement = pooled_reader_agreement([(values >= 0.5).astype(int) for values in readers])
    assert -1.0 <= agreement["kappa"] <= 1.0


def test_silent_mode_metrics_reproduce_table_s15() -> None:
    metrics = silent_mode_metrics()
    assert metrics["adoption_rate"] == pytest.approx(725 / 768, rel=1e-9)
    assert metrics["retrieval_rate"] == pytest.approx(412 / 578, rel=1e-9)
    assert metrics["decision_relevant_rate"] == pytest.approx(263 / 412, rel=1e-9)
    assert metrics["turnaround_change_days"] == pytest.approx(-0.5, abs=1e-9)
    assert metrics["escalation_rate"] == pytest.approx(47 / 49, rel=1e-9)


def test_turnaround_from_series() -> None:
    report = turnaround_from_series([3.0, 3.4, 4.0], [2.5, 2.9, 3.5])
    assert report["median_change"] < 0.0


def test_nested_fraction_cohort_is_nested_and_stratified(portions: dict[str, Cohort]) -> None:
    development = portions["development"]
    half = nested_fraction_cohort(development, 0.5, seed=3)
    assert len(half) < len(development)
    labels = development.labels
    assert abs(float(half.labels.mean()) - float(labels.mean())) < 0.15


def test_run_dispersion_and_ensemble() -> None:
    rng = np.random.default_rng(0)
    labels = (rng.random(200) < 0.3).astype(float)
    runs = [np.clip(0.3 + 0.4 * labels + rng.normal(0, 0.2, 200), 0, 1) for _ in range(5)]
    dispersion = run_dispersion(labels, runs)
    assert dispersion["sd"] >= 0.0
    summary = ensemble_summary(labels, runs, runs)
    assert "five_run_probability_average" in summary
    assert "five_run_gate_weighted_average" in summary


def test_parity_assessment_places_the_gain_on_the_efficiency_axis() -> None:
    verdict = parity_assessment(218.0, 34.0, 412.0, 58.0, 0.786, 0.782)
    assert verdict["inside_margin"] is True
    assert "efficiency" in str(verdict["verdict"])


def test_trainable_fraction_bounds(model: FMMorph) -> None:
    report = trainable_fraction(model)
    assert 0.0 < report["fraction"] <= 1.0


def test_subgroups_and_error_slices(
    cohorts: dict[str, Cohort], model: FMMorph, loaders: dict[str, object], statistics: object
) -> None:
    from torch.utils.data import DataLoader

    from fm_morph.data.dataset import MultiOmicsDataset, collate_records

    loader = DataLoader(
        MultiOmicsDataset(cohorts["external"], statistics, model.config.widths),  # type: ignore[arg-type]
        batch_size=16,
        shuffle=False,
        collate_fn=collate_records,
    )
    scores = score_split(model, loader, torch.device("cpu"))
    table = subgroup_table(scores, cohorts["external"])
    assert "imdc_intermediate" in table
    slices = error_slices(scores, cohorts["external"], 0.5)
    assert "all" in slices
    assert isinstance(hazardous_collapse(table), list)


def test_phenotype_stack_runs(
    cohorts: dict[str, Cohort], model: FMMorph, loaders: dict[str, object], statistics: object
) -> None:
    from torch.utils.data import DataLoader

    from fm_morph.data.dataset import MultiOmicsDataset, collate_records

    loader = DataLoader(
        MultiOmicsDataset(cohorts["external"], statistics, model.config.widths),  # type: ignore[arg-type]
        batch_size=16,
        shuffle=False,
        collate_fn=collate_records,
    )
    scores = score_split(model, loader, torch.device("cpu"))
    attribution = programme_attribution(scores)
    assert set(attribution) == set(registry.PROGRAMMES)
    prevalence = combined_phenotype_prevalence(scores)
    assert 0.0 <= prevalence["cohort"] <= 1.0
    strata = stratum_table(scores)
    assert len(strata) == 4
    invariance = regimen_invariance(scores, cohorts["external"])
    assert "interaction_p" in invariance


def test_calibration_diagnostics_and_operating_point(
    cohorts: dict[str, Cohort], model: FMMorph, statistics: object
) -> None:
    from torch.utils.data import DataLoader

    from fm_morph.data.dataset import MultiOmicsDataset, collate_records

    loader = DataLoader(
        MultiOmicsDataset(cohorts["external"], statistics, model.config.widths),  # type: ignore[arg-type]
        batch_size=16,
        shuffle=False,
        collate_fn=collate_records,
    )
    scores = score_split(model, loader, torch.device("cpu"))
    diagnostics = calibration_diagnostics(scores)
    assert "calibration_slope" in diagnostics
    point = freeze_operating_point(scores)
    applied = apply_frozen_point(scores, point)
    assert 0.0 <= applied["sensitivity"] <= 1.0


def test_robustness_transformations_run(cohorts: dict[str, Cohort]) -> None:
    external = cohorts["external"]
    reduced = remove_modalities(external, 0.5, seed=0)
    assert len(reduced) == len(external)
    dropped = drop_modality(external, (registry.METHYLATION,))
    assert all(registry.METHYLATION not in record.observed_set for record in dropped.records)
    degraded = degrade_measurements(external, relative_noise=0.1, depth_fraction=0.5, seed=0)
    measured = [
        record for record in degraded.records if registry.TRANSCRIPTOME in record.observed_set
    ]
    assert measured
    assert np.isfinite(measured[0].layers[registry.TRANSCRIPTOME]).all()
    table = modality_removal_sweep(
        {0.0: (external.labels, np.linspace(0, 1, len(external)))},
        {0.0: 0.0},
    )
    assert "0.00" in table
    comparison = imputation_comparison({"methylation": 0.774}, {"methylation": 0.769})
    assert comparison["methylation"]["difference"] == pytest.approx(0.005)
    viable = minimum_viable_set(
        {"two": {"layers": 2, "auroc": 0.752}, "one": {"layers": 1, "auroc": 0.664}}
    )
    assert viable["layers"] == 2.0
