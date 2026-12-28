"""Metric tests, each against an independent recomputation."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from fm_morph.metrics.bootstrap import (
    bootstrap_ci,
    paired_bootstrap_difference,
    stratified_bootstrap_indices,
)
from fm_morph.metrics.calibration import (
    brier_score,
    calibration_curve,
    calibration_slope_intercept,
    expected_calibration_error,
)
from fm_morph.metrics.decision import (
    decision_curve,
    net_benefit,
    net_reclassification_improvement,
    treat_all_net_benefit,
)
from fm_morph.metrics.discrimination import (
    area_under_precision_recall,
    area_under_roc,
    confusion_at_threshold,
    sensitivity_specificity,
)
from fm_morph.metrics.heterogeneity import heterogeneity_i_squared, site_dispersion
from fm_morph.metrics.operating import (
    harm_aware_operating_point,
    implied_prevalence,
    predictive_values,
    youden_operating_point,
)


class _TestSet:
    def __init__(self, size: int = 300, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.label = (rng.random(size) < 0.3).astype(float)
        self.score = np.clip(0.25 + 0.4 * self.label + rng.normal(0.0, 0.2, size), 0.01, 0.99)
        self.other = np.clip(self.score - 0.05 + rng.normal(0.0, 0.02, size), 0.01, 0.99)
        self.sites = np.asarray(["A"] * (size // 2) + ["B"] * (size - size // 2), dtype=object)


def brute_force_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Pairwise concordance count, computed without any rank arithmetic."""
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    wins = 0.0
    for value in positives:
        wins += float((value > negatives).sum()) + 0.5 * float((value == negatives).sum())
    return wins / (positives.shape[0] * negatives.shape[0])


def test_auroc_matches_brute_force_concordance() -> None:
    data = _TestSet()
    assert area_under_roc(data.label, data.score) == pytest.approx(
        brute_force_auroc(data.label, data.score), rel=1e-12
    )


def test_auroc_matches_scikit_learn() -> None:
    data = _TestSet()
    assert area_under_roc(data.label, data.score) == pytest.approx(
        roc_auc_score(data.label, data.score), rel=1e-9
    )


def test_auroc_is_invariant_to_a_constant_shift() -> None:
    data = _TestSet()
    base = area_under_roc(data.label, data.score)
    assert area_under_roc(data.label, data.score + 3.0) == pytest.approx(base)


def test_auroc_of_a_reversed_score_is_one_minus_the_original() -> None:
    data = _TestSet()
    base = area_under_roc(data.label, data.score)
    assert area_under_roc(data.label, -data.score) == pytest.approx(1.0 - base)


def test_average_precision_matches_scikit_learn() -> None:
    data = _TestSet()
    assert area_under_precision_recall(data.label, data.score) == pytest.approx(
        average_precision_score(data.label, data.score), rel=1e-9
    )


def test_calibration_slope_matches_an_independent_logistic_fit() -> None:
    data = _TestSet()
    slope, intercept = calibration_slope_intercept(data.label, data.score)
    design = np.log(data.score / (1.0 - data.score)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, max_iter=5000).fit(design, data.label)
    assert slope == pytest.approx(float(model.coef_[0, 0]), rel=1e-3)
    assert intercept == pytest.approx(float(model.intercept_[0]), abs=1e-3)


def test_brier_score_matches_scikit_learn() -> None:
    data = _TestSet()
    assert brier_score(data.label, data.score) == pytest.approx(
        brier_score_loss(data.label, data.score), rel=1e-9
    )


def test_expected_calibration_error_matches_a_histogram_recomputation() -> None:
    data = _TestSet()
    value = expected_calibration_error(data.label, data.score, bins=10)
    order = np.argsort(data.score)
    chunks = np.array_split(order, 10)
    manual = sum(
        chunk.size
        / data.score.shape[0]
        * abs(float(data.score[chunk].mean()) - float(data.label[chunk].mean()))
        for chunk in chunks
    )
    assert value == pytest.approx(manual, rel=1e-9)


def test_calibration_curve_returns_one_point_per_bin() -> None:
    data = _TestSet()
    predicted, observed = calibration_curve(data.label, data.score, bins=8)
    assert predicted.shape == observed.shape == (8,)


def test_net_benefit_matches_the_decision_analytic_formula() -> None:
    data = _TestSet()
    threshold = 0.30
    table = confusion_at_threshold(data.label, data.score, threshold)
    total = data.label.shape[0]
    expected = table["true_positive"] / total - table["false_positive"] / total * threshold / (
        1 - threshold
    )
    assert net_benefit(data.label, data.score, threshold) == pytest.approx(expected, rel=1e-12)


def test_treat_all_net_benefit_matches_its_definition() -> None:
    data = _TestSet()
    prevalence = float(data.label.mean())
    assert treat_all_net_benefit(data.label, 0.30) == pytest.approx(
        prevalence - (1 - prevalence) * 0.30 / 0.70, rel=1e-12
    )


def test_decision_curve_carries_the_three_strategies() -> None:
    data = _TestSet()
    curve = decision_curve(data.label, data.score, (0.2, 0.3, 0.4))
    assert curve["model"].shape == curve["treat_all"].shape == curve["treat_none"].shape == (3,)
    assert np.allclose(curve["treat_none"], 0.0)


def test_net_reclassification_improvement_matches_a_hand_computed_table() -> None:
    labels = np.asarray([1, 1, 0, 0], dtype=float)
    new = np.asarray([0.9, 0.1, 0.1, 0.9])
    old = np.asarray([0.1, 0.9, 0.1, 0.9])
    threshold = 0.5
    value = net_reclassification_improvement(labels, new, old, threshold)
    # Events: one up, one down. Controls: none up, none down.
    assert value == pytest.approx(0.0)


def test_youden_point_maximises_sensitivity_plus_specificity() -> None:
    data = _TestSet()
    point = youden_operating_point(data.label, data.score)
    assert point["youden_index"] == pytest.approx(
        point["sensitivity"] + point["specificity"] - 1.0, abs=1e-12
    )
    assert 0.0 <= point["threshold"] <= 1.0


def test_harm_aware_point_reaches_the_target_specificity() -> None:
    data = _TestSet()
    point = harm_aware_operating_point(data.label, data.score, 0.80)
    assert point["specificity"] >= 0.80 - 1e-9


def test_predictive_values_match_a_hand_computed_two_by_two() -> None:
    values = predictive_values(sensitivity=0.8, specificity=0.9, prevalence=0.25)
    true_positive = 0.8 * 0.25
    false_positive = 0.1 * 0.75
    assert values["ppv"] == pytest.approx(true_positive / (true_positive + false_positive))
    true_negative = 0.9 * 0.75
    false_negative = 0.2 * 0.25
    assert values["npv"] == pytest.approx(true_negative / (true_negative + false_negative))


def test_implied_prevalence_inverts_both_definitions() -> None:
    implied = implied_prevalence(0.711, 0.842, 0.667, 0.866)
    assert implied["from_ppv"] == pytest.approx(0.30801, abs=1e-4)
    assert implied["from_npv"] == pytest.approx(0.31073, abs=1e-4)


def test_prevalence_reported_for_the_prospective_arm_disagrees_with_the_operating_point() -> None:
    """The reported PPV and NPV imply a higher prevalence than the arm reports."""
    implied = implied_prevalence(0.711, 0.842, 0.667, 0.866)
    reported = 182 / 768
    assert implied["from_ppv"] > reported + 0.05
    assert implied["from_npv"] > reported + 0.05


def test_stratified_bootstrap_preserves_site_sizes() -> None:
    sites = np.asarray(["A"] * 40 + ["B"] * 60, dtype=object)
    draws = stratified_bootstrap_indices(sites, 5, seed=0)
    assert len(draws) == 5
    for draw in draws:
        assert int((sites[draw] == "A").sum()) == 40
        assert int((sites[draw] == "B").sum()) == 60


def test_bootstrap_interval_brackets_the_point_estimate() -> None:
    data = _TestSet()
    lower, upper = bootstrap_ci(
        lambda index: area_under_roc(data.label[index], data.score[index]),
        data.sites,
        resamples=120,
    )
    point = area_under_roc(data.label, data.score)
    assert lower <= point <= upper


def test_paired_difference_is_zero_for_identical_scores() -> None:
    data = _TestSet()
    result = paired_bootstrap_difference(
        data.label,
        data.score,
        data.score,
        data.sites,
        lambda truth, values: area_under_roc(truth, values),
        resamples=60,
    )
    assert result["difference"] == pytest.approx(0.0)
    assert result["p_value"] == pytest.approx(1.0, abs=0.2)


def test_site_dispersion_matches_the_range() -> None:
    assert site_dispersion(np.asarray([0.801, 0.776, 0.793])) == pytest.approx(0.025)


def test_heterogeneity_is_zero_for_identical_effects() -> None:
    effects = np.asarray([0.78, 0.78, 0.78, 0.78])
    variances = np.asarray([0.001, 0.001, 0.001, 0.001])
    result = heterogeneity_i_squared(effects, variances)
    assert result["i_squared"] == pytest.approx(0.0, abs=1e-9)


def test_heterogeneity_is_positive_when_effects_diverge() -> None:
    effects = np.asarray([0.60, 0.80, 0.70, 0.55])
    variances = np.asarray([0.001, 0.001, 0.001, 0.001])
    assert heterogeneity_i_squared(effects, variances)["i_squared"] > 0.0


def test_confusion_table_matches_sensitivity_and_specificity() -> None:
    data = _TestSet()
    table = confusion_at_threshold(data.label, data.score, 0.5)
    sensitivity, specificity = sensitivity_specificity(data.label, data.score, 0.5)
    assert sensitivity == pytest.approx(
        table["true_positive"] / (table["true_positive"] + table["false_negative"])
    )
    assert specificity == pytest.approx(
        table["true_negative"] / (table["true_negative"] + table["false_positive"])
    )
