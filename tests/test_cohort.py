"""Cohort, splitting and preprocessing tests."""

from __future__ import annotations

import numpy as np
import pytest

from fm_morph import registry
from fm_morph.data.deconvolution import PROGRAMME_MARKERS, programme_scores, standardise_scores
from fm_morph.data.preprocessing import (
    fit_preprocessing,
    site_index,
    transform_layer,
    variance_stabilise,
)
from fm_morph.data.schema import Cohort, raw_dimensions
from fm_morph.data.splitting import (
    leakage_report,
    scaled_portion_sizes,
    split_cohort,
    stratified_patient_split,
)
from fm_morph.data.synthetic import SyntheticCohortParameters, generate_cohort


def test_cohort_size_and_site_marginals(cohorts: dict[str, Cohort]) -> None:
    retrospective = cohorts["retrospective"]
    assert len(retrospective) == 240
    counts = dict.fromkeys(registry.SITE_CODES, 0)
    for record in retrospective.records:
        counts[record.site] += 1
    assert sum(counts.values()) == 240
    assert counts["E"] < counts["A"]


def test_event_counts_are_exact(cohorts: dict[str, Cohort]) -> None:
    retrospective = cohorts["retrospective"]
    declared = round(
        registry.RETROSPECTIVE_EVENTS * len(retrospective) / registry.RETROSPECTIVE_PATIENTS
    )
    assert int(retrospective.labels.sum()) == declared


def test_modality_availability_matches_table_one(cohorts: dict[str, Cohort]) -> None:
    availability = cohorts["retrospective"].modality_availability()
    for modality, expected in registry.MODALITY_AVAILABILITY.items():
        assert availability[modality] == pytest.approx(expected, abs=0.01)


def test_every_record_observes_at_least_one_layer(cohorts: dict[str, Cohort]) -> None:
    assert all(record.observed for record in cohorts["retrospective"].records)


def test_transcriptome_and_deconvolution_share_the_source_assay(cohorts: dict[str, Cohort]) -> None:
    for record in cohorts["retrospective"].records:
        assert (registry.TRANSCRIPTOME in record.observed_set) == (
            registry.DECONVOLUTION in record.observed_set
        )


def test_programme_effect_sizes_are_held(cohorts: dict[str, Cohort]) -> None:
    retrospective = cohorts["retrospective"]
    scores = np.stack([record.programme_scores for record in retrospective.records], axis=0)
    labels = retrospective.labels
    for index, programme in enumerate(registry.PROGRAMMES):
        difference = (
            scores[labels == 1, index].mean() - scores[labels == 0, index].mean()
        ) / scores[:, index].std()
        assert difference == pytest.approx(registry.PROGRAMME_EFFECT_SD[programme], abs=1e-3)


def test_split_sizes_are_exact(retrospective: Cohort) -> None:
    assignment = stratified_patient_split(retrospective, seed=11)
    counts = {name: len(members) for name, members in assignment.as_dict().items()}
    assert counts == {"development": 168, "internal_validation": 36, "retrospective_test": 36}


def test_split_is_patient_disjoint_and_stratified(retrospective: Cohort) -> None:
    assignment = stratified_patient_split(retrospective, seed=11)
    report = leakage_report(retrospective, assignment)
    assert report["duplicated"] == 0.0
    assert report["unassigned"] == 0.0
    assert report["prevalence_deviation"] <= 0.05


def test_scaled_portion_sizes_sum_to_the_cohort() -> None:
    for patients in (240, 4712, 1000):
        assert sum(scaled_portion_sizes(patients)) == patients


def test_variance_stabilisation_is_monotone() -> None:
    raw = np.asarray([[0.0, 1.0, 10.0], [5.0, 5.0, 5.0]])
    transformed = variance_stabilise(raw)
    assert np.all(np.diff(transformed[0]) > 0.0)
    assert np.allclose(transformed[1], transformed[1][0])


def test_preprocessing_statistics_are_fitted_on_the_training_split_only(
    portions: dict[str, Cohort], retrospective: Cohort
) -> None:
    training = tuple(portions["development"].records)
    statistics = fit_preprocessing(training, site_index(portions["development"]))
    reference = fit_preprocessing(tuple(retrospective.records), site_index(retrospective))
    assert not np.allclose(statistics.gene_mean, reference.gene_mean)
    assert (
        statistics.gene_mean.shape[0]
        == portions["development"].records[0].layer(registry.TRANSCRIPTOME).shape[0]
    )


def test_methylation_is_standardised_per_site(portions: dict[str, Cohort]) -> None:
    development = portions["development"]
    statistics = fit_preprocessing(tuple(development.records), site_index(development))
    for site in statistics.methylation_mean:
        member = [record for record in development.records if record.site == site]
        if not member:
            continue
        values = np.stack(
            [
                transform_layer(record, registry.METHYLATION, statistics)
                for record in member
                if registry.METHYLATION in record.observed_set
            ],
            axis=0,
        )
        if values.shape[0] >= 2:
            assert abs(float(values.mean())) < 1e-6


def test_deconvolution_recovers_the_programme_blocks(cohorts: dict[str, Cohort]) -> None:
    retrospective = cohorts["retrospective"]
    markers = PROGRAMME_MARKERS(48)
    measured = [
        record for record in retrospective.records if registry.TRANSCRIPTOME in record.observed_set
    ]
    expression = np.stack([record.layers[registry.TRANSCRIPTOME] for record in measured], axis=0)
    scores = standardise_scores(programme_scores(expression, markers))
    declared = np.stack([record.programme_scores for record in measured], axis=0)
    correlations = [
        float(np.corrcoef(scores[:, index], declared[:, index])[0, 1]) for index in range(3)
    ]
    assert all(value > 0.2 for value in correlations), correlations


def test_raw_dimensions_match_the_registry() -> None:
    widths = raw_dimensions()
    assert widths == dict(registry.RAW_DIMENSIONS)
    assert sum(widths.values()) == registry.TOKENS_RAW_PROPORTIONAL


def test_generator_is_deterministic() -> None:
    parameters = SyntheticCohortParameters(
        retrospective_patients=120,
        prospective_patients=24,
        external_patients=30,
        genes=16,
        driver_genes=8,
        copy_number_segments=8,
        methylation_probes=8,
        deconvolution_features=6,
    )
    first = generate_cohort(parameters)["retrospective"]
    second = generate_cohort(parameters)["retrospective"]
    shared = [
        modality
        for modality in first.records[0].observed
        if modality in second.records[0].observed_set
    ]
    assert shared
    for modality in shared:
        assert np.allclose(first.records[0].layers[modality], second.records[0].layers[modality])
    assert first.labels.tolist() == second.labels.tolist()


def test_split_cohort_materialises_every_portion(retrospective: Cohort) -> None:
    assignment = stratified_patient_split(retrospective, seed=11)
    portions = split_cohort(retrospective, assignment)
    total = sum(len(portion) for portion in portions.values())
    assert total == len(retrospective)
