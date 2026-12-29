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


def test_public_source_registry_matches_manuscript_totals() -> None:
    from fm_morph.data.public_cohorts import (
        SOURCE_ACCESSIONS,
        SOURCE_COLLECTIONS,
        accession_record_sums,
        collection_totals,
    )

    totals = collection_totals()
    retrospective = sum(
        collection.records
        for collection in SOURCE_COLLECTIONS
        if collection.cohort == "retrospective"
    )
    external = sum(
        collection.records for collection in SOURCE_COLLECTIONS if collection.cohort == "external"
    )
    assert retrospective == registry.RETROSPECTIVE_PATIENTS == 4712
    assert external == registry.EXTERNAL_PATIENTS == 1084
    assert totals["collection_1"] == 1284
    assert totals["collection_5"] == 550
    sums = accession_record_sums()
    for key in ("collection_1", "collection_5", "external_F", "external_G", "external_H"):
        assert sums[key] == totals[key]
    by_accession = {entry.accession: entry.records for entry in SOURCE_ACCESSIONS}
    assert by_accession["JAVELIN Renal 101"] == 442
    assert by_accession["GSE53000"] == 9
    for accession in (
        "GSE14994",
        "GSE95239",
        "GSE11024",
        "GSE14762",
        "GSE2109",
        "GSE29609",
        "GSE12606",
    ):
        assert accession in by_accession


def test_public_eligibility_and_outcome_rules() -> None:
    import datetime as dt

    from fm_morph.data.public_cohorts import CuratedRecord, classify_outcome, is_eligible

    base = {
        "patient_id": "P1",
        "accession": "GSE14994",
        "collection": "collection_1",
        "index_date": dt.date(2020, 1, 1),
        "regimen": registry.IO_TKI,
        "specimen_date": dt.date(2019, 12, 1),
        "observed": (registry.TRANSCRIPTOME,),
        "response_first": "PD",
        "response_second": "PD",
        "discontinuation_reason": "inefficacy",
        "discontinuation_date": dt.date(2020, 3, 1),
    }
    eligible = CuratedRecord(**base)  # type: ignore[arg-type]
    assert is_eligible(eligible)
    assert classify_outcome(eligible)["label"] == 1
    stable = CuratedRecord(**{**base, "response_first": "SD", "response_second": "SD"})  # type: ignore[arg-type]
    assert classify_outcome(stable)["label"] == 1
    shrink = CuratedRecord(
        **{**base, "response_first": "SD", "response_second": "PR", "subsequent_shrinkage": True}
    )  # type: ignore[arg-type]
    assert classify_outcome(shrink)["label"] == 0
    toxicity = CuratedRecord(**{**base, "discontinuation_reason": "toxicity"})  # type: ignore[arg-type]
    outcome = classify_outcome(toxicity)
    assert outcome["label"] == 0
    assert outcome["toxicity_discontinuation"] is True
    unknown_late = CuratedRecord(
        **{
            **base,
            "discontinuation_reason": "",
            "discontinuation_date": dt.date(2021, 1, 1),
        }
    )  # type: ignore[arg-type]
    assert classify_outcome(unknown_late)["label"] == 0
    assert not is_eligible(CuratedRecord(**{**base, "single_agent_first_line": True}))  # type: ignore[arg-type]
    assert not is_eligible(CuratedRecord(**{**base, "follow_up_months": 2.0}))  # type: ignore[arg-type]
    assert not is_eligible(CuratedRecord(**{**base, "specimen_date": dt.date(2020, 2, 1)}))  # type: ignore[arg-type]


def test_derived_cohort_round_trip(tmp_path: object, retrospective: Cohort) -> None:
    import pathlib

    from fm_morph.data.public_cohorts import read_derived_cohorts, write_derived_cohorts

    directory = pathlib.Path(str(tmp_path))
    subset = Cohort("retrospective", retrospective.records[:12])
    manifest = write_derived_cohorts({"retrospective": subset}, directory)
    assert manifest["format"] == "fm-morph-derived-v1"
    loaded = read_derived_cohorts(directory)["retrospective"]
    assert len(loaded) == len(subset)
    assert loaded.labels.tolist() == subset.labels.tolist()
    for original, restored in zip(subset.records, loaded.records):
        assert restored.patient_id == original.patient_id
        assert restored.observed == original.observed
        assert np.allclose(restored.programme_scores, original.programme_scores)
        for modality in original.observed:
            assert np.allclose(restored.layers[modality], original.layers[modality])


def test_assemble_public_cohort_from_curated_tables(tmp_path: object) -> None:
    import pathlib

    from fm_morph.data.public_cohorts import assemble_public_cohort

    directory = pathlib.Path(str(tmp_path))
    header = [
        "patient_id",
        "accession",
        "collection",
        "index_date",
        "regimen",
        "histology",
        "metastatic",
        "first_line",
        "prior_systemic_therapy",
        "single_agent_first_line",
        "follow_up_months",
        "specimen_date",
        "assay_qc_passed",
        "response_first",
        "response_second",
        "subsequent_shrinkage",
        "discontinuation_reason",
        "discontinuation_date",
        "imdc",
        "sarcomatoid",
        "metastatic_sites",
        "prior_nephrectomy",
        "observed",
    ]
    rows = [
        [
            "P1",
            "GSE14994",
            "collection_1",
            "2020-01-01",
            registry.IO_TKI,
            "clear_cell_renal_cell_carcinoma",
            "true",
            "true",
            "false",
            "false",
            "12",
            "2019-12-01",
            "true",
            "PD",
            "PD",
            "false",
            "inefficacy",
            "2020-03-01",
            "intermediate",
            "false",
            "2",
            "false",
            f"{registry.TRANSCRIPTOME};{registry.DRIVER_PANEL}",
        ],
        [
            "P2",
            "GSE14994",
            "collection_1",
            "2020-01-01",
            registry.IO_IO,
            "clear_cell_renal_cell_carcinoma",
            "true",
            "true",
            "false",
            "true",
            "12",
            "2019-12-01",
            "true",
            "PD",
            "PD",
            "false",
            "inefficacy",
            "2020-03-01",
            "intermediate",
            "false",
            "2",
            "false",
            registry.TRANSCRIPTOME,
        ],
    ]
    metadata = directory / "metadata.csv"
    metadata.write_text(
        ",".join(header) + "\n" + "\n".join(",".join(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    features = directory / "features.npz"
    np.savez(
        features,
        transcriptome=np.asarray([[0.5, 0.1], [9.0, 9.0]]),
        driver_panel=np.asarray([[1.0, 0.0], [0.0, 0.0]]),
        programme_scores=np.asarray([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]]),
    )
    cohort = assemble_public_cohort(metadata, features, "retrospective")
    assert len(cohort) == 1
    record = cohort.records[0]
    assert record.patient_id == "P1"
    assert record.label == 1
    assert record.site == "A"
    assert record.observed == (registry.TRANSCRIPTOME, registry.DRIVER_PANEL)
    assert np.allclose(record.layers[registry.TRANSCRIPTOME], np.asarray([0.5, 0.1]))
    assert np.allclose(record.programme_scores, np.asarray([0.1, 0.2, 0.3]))
