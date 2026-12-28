"""Shared fixtures for the test suite.

The cohort fixtures are deliberately small so the suite runs on a laptop; the
smoke configuration is the one the tests exercise the pipeline with.
"""

from __future__ import annotations

import pathlib

import pytest
import torch
from torch.utils.data import DataLoader

from fm_morph.data.dataset import MultiOmicsDataset, collate_records
from fm_morph.data.preprocessing import (
    PreprocessingStatistics,
    feature_widths,
    fit_preprocessing,
    site_index,
)
from fm_morph.data.schema import Cohort
from fm_morph.data.splitting import split_cohort, stratified_patient_split
from fm_morph.data.synthetic import SyntheticCohortParameters, generate_cohort
from fm_morph.models.fm_morph import FMMorph, FMMorphConfig

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parent.parent
SMOKE_CONFIG = REPOSITORY_ROOT / "configs" / "experiment" / "_smoke.yaml"


@pytest.fixture(scope="session")
def parameter_set() -> SyntheticCohortParameters:
    return SyntheticCohortParameters(
        seed=11,
        retrospective_patients=240,
        prospective_patients=60,
        external_patients=80,
        genes=48,
        driver_genes=32,
        copy_number_segments=24,
        methylation_probes=16,
        deconvolution_features=12,
    )


@pytest.fixture(scope="session")
def cohorts(parameter_set: SyntheticCohortParameters) -> dict[str, Cohort]:
    return generate_cohort(parameter_set)


@pytest.fixture(scope="session")
def retrospective(cohorts: dict[str, Cohort]) -> Cohort:
    return cohorts["retrospective"]


@pytest.fixture(scope="session")
def portions(retrospective: Cohort) -> dict[str, Cohort]:
    assignment = stratified_patient_split(retrospective, seed=11)
    return split_cohort(retrospective, assignment)


@pytest.fixture(scope="session")
def statistics(portions: dict[str, Cohort]) -> PreprocessingStatistics:
    return fit_preprocessing(
        tuple(portions["development"].records), site_index(portions["development"])
    )


@pytest.fixture(scope="session")
def widths(retrospective: Cohort) -> dict[str, int]:
    return feature_widths(retrospective)


@pytest.fixture(scope="session")
def model_config(widths: dict[str, int]) -> FMMorphConfig:
    return FMMorphConfig(
        widths=widths,
        hidden_dim=24,
        backbone_layers=2,
        heads=4,
        ffn_dim=48,
        dropout=0.0,
        token_scale=0.05,
    )


@pytest.fixture(scope="session")
def model(model_config: FMMorphConfig) -> FMMorph:
    torch.manual_seed(0)
    return FMMorph(model_config)


@pytest.fixture(scope="session")
def loaders(
    portions: dict[str, Cohort], statistics: PreprocessingStatistics, widths: dict[str, int]
) -> dict[str, DataLoader[dict[str, object]]]:
    def build(
        portion: Cohort, shuffle: bool, drop_last: bool = False
    ) -> DataLoader[dict[str, object]]:
        return DataLoader(
            MultiOmicsDataset(portion, statistics, widths),
            batch_size=16,
            shuffle=shuffle,
            collate_fn=collate_records,
            drop_last=drop_last,
        )

    return {
        "development": build(portions["development"], True, True),
        "internal_validation": build(portions["internal_validation"], False),
        "retrospective_test": build(portions["retrospective_test"], False),
    }


@pytest.fixture(scope="session")
def batch(loaders: dict[str, DataLoader[dict[str, object]]]) -> object:
    return next(iter(loaders["development"]))
