"""Shared pipeline: cohort construction, splitting, loaders and model assembly.

Ref: Sec. 4.1-4.3, Sec. 4.9.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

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
from fm_morph.data.splitting import (
    SplitAssignment,
    split_cohort,
    stratified_patient_split,
)
from fm_morph.data.synthetic import SyntheticCohortParameters, generate_cohort
from fm_morph.evaluation.robustness import drop_modality
from fm_morph.models.fm_morph import FMMorph, FMMorphConfig
from fm_morph.models.variants import build_model, build_model_config
from fm_morph.utils.config import ExperimentConfig


@dataclass
class PreparedCohorts:
    """Everything the commands need, built once from a configuration."""

    cohorts: dict[str, Cohort]
    split: SplitAssignment
    portions: dict[str, Cohort]
    statistics: PreprocessingStatistics
    widths: dict[str, int]
    loaders: dict[str, DataLoader[dict[str, object]]]
    model_config: FMMorphConfig

    def cohort(self, name: str) -> Cohort:
        return self.cohorts[name]


def build_cohorts(config: ExperimentConfig) -> dict[str, Cohort]:
    """Load the configured cohorts: derived public data or the synthetic testbed."""
    if config.data.cohort_source == "public":
        if not config.data.derived_dir:
            raise ValueError(
                "data.cohort_source=public requires data.derived_dir pointing at the "
                "derived feature matrices and labels written by "
                "data.public_cohorts.write_derived_cohorts"
            )
        from fm_morph.data.public_cohorts import read_derived_cohorts

        cohorts = read_derived_cohorts(pathlib.Path(config.data.derived_dir))
    elif config.data.cohort_source == "synthetic":
        parameters = SyntheticCohortParameters(
            seed=config.seed,
            retrospective_patients=config.data.synthetic_patients,
            external_patients=config.data.external_patients,
            genes=config.data.expression_genes,
            driver_genes=config.data.driver_genes,
            copy_number_segments=config.data.copy_number_segments,
            copy_number_states=config.data.copy_number_states,
            methylation_probes=config.data.methylation_probes,
            deconvolution_features=config.data.deconvolution_features,
        )
        cohorts = generate_cohort(parameters)
    else:
        raise ValueError(f"unknown cohort_source {config.data.cohort_source!r}")
    if config.data.drop_modalities:
        cohorts = {
            name: drop_modality(cohort, config.data.drop_modalities)
            for name, cohort in cohorts.items()
        }
    return cohorts


def build_loaders(
    portion: Cohort,
    statistics: PreprocessingStatistics,
    widths: dict[str, int],
    batch_size: int,
    shuffle: bool,
    drop_last: bool = False,
) -> DataLoader[dict[str, object]]:
    dataset = MultiOmicsDataset(portion, statistics, widths)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_records,
        drop_last=drop_last,
    )


def prepare(config: ExperimentConfig, device: str = "cpu") -> PreparedCohorts:
    """Build the cohorts, the split, the frozen statistics and the loaders."""
    del device
    cohorts = build_cohorts(config)
    retrospective = cohorts["retrospective"]
    split = stratified_patient_split(retrospective, seed=config.data.split_seed)
    portions = split_cohort(retrospective, split)
    statistics = fit_preprocessing(
        tuple(portions["development"].records), site_index(portions["development"])
    )
    widths = feature_widths(retrospective)
    loaders = {
        "development": build_loaders(
            portions["development"], statistics, widths, config.train.batch_size, True, True
        ),
        "internal_validation": build_loaders(
            portions["internal_validation"], statistics, widths, config.train.batch_size, False
        ),
        "retrospective_test": build_loaders(
            portions["retrospective_test"], statistics, widths, config.train.batch_size, False
        ),
        "independent_external": build_loaders(
            cohorts["external"], statistics, widths, config.train.batch_size, False
        ),
    }
    return PreparedCohorts(
        cohorts=cohorts,
        split=split,
        portions=portions,
        statistics=statistics,
        widths=widths,
        loaders=loaders,
        model_config=build_model_config(config),
    )


def build_trained_model(
    config: ExperimentConfig,
    prepared: PreparedCohorts,
    variant: str = "full",
    device: str = "cpu",
    checkpoint: pathlib.Path | None = None,
) -> tuple[FMMorph, dict[str, object]]:
    """Assemble the model, optionally loading a checkpoint, and report the setup."""
    model = build_model(config, variant)
    if config.model.pretrained_checkpoint:
        loaded = model.load_backbone_checkpoint(config.model.pretrained_checkpoint)
    else:
        loaded = {"path": "", "loaded_keys": 0, "missing_keys": 0, "unexpected_keys": 0}
    if checkpoint is not None and checkpoint.exists():
        from fm_morph.training.checkpoint import load_checkpoint

        state = load_checkpoint(checkpoint, map_location=device)
        model.load_state_dict(state.model_state)
        restored = {"epoch": float(state.epoch), "seed": float(state.seed)}
    else:
        restored = {}
    model.to(device)
    return model, {"backbone_checkpoint": loaded, **restored}


def torch_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def cohort_summary(prepared: PreparedCohorts) -> dict[str, object]:
    """Population, prevalence and availability per cohort, for the reports."""
    summary: dict[str, object] = {}
    for name, cohort in prepared.cohorts.items():
        summary[name] = {
            "patients": len(cohort),
            "prevalence": cohort.prevalence,
        }
    summary["split"] = {name: len(members) for name, members in prepared.split.as_dict().items()}
    return summary
