"""Evaluation command.

Scores every cohort of the testbed and emits the analysis stack of the
manuscript: discrimination with bootstrap intervals, calibration, decision
curves, subgroups and error slices, the refractory phenotype and its regimen
invariance, the abstention sweep, the modality-removal and assay-degradation
probes, the scaling curve, the reader study, the cost table and the parameter
budget.

Every number it prints is a testbed measurement. The cohort-level values of the
manuscript require the private multi-centre cohort and are reported as blocked
in verification_report.json.

Ref: Sec. 2.2-2.12 and Sec. 4.10-4.13.
"""

from __future__ import annotations

import argparse
import pathlib
from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from fm_morph import registry
from fm_morph.cli.pipeline import (
    PreparedCohorts,
    build_loaders,
    build_trained_model,
    cohort_summary,
    prepare,
    torch_device,
)
from fm_morph.data.dataset import ModalityBatch
from fm_morph.evaluation.baselines import fit_and_score_baselines
from fm_morph.evaluation.calibration_report import calibration_diagnostics
from fm_morph.evaluation.cost import cost_row, latency_measurement, trainable_fraction
from fm_morph.evaluation.decision_curve import decision_table
from fm_morph.evaluation.operating import apply_frozen_point, freeze_operating_point
from fm_morph.evaluation.phenotype import (
    combined_phenotype_prevalence,
    programme_attribution,
    regimen_invariance,
    stratum_table,
)
from fm_morph.evaluation.predict import abstention_report, score_with_attribution
from fm_morph.evaluation.reader_study import pooled_reader_agreement, reader_study
from fm_morph.evaluation.reporting import (
    provenance_block,
    render_mapping,
    render_table,
    write_report,
)
from fm_morph.evaluation.robustness import (
    assay_noise_sweep,
    degrade_measurements,
    modality_removal_sweep,
    remove_modalities,
    summarise_scores,
)
from fm_morph.evaluation.scaling import nested_fraction_cohort
from fm_morph.evaluation.subgroups import error_slices, hazardous_collapse, subgroup_table
from fm_morph.metrics.bootstrap import bootstrap_ci
from fm_morph.metrics.discrimination import area_under_roc
from fm_morph.metrics.heterogeneity import heterogeneity_i_squared
from fm_morph.models.variants import build_model
from fm_morph.training.loops import Scores, score_split
from fm_morph.training.trainer import Trainer, run_training
from fm_morph.utils.config import ExperimentConfig, load_config
from fm_morph.utils.logging import get_logger
from fm_morph.utils.seed import set_seed

LOGGER = get_logger("cli.evaluate")

ABSTENTION_SWEEP = (0.00, 0.20, 0.35, 0.50)
REMOVAL_SWEEP = (0.00, 0.20, 0.40)
NOISE_SWEEP = (("noise_5pct", 0.05, 1.0), ("noise_15pct", 0.15, 1.0), ("depth_50pct", 0.0, 0.5))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="evaluate FM-MORPH on the configured cohort")
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint", type=pathlib.Path, default=None)
    parser.add_argument("--output", type=pathlib.Path, default=None)
    parser.add_argument("--resamples", type=int, default=0)
    parser.add_argument("--override", action="append", default=[])
    return parser


def site_effects(scores: Scores, seed: int, resamples: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-site AUROC and its bootstrap variance."""
    effects: list[float] = []
    variances: list[float] = []
    for code in sorted(set(scores.sites.tolist())):
        mask = scores.sites == code
        labels = scores.label[mask]
        values = scores.probability[mask]
        if labels.shape[0] == 0 or len(set(labels.tolist())) < 2:
            continue
        effects.append(area_under_roc(labels, values))
        rng = np.random.default_rng(seed)
        draws = [
            area_under_roc(labels[draw], values[draw])
            for draw in (
                rng.integers(0, labels.shape[0], labels.shape[0])
                for _ in range(max(50, resamples // 4))
            )
        ]
        variances.append(float(np.var(draws, ddof=1)))
    return np.asarray(effects), np.asarray(variances)


def first_batch(loader: DataLoader[dict[str, object]]) -> ModalityBatch:
    batch = next(iter(loader))
    if not isinstance(batch, ModalityBatch):
        raise TypeError("loader did not yield a modality batch")
    return batch


def _discrimination_sections(
    model: torch.nn.Module,
    prepared: PreparedCohorts,
    resamples: int,
    device: torch.device,
) -> tuple[list[str], dict[str, Scores]]:
    rows: list[dict[str, object]] = []
    scores_by_cohort: dict[str, Scores] = {}
    for name, loader in prepared.loaders.items():
        scores = score_split(model, loader, device)
        scores_by_cohort[name] = scores

        def statistic(index: np.ndarray, current: Scores = scores) -> float:
            return area_under_roc(current.label[index], current.probability[index])

        interval = bootstrap_ci(statistic, scores.sites, resamples=max(50, resamples))
        rows.append(
            {
                "cohort": name,
                "patients": float(scores.label.shape[0]),
                "events": float(scores.label.sum()),
                "auroc": area_under_roc(scores.label, scores.probability),
                "ci_lower": interval[0],
                "ci_upper": interval[1],
                "abstention_rate": float(scores.abstain.mean()),
            }
        )
    return [render_table("discrimination by cohort", rows)], scores_by_cohort


def _scaling_rows(
    config: ExperimentConfig,
    prepared: PreparedCohorts,
    device: torch.device,
    external: Scores,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for fraction in registry.SCALING_FRACTIONS:
        subset = nested_fraction_cohort(prepared.portions["development"], fraction, config.seed)
        if len(subset) == 0:
            continue
        loader = build_loaders(
            subset, prepared.statistics, prepared.widths, config.train.batch_size, True, True
        )
        model = build_model(config)
        trainer = Trainer(
            model,
            loader,
            prepared.loaders["internal_validation"],
            config.train,
            device,
            config.seed,
        )
        trainer.prepare()
        trainer.fit()
        scored = trainer.score(prepared.loaders["independent_external"])
        rows.append(
            {
                "fraction": fraction,
                "patients": float(len(subset)),
                "auroc": area_under_roc(scored.label, scored.probability),
                "comparator_auroc": area_under_roc(external.label, external.probability),
            }
        )
    return rows


def _reader_rows(scores: Scores, resamples: int) -> list[dict[str, object]]:
    rng = np.random.default_rng(0)
    labels = scores.label
    readers = [
        np.clip(
            scores.probability + rng.normal(0.0, 0.08 + 0.03 * index, size=labels.shape[0]),
            1e-4,
            1 - 1e-4,
        )
        for index in range(len(registry.READER_AUROCS))
    ]
    agreement = pooled_reader_agreement([(values >= 0.5).astype(int) for values in readers])
    comparison = reader_study(labels, readers, scores.probability, scores.sites)
    rows: list[dict[str, object]] = [
        {
            "arm": f"reader_{index + 1}",
            "auroc": area_under_roc(labels, values),
            "reported_auroc": registry.READER_AUROCS[index],
        }
        for index, values in enumerate(readers)
    ]
    rows.extend(
        [
            {
                "arm": "clinician_alone",
                "auroc": comparison["clinician_alone_auroc"],
                "reported_auroc": registry.CLINICIAN_ALONE_AUROC,
            },
            {
                "arm": "model_alone",
                "auroc": comparison["model_alone_auroc"],
                "reported_auroc": registry.MODEL_ALONE_AUROC,
            },
            {
                "arm": "clinician_with_model",
                "auroc": comparison["clinician_with_model_auroc"],
                "reported_auroc": registry.CLINICIAN_WITH_MODEL_AUROC,
            },
            {
                "arm": "cohens_kappa",
                "auroc": agreement["kappa"],
                "reported_auroc": registry.READER_KAPPA,
            },
        ]
    )
    del resamples
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    namespace = build_parser().parse_args(argv)
    config = load_config(namespace.config, tuple(namespace.override))
    device = torch_device(config.device)
    resamples = namespace.resamples or config.bootstrap_resamples
    output = namespace.output or pathlib.Path("reports") / f"evaluate_{config.name}.txt"
    output.parent.mkdir(parents=True, exist_ok=True)

    prepared = prepare(config, config.device)
    set_seed(config.seed, config.deterministic)
    model, restored = build_trained_model(
        config, prepared, "full", config.device, namespace.checkpoint
    )
    training_report: dict[str, float | str] = {}
    if namespace.checkpoint is None or not namespace.checkpoint.exists():
        trainer = Trainer(
            model,
            prepared.loaders["development"],
            prepared.loaders["internal_validation"],
            config.train,
            device,
            config.seed,
        )
        _, training_report = run_training(
            model, trainer, config.train, pathlib.Path("runs") / f"{config.name}_eval"
        )
    model.eval()

    sections = [
        provenance_block(
            config.name,
            config.seed,
            "synthetic testbed",
            {
                "checkpoint": str(namespace.checkpoint) if namespace.checkpoint else "trained here",
                "device": str(device),
                "resamples": float(resamples),
            },
        ),
        render_mapping(
            "cohort size",
            {
                name: value
                for name, value in cohort_summary(prepared).items()
                if isinstance(value, dict) and "patients" in value
            },
        ),
        render_mapping(
            "restoration",
            {key: value for key, value in restored.items() if not isinstance(value, dict)},
        ),
    ]
    if training_report:
        sections.append(
            render_mapping(
                "training",
                {k: v for k, v in training_report.items() if not isinstance(v, str)},
            )
        )

    discrimination_sections, scores_by_cohort = _discrimination_sections(
        model, prepared, resamples, device
    )
    sections.extend(discrimination_sections)

    external = scores_by_cohort["independent_external"]
    internal = scores_by_cohort["internal_validation"]
    frozen = freeze_operating_point(internal)
    sections.append(
        render_mapping(
            "operating point",
            {
                "primary_threshold": frozen.primary_threshold,
                "primary_sensitivity": frozen.primary_sensitivity,
                "primary_specificity": frozen.primary_specificity,
                "harm_aware_threshold": frozen.harm_aware_threshold,
                "harm_aware_sensitivity": frozen.harm_aware_sensitivity,
                "harm_aware_specificity": frozen.harm_aware_specificity,
            },
        )
    )
    sections.append(
        render_mapping("external at the frozen point", apply_frozen_point(external, frozen))
    )

    comparators = fit_and_score_baselines(
        prepared.portions["development"], prepared.cohorts["external"], prepared.statistics
    )
    decision = decision_table(
        external, comparators, comparators["IMDC risk stratum"], registry.DECISION_THRESHOLDS
    )
    sections.append(
        render_table(
            "decision curve (net benefit)",
            [{"strategy": name, **row} for name, row in decision.items()],
        )
    )
    sections.append(
        render_mapping(
            "calibration",
            calibration_diagnostics(external, comparators["Non-foundation concatenation fusion"]),
        )
    )
    sections.append(
        render_table(
            "comparators",
            [
                {"model": name, "auroc": area_under_roc(external.label, values)}
                for name, values in comparators.items()
            ],
        )
    )

    effects, variances = site_effects(external, config.seed, resamples)
    consistency = (
        heterogeneity_i_squared(effects, variances)
        if effects.shape[0] >= 2
        else {"q": 0.0, "i_squared": 0.0}
    )
    sections.append(
        render_mapping(
            "multi-centre consistency",
            {
                "sites_scored": float(effects.shape[0]),
                "site_auroc_min": float(effects.min()) if effects.size else float("nan"),
                "site_auroc_max": float(effects.max()) if effects.size else float("nan"),
                "i_squared": consistency["i_squared"],
                "reported_i_squared": registry.REPORTED_HETEROGENEITY_I2,
            },
        )
    )

    subgroup = subgroup_table(external, prepared.cohorts["external"])
    sections.append(
        render_table("subgroups", [{"subgroup": name, **row} for name, row in subgroup.items()])
    )
    sections.append(
        render_table(
            "error slices",
            [
                {"slice": name, **row}
                for name, row in error_slices(
                    external, prepared.cohorts["external"], frozen.primary_threshold
                ).items()
            ],
        )
    )
    sections.append(
        render_mapping(
            "hazardous collapse",
            {
                "subgroups_below_floor": float(len(hazardous_collapse(subgroup))),
                "usefulness_floor": registry.USEFULNESS_FLOOR,
            },
        )
    )

    sections.append(
        render_table(
            "programme attribution",
            [{"programme": name, **row} for name, row in programme_attribution(external).items()],
        )
    )
    sections.append(
        render_mapping("combined phenotype prevalence", combined_phenotype_prevalence(external))
    )
    sections.append(
        render_table(
            "programme strata",
            [{"stratum": name, **row} for name, row in stratum_table(external).items()],
        )
    )
    sections.append(
        render_mapping(
            "regimen invariance", regimen_invariance(external, prepared.cohorts["external"])
        )
    )

    sections.append(
        render_table(
            "abstention sweep",
            [
                {"threshold": threshold, **abstention_report(external, threshold)}
                for threshold in ABSTENTION_SWEEP
            ],
        )
    )

    removal_scores: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    removal_abstention: dict[float, float] = {}
    for fraction in REMOVAL_SWEEP:
        reduced = remove_modalities(prepared.cohorts["external"], fraction, config.seed)
        loader = build_loaders(
            reduced, prepared.statistics, prepared.widths, config.train.batch_size, False
        )
        scored = score_split(model, loader, device)
        removal_scores[fraction] = (scored.label, scored.probability)
        removal_abstention[fraction] = summarise_scores(scored)["abstention_rate"]
    removal_table = modality_removal_sweep(removal_scores, removal_abstention)
    sections.append(
        render_table(
            "modality removal",
            [
                {
                    "fraction": float(fraction),
                    **row,
                    "reported_auroc": registry.MODALITY_REMOVAL_AUROC[index],
                    "reported_abstention": registry.MODALITY_REMOVAL_ABSTENTION[index],
                }
                for index, (fraction, row) in enumerate(removal_table.items())
            ],
        )
    )
    sections.append(
        render_mapping(
            "minimum viable set",
            {
                "reported_layers": float(registry.MODALITY_MINIMUM_VIABLE_LAYERS),
                "reported_auroc": registry.MODALITY_MINIMUM_VIABLE_AUROC,
                "layers_available": float(len(registry.MODALITIES)),
            },
        )
    )

    baseline_auroc = summarise_scores(external)["auroc"]
    noise_rows: list[dict[str, object]] = []
    for name, noise, depth in NOISE_SWEEP:
        degraded = degrade_measurements(prepared.cohorts["external"], noise, depth, config.seed)
        loader = build_loaders(
            degraded, prepared.statistics, prepared.widths, config.train.batch_size, False
        )
        scored = score_split(model, loader, device)
        row = assay_noise_sweep({name: (scored.label, scored.probability)}, baseline_auroc)[name]
        noise_rows.append({"setting": name, **row})
    sections.append(render_table("assay degradation", noise_rows))

    sections.append(
        render_table("scaling (testbed curve)", _scaling_rows(config, prepared, device, external))
    )
    sections.append(
        render_table("reader study (surrogate readers)", _reader_rows(external, resamples))
    )

    attribution = score_with_attribution(
        model, prepared.loaders["independent_external"], str(device)
    )
    sections.append(
        render_mapping(
            "attribution",
            {
                "records": float(len(attribution)),
                "abstained": float(sum(1 for record in attribution if record.abstained)),
                "top_layer_of_first_record": (
                    attribution[0].ranked_layers[0][0] if attribution else "n/a"
                ),
            },
        )
    )

    latency = latency_measurement(
        model, first_batch(prepared.loaders["independent_external"]), str(device), 20
    )
    cost: dict[str, float | str] = dict(
        cost_row(model, float(latency["median_ms"]), baseline_auroc, "FM-MORPH")
    )
    sections.append(
        render_mapping(
            "cost",
            {
                "parameters": float(cost["params"]),
                "parameters_millions": float(cost["params_millions"]),
                "median_latency_ms": float(cost["latency_ms"]),
                "reported_parameters_millions": float(registry.REPORTED_FULL_PARAMS_M),
                "reported_latency_ms": float(registry.REPORTED_FULL_LATENCY_MS),
            },
        )
    )
    sections.append(
        render_mapping(
            "parameter budget",
            {
                "trainable": trainable_fraction(model)["trainable"],
                "total": trainable_fraction(model)["total"],
                "fraction": trainable_fraction(model)["fraction"],
            },
        )
    )

    path = write_report(output.parent, output.name, sections)
    print(f"wrote {path}")
    return 0


__all__ = ["build_parser", "main", "site_effects"]


if __name__ == "__main__":
    raise SystemExit(main())
