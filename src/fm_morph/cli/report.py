"""Reproducibility report command.

Emits the run configuration, the parameter budget, the tokenisation geometry and
the arithmetic identities of the reported tables, including the two residuals
where a table does not close. All of it goes to plain text.

Ref: Sec. 4.14 and the tables of the Results.
"""

from __future__ import annotations

import argparse
import pathlib
from collections.abc import Sequence

from fm_morph.cli.pipeline import cohort_summary, prepare, torch_device
from fm_morph.evaluation import paper_tables
from fm_morph.evaluation.reporting import render_mapping, render_table, write_report
from fm_morph.models.variants import build_model_config
from fm_morph.utils.config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="emit the reproducibility report")
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument(
        "--output", type=pathlib.Path, default=pathlib.Path("reports/reproducibility.txt")
    )
    parser.add_argument("--override", action="append", default=[])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    namespace = build_parser().parse_args(argv)
    config = load_config(namespace.config, tuple(namespace.override))
    prepared = prepare(config, config.device)
    model_config = build_model_config(config)
    device = torch_device(config.device)

    sections = [
        render_mapping(
            "run configuration",
            {
                "experiment": config.name,
                "seed": float(config.seed),
                "device": str(device),
                "deterministic": float(config.deterministic),
                "bootstrap_resamples": float(config.bootstrap_resamples),
                "batch_size": float(config.train.batch_size),
                "grad_accumulation": float(config.train.grad_accumulation),
                "world_size": float(config.train.world_size),
                "effective_batch": float(
                    config.train.batch_size
                    * config.train.grad_accumulation
                    * config.train.world_size
                ),
                "epochs": float(config.train.epochs),
                "learning_rate": config.train.learning_rate,
                "weight_decay": config.train.weight_decay,
                "warmup_fraction": config.train.warmup_fraction,
                "scheduler": config.train.scheduler,
                "precision": config.train.precision,
                "grad_clip": config.train.grad_clip,
                "early_stopping_patience": float(config.train.early_stopping_patience),
                "lambda_reconstruction": config.train.lambda_reconstruction,
                "lambda_agreement": config.train.lambda_agreement,
                "abstention_threshold": config.train.abstention_threshold,
                "runs": float(config.train.runs),
            },
        ),
        render_mapping(
            "architecture",
            {
                "hidden_dim": float(model_config.hidden_dim),
                "backbone_layers": float(model_config.backbone_layers),
                "attention_heads": float(model_config.heads),
                "ffn_dim": float(model_config.ffn_dim),
                "dropout": model_config.dropout,
                "tokenisation": model_config.tokenisation,
                "fusion": model_config.fusion,
                "reliability": model_config.reliability,
                "core_modality": model_config.core_modality,
                "trainable_blocks": float(model_config.trainable_blocks),
            },
        ),
        render_table(
            "cohort size",
            [
                {
                    "cohort": name,
                    "patients": float(value["patients"]),
                    "prevalence": float(value["prevalence"]),
                }
                for name, value in cohort_summary(prepared).items()
                if isinstance(value, dict) and "patients" in value
            ],
        ),
        render_mapping("tokenisation totals", paper_tables.tokenisation_totals()),
        render_table("ablation change", paper_tables.ablation_change_table()),
        render_mapping(
            "interaction ratio",
            dict(paper_tables.interaction_ratio()),
        ),
        render_mapping(
            "run dispersion",
            dict(paper_tables.run_dispersion_arithmetic()),
        ),
        render_mapping("cost reductions", dict(paper_tables.cost_reductions())),
        render_mapping(
            "abstention sweep monotonicity",
            {k: float(v) for k, v in paper_tables.abstention_monotonicity().items()},
        ),
        render_mapping(
            "modality removal monotonicity",
            {k: float(v) for k, v in paper_tables.modality_removal_monotonicity().items()},
        ),
        render_mapping(
            "stratum event-rate ordering",
            {k: float(v) for k, v in paper_tables.stratum_event_rate_ordering().items()},
        ),
        render_table("scaling arithmetic", paper_tables.scaling_gain_arithmetic()),
        render_mapping(
            "decision-curve increments",
            dict(paper_tables.decision_curve_increments()),
        ),
        render_mapping(
            "primary criterion",
            {k: float(v) for k, v in paper_tables.calibration_slope_criterion().items()},
        ),
        render_mapping(
            "residual: operating-point prevalence",
            dict(paper_tables.operating_point_implied_prevalence()),
        ),
        render_mapping(
            "residual: phenotype prevalence",
            dict(paper_tables.phenotype_prevalence_consistency()),
        ),
        render_mapping(
            "baseline stage deltas",
            paper_tables.baseline_stage_deltas(),
        ),
    ]
    path = write_report(namespace.output.parent, namespace.output.name, sections)
    print(f"wrote {path}")
    return 0


__all__ = ["build_parser", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
