"""Training command.

Ref: Algorithm 1 and Sec. 4.9.
"""

from __future__ import annotations

import argparse
import pathlib
from collections.abc import Sequence

from fm_morph.cli.pipeline import cohort_summary, prepare, torch_device
from fm_morph.evaluation.reporting import (
    provenance_block,
    render_mapping,
    render_table,
    write_report,
)
from fm_morph.models.variants import build_model
from fm_morph.training.trainer import Trainer, run_training
from fm_morph.utils.config import load_config
from fm_morph.utils.logging import get_logger
from fm_morph.utils.seed import derive_seed, set_seed

LOGGER = get_logger("cli.train")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="train FM-MORPH on the configured cohort")
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, default=None)
    parser.add_argument("--variant", default="full")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--override", action="append", default=[])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    namespace = build_parser().parse_args(argv)
    config = load_config(namespace.config, tuple(namespace.override))
    device = torch_device(config.device)
    output = namespace.output or pathlib.Path("reports") / f"train_{config.name}.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    run_root = pathlib.Path("runs") / config.name
    prepared = prepare(config, config.device)
    sections = [
        provenance_block(
            config.name,
            config.seed,
            "synthetic testbed",
            {
                "variant": namespace.variant,
                "device": str(device),
                "runs": namespace.runs,
            },
        ),
        render_mapping("cohorts", cohort_summary(prepared)),
    ]
    run_reports: list[dict[str, object]] = []
    for run_index in range(max(1, namespace.runs)):
        seed = derive_seed(config.seed, run_index)
        set_seed(seed, config.deterministic)
        model = build_model(config, namespace.variant)
        if config.model.pretrained_checkpoint:
            model.load_backbone_checkpoint(config.model.pretrained_checkpoint)
        model.to(device)
        trainer = Trainer(
            model,
            prepared.loaders["development"],
            prepared.loaders["internal_validation"],
            config.train,
            device,
            seed,
        )
        directory = (
            run_root if namespace.runs == 1 else run_root.with_name(f"{config.name}_run{run_index}")
        )
        history, report = run_training(model, trainer, config.train, directory)
        run_reports.append(
            {"run": run_index, "seed": seed, "best_epoch": history.best_epoch, **report}
        )
        LOGGER.info(
            "run %d finished: epochs=%d validation_auroc=%.4f",
            run_index,
            len(history.epochs),
            report["validation_auroc"],
        )
    sections.append(render_table("runs", run_reports))
    path = write_report(output.parent, output.name, sections)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
