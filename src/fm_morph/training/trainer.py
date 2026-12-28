"""Training driver.

The trainer fixes the reconstruction scale on the development split, fits the
label-free reliability map, then trains the composite objective with early
stopping on the internal validation fold. The seed is stored in every
checkpoint and every resumed run restores it.

Ref: Algorithm 1, Sec. 4.9.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader

from fm_morph import registry
from fm_morph.data.dataset import ModalityBatch
from fm_morph.losses.composite import CompositeLoss
from fm_morph.metrics.discrimination import area_under_roc
from fm_morph.models.fm_morph import FMMorph
from fm_morph.training.checkpoint import CheckpointState, load_checkpoint, save_checkpoint
from fm_morph.training.loops import Scores, evaluate_loss, score_split, train_epoch
from fm_morph.training.optim import build_optimizer
from fm_morph.training.scheduler import build_scheduler
from fm_morph.utils.config import TrainConfig
from fm_morph.utils.seed import set_seed


@dataclass
class TrainHistory:
    """Per-epoch records and the early-stopping outcome."""

    epochs: list[dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    best_metric: float = float("inf")

    def as_dict(self) -> dict[str, object]:
        return {
            "epochs": self.epochs,
            "best_epoch": self.best_epoch,
            "best_metric": self.best_metric,
        }


def _materialise(
    batches: list[ModalityBatch],
) -> list[tuple[dict[str, torch.Tensor], torch.Tensor]]:
    return [(batch.features, batch.mask) for batch in batches]


class Trainer:
    """Owns the optimisation loop and the checkpoint contract."""

    def __init__(
        self,
        model: FMMorph,
        train_loader: DataLoader[dict[str, object]],
        validation_loader: DataLoader[dict[str, object]],
        config: TrainConfig,
        device: torch.device,
        seed: int,
        criterion: CompositeLoss | None = None,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.config = config
        self.device = device
        self.seed = seed
        self.criterion = (
            criterion
            if criterion is not None
            else CompositeLoss(config.lambda_reconstruction, config.lambda_agreement)
        )
        self.optimizer = build_optimizer(model, config.learning_rate, config.weight_decay)
        self.scheduler = build_scheduler(
            self.optimizer,
            total_steps=max(1, len(train_loader) * config.epochs),
            warmup_fraction=config.warmup_fraction,
            kind=config.scheduler,
        )
        self.generator = torch.Generator().manual_seed(seed)

    def prepare(self, batches: int = 8) -> dict[str, float]:
        """Fix the reconstruction scale and fit the label-free reliability map."""
        sample: list[ModalityBatch] = []
        for index, batch in enumerate(self.train_loader):
            sample.append(batch)
            if index + 1 >= batches:
                break
        moved = [batch.to(self.device) for batch in sample]
        scale = self.model.estimate_reconstruction_scale(_materialise(moved), self.generator)
        fitted = self.model.fit_reliability_map(_materialise(moved))
        self._fresh_optimizer()
        return {
            "scale_min": float(scale.min()),
            "scale_max": float(scale.max()),
            **{f"fit_{key}": float(value) for key, value in fitted.items()},
        }

    def _fresh_optimizer(self) -> None:
        self.optimizer = build_optimizer(
            self.model, self.config.learning_rate, self.config.weight_decay
        )
        self.scheduler = build_scheduler(
            self.optimizer,
            total_steps=max(1, len(self.train_loader) * self.config.epochs),
            warmup_fraction=self.config.warmup_fraction,
            kind=self.config.scheduler,
        )

    def fit(self) -> TrainHistory:
        history = TrainHistory()
        patience = 0
        for epoch in range(self.config.epochs):
            train_metrics = train_epoch(
                self.model,
                self.train_loader,
                self.criterion,
                self.optimizer,
                self.scheduler,
                self.device,
                self.config.precision,
                self.config.grad_clip,
                self.config.grad_accumulation,
                self.generator,
            )
            validation = evaluate_loss(
                self.model, self.validation_loader, self.criterion, self.device
            )
            record: dict[str, float] = {
                "epoch": float(epoch),
                "train_total": train_metrics["total"],
                "train_bce": train_metrics["bce"],
                "validation_total": validation["total"],
                "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            }
            history.epochs.append(record)
            if validation["total"] < history.best_metric - 1e-6:
                history.best_metric = validation["total"]
                history.best_epoch = epoch
                patience = 0
            else:
                patience += 1
                if patience >= self.config.early_stopping_patience:
                    break
        return history

    def score(self, loader: DataLoader[dict[str, object]]) -> Scores:
        return score_split(self.model, loader, self.device)

    def validation_auroc(self) -> float:
        scores = self.score(self.validation_loader)
        return area_under_roc(scores.label, scores.probability)

    def checkpoint(self, path: pathlib.Path, history: TrainHistory, epoch: int, step: int) -> str:
        state = CheckpointState(
            model_state=self.model.state_dict(),
            optimiser_state=self.optimizer.state_dict(),
            scheduler_state=self.scheduler.state_dict(),
            epoch=epoch,
            step=step,
            seed=self.seed,
            best_metric=history.best_metric,
            history=history.epochs,
        )
        return save_checkpoint(path, state)

    def restore(self, path: pathlib.Path) -> CheckpointState:
        state = load_checkpoint(path, map_location=str(self.device))
        self.model.load_state_dict(state.model_state)
        if state.optimiser_state is not None:
            self.optimizer.load_state_dict(state.optimiser_state)
        if state.scheduler_state is not None:
            self.scheduler.load_state_dict(state.scheduler_state)
        set_seed(state.seed)
        return state


def run_training(
    model: FMMorph,
    trainer: Trainer,
    config: TrainConfig,
    output_directory: pathlib.Path,
) -> tuple[TrainHistory, dict[str, float | str]]:
    """Prepare, fit, checkpoint and report for one training run."""
    preparation = trainer.prepare()
    history = trainer.fit()
    digest = trainer.checkpoint(
        output_directory / "checkpoint.pt", history, history.best_epoch, len(history.epochs)
    )
    scores = trainer.score(trainer.validation_loader)
    report: dict[str, float | str] = {
        **preparation,
        "checkpoint_digest": digest,
        "epochs_run": float(len(history.epochs)),
        "validation_auroc": area_under_roc(scores.label, scores.probability),
        "validation_abstention_rate": float(np.mean(scores.abstain)),
        "run_count": float(registry.TRAINING_RUNS),
    }
    return history, report
