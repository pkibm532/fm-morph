"""Minimal training loop, checkpoint round trip and pipeline tests.

These run on the smoke configuration so the suite stays inside a laptop budget.
The smoke configuration exists only for these tests and produces no reported
number.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch

from conftest import SMOKE_CONFIG
from fm_morph.data.dataset import ModalityBatch
from fm_morph.losses.composite import CompositeLoss
from fm_morph.models.fm_morph import FMMorph
from fm_morph.training.checkpoint import (
    CheckpointState,
    load_checkpoint,
    payload_digest,
    save_checkpoint,
)
from fm_morph.training.loops import evaluate_loss, score_split, single_batch_overfit, train_epoch
from fm_morph.training.optim import build_optimizer
from fm_morph.training.scheduler import build_scheduler, warmup_cosine_factor
from fm_morph.training.trainer import Trainer
from fm_morph.utils.config import load_config
from fm_morph.utils.io import digest_tensors
from fm_morph.utils.seed import set_seed


def test_warmup_cosine_schedule_shape() -> None:
    assert warmup_cosine_factor(0, 100, 10) == pytest.approx(0.1)
    assert warmup_cosine_factor(10, 100, 10) == pytest.approx(1.0)
    assert warmup_cosine_factor(100, 100, 10) == pytest.approx(0.0, abs=1e-9)
    values = [warmup_cosine_factor(step, 100, 10) for step in range(101)]
    assert all(0.0 <= value <= 1.0 + 1e-9 for value in values)


def test_scheduler_steps_without_error(model: FMMorph) -> None:
    optimizer = build_optimizer(model, 0.01, 0.0)
    scheduler = build_scheduler(optimizer, total_steps=5, warmup_fraction=0.2)
    before = float(optimizer.param_groups[0]["lr"])
    for _ in range(5):
        optimizer.step()
        scheduler.step()
    assert float(optimizer.param_groups[0]["lr"]) != before


def test_train_epoch_moves_parameters(model: FMMorph, loaders: dict[str, object]) -> None:
    set_seed(0)
    optimizer = build_optimizer(model, 0.01, 0.0)
    scheduler = build_scheduler(optimizer, total_steps=4, warmup_fraction=0.0)
    before = [
        parameter.detach().clone() for parameter in model.parameters() if parameter.requires_grad
    ]
    metrics = train_epoch(
        model,
        loaders["development"],  # type: ignore[arg-type]
        CompositeLoss(),
        optimizer,
        scheduler,
        torch.device("cpu"),
        "fp32",
        1.0,
    )
    moved = sum(
        1
        for parameter, reference in zip([p for p in model.parameters() if p.requires_grad], before)
        if not torch.allclose(parameter.detach(), reference)
    )
    assert moved > 0
    assert np.isfinite(metrics["total"])


def test_loss_decreases_over_two_epochs(model: FMMorph, loaders: dict[str, object]) -> None:
    set_seed(1)
    optimizer = build_optimizer(model, 0.01, 0.0)
    scheduler = build_scheduler(optimizer, total_steps=20, warmup_fraction=0.0)
    criterion = CompositeLoss()
    first = train_epoch(
        model,
        loaders["development"],
        criterion,
        optimizer,
        scheduler,
        torch.device("cpu"),
        "fp32",
        1.0,  # type: ignore[arg-type]
    )["total"]
    for _ in range(3):
        last = train_epoch(
            model,
            loaders["development"],
            criterion,
            optimizer,
            scheduler,
            torch.device("cpu"),
            "fp32",
            1.0,  # type: ignore[arg-type]
        )["total"]
    assert last < first


def test_single_batch_overfit_drives_the_loss_down(model: FMMorph, batch: ModalityBatch) -> None:
    set_seed(2)
    optimizer = build_optimizer(model, 0.02, 0.0)
    result = single_batch_overfit(
        model, batch, CompositeLoss(), optimizer, torch.device("cpu"), steps=60
    )
    assert result["last_loss"] < result["first_loss"]


def test_checkpoint_round_trip_restores_weights_seed_and_history(
    model: FMMorph, loaders: dict[str, object], tmp_path: pathlib.Path
) -> None:
    set_seed(3)
    trainer = Trainer(
        model,
        loaders["development"],  # type: ignore[arg-type]
        loaders["internal_validation"],  # type: ignore[arg-type]
        load_config(SMOKE_CONFIG).train,
        torch.device("cpu"),
        seed=3,
    )
    history = trainer.fit()
    path = tmp_path / "checkpoint.pt"
    digest = trainer.checkpoint(path, history, history.best_epoch, len(history.epochs))
    state = load_checkpoint(path)
    assert state.seed == 3
    assert state.epoch == history.best_epoch
    assert len(state.history) == len(history.epochs)
    assert state.best_metric == pytest.approx(history.best_metric)
    assert len(digest) == 64

    restored = type(model)(model.config)
    restored.load_state_dict(state.model_state)
    reference = dict(model.state_dict())
    difference = max(
        float((value - reference[name]).abs().max())
        for name, value in restored.state_dict().items()
    )
    assert difference == 0.0


def test_checkpoint_digest_ignores_container_metadata(
    model: FMMorph, tmp_path: pathlib.Path
) -> None:
    first = CheckpointState(model_state=model.state_dict(), seed=5)
    second = CheckpointState(model_state=model.state_dict(), seed=5)
    assert payload_digest(first) == payload_digest(second)
    save_checkpoint(tmp_path / "a.pt", first)
    save_checkpoint(tmp_path / "b.pt", second)
    assert digest_tensors(first.model_state) == digest_tensors(second.model_state)


def test_evaluate_loss_is_finite(model: FMMorph, loaders: dict[str, object]) -> None:
    metrics = evaluate_loss(
        model,
        loaders["internal_validation"],
        CompositeLoss(),
        torch.device("cpu"),  # type: ignore[arg-type]
    )
    assert np.isfinite(metrics["total"])


def test_trainer_prepare_returns_scale_and_fit(model: FMMorph, loaders: dict[str, object]) -> None:
    trainer = Trainer(
        model,
        loaders["development"],  # type: ignore[arg-type]
        loaders["internal_validation"],  # type: ignore[arg-type]
        load_config(SMOKE_CONFIG).train,
        torch.device("cpu"),
        seed=4,
    )
    report = trainer.prepare()
    assert report["scale_min"] > 0.0
    assert "fit_score" in report


def test_pipeline_smoke_end_to_end() -> None:
    from fm_morph.cli.pipeline import prepare, torch_device
    from fm_morph.evaluation.operating import apply_frozen_point, freeze_operating_point
    from fm_morph.models.variants import build_model

    config = load_config(SMOKE_CONFIG)
    prepared = prepare(config, config.device)
    assert len(prepared.portions["development"]) == config.data.development
    model = build_model(config)
    device = torch_device("cpu")
    trainer = Trainer(
        model,
        prepared.loaders["development"],
        prepared.loaders["internal_validation"],
        config.train,
        device,
        config.seed,
    )
    trainer.prepare()
    history = trainer.fit()
    assert len(history.epochs) >= 1
    scores = score_split(model, prepared.loaders["retrospective_test"], device)
    assert scores.probability.shape[0] == len(prepared.portions["retrospective_test"])
    point = freeze_operating_point(trainer.score(prepared.loaders["internal_validation"]))
    applied = apply_frozen_point(scores, point)
    assert 0.0 <= applied["specificity"] <= 1.0


def test_smoke_config_is_marked_as_test_only() -> None:
    text = SMOKE_CONFIG.read_text()
    assert "for unit-test smoke only; do not use for reporting" in text


def test_smoke_config_is_not_the_primary_configuration() -> None:
    smoke = load_config(SMOKE_CONFIG)
    main = load_config(SMOKE_CONFIG.parent / "main.yaml")
    assert smoke.train.batch_size < main.train.batch_size
    assert smoke.train.epochs < main.train.epochs
    assert smoke.data.synthetic_patients < main.data.synthetic_patients
    assert main.train.lambda_reconstruction == 0.1
    assert main.train.lambda_agreement == 0.05
    assert main.train.abstention_threshold == 0.35
    assert main.train.runs == 5


def test_effective_batch_is_reported_consistently() -> None:
    config = load_config(SMOKE_CONFIG.parent / "main.yaml")
    effective = config.train.batch_size * config.train.grad_accumulation * config.train.world_size
    assert effective == 128


def test_loader_batches_carry_patient_metadata(loaders: dict[str, object]) -> None:
    batch = next(iter(loaders["internal_validation"]))  # type: ignore[arg-type]
    assert isinstance(batch, ModalityBatch)
    assert len(batch.patient_ids) == len(batch.sites) == batch.size
