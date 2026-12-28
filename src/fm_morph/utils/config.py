"""Typed experiment configuration loaded from YAML with dotted overrides."""

from __future__ import annotations

import dataclasses
import pathlib
from dataclasses import dataclass, field
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


@dataclass(frozen=True)
class DataConfig:
    """Cohort and preprocessing settings."""

    cohort_source: str = "synthetic"
    synthetic_patients: int = 4712
    prospective_patients: int = 768
    external_patients: int = 1084
    split_seed: int = 20260101
    development: int = 3298
    internal_validation: int = 706
    retrospective_test: int = 708
    expression_genes: int = 480
    driver_genes: int = 450
    copy_number_segments: int = 320
    copy_number_states: int = 8
    methylation_probes: int = 100
    deconvolution_features: int = 40
    missingness_mode: str = "observed"
    imputation: str = "none"
    drop_modalities: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelConfig:
    """FM-MORPH architecture settings."""

    fusion: str = "gated_attention_before"
    tokenisation: str = "intrinsic_dimension_proportional"
    core_modality: str = "transcriptome"
    reliability: str = "both"
    backbone: str = "transcriptome_foundation"
    hidden_dim: int = 128
    attention_heads: int = 4
    transformer_layers: int = 6
    transformer_ffn_dim: int = 512
    dropout: float = 0.1
    trainable_blocks: int = 4
    pretrained_checkpoint: str = ""
    ungated_modalities: tuple[str, ...] = ()
    distilled_hidden_dim: int = 48
    distilled_layers: int = 2


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation settings."""

    batch_size: int = 32
    grad_accumulation: int = 4
    world_size: int = 1
    epochs: int = 60
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    warmup_fraction: float = 0.05
    scheduler: str = "cosine"
    precision: str = "bf16"
    grad_clip: float = 1.0
    early_stopping_patience: int = 8
    mask_fraction: float = 0.15
    lambda_reconstruction: float = 0.1
    lambda_agreement: float = 0.05
    abstention_threshold: float = 0.35
    runs: int = 5
    distill_temperature: float = 2.0
    oversample_positive: float = 1.0


@dataclass(frozen=True)
class ExperimentConfig:
    """One named experiment."""

    name: str = "main"
    seed: int = 20260101
    device: str = "cpu"
    deterministic: bool = True
    bootstrap_resamples: int = 1000
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _coerce(value: Any) -> Any:
    """Cast dotted-override strings to the type of the field they replace."""
    if not isinstance(value, str):
        return value
    lowered = value.lower()
    if lowered in {"true", "yes"}:
        return True
    if lowered in {"false", "no"}:
        return False
    if lowered in {"none", "null"}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _build(cls: type[T], payload: dict[str, Any]) -> T:
    names = {field.name for field in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = set(payload) - names
    if unknown:
        raise KeyError(f"{cls.__name__} received unknown keys: {sorted(unknown)}")
    return cls(**payload)


def _apply_override(payload: dict[str, Any], dotted: str) -> None:
    if "=" not in dotted:
        raise ValueError(f"override must be key=value, received {dotted!r}")
    key, raw = dotted.split("=", 1)
    parts = key.split(".")
    node: dict[str, Any] = payload
    for part in parts[:-1]:
        nested = node.get(part)
        if not isinstance(nested, dict):
            nested = {}
            node[part] = nested
        node = nested
    node[parts[-1]] = _coerce(raw)


def load_config(path: pathlib.Path, overrides: tuple[str, ...] = ()) -> ExperimentConfig:
    """Read a YAML configuration and apply dotted overrides."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path} does not contain a mapping at the top level")
    for dotted in overrides:
        _apply_override(payload, dotted)
    top = dict(payload)
    data = _build(DataConfig, dict(top.pop("data", {})))
    model = _build(ModelConfig, dict(top.pop("model", {})))
    train = _build(TrainConfig, dict(top.pop("train", {})))
    return ExperimentConfig(
        name=str(top.pop("name", path.stem)),
        seed=int(top.pop("seed", 20260101)),
        device=str(top.pop("device", "cpu")),
        deterministic=bool(top.pop("deterministic", True)),
        bootstrap_resamples=int(top.pop("bootstrap_resamples", 1000)),
        data=data,
        model=model,
        train=train,
    )
