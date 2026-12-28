"""Model construction and the ablation variants.

Every row of Table 3 and of Tables S2-S5 is one parameter change on the same
constructor, so differences between rows come from the component that changes
rather than from the configuration around it.

Ref: Tables 3, S2, S3, S4, S5 and 7.
"""

from __future__ import annotations

from dataclasses import replace

from fm_morph import registry
from fm_morph.data.schema import raw_dimensions
from fm_morph.models.backbone import BackboneConfig
from fm_morph.models.fm_morph import FMMorph, FMMorphConfig
from fm_morph.models.gated_attention import (
    ADDITIVE_GATING,
    CONCATENATION,
    GATED_AFTER,
    GATED_BEFORE,
    LATE_FUSION,
    PLAIN_ATTENTION,
)
from fm_morph.models.reliability import (
    AGREEMENT_ONLY,
    OUTCOME_TRAINED,
    RECONSTRUCTION_ONLY,
    UNIFORM,
)
from fm_morph.models.tokenizers import (
    EQUAL_TOKENS,
    RAW_PROPORTIONAL,
    SINGLE_POOLED,
)
from fm_morph.utils.config import DataConfig, ExperimentConfig

VARIANT_FUSION: dict[str, str] = {
    "concat_fusion": CONCATENATION,
    "late_fusion": LATE_FUSION,
    "plain_attention": PLAIN_ATTENTION,
    "additive_gating": ADDITIVE_GATING,
    "gating_after_attention": GATED_AFTER,
}

VARIANT_RELIABILITY: dict[str, str] = {
    "reconstruction_only": RECONSTRUCTION_ONLY,
    "agreement_only": AGREEMENT_ONLY,
    "uniform_reliability": UNIFORM,
    "outcome_trained_reliability": OUTCOME_TRAINED,
}

VARIANT_TOKENISATION: dict[str, str] = {
    "raw_proportional_tokenisation": RAW_PROPORTIONAL,
    "equal_tokens_tokenisation": EQUAL_TOKENS,
    "single_pooled_tokenisation": SINGLE_POOLED,
}

VARIANT_CORE: dict[str, str] = {
    "driver_panel_core": registry.DRIVER_PANEL,
    "methylation_core": registry.METHYLATION,
}


def widths_from_data(data: DataConfig) -> dict[str, int]:
    """Raw width of every layer for the configured preprocessing shape."""
    return raw_dimensions(
        genes=data.expression_genes,
        driver_genes=data.driver_genes,
        copy_number_segments=data.copy_number_segments,
        methylation_probes=data.methylation_probes,
        deconvolution_features=data.deconvolution_features,
    )


def build_model_config(experiment: ExperimentConfig) -> FMMorphConfig:
    """Architecture configuration for a named experiment."""
    model = experiment.model
    widths = widths_from_data(experiment.data)
    return FMMorphConfig(
        widths=widths,
        hidden_dim=model.hidden_dim,
        backbone_layers=model.transformer_layers,
        heads=model.attention_heads,
        ffn_dim=model.transformer_ffn_dim,
        dropout=model.dropout,
        mask_fraction=experiment.train.mask_fraction,
        tokenisation=model.tokenisation,
        fusion=model.fusion,
        reliability=model.reliability,
        core_modality=model.core_modality,
        trainable_blocks=model.trainable_blocks,
        ungated_modalities=model.ungated_modalities,
    )


def apply_variant(base: FMMorphConfig, variant: str) -> FMMorphConfig:
    """Return the configuration of one named ablation or design row."""
    if variant == "full":
        return base
    if variant in VARIANT_FUSION:
        return replace(base, fusion=VARIANT_FUSION[variant])
    if variant in VARIANT_RELIABILITY:
        return replace(base, reliability=VARIANT_RELIABILITY[variant])
    if variant in VARIANT_TOKENISATION:
        return replace(base, tokenisation=VARIANT_TOKENISATION[variant])
    if variant in VARIANT_CORE:
        core = VARIANT_CORE[variant]
        return replace(base, core_modality=core)
    if variant == "task_specific_encoder":
        return replace(base, trainable_blocks=base.backbone_layers, use_pretrained=False)
    if variant == "foundation_backbone":
        return replace(base, use_pretrained=True)
    if variant == "fully_frozen_backbone":
        return replace(base, trainable_blocks=0)
    if variant == "top_two_blocks":
        return replace(base, trainable_blocks=min(2, base.backbone_layers))
    if variant == "fully_trainable_backbone":
        return replace(base, trainable_blocks=base.backbone_layers)
    if variant == "remove_abstention":
        # Abstention is an inference-time rule, not a component of the
        # architecture, so the trained parameters are identical to the full
        # model and the scored ranking is unchanged (Table 3, row -abstention).
        return replace(base, fusion=GATED_BEFORE)
    raise KeyError(f"unknown variant {variant!r}")


def build_model(experiment: ExperimentConfig, variant: str = "full") -> FMMorph:
    """Construct an FM-MORPH model for an experiment, optionally ablated."""
    return FMMorph(apply_variant(build_model_config(experiment), variant))


def core_layer_choices() -> tuple[str, ...]:
    return tuple(VARIANT_CORE)


def fusion_choices() -> tuple[str, ...]:
    return tuple(VARIANT_FUSION)


def tokenisation_choices() -> tuple[str, ...]:
    return tuple(VARIANT_TOKENISATION)


def backbone_config_for(config: FMMorphConfig) -> BackboneConfig:
    return BackboneConfig(
        genes=config.widths[config.core_modality],
        hidden_dim=config.hidden_dim,
        layers=config.backbone_layers,
        heads=config.heads,
        ffn_dim=config.ffn_dim,
        dropout=config.dropout,
        mask_fraction=config.mask_fraction,
    )
