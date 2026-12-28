"""Model tests: tokenisation geometry, reliability, fusion and the full network."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fm_morph import registry
from fm_morph.data.dataset import ModalityBatch
from fm_morph.models.backbone import mask_vector
from fm_morph.models.fm_morph import FMMorph, FMMorphConfig
from fm_morph.models.gated_attention import GatedCrossLayerAttention
from fm_morph.models.reliability import (
    ReliabilityProxies,
    aggregate_reliability,
    cross_layer_agreement,
    program_divergence,
    reconstruction_confidence,
)
from fm_morph.models.tokenizers import (
    EQUAL_TOKENS,
    INTRINSIC_PROPORTIONAL,
    RAW_PROPORTIONAL,
    SINGLE_POOLED,
    scheme_weights,
    token_counts,
)


def test_token_counts_reproduce_table_s4() -> None:
    widths = dict(registry.RAW_DIMENSIONS)
    assert sum(token_counts(RAW_PROPORTIONAL, widths).values()) == registry.TOKENS_RAW_PROPORTIONAL
    assert sum(token_counts(EQUAL_TOKENS, widths).values()) == registry.TOKENS_EQUAL_PER_LAYER
    assert (
        sum(token_counts(INTRINSIC_PROPORTIONAL, widths).values())
        == registry.TOKENS_INTRINSIC_PROPORTIONAL
    )
    assert sum(token_counts(SINGLE_POOLED, widths).values()) == registry.TOKENS_SINGLE_POOLED
    equal = token_counts(EQUAL_TOKENS, widths)
    assert len(set(equal.values())) == 1
    assert equal[registry.TRANSCRIPTOME] == registry.EQUAL_TOKENS_PER_LAYER


def test_raw_proportional_lets_the_driver_panel_dominate() -> None:
    widths = dict(registry.RAW_DIMENSIONS)
    counts = token_counts(RAW_PROPORTIONAL, widths)
    assert counts[registry.DRIVER_PANEL] > counts[registry.TRANSCRIPTOME]


def test_scheme_weights_are_positive() -> None:
    for scheme in (RAW_PROPORTIONAL, EQUAL_TOKENS, INTRINSIC_PROPORTIONAL, SINGLE_POOLED):
        assert all(
            value >= 1 for value in scheme_weights(scheme, dict(registry.RAW_DIMENSIONS)).values()
        )


def test_reconstruction_confidence_closed_form() -> None:
    targets = torch.tensor([[1.0, 2.0]])
    predictions = torch.tensor([[1.5, 2.5]])
    positions = torch.tensor([0, 1])
    scale = torch.tensor([0.5])
    value = reconstruction_confidence(targets, predictions, positions, scale)
    expected = float(np.exp(-0.25 / 0.5))
    assert float(value) == pytest.approx(expected, rel=1e-6)


def test_reconstruction_confidence_is_bounded() -> None:
    targets = torch.zeros((4, 3))
    predictions = torch.full((4, 3), 100.0)
    scale = torch.ones(4)
    values = reconstruction_confidence(targets, predictions, torch.arange(3), scale)
    assert bool((values >= 0.0).all() and (values <= 1.0).all())


def test_program_divergence_is_symmetric_and_bounded() -> None:
    left = torch.tensor([[1.0, -1.0, 0.5]])
    right = torch.tensor([[-1.0, 1.0, -0.5]])
    forward = program_divergence(left, right)
    backward = program_divergence(right, left)
    assert torch.allclose(forward, backward)
    assert bool((forward >= 0.0).all() and (forward <= 1.0).all())


def test_cross_layer_agreement_uses_the_other_layers() -> None:
    programme = torch.tensor([[[0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]])
    observed = torch.ones((1, 3))
    agreement = cross_layer_agreement(programme, observed)
    assert torch.allclose(agreement, torch.ones_like(agreement), atol=1e-6)


def test_cross_layer_agreement_is_one_for_a_single_layer() -> None:
    programme = torch.randn(2, 3, 3)
    observed = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    agreement = cross_layer_agreement(programme, observed)
    assert torch.allclose(agreement, torch.ones_like(agreement))


def test_aggregate_reliability_is_the_observed_layer_mean() -> None:
    gate = torch.tensor([[0.2, 0.8, 0.4]])
    observed = torch.tensor([[1.0, 1.0, 0.0]])
    assert float(aggregate_reliability(gate, observed)) == pytest.approx(0.5)


def test_reliability_gate_modes_are_bounded(model: FMMorph) -> None:
    gate = model.reliability
    proxies = ReliabilityProxies(
        reconstruction=torch.rand(4, 5),
        agreement=torch.rand(4, 5),
        observed=torch.ones(4, 5),
    )
    values = gate(proxies)
    assert bool((values >= 0.0).all() and (values <= 1.0).all())


def test_uniform_reliability_returns_ones() -> None:
    from fm_morph.models.reliability import UNIFORM, ReliabilityGate

    gate = ReliabilityGate(UNIFORM)
    proxies = ReliabilityProxies(
        reconstruction=torch.rand(3, 5), agreement=torch.rand(3, 5), observed=torch.ones(3, 5)
    )
    assert torch.allclose(gate(proxies), torch.ones(3, 5))


def test_mask_vector_always_masks_something() -> None:
    for seed in range(5):
        masked = mask_vector(32, 0.0, torch.Generator().manual_seed(seed))
        assert bool(masked.any())
        assert int(masked.sum()) == 1


def test_gated_attention_gate_before_attention_filters_a_layer() -> None:
    """A layer gated to zero cannot affect the fused representation.

    This is the property that separates a multiplicative gate from a
    reweighting: the gated tokens of that layer collapse to the null token, so
    the layer's measurement content is removed from the aggregation entirely.
    """
    torch.manual_seed(0)
    fusion = GatedCrossLayerAttention(hidden_dim=8, mode="gated_attention_before")
    tokens = torch.randn(1, 6, 8)
    layer_of_token = torch.tensor([0, 0, 1, 1, 1, 1])
    observed = torch.tensor([[0.0, 1.0]])
    gate = torch.tensor([[0.0, 1.0]])
    baseline = fusion(tokens, layer_of_token, torch.ones(1, 6), gate, observed).fused
    perturbed = tokens.clone()
    perturbed[:, :2] = perturbed[:, :2] + 10.0
    changed = fusion(perturbed, layer_of_token, torch.ones(1, 6), gate, observed).fused
    assert torch.allclose(baseline, changed, atol=1e-6)


def test_additive_gating_keeps_a_residual_contribution() -> None:
    torch.manual_seed(5)
    fusion = GatedCrossLayerAttention(hidden_dim=8, mode="additive_gating")
    tokens = torch.randn(1, 6, 8)
    layer_of_token = torch.tensor([0, 0, 1, 1, 1, 1])
    observed = torch.tensor([[0.0, 1.0]])
    low = fusion(
        tokens, layer_of_token, torch.ones(1, 6), torch.tensor([[0.0, 1.0]]), observed
    ).fused
    high = fusion(
        tokens, layer_of_token, torch.ones(1, 6), torch.tensor([[0.9, 1.0]]), observed
    ).fused
    assert not torch.allclose(low, high, atol=1e-6)


def test_gated_attention_is_permutation_equivariant_across_layers() -> None:
    torch.manual_seed(1)
    fusion = GatedCrossLayerAttention(hidden_dim=8, mode="gated_attention_before")
    tokens = torch.randn(1, 6, 8)
    layer_of_token = torch.tensor([0, 0, 1, 1, 2, 2])
    order = torch.tensor([2, 3, 0, 1, 4, 5])
    observed = torch.ones(1, 3)
    gate = torch.tensor([[0.3, 0.7, 0.5]])
    direct = fusion(tokens, layer_of_token, torch.ones(1, 6), gate, observed).fused
    permuted_tokens = tokens[:, order]
    permuted_layers = layer_of_token[order]
    permuted = fusion(permuted_tokens, permuted_layers, torch.ones(1, 6), gate, observed).fused
    assert torch.allclose(direct, permuted, atol=1e-6)


def test_late_fusion_and_concatenation_run() -> None:
    torch.manual_seed(2)
    layer_count = len(registry.MODALITIES)
    tokens = torch.randn(2, 10, 8)
    layer_of_token = torch.tensor([index // 2 for index in range(10)])
    observed = torch.ones(2, layer_count)
    gate = torch.full((2, layer_count), 0.5)
    for mode in ("late_fusion", "concatenation"):
        fusion = GatedCrossLayerAttention(hidden_dim=8, mode=mode)
        output = fusion(tokens, layer_of_token, torch.ones(2, 10), gate, observed)
        assert output.fused.shape == (2, 8)


def test_model_forward_shapes(model: FMMorph, batch: ModalityBatch) -> None:
    output = model(batch.features, batch.mask, generator=torch.Generator().manual_seed(0))
    size = int(batch.label.shape[0])
    assert output.logit.shape == (size,)
    assert output.gate.shape == (size, len(registry.MODALITIES))
    assert output.aggregate_reliability.shape == (size,)
    assert output.attention.shape[0] == size
    assert output.layer_programmes.shape == (
        size,
        len(registry.MODALITIES),
        len(registry.PROGRAMMES),
    )


def test_model_gate_respects_the_observation_mask(model: FMMorph, batch: ModalityBatch) -> None:
    output = model(batch.features, batch.mask)
    unobserved = batch.mask == 0.0
    assert float(output.gate[unobserved].abs().sum().detach()) == 0.0


def test_ungated_modality_is_not_down_weighted(
    model_config: FMMorphConfig, batch: ModalityBatch
) -> None:
    from dataclasses import replace

    torch.manual_seed(3)
    ungated = FMMorph(replace(model_config, ungated_modalities=(registry.METHYLATION,)))
    output = ungated(batch.features, batch.mask)
    index = registry.MODALITY_INDEX[registry.METHYLATION]
    expected = batch.mask[:, index]
    assert torch.allclose(output.gate[:, index], expected)


def test_freezing_schedule_reduces_trainable_parameters(model_config: FMMorphConfig) -> None:
    from dataclasses import replace

    torch.manual_seed(4)
    full = FMMorph(replace(model_config, trainable_blocks=model_config.backbone_layers))
    torch.manual_seed(4)
    frozen = FMMorph(replace(model_config, trainable_blocks=0))
    assert frozen.trainable_parameters() < full.trainable_parameters()


def test_estimate_reconstruction_scale_is_finite(
    model: FMMorph, loaders: dict[str, object]
) -> None:
    loader = loaders["internal_validation"]
    batches = []
    for index, item in enumerate(loader):  # type: ignore[union-attr]
        batches.append((item.features, item.mask))
        if index >= 1:
            break
    scale = model.estimate_reconstruction_scale(batches)
    assert scale.shape[0] == len(registry.MODALITIES)
    assert bool((scale > 0).all()) and bool(torch.isfinite(scale).all())


def test_reliability_map_fit_touches_no_label(model: FMMorph, loaders: dict[str, object]) -> None:
    loader = loaders["internal_validation"]
    batches = [(item.features, item.mask) for index, item in enumerate(loader) if index < 2]  # type: ignore[union-attr]
    fitted = model.fit_reliability_map(batches)
    assert set(fitted) == {"coefficient_reconstruction", "coefficient_agreement", "score"}
    assert np.isfinite(list(fitted.values())).all()


def test_model_parameter_count_is_positive(model: FMMorph) -> None:
    assert model.parameter_count() > 0
    assert model.token_count() > 0
