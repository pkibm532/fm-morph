"""FM-MORPH: reliability-gated cross-modal attention over a foundation backbone.

The model computes layer tokens, estimates a per-patient per-layer reliability
from two label-free proxies, gates the tokens multiplicatively before attention,
fuses them, and maps the fused representation to a shallow head that produces
the log-hazard of six-month primary refractoriness. The aggregate gate also
drives the abstention rule.

Ref: Sec. 4.4-4.7, Algorithm 1 and Algorithm 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from fm_morph import registry
from fm_morph.models.backbone import BackboneConfig, TranscriptomeFoundation, mask_vector
from fm_morph.models.gated_attention import (
    GATED_BEFORE,
    FusionOutput,
    GatedCrossLayerAttention,
)
from fm_morph.models.reliability import (
    BOTH,
    RELIABILITY_MODES,
    ReliabilityGate,
    ReliabilityProxies,
    aggregate_reliability,
    cross_layer_agreement,
)
from fm_morph.models.tokenizers import INTRINSIC_PROPORTIONAL, UnifiedTokeniser


@dataclass(frozen=True)
class FMMorphConfig:
    """Complete architecture description."""

    widths: dict[str, int] = field(default_factory=dict)
    hidden_dim: int = 128
    backbone_layers: int = 6
    heads: int = 4
    ffn_dim: int = 512
    dropout: float = 0.1
    mask_fraction: float = 0.15
    tokenisation: str = INTRINSIC_PROPORTIONAL
    token_scale: float = 1.0
    fusion: str = GATED_BEFORE
    reliability: str = BOTH
    core_modality: str = registry.TRANSCRIPTOME
    trainable_blocks: int = 4
    head_hidden: int = 64
    use_pretrained: bool = True
    ungated_modalities: tuple[str, ...] = ()


@dataclass(frozen=True)
class FMMorphOutput:
    """Everything the losses, metrics and attribution paths consume."""

    logit: Tensor
    prob: Tensor
    gate: Tensor
    attention: Tensor
    aggregate_reliability: Tensor
    program_scores: Tensor
    layer_programmes: Tensor
    reconstruction_mse: Tensor
    agreement_divergence: Tensor
    observed: Tensor
    fused: Tensor

    @property
    def abstain(self) -> Tensor:
        return self.aggregate_reliability < registry.ABSTENTION_THRESHOLD


class FMMorph(nn.Module):
    """Reliability-gated multi-omics fusion network."""

    reconstruction_scale: Tensor
    ungated: Tensor

    def __init__(self, config: FMMorphConfig) -> None:
        super().__init__()
        if not config.widths:
            raise ValueError("widths must be provided for every modality")
        if config.reliability not in RELIABILITY_MODES:
            raise KeyError(f"unknown reliability mode {config.reliability!r}")
        self.config = config
        self.core_modality = config.core_modality
        self.core_width = config.widths[config.core_modality]
        self.backbone = TranscriptomeFoundation(
            BackboneConfig(
                genes=self.core_width,
                hidden_dim=config.hidden_dim,
                layers=config.backbone_layers,
                heads=config.heads,
                ffn_dim=config.ffn_dim,
                dropout=config.dropout,
                mask_fraction=config.mask_fraction,
            )
        )
        self.tokeniser = UnifiedTokeniser(
            raw_widths=config.widths,
            hidden_dim=config.hidden_dim,
            scheme=config.tokenisation,
            scale=config.token_scale,
            core_modality=config.core_modality,
        )
        self.reliability = ReliabilityGate(config.reliability)
        self.fusion = GatedCrossLayerAttention(config.hidden_dim, config.fusion)
        self.head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.head_hidden),
            nn.GELU(),
            nn.Linear(config.head_hidden, 1),
        )
        self.register_buffer(
            "reconstruction_scale", torch.ones(len(registry.MODALITIES), dtype=torch.float32)
        )
        ungated = torch.zeros(len(registry.MODALITIES), dtype=torch.float32)
        for modality in config.ungated_modalities:
            ungated[registry.MODALITY_INDEX[modality]] = 1.0
        self.register_buffer("ungated", ungated)
        self.backbone.freeze_blocks(config.trainable_blocks)

    def load_backbone_checkpoint(self, path: str) -> dict[str, object]:
        """Load the public backbone checkpoint; no-op when the path is empty."""
        if not path:
            return {"path": "", "loaded_keys": 0, "missing_keys": 0, "unexpected_keys": 0}
        return self.backbone.load_checkpoint(path)

    def token_count(self) -> int:
        return self.tokeniser.total_tokens()

    def trainable_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def _reconstruction(
        self, features: dict[str, Tensor], observed: Tensor, shared_mask: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor]:
        """Per-layer masked-reconstruction mean squared error and validity."""
        batch = observed.shape[0]
        mse = torch.zeros(batch, len(registry.MODALITIES), device=observed.device)
        core = self.core_modality
        core_index = registry.MODALITY_INDEX[core]
        core_features = features[core]
        core_mask = shared_mask[core]
        core_valid = observed[:, core_index].view(-1, 1)
        masked_core = core_features * (1.0 - core_mask.to(core_features.dtype)).unsqueeze(0)
        mask_expanded = core_mask.unsqueeze(0).expand(core_features.shape[0], -1)
        hidden = self.backbone.encode(self.backbone.tokenise(masked_core, mask_expanded))
        positions = core_mask.nonzero(as_tuple=False).squeeze(-1)
        predicted = self.backbone.reconstruct(hidden, positions)
        target = torch.gather(core_features, 1, positions.unsqueeze(0).expand(batch, -1))
        core_mse = ((predicted - target) ** 2).mean(dim=1, keepdim=True)
        mse[:, core_index] = (core_mse * core_valid).squeeze(1)

        decoded = self.tokeniser.reconstruct_supporting(features, observed, shared_mask)
        for modality, prediction in decoded.items():
            index = registry.MODALITY_INDEX[modality]
            validity = observed[:, index].view(-1, 1)
            mask = shared_mask[modality].to(prediction.dtype)
            difference = (prediction - features[modality]) * mask.unsqueeze(0)
            denominator = mask.sum().clamp_min(1.0)
            layer_mse = (difference**2).sum(dim=1, keepdim=True) / denominator
            mse[:, index] = (layer_mse * validity).squeeze(1)
        return mse, observed

    def forward(
        self,
        features: dict[str, Tensor],
        observed: Tensor,
        masks: dict[str, Tensor] | None = None,
        generator: torch.Generator | None = None,
    ) -> FMMorphOutput:
        core = self.core_modality
        core_features = features[core]
        shared_mask = (
            masks
            if masks is not None
            else {
                name: mask_vector(value.shape[1], self.config.mask_fraction, generator)
                for name, value in features.items()
            }
        )
        core_mask = shared_mask[core]
        masked_core = core_features * (1.0 - core_mask.to(core_features.dtype)).unsqueeze(0)
        mask_expanded = core_mask.unsqueeze(0).expand(core_features.shape[0], -1)
        core_tokens = self.backbone.tokenise(masked_core, mask_expanded)
        core_hidden = self.backbone.encode(core_tokens)

        tokenised = self.tokeniser(features, observed, core_hidden)
        reconstruction_mse, _ = self._reconstruction(features, observed, shared_mask)
        core_programmes = self.backbone.programme_scores(core_hidden)
        layer_programmes = self.tokeniser.layer_programmes(features, observed, core_programmes)
        agreement_divergence = 1.0 - cross_layer_agreement(layer_programmes, observed)

        scale = self.reconstruction_scale.to(reconstruction_mse.dtype)
        proxies = ReliabilityProxies(
            reconstruction=torch.exp(-reconstruction_mse / scale.clamp_min(1e-6)),
            agreement=1.0 - agreement_divergence,
            observed=observed,
        )
        gate = self.reliability(proxies) * observed
        # A layer listed as ungated contributes without a gate, which is the
        # "+ methylation without gating" row of Table 3.
        gate = gate * (1.0 - self.ungated.unsqueeze(0)) + self.ungated.unsqueeze(0) * observed
        fusion: FusionOutput = self.fusion(
            tokenised.tokens, tokenised.layer_of_token, tokenised.token_valid, gate, observed
        )
        logit = self.head(fusion.fused).squeeze(-1)
        program_scores = layer_programmes.mean(dim=1)
        return FMMorphOutput(
            logit=logit,
            prob=torch.sigmoid(logit),
            gate=gate,
            attention=fusion.attention,
            aggregate_reliability=aggregate_reliability(gate, observed),
            program_scores=program_scores,
            layer_programmes=layer_programmes,
            reconstruction_mse=reconstruction_mse,
            agreement_divergence=agreement_divergence,
            observed=observed,
            fused=fusion.fused,
        )

    @torch.no_grad()
    def estimate_reconstruction_scale(
        self,
        batches: list[tuple[dict[str, Tensor], Tensor]],
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Fix the per-layer reconstruction scale on the training split once."""
        totals = torch.zeros(len(registry.MODALITIES))
        counts = torch.zeros(len(registry.MODALITIES))
        for features, observed in batches:
            masks = {
                name: mask_vector(value.shape[1], self.config.mask_fraction, generator)
                for name, value in features.items()
            }
            mse, validity = self._reconstruction(features, observed, masks)
            totals += (mse * validity).sum(dim=0)
            counts += validity.sum(dim=0)
        scale = totals / counts.clamp_min(1.0)
        scale = torch.where(counts > 0, scale, torch.ones_like(scale))
        self.reconstruction_scale.copy_(scale.to(self.reconstruction_scale.dtype))
        return self.reconstruction_scale.clone()

    def fit_reliability_map(
        self, batches: list[tuple[dict[str, Tensor], Tensor]]
    ) -> dict[str, float]:
        """Fit the two-parameter logistic map of the gate without labels.

        The map is fitted to the reconstruction proxy, so no outcome label is
        touched and the gate stays independently auditable.
        """
        scale = self.reconstruction_scale
        reconstruction: list[Tensor] = []
        agreement: list[Tensor] = []
        with torch.no_grad():
            for features, observed in batches:
                output = self.forward(features, observed)
                reconstruction.append(1.0 - output.reconstruction_mse / scale.clamp_min(1e-6))
                agreement.append(1.0 - output.agreement_divergence)
        return self.reliability.fit_logistic_map(
            torch.cat(reconstruction, dim=0), torch.cat(agreement, dim=0)
        )
