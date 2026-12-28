"""Unified layer tokenisation.

Every layer is mapped into one shared token space. The number of tokens a layer
receives follows the tokenisation scheme: raw-dimensionality proportional,
equal tokens per layer, intrinsic-dimension proportional (the selected scheme)
or a single pooled token per layer.

Ref: Sec. 4.6 and Table S4.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from fm_morph import registry
from fm_morph.data.synthetic import largest_remainder

RAW_PROPORTIONAL = "raw_dimensionality_proportional"
EQUAL_TOKENS = "equal_tokens_per_layer"
INTRINSIC_PROPORTIONAL = "intrinsic_dimension_proportional"
SINGLE_POOLED = "single_pooled_token"

TOKENISATION_SCHEMES: tuple[str, ...] = (
    RAW_PROPORTIONAL,
    EQUAL_TOKENS,
    INTRINSIC_PROPORTIONAL,
    SINGLE_POOLED,
)

_SCHEME_TOTALS: dict[str, int] = {
    RAW_PROPORTIONAL: registry.TOKENS_RAW_PROPORTIONAL,
    EQUAL_TOKENS: registry.TOKENS_EQUAL_PER_LAYER,
    INTRINSIC_PROPORTIONAL: registry.TOKENS_INTRINSIC_PROPORTIONAL,
    SINGLE_POOLED: registry.TOKENS_SINGLE_POOLED,
}


def scheme_weights(scheme: str, raw_widths: dict[str, int]) -> dict[str, int]:
    """Relative token budget of each layer under a tokenisation scheme."""
    if scheme == RAW_PROPORTIONAL:
        return {modality: max(1, raw_widths[modality]) for modality in registry.MODALITIES}
    if scheme == EQUAL_TOKENS:
        return dict.fromkeys(registry.MODALITIES, 1)
    if scheme == INTRINSIC_PROPORTIONAL:
        return {
            modality: max(1, registry.INTRINSIC_DIMENSIONS[modality])
            for modality in registry.MODALITIES
        }
    if scheme == SINGLE_POOLED:
        return dict.fromkeys(registry.MODALITIES, 1)
    raise KeyError(f"unknown tokenisation scheme {scheme!r}")


def token_counts(scheme: str, raw_widths: dict[str, int], scale: float = 1.0) -> dict[str, int]:
    """Per-layer token counts for a patient with every layer observed."""
    if scheme == SINGLE_POOLED:
        return dict.fromkeys(registry.MODALITIES, 1)
    weights = scheme_weights(scheme, raw_widths)
    total = max(len(registry.MODALITIES), round(_SCHEME_TOTALS[scheme] * scale))
    return largest_remainder(total, weights)


@dataclass(frozen=True)
class TokenisedLayers:
    """Flat token sequence with the layer each token came from."""

    tokens: Tensor
    layer_of_token: Tensor
    token_valid: Tensor

    @property
    def token_count(self) -> int:
        return int(self.tokens.shape[1])


class LayerAdapter(nn.Module):
    """Maps one layer's measurement vector to a fixed number of tokens."""

    def __init__(self, in_dim: int, tokens: int, hidden_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.tokens = tokens
        self.project = nn.Linear(in_dim, hidden_dim)
        self.token_basis = nn.Parameter(torch.zeros(tokens, hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)
        self.decoder = nn.Linear(hidden_dim, in_dim)
        nn.init.normal_(self.token_basis, std=0.02)

    def forward(self, features: Tensor, valid: Tensor) -> Tensor:
        content = self.project(features)
        tokens = content.unsqueeze(1) + self.token_basis.unsqueeze(0)
        tokens = self.norm(tokens)
        gated: Tensor = tokens * valid.view(-1, 1, 1).to(tokens.dtype)
        return gated

    def decode(self, tokens: Tensor) -> Tensor:
        decoded: Tensor = self.decoder(tokens.mean(dim=1))
        return decoded


class UnifiedTokeniser(nn.Module):
    """Shared token space across the five molecular layers."""

    def __init__(
        self,
        raw_widths: dict[str, int],
        hidden_dim: int,
        scheme: str = INTRINSIC_PROPORTIONAL,
        scale: float = 1.0,
        core_modality: str = registry.TRANSCRIPTOME,
    ) -> None:
        super().__init__()
        if core_modality not in registry.MODALITIES:
            raise KeyError(f"unknown core modality {core_modality!r}")
        self.scheme = scheme
        self.core_modality = core_modality
        self.raw_widths = dict(raw_widths)
        self.core_width = raw_widths[core_modality]
        self.counts = token_counts(scheme, self.raw_widths, scale)
        self.hidden_dim = hidden_dim
        self.adapters = nn.ModuleDict(
            {
                modality: LayerAdapter(self.raw_widths[modality], self.counts[modality], hidden_dim)
                for modality in registry.MODALITIES
                if modality != core_modality
            }
        )
        self.core_pool = nn.Linear(self.core_width, self.counts[core_modality], bias=False)
        self.core_token_bias = nn.Parameter(torch.zeros(self.counts[core_modality], hidden_dim))
        self.core_norm = nn.LayerNorm(hidden_dim)
        self.core_decoder = nn.Linear(hidden_dim, self.core_width)
        self.programme_heads = nn.ModuleDict(
            {
                modality: nn.Linear(hidden_dim, len(registry.PROGRAMMES))
                for modality in registry.MODALITIES
                if modality != core_modality
            }
        )

    def total_tokens(self) -> int:
        return int(sum(self.counts.values()))

    def adapter(self, modality: str) -> LayerAdapter:
        adapter = self.adapters[modality]
        if not isinstance(adapter, LayerAdapter):
            raise TypeError(f"adapter for {modality} is not a LayerAdapter")
        return adapter

    def forward(
        self,
        features: dict[str, Tensor],
        observed: Tensor,
        core_tokens: Tensor,
    ) -> TokenisedLayers:
        """Build the flat token sequence.

        ``core_tokens`` carries the core layer's backbone tokens of shape
        ``(batch, core_width, hidden)``; every other layer is adapted from its
        raw measurement through a dimension-proportional adapter.
        """
        blocks: list[Tensor] = []
        layer_of_token: list[int] = []
        valid_blocks: list[Tensor] = []
        for modality in registry.MODALITIES:
            index = registry.MODALITY_INDEX[modality]
            validity = observed[:, index]
            if modality == self.core_modality:
                pooled = torch.einsum("bgh,gc->bch", core_tokens, self.core_pool.weight.t())
                tokens = self.core_norm(pooled + self.core_token_bias.unsqueeze(0))
            else:
                tokens = self.adapter(modality)(features[modality], validity)
            blocks.append(tokens)
            layer_of_token.extend([index] * tokens.shape[1])
            valid_blocks.append(validity.view(-1, 1).expand(-1, tokens.shape[1]))
        stacked = torch.cat(blocks, dim=1)
        return TokenisedLayers(
            tokens=stacked,
            layer_of_token=torch.as_tensor(layer_of_token, dtype=torch.long, device=stacked.device),
            token_valid=torch.cat(valid_blocks, dim=1),
        )

    def reconstruct_supporting(
        self, features: dict[str, Tensor], observed: Tensor, masks: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Decode each supporting layer from its own masked input."""
        predictions: dict[str, Tensor] = {}
        for modality in registry.MODALITIES:
            if modality == self.core_modality:
                continue
            index = registry.MODALITY_INDEX[modality]
            masked_input = features[modality] * (1.0 - masks[modality].to(features[modality].dtype))
            adapter = self.adapter(modality)
            predictions[modality] = adapter.decode(adapter(masked_input, observed[:, index]))
        return predictions

    def layer_programmes(
        self, features: dict[str, Tensor], observed: Tensor, core_programmes: Tensor
    ) -> Tensor:
        """Programme vector proposed by each layer, shaped ``(batch, layers, 3)``."""
        batch = core_programmes.shape[0]
        output = torch.zeros(
            batch,
            len(registry.MODALITIES),
            len(registry.PROGRAMMES),
            device=core_programmes.device,
            dtype=core_programmes.dtype,
        )
        for modality in registry.MODALITIES:
            index = registry.MODALITY_INDEX[modality]
            if modality == self.core_modality:
                output[:, index, :] = core_programmes
                continue
            validity = observed[:, index].view(-1, 1)
            tokens = self.adapter(modality)(features[modality], validity)
            head = self.programme_heads[modality]
            if not isinstance(head, nn.Linear):
                raise TypeError("programme head must be a linear layer")
            output[:, index, :] = head(tokens.mean(dim=1))
        return output

    def decode_core(self, core_hidden: Tensor) -> Tensor:
        decoded: Tensor = self.core_decoder(core_hidden.mean(dim=1))
        return decoded
