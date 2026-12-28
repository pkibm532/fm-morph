"""Cross-modal gated attention fusion (CGA-Fuse).

The reliability gate is multiplicative and applied before attention, so an
unreliable layer is filtered rather than reweighted: it cannot influence the
attention weights, and its contribution can be driven to zero. The query comes
from the patient-level context vector and the keys and values from the gated
tokens.

Ref: Sec. 4.6, Algorithm 1 lines 10-13 and Table S3.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from fm_morph import registry

GATED_BEFORE = "gated_attention_before"
GATED_AFTER = "gated_attention_after"
PLAIN_ATTENTION = "plain_attention"
ADDITIVE_GATING = "additive_gating"
CONCATENATION = "concatenation"
LATE_FUSION = "late_fusion"

FUSION_STRATEGIES: tuple[str, ...] = (
    GATED_BEFORE,
    GATED_AFTER,
    PLAIN_ATTENTION,
    ADDITIVE_GATING,
    CONCATENATION,
    LATE_FUSION,
)


@dataclass(frozen=True)
class FusionOutput:
    """Fused representation, attention weights and the gate actually applied."""

    fused: Tensor
    attention: Tensor
    gate_applied: Tensor


class GatedCrossLayerAttention(nn.Module):
    """Permutation-equivariant, monotonic aggregation over layer tokens."""

    def __init__(self, hidden_dim: int, mode: str = GATED_BEFORE) -> None:
        super().__init__()
        if mode not in FUSION_STRATEGIES:
            raise KeyError(f"unknown fusion strategy {mode!r}")
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.layer_count = len(registry.MODALITIES)
        self.null_tokens = nn.Parameter(torch.zeros(self.layer_count, hidden_dim))
        self.context = nn.Parameter(torch.zeros(hidden_dim))
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.concat = nn.Linear(self.layer_count * hidden_dim, hidden_dim)
        nn.init.normal_(self.null_tokens, std=0.02)
        nn.init.normal_(self.context, std=0.02)

    def _gated_tokens(
        self, tokens: Tensor, layer_of_token: Tensor, gate: Tensor, additive: bool
    ) -> Tensor:
        layer_gate = gate[:, layer_of_token].unsqueeze(-1)
        null = self.null_tokens[layer_of_token].unsqueeze(0)
        if additive:
            return tokens + layer_gate * null
        return layer_gate * tokens + (1.0 - layer_gate) * null

    def _masked_attention(self, logits: Tensor, token_valid: Tensor) -> Tensor:
        valid = token_valid.bool()
        negated = torch.where(valid, logits, torch.full_like(logits, float("-inf")))
        weights = torch.softmax(negated, dim=-1)
        empty = ~valid.any(dim=-1, keepdim=True)
        return torch.where(empty, torch.zeros_like(weights), weights)

    def _attention(
        self, tokens: Tensor, token_valid: Tensor, context: Tensor
    ) -> tuple[Tensor, Tensor]:
        query = self.query(context).unsqueeze(1)
        keys = self.key(tokens)
        logits = torch.matmul(query, keys.transpose(1, 2)).squeeze(1) / (self.hidden_dim**0.5)
        weights = self._masked_attention(logits, token_valid)
        values = self.value(tokens)
        fused = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
        return fused, weights

    def _layer_pool(self, tokens: Tensor, layer_of_token: Tensor) -> Tensor:
        """Mean token of each layer, shaped ``(batch, layers, hidden)``."""
        batch = tokens.shape[0]
        pooled = torch.zeros(
            batch, self.layer_count, self.hidden_dim, device=tokens.device, dtype=tokens.dtype
        )
        for index in range(self.layer_count):
            member = layer_of_token == index
            if bool(member.any()):
                pooled[:, index, :] = tokens[:, member, :].mean(dim=1)
        return pooled

    def _concatenation(
        self, tokens: Tensor, layer_of_token: Tensor, observed: Tensor
    ) -> FusionOutput:
        pooled = self._layer_pool(tokens, layer_of_token)
        fused = self.concat(pooled.reshape(tokens.shape[0], -1))
        attention = torch.full(
            (tokens.shape[0], tokens.shape[1]), 1.0 / max(tokens.shape[1], 1), device=tokens.device
        )
        return FusionOutput(fused, attention, observed)

    def _late_fusion(
        self, tokens: Tensor, layer_of_token: Tensor, observed: Tensor
    ) -> FusionOutput:
        pooled = self._layer_pool(tokens, layer_of_token)
        contributions = self.value(pooled * observed.unsqueeze(-1))
        count = observed.sum(dim=1, keepdim=True).clamp_min(1.0)
        fused = contributions.sum(dim=1) / count
        attention = torch.full(
            (tokens.shape[0], tokens.shape[1]), 1.0 / max(tokens.shape[1], 1), device=tokens.device
        )
        return FusionOutput(fused, attention, observed)

    def forward(
        self,
        tokens: Tensor,
        layer_of_token: Tensor,
        token_valid: Tensor,
        gate: Tensor,
        observed: Tensor,
    ) -> FusionOutput:
        if self.mode == CONCATENATION:
            return self._concatenation(tokens, layer_of_token, observed)
        if self.mode == LATE_FUSION:
            return self._late_fusion(tokens, layer_of_token, observed)

        additive = self.mode == ADDITIVE_GATING
        gated = self._gated_tokens(tokens, layer_of_token, gate, additive)
        context = gated.mean(dim=1) + self.context.unsqueeze(0)
        fused, weights = self._attention(gated, token_valid, context)
        if self.mode == GATED_AFTER:
            layer_gate = gate[:, layer_of_token]
            weights = self._masked_attention(
                torch.log(weights.clamp_min(1e-9)) + torch.log(layer_gate.clamp_min(1e-9)),
                token_valid,
            )
            values = self.value(tokens)
            fused = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
        return FusionOutput(fused, weights, gate if not additive else torch.ones_like(gate))
