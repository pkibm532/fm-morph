"""Transcriptome foundation backbone with a masked-token objective.

The backbone is a transformer over gene tokens trained with a masked-token
reconstruction objective on bulk transcriptomes. It exposes the two things the
fusion needs: a reconstruction path for the reconstruction-confidence proxy,
and a programme-score head. Weights are loaded from a public checkpoint when
one is configured, and the block-freezing schedule of Table 7 varies how many
top blocks stay trainable.

Ref: Sec. 4.5-4.6, Table 7.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class BackboneConfig:
    """Backbone geometry."""

    genes: int = 480
    hidden_dim: int = 128
    layers: int = 6
    heads: int = 4
    ffn_dim: int = 512
    dropout: float = 0.1
    mask_fraction: float = 0.15
    programmes: int = 3


class TransformerBlock(nn.Module):
    """Pre-norm multi-head self-attention block with a feed-forward path."""

    def __init__(self, hidden_dim: int, heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        normed: Tensor = self.norm_attention(tokens)
        attended, _ = self.attention(normed, normed, normed, need_weights=False)
        tokens = tokens + self.dropout(attended)
        result: Tensor = tokens + self.dropout(self.ffn(self.norm_ffn(tokens)))
        return result


class TranscriptomeFoundation(nn.Module):
    """Gene-token transformer with a masked-token objective and a programme head."""

    def __init__(self, config: BackboneConfig) -> None:
        super().__init__()
        self.config = config
        self.value_projection = nn.Linear(1, config.hidden_dim)
        self.gene_embedding = nn.Parameter(torch.zeros(config.genes, config.hidden_dim))
        self.mask_token = nn.Parameter(torch.zeros(config.hidden_dim))
        self.blocks = nn.ModuleList(
            TransformerBlock(config.hidden_dim, config.heads, config.ffn_dim, config.dropout)
            for _ in range(config.layers)
        )
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.decoder = nn.Linear(config.hidden_dim, 1)
        self.programme_head = nn.Linear(config.hidden_dim, config.programmes)
        nn.init.normal_(self.gene_embedding, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)

    def tokenise(self, expression: Tensor, masked: Tensor | None = None) -> Tensor:
        """Embed gene values as tokens, substituting the mask token where masked."""
        tokens = self.value_projection(expression.unsqueeze(-1)) + self.gene_embedding.unsqueeze(0)
        if masked is not None:
            substitute = masked.unsqueeze(-1).to(tokens.dtype)
            tokens = tokens * (1.0 - substitute) + self.mask_token.view(1, 1, -1) * substitute
        embedded: Tensor = tokens
        return embedded

    def encode(self, tokens: Tensor) -> Tensor:
        for block in self.blocks:
            tokens = block(tokens)
        normalised: Tensor = self.norm(tokens)
        return normalised

    def forward(self, expression: Tensor, masked: Tensor | None = None) -> Tensor:
        return self.encode(self.tokenise(expression, masked))

    def reconstruct(self, hidden: Tensor, positions: Tensor) -> Tensor:
        """Predict the masked expression value at the given gene positions."""
        index = positions.view(1, -1, 1).expand(hidden.shape[0], -1, hidden.shape[-1])
        gathered = torch.gather(hidden, 1, index)
        decoded: Tensor = self.decoder(gathered).squeeze(-1)
        return decoded

    def pooled_tokens(self, hidden: Tensor) -> Tensor:
        pooled: Tensor = hidden.mean(dim=1)
        return pooled

    def programme_scores(self, hidden: Tensor) -> Tensor:
        scores: Tensor = self.programme_head(self.pooled_tokens(hidden))
        return scores

    def freeze_blocks(self, trainable_blocks: int) -> int:
        """Freeze all but the top ``trainable_blocks`` blocks; return how many stayed trainable."""
        resolved = max(0, min(trainable_blocks, len(self.blocks)))
        frozen = len(self.blocks) - resolved
        embedding_trainable = frozen == 0
        for parameter in self.value_projection.parameters():
            parameter.requires_grad_(embedding_trainable)
        self.gene_embedding.requires_grad_(embedding_trainable)
        self.mask_token.requires_grad_(embedding_trainable)
        for index, block in enumerate(self.blocks):
            trainable = index >= frozen
            for parameter in block.parameters():
                parameter.requires_grad_(trainable)
        return resolved

    def trainable_parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def load_checkpoint(self, path: str) -> dict[str, object]:
        """Load backbone weights from a public checkpoint, reporting what was read."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else {}
        if not isinstance(state, dict):
            raise TypeError("checkpoint does not hold a state dictionary")
        missing, unexpected = self.load_state_dict(state, strict=False)
        return {
            "path": path,
            "loaded_keys": len(state),
            "missing_keys": len(missing),
            "unexpected_keys": len(unexpected),
        }


def mask_vector(dim: int, fraction: float, generator: torch.Generator | None = None) -> Tensor:
    """Bernoulli mask over measurement positions, with at least one position set.

    One mask is drawn per layer and per step and shared across the batch, which
    is the masked-token scheme Algorithm 1 line 7 describes.
    """
    masked = torch.rand(dim, generator=generator) < fraction
    if not bool(masked.any()):
        masked[torch.randint(0, dim, (1,), generator=generator)] = True
    return masked
