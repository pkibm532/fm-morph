"""Immune-microenvironment deconvolution into programme scores.

The deconvolution layer is not a separate assay: it is derived from the
transcriptome and expressed as continuous programme scores over the three
axes of interest rather than as cell counts, which is the representation the
fusion consumes.

Ref: Sec. 4.3 and Note 3.

The manuscript names the three programme axes but does not publish the marker
panel, so the gene-to-programme partition below is an ENGINEERING_DEFAULT that
is fixed, deterministic and exposed in configuration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fm_morph import registry


@dataclass(frozen=True)
class MarkerBlock:
    """A contiguous gene-index block standing in for one programme's panel."""

    programme: str
    start_fraction: float
    stop_fraction: float


MARKER_BLOCKS: tuple[MarkerBlock, ...] = (
    MarkerBlock(registry.ANGIOGENIC, 0.00, 0.45),
    MarkerBlock(registry.MYELOID, 0.45, 0.75),
    MarkerBlock(registry.T_EFFECTOR, 0.75, 1.00),
)


def programme_markers(genes: int) -> dict[str, np.ndarray]:
    """Index arrays of the marker panel for each programme."""
    markers: dict[str, np.ndarray] = {}
    for block in MARKER_BLOCKS:
        start = round(block.start_fraction * genes)
        stop = round(block.stop_fraction * genes)
        markers[block.programme] = np.arange(start, stop, dtype=np.int64)
    return markers


class _ProgrammeMarkerTable:
    """Lazily built marker table keyed by the transcriptome width."""

    def __init__(self) -> None:
        self._cache: dict[int, dict[str, np.ndarray]] = {}

    def __call__(self, genes: int) -> dict[str, np.ndarray]:
        if genes not in self._cache:
            self._cache[genes] = programme_markers(genes)
        return self._cache[genes]


PROGRAMME_MARKERS = _ProgrammeMarkerTable()


def programme_scores(expression: np.ndarray, markers: dict[str, np.ndarray]) -> np.ndarray:
    """Mean expression over each programme's marker panel.

    ``expression`` has shape ``(samples, genes)``; the result has shape
    ``(samples, 3)`` ordered as the programme tuple in the registry.
    """
    matrix = np.asarray(expression, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"expected a two-dimensional matrix, received shape {matrix.shape}")
    columns = [matrix[:, markers[programme]].mean(axis=1) for programme in registry.PROGRAMMES]
    return np.stack(columns, axis=1)


def standardise_scores(scores: np.ndarray) -> np.ndarray:
    """Centre and scale each programme column to unit variance."""
    matrix = np.asarray(scores, dtype=np.float64)
    centred = matrix - matrix.mean(axis=0, keepdims=True)
    scale = centred.std(axis=0, keepdims=True)
    scale = np.where(scale > 0.0, scale, 1.0)
    standardised: np.ndarray = centred / scale
    return standardised
