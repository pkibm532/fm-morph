from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fm_morph import registry


@dataclass(frozen=True)
class MarkerBlock:
    programme: str
    start_fraction: float
    stop_fraction: float


MARKER_BLOCKS: tuple[MarkerBlock, ...] = (
    MarkerBlock(registry.ANGIOGENIC, 0.0, 0.45),
    MarkerBlock(registry.MYELOID, 0.45, 0.75),
    MarkerBlock(registry.T_EFFECTOR, 0.75, 1.0),
)


def programme_markers(genes: int) -> dict[str, np.ndarray]:
    markers: dict[str, np.ndarray] = {}
    for block in MARKER_BLOCKS:
        start = round(block.start_fraction * genes)
        stop = round(block.stop_fraction * genes)
        markers[block.programme] = np.arange(start, stop, dtype=np.int64)
    return markers


class _ProgrammeMarkerTable:
    def __init__(self) -> None:
        self._cache: dict[int, dict[str, np.ndarray]] = {}

    def __call__(self, genes: int) -> dict[str, np.ndarray]:
        if genes not in self._cache:
            self._cache[genes] = programme_markers(genes)
        return self._cache[genes]


PROGRAMME_MARKERS = _ProgrammeMarkerTable()


def programme_scores(expression: np.ndarray, markers: dict[str, np.ndarray]) -> np.ndarray:
    matrix = np.asarray(expression, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"expected a two-dimensional matrix, received shape {matrix.shape}")
    columns = [matrix[:, markers[programme]].mean(axis=1) for programme in registry.PROGRAMMES]
    return np.stack(columns, axis=1)


def standardise_scores(scores: np.ndarray) -> np.ndarray:
    matrix = np.asarray(scores, dtype=np.float64)
    centred = matrix - matrix.mean(axis=0, keepdims=True)
    scale = centred.std(axis=0, keepdims=True)
    scale = np.where(scale > 0.0, scale, 1.0)
    standardised: np.ndarray = centred / scale
    return standardised
