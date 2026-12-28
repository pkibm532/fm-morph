"""Per-layer preprocessing.

Each layer is preprocessed differently by design: the transcriptome is
variance-stabilised, the driver panel keeps an explicit missingness channel,
allele-specific copy number is carried as ordered levels and aggregated to the
gene level, and methylation promoter scores are standardised. All fitted
statistics come from the training split alone.

Ref: Sec. 4.3 and Note 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fm_morph import registry
from fm_morph.data.schema import Cohort, PatientRecord, raw_dimensions


@dataclass
class PreprocessingStatistics:
    """Statistics fitted on the training split and frozen thereafter."""

    gene_mean: np.ndarray = field(default_factory=lambda: np.zeros(0))
    gene_scale: np.ndarray = field(default_factory=lambda: np.ones(0))
    methylation_mean: dict[str, np.ndarray] = field(default_factory=dict)
    methylation_scale: dict[str, np.ndarray] = field(default_factory=dict)
    copy_number_mean: float = 0.0
    copy_number_scale: float = 1.0
    deconvolution_mean: np.ndarray = field(default_factory=lambda: np.zeros(0))
    deconvolution_scale: np.ndarray = field(default_factory=lambda: np.ones(0))

    def as_dict(self) -> dict[str, object]:
        return {
            "gene_mean": self.gene_mean.tolist(),
            "gene_scale": self.gene_scale.tolist(),
            "methylation_sites": sorted(self.methylation_mean),
            "copy_number_mean": self.copy_number_mean,
            "copy_number_scale": self.copy_number_scale,
            "deconvolution_mean": self.deconvolution_mean.tolist(),
            "deconvolution_scale": self.deconvolution_scale.tolist(),
        }


def _collect(records: tuple[PatientRecord, ...], modality: str) -> np.ndarray | None:
    present = [record.layer(modality) for record in records if modality in record.observed_set]
    stacked = [layer for layer in present if layer is not None]
    if not stacked:
        return None
    return np.stack(stacked, axis=0)


def variance_stabilise(expression: np.ndarray) -> np.ndarray:
    """log1p of library-size-scaled counts, the stabilising step of Note 3."""
    matrix = np.asarray(expression, dtype=np.float64)
    library = np.clip(matrix.sum(axis=1, keepdims=True), 1e-9, None)
    scaled = matrix / library * float(matrix.shape[1])
    stabilised: np.ndarray = np.log1p(np.clip(scaled, 0.0, None))
    return stabilised


def fit_preprocessing(
    records: tuple[PatientRecord, ...], site_by_record: dict[str, str]
) -> PreprocessingStatistics:
    """Fit every layer statistic on the training split."""
    statistics = PreprocessingStatistics()

    expression = _collect(records, registry.TRANSCRIPTOME)
    if expression is not None:
        stabilised = variance_stabilise(expression)
        statistics.gene_mean = stabilised.mean(axis=0)
        scale = stabilised.std(axis=0)
        statistics.gene_scale = np.where(scale > 0.0, scale, 1.0)

    for site in sorted(set(site_by_record.values())):
        subset = tuple(
            record for record in records if site_by_record.get(record.patient_id) == site
        )
        methylation = _collect(subset, registry.METHYLATION)
        if methylation is not None:
            statistics.methylation_mean[site] = methylation.mean(axis=0)
            scale = methylation.std(axis=0)
            statistics.methylation_scale[site] = np.where(scale > 0.0, scale, 1.0)

    copy_number = _collect(records, registry.COPY_NUMBER)
    if copy_number is not None:
        statistics.copy_number_mean = float(copy_number.mean())
        statistics.copy_number_scale = float(copy_number.std()) or 1.0

    deconvolution = _collect(records, registry.DECONVOLUTION)
    if deconvolution is not None:
        statistics.deconvolution_mean = deconvolution.mean(axis=0)
        scale = deconvolution.std(axis=0)
        statistics.deconvolution_scale = np.where(scale > 0.0, scale, 1.0)
    return statistics


def transform_layer(
    record: PatientRecord,
    modality: str,
    statistics: PreprocessingStatistics,
) -> np.ndarray:
    """Apply the frozen statistics to one observed layer."""
    layer = record.layer(modality)
    if layer is None:
        raise KeyError(f"record {record.patient_id} does not observe {modality}")
    values = np.asarray(layer, dtype=np.float64)
    if modality == registry.TRANSCRIPTOME:
        stabilised = np.asarray(variance_stabilise(values[None, :])[0], dtype=np.float64)
        if statistics.gene_mean.shape[0] == stabilised.shape[0]:
            standardised: np.ndarray = (stabilised - statistics.gene_mean) / statistics.gene_scale
            return standardised
        return stabilised
    if modality == registry.METHYLATION:
        mean = statistics.methylation_mean.get(record.site)
        scale = statistics.methylation_scale.get(record.site)
        if mean is None or scale is None or mean.shape[0] != values.shape[0]:
            return values
        centred: np.ndarray = (values - mean) / scale
        return centred
    if modality == registry.COPY_NUMBER:
        shifted: np.ndarray = (values - statistics.copy_number_mean) / statistics.copy_number_scale
        return shifted
    if modality == registry.DECONVOLUTION:
        if statistics.deconvolution_mean.shape[0] == values.shape[0]:
            rescaled: np.ndarray = (
                values - statistics.deconvolution_mean
            ) / statistics.deconvolution_scale
            return rescaled
        return values
    return values


def transform_record(
    record: PatientRecord, statistics: PreprocessingStatistics
) -> dict[str, np.ndarray]:
    """Apply the frozen statistics to every observed layer of a record."""
    return {modality: transform_layer(record, modality, statistics) for modality in record.observed}


def feature_widths(record_cohort: Cohort) -> dict[str, int]:
    """Raw measurement width of each layer, taken from the widest observed record."""
    widths = dict.fromkeys(registry.MODALITIES, 0)
    for record in record_cohort.records:
        for modality in record.observed:
            layer = record.layer(modality)
            if layer is not None:
                widths[modality] = max(widths[modality], int(layer.shape[0]))
    defaults = raw_dimensions()
    for modality in registry.MODALITIES:
        if widths[modality] == 0:
            widths[modality] = defaults[modality]
    return widths


def site_index(record_cohort: Cohort) -> dict[str, str]:
    return {record.patient_id: record.site for record in record_cohort.records}
