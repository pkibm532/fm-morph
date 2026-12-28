"""Cohort schema.

Every record carries the five molecular layers of Sec. 4.3, the outcome of
Sec. 4.2 and the clinical descriptors the subgroup analyses stratify on
(Sec. 4.10).

Ref: Sec. 4.1-4.3, Tables 1, 6 and S11.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fm_morph import registry

COHORTS: tuple[str, ...] = (
    "retrospective",
    "prospective",
    "external",
)

IMDC_STRATA: tuple[str, ...] = ("favourable", "intermediate", "poor")


@dataclass(frozen=True)
class PatientRecord:
    """One patient-level molecular record."""

    patient_id: str
    cohort: str
    site: str
    region: str
    label: int
    regimen: str
    imdc: str
    sarcomatoid: bool
    metastatic_sites: int
    prior_nephrectomy: bool
    observed: tuple[str, ...]
    layers: dict[str, np.ndarray] = field(default_factory=dict)
    programme_scores: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    @property
    def observed_set(self) -> frozenset[str]:
        return frozenset(self.observed)

    def layer(self, modality: str) -> np.ndarray | None:
        return self.layers.get(modality)

    def measured_programme_scores(self) -> np.ndarray:
        """Programme scores on the three axes the phenotype is defined over."""
        return np.asarray(self.programme_scores, dtype=np.float64)


@dataclass(frozen=True)
class Cohort:
    """A named set of records plus its declared population size."""

    name: str
    records: tuple[PatientRecord, ...]

    def __len__(self) -> int:
        return len(self.records)

    @property
    def labels(self) -> np.ndarray:
        return np.asarray([record.label for record in self.records], dtype=np.int64)

    @property
    def sites(self) -> np.ndarray:
        return np.asarray([record.site for record in self.records], dtype=object)

    @property
    def prevalence(self) -> float:
        return float(self.labels.mean()) if self.records else 0.0

    def modality_availability(self) -> dict[str, float]:
        size = len(self.records)
        availability: dict[str, float] = {}
        for modality in registry.MODALITIES:
            if size == 0:
                availability[modality] = 0.0
                continue
            observed = sum(1.0 for record in self.records if modality in record.observed_set)
            availability[modality] = observed / size
        return availability

    def subset(self, mask: np.ndarray) -> Cohort:
        keep = np.asarray(mask, dtype=bool)
        if keep.shape[0] != len(self.records):
            raise ValueError("mask length does not match cohort size")
        return Cohort(self.name, tuple(r for r, k in zip(self.records, keep) if k))


def raw_dimensions(
    genes: int = 480,
    driver_genes: int = 450,
    copy_number_segments: int = 320,
    methylation_probes: int = 100,
    deconvolution_features: int = 40,
) -> dict[str, int]:
    """Raw measurement width of each layer.

    The driver panel carries an explicit missingness channel, so its width is
    twice the number of assayed genes.

    Ref: Sec. 4.3 and Note 3.
    """
    return {
        registry.TRANSCRIPTOME: genes,
        registry.DRIVER_PANEL: 2 * driver_genes,
        registry.COPY_NUMBER: copy_number_segments,
        registry.METHYLATION: methylation_probes,
        registry.DECONVOLUTION: deconvolution_features,
    }
