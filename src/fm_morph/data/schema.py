from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fm_morph import registry

COHORTS: tuple[str, ...] = ("retrospective", "external")
IMDC_STRATA: tuple[str, ...] = ("favourable", "intermediate", "poor")


@dataclass(frozen=True)
class PatientRecord:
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
        return np.asarray(self.programme_scores, dtype=np.float64)


@dataclass(frozen=True)
class Cohort:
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
        return Cohort(self.name, tuple((r for r, k in zip(self.records, keep) if k)))


def raw_dimensions(
    genes: int = 480,
    driver_genes: int = 450,
    copy_number_segments: int = 320,
    methylation_probes: int = 100,
    deconvolution_features: int = 40,
) -> dict[str, int]:
    return {
        registry.TRANSCRIPTOME: genes,
        registry.DRIVER_PANEL: 2 * driver_genes,
        registry.COPY_NUMBER: copy_number_segments,
        registry.METHYLATION: methylation_probes,
        registry.DECONVOLUTION: deconvolution_features,
    }
