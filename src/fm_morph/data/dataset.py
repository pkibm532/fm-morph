"""Torch dataset and collation over multi-omics records.

A record is presented as one zero-filled vector per layer plus an observation
mask, so the fusion consumes only the layers that were measured.

Ref: Sec. 4.3-4.4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from fm_morph import registry
from fm_morph.data.preprocessing import PreprocessingStatistics, transform_layer
from fm_morph.data.schema import Cohort, PatientRecord


@dataclass(frozen=True)
class ModalityBatch:
    """A collated mini-batch."""

    features: dict[str, Tensor]
    mask: Tensor
    label: Tensor
    index: Tensor
    patient_ids: tuple[str, ...]
    sites: tuple[str, ...]

    @property
    def size(self) -> int:
        return int(self.label.shape[0])

    def to(self, device: torch.device | str) -> ModalityBatch:
        return ModalityBatch(
            features={name: tensor.to(device) for name, tensor in self.features.items()},
            mask=self.mask.to(device),
            label=self.label.to(device),
            index=self.index.to(device),
            patient_ids=self.patient_ids,
            sites=self.sites,
        )


class MultiOmicsDataset(Dataset[dict[str, object]]):
    """One item per patient record; missing layers are zero with mask zero."""

    def __init__(
        self,
        records: Cohort,
        statistics: PreprocessingStatistics,
        widths: dict[str, int],
    ) -> None:
        self.records = records.records
        self.statistics = statistics
        self.widths = widths
        self.modalities = registry.MODALITIES

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        vectors: dict[str, np.ndarray] = {}
        mask = np.zeros(len(self.modalities), dtype=np.float32)
        for position, modality in enumerate(self.modalities):
            width = self.widths[modality]
            vector = np.zeros(width, dtype=np.float32)
            if modality in record.observed_set:
                transformed = transform_layer(record, modality, self.statistics)
                clipped = transformed[:width]
                vector[: clipped.shape[0]] = clipped.astype(np.float32)
                mask[position] = 1.0
            vectors[modality] = vector
        return {
            "features": vectors,
            "mask": mask,
            "label": np.float32(record.label),
            "index": int(index),
            "patient_id": record.patient_id,
            "site": record.site,
        }


def collate_records(items: list[dict[str, object]]) -> ModalityBatch:
    """Stack per-record dictionaries into one batch."""
    first = items[0]
    feature_map = first["features"]
    if not isinstance(feature_map, dict):
        raise TypeError("record features must be a mapping")
    names = list(feature_map)
    features = {
        name: torch.stack([torch.as_tensor(item["features"][name]) for item in items])  # type: ignore[index]
        for name in names
    }
    mask = torch.stack([torch.as_tensor(item["mask"]) for item in items])
    label = torch.stack([torch.as_tensor(item["label"]) for item in items]).to(torch.float32)
    index = torch.as_tensor([cast(int, item["index"]) for item in items], dtype=torch.long)
    return ModalityBatch(
        features=features,
        mask=mask,
        label=label,
        index=index,
        patient_ids=tuple(str(item["patient_id"]) for item in items),
        sites=tuple(str(item["site"]) for item in items),
    )


def record_tensor(
    record: PatientRecord, statistics: PreprocessingStatistics, widths: dict[str, int]
) -> ModalityBatch:
    """Wrap a single record as a batch of one, for inference-time scoring."""
    dataset = MultiOmicsDataset(Cohort("single", (record,)), statistics, widths)
    return collate_records([dataset[0]])
