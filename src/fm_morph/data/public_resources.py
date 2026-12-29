"""Public resources the study is assembled from and cross-checks against.

The retrospective supporting cohort and the independent external cohort are
assembled from the public repositories and published supplementary datasets
listed in data/public_cohorts.py and dataset_urls.txt. The three resources below
carry the cross-omic consistency check, the CPTAC contribution to the first
source collection and the public cell-line expression reference; none of them
is a restricted or institution-held resource.

Ref: Sec. 4.3, Sec. 4.5 and the Data and Code Availability statements.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np

from fm_morph import registry


@dataclass(frozen=True)
class ResourceDescriptor:
    """Identity and role of one public resource."""

    key: str
    title: str
    landing_page: str
    licence: str
    role: str
    access: str


PUBLIC_RESOURCES: tuple[ResourceDescriptor, ...] = (
    ResourceDescriptor(
        key="tcga_kirc",
        title="The Cancer Genome Atlas Kidney Renal Clear Cell Carcinoma (TCGA-KIRC)",
        landing_page="https://portal.gdc.cancer.gov/projects/TCGA-KIRC",
        licence="NIH Genomic Data Sharing policy; open tier for gene-level matrices",
        role="open repository contributing derived gene-level matrices to Collection 1 and the cross-omic consistency check",
        access="open tier; no registration required for the derived gene-level matrices",
    ),
    ResourceDescriptor(
        key="cptac_ccrcc",
        title="Clinical Proteomic Tumor Analysis Consortium clear-cell collection (CPTAC-CCRCC)",
        landing_page="https://www.cancerimagingarchive.net/collection/cptac-ccrcc/",
        licence="TCIA data usage policy",
        role="open repository contributing derived feature matrices to Collection 1 and the cross-omic consistency check",
        access="public release of the Phase 3 cohort",
    ),
    ResourceDescriptor(
        key="depmap",
        title="Cancer Cell Line Encyclopedia with the Dependency Map (CCLE / DepMap)",
        landing_page="https://depmap.org/portal/data_page/?tab=allData",
        licence="DepMap data is released for research use; see the portal terms",
        role="public cell-line expression reference only; not used for model training or evaluation",
        access="open public release",
    ),
)


def resource_by_key(key: str) -> ResourceDescriptor:
    for descriptor in PUBLIC_RESOURCES:
        if descriptor.key == key:
            return descriptor
    raise KeyError(f"unknown public resource {key!r}")


def cross_omic_consistency(
    driver_matrix: np.ndarray, programme_scores: np.ndarray
) -> dict[str, float]:
    """Spearman agreement between driver-panel burden and each programme score.

    This is the cross-omic check the manuscript describes: an independent
    cohort verifies that the layers agree on direction rather than supplying a
    clinical endpoint.
    """
    drivers = np.asarray(driver_matrix, dtype=np.float64)
    programmes = np.asarray(programme_scores, dtype=np.float64)
    if drivers.ndim != 2 or programmes.ndim != 2:
        raise ValueError("both inputs must be two-dimensional")
    if drivers.shape[0] != programmes.shape[0]:
        raise ValueError("driver matrix and programme scores must share the sample axis")
    burden = drivers.mean(axis=1)
    from fm_morph.utils.numerics import spearman_correlation

    return {
        programme: spearman_correlation(burden, programmes[:, index])
        for index, programme in enumerate(registry.PROGRAMMES)
    }


def resource_manifest(note: str) -> dict[str, object]:
    """Descriptors of every external resource, for the preparation script."""
    return {
        "note": note,
        "resources": [
            {
                "key": descriptor.key,
                "title": descriptor.title,
                "landing_page": descriptor.landing_page,
                "licence": descriptor.licence,
                "role": descriptor.role,
                "access": descriptor.access,
            }
            for descriptor in PUBLIC_RESOURCES
        ],
        "redistributed_payloads": [],
    }


def write_resource_manifest(path: pathlib.Path, note: str) -> dict[str, object]:
    """Write the resource manifest atomically and return it."""
    from fm_morph.utils.io import write_json_atomic

    manifest = resource_manifest(note)
    write_json_atomic(path, manifest)
    return manifest
