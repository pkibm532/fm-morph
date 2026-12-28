"""Cohort schema, synthetic generator, preprocessing, splitting and loaders."""

from fm_morph.data.dataset import ModalityBatch, MultiOmicsDataset, collate_records, record_tensor
from fm_morph.data.deconvolution import (
    MARKER_BLOCKS,
    PROGRAMME_MARKERS,
    programme_scores,
    standardise_scores,
)
from fm_morph.data.preprocessing import (
    PreprocessingStatistics,
    feature_widths,
    fit_preprocessing,
    site_index,
    transform_layer,
    transform_record,
    variance_stabilise,
)
from fm_morph.data.public_resources import (
    PUBLIC_RESOURCES,
    ResourceDescriptor,
    cell_line_provenance,
    cross_omic_consistency,
)
from fm_morph.data.schema import Cohort, PatientRecord, raw_dimensions
from fm_morph.data.splitting import (
    SplitAssignment,
    leakage_report,
    split_cohort,
    stratified_patient_split,
)
from fm_morph.data.synthetic import (
    SyntheticCohortParameters,
    calibrate_latent_correlation,
    generate_cohort,
    largest_remainder,
    phenotype_mask,
    phenotype_prevalence_from_latent,
    stratum_event_rate_from_latent,
)

__all__ = [
    "MARKER_BLOCKS",
    "PROGRAMME_MARKERS",
    "PUBLIC_RESOURCES",
    "Cohort",
    "ModalityBatch",
    "MultiOmicsDataset",
    "PatientRecord",
    "PreprocessingStatistics",
    "ResourceDescriptor",
    "SplitAssignment",
    "SyntheticCohortParameters",
    "calibrate_latent_correlation",
    "cell_line_provenance",
    "collate_records",
    "cross_omic_consistency",
    "feature_widths",
    "fit_preprocessing",
    "generate_cohort",
    "largest_remainder",
    "leakage_report",
    "phenotype_mask",
    "phenotype_prevalence_from_latent",
    "programme_scores",
    "raw_dimensions",
    "record_tensor",
    "site_index",
    "split_cohort",
    "standardise_scores",
    "stratified_patient_split",
    "stratum_event_rate_from_latent",
    "transform_layer",
    "transform_record",
    "variance_stabilise",
]
