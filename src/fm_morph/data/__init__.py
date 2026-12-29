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
from fm_morph.data.public_cohorts import (
    CURATION_NOTES,
    SOURCE_ACCESSIONS,
    SOURCE_COLLECTIONS,
    CuratedRecord,
    assemble_public_cohort,
    classify_outcome,
    collection_totals,
    is_eligible,
    primary_refractory_label,
    read_derived_cohorts,
    write_derived_cohorts,
)
from fm_morph.data.public_resources import (
    PUBLIC_RESOURCES,
    ResourceDescriptor,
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
    "CURATION_NOTES",
    "MARKER_BLOCKS",
    "PROGRAMME_MARKERS",
    "PUBLIC_RESOURCES",
    "SOURCE_ACCESSIONS",
    "SOURCE_COLLECTIONS",
    "Cohort",
    "CuratedRecord",
    "ModalityBatch",
    "MultiOmicsDataset",
    "PatientRecord",
    "PreprocessingStatistics",
    "ResourceDescriptor",
    "SplitAssignment",
    "SyntheticCohortParameters",
    "assemble_public_cohort",
    "calibrate_latent_correlation",
    "classify_outcome",
    "collate_records",
    "collection_totals",
    "cross_omic_consistency",
    "feature_widths",
    "fit_preprocessing",
    "generate_cohort",
    "is_eligible",
    "largest_remainder",
    "leakage_report",
    "phenotype_mask",
    "phenotype_prevalence_from_latent",
    "primary_refractory_label",
    "programme_scores",
    "raw_dimensions",
    "read_derived_cohorts",
    "record_tensor",
    "site_index",
    "split_cohort",
    "standardise_scores",
    "stratified_patient_split",
    "stratum_event_rate_from_latent",
    "transform_layer",
    "transform_record",
    "variance_stabilise",
    "write_derived_cohorts",
]
