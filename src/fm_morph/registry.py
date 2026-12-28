"""Study registry: cohort shape, modality geometry and training constants.

Every value here is either read from the manuscript or declared as an
engineering default. Values read from the manuscript cite the table or section
they come from; values the manuscript does not state are marked
``ENGINEERING_DEFAULT`` and are exposed in configuration.

Ref: Tables 1-7, Supplementary Tables S2-S21, Sec. 4.3-4.9.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

# ---------------------------------------------------------------------------
# Modalities. Sec. 4.3 lists five molecular layers; the immune deconvolution
# layer is derived from the transcriptome assay, so the two share a source.
# ---------------------------------------------------------------------------

TRANSCRIPTOME: Final[str] = "transcriptome"
DRIVER_PANEL: Final[str] = "driver_panel"
COPY_NUMBER: Final[str] = "copy_number"
METHYLATION: Final[str] = "methylation"
DECONVOLUTION: Final[str] = "deconvolution"

MODALITIES: Final[tuple[str, ...]] = (
    TRANSCRIPTOME,
    DECONVOLUTION,
    COPY_NUMBER,
    DRIVER_PANEL,
    METHYLATION,
)

MODALITY_INDEX: Final[dict[str, int]] = {name: index for index, name in enumerate(MODALITIES)}

# Ref: Table 1, "Modality availability in the retrospective cohort (%)".
MODALITY_AVAILABILITY: Final[dict[str, float]] = {
    TRANSCRIPTOME: 0.968,
    DECONVOLUTION: 0.968,
    DRIVER_PANEL: 0.884,
    COPY_NUMBER: 0.812,
    METHYLATION: 0.637,
}

# Raw measurement dimensionality per layer. The manuscript states the aggregate
# token count of the raw-dimensionality scheme (1840, Table S4) and that the
# driver panel dominates it by token count; the split below reproduces both.
# ENGINEERING_DEFAULT: within-layer allocation.
RAW_DIMENSIONS: Final[dict[str, int]] = {
    TRANSCRIPTOME: 480,
    DRIVER_PANEL: 900,
    COPY_NUMBER: 320,
    METHYLATION: 100,
    DECONVOLUTION: 40,
}

# Intrinsic dimensionality per layer, used by the selected tokenisation scheme.
# The manuscript fixes the aggregate at 1420 tokens for a patient with all five
# layers observed (Table S4) and selects this scheme; the per-layer split is an
# ENGINEERING_DEFAULT that reproduces the reported aggregate.
INTRINSIC_DIMENSIONS: Final[dict[str, int]] = {
    TRANSCRIPTOME: 1200,
    DECONVOLUTION: 96,
    COPY_NUMBER: 64,
    DRIVER_PANEL: 40,
    METHYLATION: 20,
}

# Ref: Table S4, token counts per patient with all five layers observed.
TOKENS_RAW_PROPORTIONAL: Final[int] = 1840
TOKENS_EQUAL_PER_LAYER: Final[int] = 1280
TOKENS_INTRINSIC_PROPORTIONAL: Final[int] = 1420
TOKENS_SINGLE_POOLED: Final[int] = 5
EQUAL_TOKENS_PER_LAYER: Final[int] = TOKENS_EQUAL_PER_LAYER // len(MODALITIES)

# ---------------------------------------------------------------------------
# Programmes. Sec. 4.3 and Fig. 2 name three programme axes; Table S13 adds
# antigen presentation and hypoxia as secondary programme scores.
# ---------------------------------------------------------------------------

ANGIOGENIC: Final[str] = "angiogenic"
MYELOID: Final[str] = "myeloid_suppressive"
T_EFFECTOR: Final[str] = "t_effector"

PROGRAMMES: Final[tuple[str, ...]] = (ANGIOGENIC, MYELOID, T_EFFECTOR)

DICHOTOMY_STATUS_AXIS: Final[tuple[str, ...]] = (MYELOID, ANGIOGENIC)

SECONDARY_PROGRAMMES: Final[tuple[str, ...]] = ("antigen_presentation", "hypoxia")

# Ref: Table S13, "Score difference, refractory minus non-refractory".
PROGRAMME_EFFECT_SD: Final[dict[str, float]] = {
    ANGIOGENIC: -0.61,
    MYELOID: 0.74,
    T_EFFECTOR: -0.28,
    "antigen_presentation": -0.22,
    "hypoxia": 0.19,
}

PROGRAMME_EFFECT_CI: Final[dict[str, tuple[float, float]]] = {
    ANGIOGENIC: (-0.72, -0.50),
    MYELOID: (0.63, 0.85),
    T_EFFECTOR: (-0.38, -0.18),
    "antigen_presentation": (-0.33, -0.11),
    "hypoxia": (0.08, 0.30),
}

# Ref: Table S13, combined phenotype prevalence.
PHENOTYPE_PREVALENCE_REFRACTORY: Final[float] = 0.614
PHENOTYPE_PREVALENCE_NON_REFRACTORY: Final[float] = 0.228

# Ref: Table S13, gene-set enrichment for the two defining programmes.
GSEA_ANGIOGENIC: Final[tuple[float, float]] = (-1.84, 0.002)
GSEA_MYELOID: Final[tuple[float, float]] = (2.07, 0.001)

# ---------------------------------------------------------------------------
# Cohort. Ref: Sec. 2.1 and Table 1.
# ---------------------------------------------------------------------------

RETROSPECTIVE_PATIENTS: Final[int] = 4712
RETROSPECTIVE_EVENTS: Final[int] = 1244
DEVELOPMENT_PATIENTS: Final[int] = 3298
INTERNAL_VALIDATION_PATIENTS: Final[int] = 706
RETROSPECTIVE_TEST_PATIENTS: Final[int] = 708
PROSPECTIVE_PATIENTS: Final[int] = 768
PROSPECTIVE_EVENTS: Final[int] = 182
EXTERNAL_PATIENTS: Final[int] = 1084
EXTERNAL_EVENTS: Final[int] = 295

OUTCOME_WINDOW_MONTHS: Final[int] = 6

# Ref: Table 1, outcome ascertainment.
INTER_ADJUDICATOR_AGREEMENT_PRIMARY: Final[float] = 0.89
INTER_ADJUDICATOR_AGREEMENT_TOXICITY: Final[float] = 0.84
THIRD_ADJUDICATOR_RESOLVED_FRACTION: Final[float] = 0.061


@dataclass(frozen=True)
class Site:
    """One accrual site of the retrospective supporting cohort."""

    code: str
    region: str
    patients: int
    events: int
    auroc: float


# Ref: Table 1, "Site composition of the retrospective supporting cohort".
SITES: Final[tuple[Site, ...]] = (
    Site("A", "I", 1284, 322, 0.801),
    Site("B", "I", 1108, 302, 0.776),
    Site("C", "II", 947, 254, 0.793),
    Site("D", "II", 823, 213, 0.769),
    Site("E", "III", 550, 153, 0.784),
)

SITE_CODES: Final[tuple[str, ...]] = tuple(site.code for site in SITES)
REGION_CODES: Final[tuple[str, ...]] = ("I", "II", "III")

# Ref: Table 1, "Region composition".
REGION_PATIENTS: Final[dict[str, int]] = {"I": 2392, "II": 1770, "III": 550}
REGION_EVENTS: Final[dict[str, int]] = {"I": 624, "II": 467, "III": 153}
REGION_AUROC: Final[dict[str, float]] = {"I": 0.789, "II": 0.783, "III": 0.784}


@dataclass(frozen=True)
class ExternalSite:
    """One site of the independent external cohort."""

    code: str
    patients: int
    events: int
    auroc: float


# Ref: Table 6, independent external cohort.
EXTERNAL_SITES: Final[tuple[ExternalSite, ...]] = (
    ExternalSite("F", 402, 112, 0.791),
    ExternalSite("G", 371, 98, 0.783),
    ExternalSite("H", 311, 85, 0.782),
)

# ---------------------------------------------------------------------------
# Treatment regimen strata. Ref: Table S16 and Table 6.
# ---------------------------------------------------------------------------

IO_TKI: Final[str] = "IO+TKI"
IO_IO: Final[str] = "IO+IO"

REGIMENS: Final[tuple[str, ...]] = (IO_TKI, IO_IO)

REGIMEN_STRATUM_PATIENTS: Final[dict[str, int]] = {IO_TKI: 3402, IO_IO: 1310}
REGIMEN_ODDS_RATIO: Final[dict[str, float]] = {IO_TKI: 2.74, IO_IO: 2.51}
REGIMEN_ODDS_RATIO_CI: Final[dict[str, tuple[float, float]]] = {
    IO_TKI: (1.91, 3.93),
    IO_IO: (1.58, 3.99),
}
REGIMEN_INTERACTION_P: Final[float] = 0.63

PROSPECTIVE_REGIMEN_PATIENTS: Final[dict[str, int]] = {IO_TKI: 549, IO_IO: 219}
PROSPECTIVE_REGIMEN_EVENTS: Final[dict[str, int]] = {IO_TKI: 131, IO_IO: 51}
PROSPECTIVE_REGIMEN_AUROC: Final[dict[str, float]] = {IO_TKI: 0.794, IO_IO: 0.782}

# Ref: Table S16, interaction with tumour burden and prior nephrectomy.
TUMOUR_BURDEN_ODDS_RATIO: Final[float] = 2.61
TUMOUR_BURDEN_CI: Final[tuple[float, float]] = (1.84, 3.70)
TUMOUR_BURDEN_INTERACTION_P: Final[float] = 0.71
NEPHRECTOMY_ODDS_RATIO: Final[float] = 2.44
NEPHRECTOMY_CI: Final[tuple[float, float]] = (1.66, 3.59)
NEPHRECTOMY_INTERACTION_P: Final[float] = 0.55

# ---------------------------------------------------------------------------
# Immune-microenvironment strata. Ref: Table S14.
# ---------------------------------------------------------------------------

MYELOID_HIGH_ANGIOGENIC_LOW: Final[str] = "myeloid_high_angiogenic_low"
MYELOID_HIGH_ANGIOGENIC_HIGH: Final[str] = "myeloid_high_angiogenic_high"
MYELOID_LOW_ANGIOGENIC_LOW: Final[str] = "myeloid_low_angiogenic_low"
MYELOID_LOW_ANGIOGENIC_HIGH: Final[str] = "myeloid_low_angiogenic_high"

IMMUNE_STRATA: Final[tuple[str, ...]] = (
    MYELOID_HIGH_ANGIOGENIC_LOW,
    MYELOID_HIGH_ANGIOGENIC_HIGH,
    MYELOID_LOW_ANGIOGENIC_LOW,
    MYELOID_LOW_ANGIOGENIC_HIGH,
)

STRATUM_PATIENTS: Final[dict[str, int]] = {
    MYELOID_HIGH_ANGIOGENIC_LOW: 1128,
    MYELOID_HIGH_ANGIOGENIC_HIGH: 964,
    MYELOID_LOW_ANGIOGENIC_LOW: 1312,
    MYELOID_LOW_ANGIOGENIC_HIGH: 1308,
}

STRATUM_EVENT_RATE: Final[dict[str, float]] = {
    MYELOID_HIGH_ANGIOGENIC_LOW: 0.412,
    MYELOID_HIGH_ANGIOGENIC_HIGH: 0.287,
    MYELOID_LOW_ANGIOGENIC_LOW: 0.246,
    MYELOID_LOW_ANGIOGENIC_HIGH: 0.189,
}

STRATUM_AUROC: Final[dict[str, float]] = {
    MYELOID_HIGH_ANGIOGENIC_LOW: 0.803,
    MYELOID_HIGH_ANGIOGENIC_HIGH: 0.774,
    MYELOID_LOW_ANGIOGENIC_LOW: 0.781,
    MYELOID_LOW_ANGIOGENIC_HIGH: 0.789,
}

STRATUM_SENSITIVITY: Final[float] = 0.782
STRATUM_SPECIFICITY: Final[float] = 0.734
STRATUM_NET_BENEFIT_INCREMENT: Final[float] = 0.061

# ---------------------------------------------------------------------------
# Training constants. Ref: Algorithm 1 line 15, Sec. 4.9.
# ---------------------------------------------------------------------------

ABSTENTION_THRESHOLD: Final[float] = 0.35
LAMBDA_RECONSTRUCTION: Final[float] = 0.1
LAMBDA_AGREEMENT: Final[float] = 0.05
MASK_FRACTION: Final[float] = 0.15
RELIABILITY_TEMPERATURE: Final[float] = 1.0

# ENGINEERING_DEFAULT: the manuscript names AdamW and early stopping on the
# internal validation fold (Sec. 4.9) but does not state the step size, the
# schedule horizon or the weight decay. These are the defaults the configs use.
DEFAULT_LEARNING_RATE: Final[float] = 3e-4
DEFAULT_WEIGHT_DECAY: Final[float] = 1e-2
DEFAULT_WARMUP_FRACTION: Final[float] = 0.05
DEFAULT_EPOCHS: Final[int] = 60
DEFAULT_BATCH_SIZE: Final[int] = 32
DEFAULT_GRAD_ACCUMULATION: Final[int] = 4
DEFAULT_WORLD_SIZE: Final[int] = 1
DEFAULT_PRECISION: Final[str] = "bf16"
DEFAULT_GRAD_CLIP: Final[float] = 1.0
DEFAULT_EARLY_STOPPING_PATIENCE: Final[int] = 8
DEFAULT_TRAINABLE_BLOCKS: Final[int] = 4

# Ref: Sec. 2.5 and 4.9, five random runs entered before training.
TRAINING_RUNS: Final[int] = 5

# ---------------------------------------------------------------------------
# Pre-specified success criterion. Ref: Sec. 4.8.
# ---------------------------------------------------------------------------

CRITERION_EXTERNAL_AUROC: Final[float] = 0.75
CRITERION_CALIBRATION_SLOPE: Final[tuple[float, float]] = (0.88, 1.12)
MINIMALLY_IMPORTANT_DIFFERENCE: Final[float] = 0.03
PRACTICE_ALTERING_DIFFERENCE: Final[float] = 0.05
SECONDARY_NET_BENEFIT_THRESHOLD: Final[float] = 0.02
SECONDARY_NRI_THRESHOLD: Final[float] = 0.10
PRIMARY_STRATUM: Final[str] = "intermediate"

# Ref: Table 5, parity assessment of the efficiency variant.
PARITY_MARGIN_AUROC: Final[float] = 0.010

# ---------------------------------------------------------------------------
# Reported reference values. These are the manuscript's published numbers,
# held here so that consistency checks and the README tolerances can cite
# them. They are never emitted as results produced by this repository.
# ---------------------------------------------------------------------------

REPORTED_EXTERNAL_AUROC: Final[float] = 0.786
REPORTED_EXTERNAL_AUROC_CI: Final[tuple[float, float]] = (0.771, 0.801)
REPORTED_CALIBRATION_SLOPE: Final[float] = 0.95
REPORTED_CALIBRATION_INTERCEPT: Final[float] = -0.06
REPORTED_BRIER: Final[float] = 0.151
REPORTED_BRIER_SKILL: Final[float] = 0.173
REPORTED_ECE: Final[float] = 0.022
REPORTED_NET_BENEFIT: Final[float] = 0.132
REPORTED_NET_BENEFIT_NON_FOUNDATION: Final[float] = 0.094
REPORTED_NET_BENEFIT_IMDC: Final[float] = 0.058
REPORTED_NRI: Final[float] = 0.18
REPORTED_NRI_CI: Final[tuple[float, float]] = (0.11, 0.25)
REPORTED_FULL_PARAMS_M: Final[int] = 218
REPORTED_FULL_LATENCY_MS: Final[int] = 412
REPORTED_DISTILLED_PARAMS_M: Final[int] = 34
REPORTED_DISTILLED_LATENCY_MS: Final[int] = 58
REPORTED_DISTILLED_AUROC: Final[float] = 0.782
REPORTED_LATENCY_REDUCTION: Final[float] = 7.1
REPORTED_PARAM_REDUCTION: Final[float] = 6.4
REPORTED_INTERACTION_RATIO: Final[float] = 1.61
REPORTED_SITE_DISPERSION: Final[float] = 0.032
REPORTED_HETEROGENEITY_I2: Final[float] = 21.4
REPORTED_SENSITIVITY: Final[float] = 0.711
REPORTED_SPECIFICITY: Final[float] = 0.842
REPORTED_PPV: Final[float] = 0.667
REPORTED_NPV: Final[float] = 0.866
REPORTED_LEAD_TIME_MONTHS: Final[float] = 2.1
REPORTED_RUN_MEAN: Final[float] = 0.785
REPORTED_RUN_SD: Final[float] = 0.0046
REPORTED_IMDC_AUROC: Final[float] = 0.566
REPORTED_CONCAT_AUROC: Final[float] = 0.712
REPORTED_TX_ONLY_AUROC: Final[float] = 0.664

# Ref: Table 7, scaling behaviour.
SCALING_FRACTIONS: Final[tuple[float, ...]] = (0.10, 0.25, 0.50, 0.75, 1.00)
SCALING_PATIENTS: Final[tuple[int, ...]] = (330, 825, 1649, 2474, 3298)
SCALING_AUROC: Final[tuple[float, ...]] = (0.724, 0.749, 0.769, 0.780, 0.786)
SCALING_COMPARATOR: Final[tuple[float, ...]] = (0.652, 0.671, 0.689, 0.702, 0.712)

# Ref: Table S6, abstention-threshold sensitivity.
ABSTENTION_SWEEP_THRESHOLD: Final[tuple[float, ...]] = (0.00, 0.20, 0.35, 0.50, 0.65)
ABSTENTION_SWEEP_RATE: Final[tuple[float, ...]] = (0.0, 0.009, 0.064, 0.138, 0.241)
ABSTENTION_SWEEP_AUROC: Final[tuple[float, ...]] = (0.786, 0.788, 0.798, 0.807, 0.812)
ABSTENTION_SWEEP_SENSITIVITY: Final[tuple[float, ...]] = (0.703, 0.706, 0.711, 0.719, 0.723)

# Ref: Table 4, systematic modality removal.
MODALITY_REMOVAL_FRACTION: Final[tuple[float, ...]] = (0.00, 0.20, 0.40, 0.60)
MODALITY_REMOVAL_AUROC: Final[tuple[float, ...]] = (0.786, 0.779, 0.769, 0.751)
MODALITY_REMOVAL_ABSTENTION: Final[tuple[float, ...]] = (0.0, 0.009, 0.064, 0.248)
MODALITY_MINIMUM_VIABLE_AUROC: Final[float] = 0.752
MODALITY_MINIMUM_VIABLE_LAYERS: Final[int] = 2

# Ref: Table S8, observed-set use versus imputation.
MISSING_MODALITY_SWEEP: Final[tuple[tuple[str, float, float, float], ...]] = (
    (METHYLATION, 0.774, 0.769, 0.005),
    (COPY_NUMBER, 0.776, 0.771, 0.005),
    (DRIVER_PANEL, 0.779, 0.775, 0.004),
    (DECONVOLUTION, 0.770, 0.764, 0.006),
)

# Ref: Table 7, label efficiency and freezing schedule.
LABEL_FREE_ESTIMATOR_10PCT: Final[float] = 0.741
LABEL_TRAINED_ESTIMATOR_10PCT: Final[float] = 0.702
FREEZING_SCHEDULE: Final[tuple[tuple[str, float], ...]] = (
    ("fully_frozen", 0.762),
    ("top_two_blocks", 0.781),
    ("top_four_blocks", 0.786),
    ("fully_trainable", 0.779),
)
TRANSFER_PRETRAINED: Final[float] = 0.786
TRANSFER_SCRATCH: Final[float] = 0.726

# Ref: Table S11, failure modes.
FAILURE_MODE_RECORDS: Final[tuple[tuple[str, int], ...]] = (
    ("sarcomatoid_non_refractory_scored_refractory", 41),
    ("single_low_quality_assay", 27),
    ("pseudo_progression_first_restaging", 19),
    ("toxicity_driven_interruption", 33),
    ("copy_number_unavailable", 12),
)

# Ref: Table S11, external error slices.
ERROR_SLICES: Final[tuple[tuple[str, int, int, int], ...]] = (
    ("IMDC favourable", 143, 6, 9),
    ("IMDC intermediate", 668, 41, 52),
    ("IMDC poor", 273, 31, 24),
    ("Metastatic sites >2", 431, 46, 44),
    ("Sarcomatoid present", 118, 27, 15),
)

# Ref: Table S12, layer gate values and attention weights.
LAYER_GATE_MEAN: Final[dict[str, float]] = {
    TRANSCRIPTOME: 0.91,
    DECONVOLUTION: 0.87,
    COPY_NUMBER: 0.74,
    DRIVER_PANEL: 0.71,
    METHYLATION: 0.62,
}
LAYER_ATTENTION_WEIGHT: Final[dict[str, float]] = {
    TRANSCRIPTOME: 0.46,
    DECONVOLUTION: 0.21,
    COPY_NUMBER: 0.15,
    DRIVER_PANEL: 0.11,
    METHYLATION: 0.07,
}
LAYER_GATE_SD: Final[dict[str, float]] = {
    TRANSCRIPTOME: 0.06,
    METHYLATION: 0.19,
    COPY_NUMBER: 0.14,
    DRIVER_PANEL: 0.17,
}

# Ref: Table S19, cell lines used in the mechanistic arm.
CELL_LINES: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("786-O", "CRL-1932", "angiogenic-low, myeloid-high", "refractory-prone"),
    ("A-498", "HTB-44", "angiogenic-low, myeloid-high", "refractory-prone"),
    ("Caki-1", "HTB-46", "angiogenic-high, myeloid-low", "responsive-prone"),
    ("ACHN", "CRL-1611", "angiogenic-low, myeloid-intermediate", "intermediate"),
)

# Ref: Table S19, mechanistic in-vitro effect sizes.
MECHANISM_EFFECTS: Final[tuple[tuple[str, float, float, float], ...]] = (
    ("angiogenic_transcript", 0.624, 0.611, 0.0),
    ("angiogenic_protein", 0.581, 0.572, 0.0),
    ("myeloid_transcript", 3.4, 3.2, 0.0),
    ("myeloid_protein", 3.1, 3.0, 0.002),
    ("viability_after_myeloid_polarisation", 2.1, 2.0, 0.0),
    ("viability_after_angiogenic_inhibition", 0.7, 0.7, 0.41),
)

MECHANISM_REPLICATES_PER_CONDITION: Final[int] = 3
MECHANISM_MINIMUM_BIOLOGICAL_SAMPLES: Final[int] = 3

# Ref: Table S15, silent-mode implementation study.
IMPLEMENTATION_TURNAROUND_BEFORE_DAYS: Final[float] = 3.4
IMPLEMENTATION_TURNAROUND_WITH_DAYS: Final[float] = 2.9
IMPLEMENTATION_USABLE_OUTPUT: Final[tuple[int, int]] = (725, 768)
IMPLEMENTATION_RETRIEVALS: Final[tuple[int, int]] = (412, 578)
IMPLEMENTATION_DECISION_RELEVANT: Final[tuple[int, int]] = (263, 412)
IMPLEMENTATION_FRICTION_PER_100: Final[float] = 2.1
IMPLEMENTATION_ESCALATED: Final[tuple[int, int]] = (47, 49)

# Ref: Table S17 and S18, reader study.
READER_AUROCS: Final[tuple[float, ...]] = (0.762, 0.735, 0.719)
READER_KAPPA: Final[float] = 0.71
READER_KAPPA_CI: Final[tuple[float, float]] = (0.66, 0.76)
CLINICIAN_ALONE_AUROC: Final[float] = 0.741
MODEL_ALONE_AUROC: Final[float] = 0.786
CLINICIAN_WITH_MODEL_AUROC: Final[float] = 0.829
TEAM_MINUS_CLINICIAN: Final[float] = 0.088
TEAM_MINUS_MODEL: Final[float] = 0.043

# Ref: Table 3, ablation of model components.
ABLATION_FULL: Final[float] = 0.786
ABLATION_REMOVE_FUSION: Final[float] = 0.712
ABLATION_REMOVE_GATE: Final[float] = 0.741
ABLATION_REMOVE_RECONSTRUCTION: Final[float] = 0.768
ABLATION_REMOVE_AGREEMENT: Final[float] = 0.772
ABLATION_REMOVE_BACKBONE: Final[float] = 0.739
ABLATION_REMOVE_DRIVER: Final[float] = 0.779
ABLATION_REMOVE_COPY_NUMBER: Final[float] = 0.776
ABLATION_REMOVE_METHYLATION: Final[float] = 0.774
ABLATION_REMOVE_DECONVOLUTION: Final[float] = 0.770
ABLATION_REMOVE_ABSTENTION: Final[float] = 0.786
ABLATION_ADD_METHYLATION_UNGATED: Final[float] = 0.788
ABLATION_NEITHER_COMPONENT: Final[float] = 0.712
ABLATION_GATE_ONLY: Final[float] = 0.741
ABLATION_TOKENISATION_ONLY: Final[float] = 0.729

# Ref: Table 2, primary comparison across the five cohorts.
BASELINE_AUROC: Final[tuple[tuple[str, tuple[float, ...]], ...]] = (
    ("IMDC risk stratum", (0.591, 0.583, 0.579, 0.571, 0.566)),
    ("MSKCC risk stratum", (0.572, 0.564, 0.558, 0.549, 0.541)),
    ("PD-L1 immunohistochemistry", (0.574, 0.567, 0.562, 0.558, 0.551)),
    ("Transcriptome-only foundation model", (0.702, 0.688, 0.681, 0.673, 0.664)),
    ("Targeted driver panel only", (0.631, 0.618, 0.611, 0.602, 0.594)),
    ("Gradient-boosted trees, clinical + molecular", (0.708, 0.695, 0.687, 0.679, 0.669)),
    ("Cox model, clinical + molecular", (0.679, 0.667, 0.658, 0.649, 0.641)),
    ("Late fusion, five layers", (0.726, 0.713, 0.702, 0.694, 0.702)),
    ("Non-foundation concatenation fusion", (0.731, 0.719, 0.712, 0.703, 0.712)),
    ("FM-MORPH", (0.826, 0.806, 0.798, 0.791, 0.786)),
)

COHORT_ORDER: Final[tuple[str, ...]] = (
    "development",
    "internal_validation",
    "retrospective_test",
    "prospective",
    "independent_external",
)

# Ref: Table 2, calibration and decision utility on the external cohort.
CALIBRATION_SLOPE_BY_COHORT: Final[tuple[float, ...]] = (1.00, 0.98, 0.97, 0.96, 0.95)
CALIBRATION_INTERCEPT_BY_COHORT: Final[tuple[float, ...]] = (0.01, -0.02, 0.03, -0.04, -0.06)
BRIER_BY_COHORT: Final[tuple[float, ...]] = (0.131, 0.140, 0.143, 0.146, 0.151)

# Ref: Table S10, decision-curve net benefit on the external cohort.
DECISION_THRESHOLDS: Final[tuple[float, ...]] = (0.20, 0.30, 0.40, 0.50)
DECISION_NET_BENEFIT: Final[dict[str, tuple[float, ...]]] = {
    "treat_all": (-0.164, -0.049, -0.011, 0.000),
    "treat_none": (0.000, 0.000, 0.000, 0.000),
    "imdc": (0.101, 0.058, 0.021, -0.014),
    "non_foundation": (0.132, 0.094, 0.058, 0.031),
    "fm_morph": (0.169, 0.132, 0.091, 0.058),
}

# Ref: Table S7, per-run primary metrics.
PER_RUN_AUROC: Final[tuple[float, ...]] = (0.784, 0.791, 0.779, 0.788, 0.783)
PER_RUN_AUPRC: Final[tuple[float, ...]] = (0.698, 0.709, 0.701, 0.712, 0.696)
PER_RUN_BRIER: Final[tuple[float, ...]] = (0.153, 0.149, 0.148, 0.151, 0.154)
PER_RUN_CALIBRATION: Final[tuple[float, ...]] = (0.94, 0.96, 0.97, 0.95, 0.93)
PER_RUN_SENSITIVITY: Final[tuple[float, ...]] = (0.699, 0.708, 0.701, 0.705, 0.702)
PER_RUN_SPECIFICITY: Final[tuple[float, ...]] = (0.841, 0.848, 0.844, 0.846, 0.843)

# Ref: Table S1, ensemble strategy.
ENSEMBLE_STRATEGIES: Final[tuple[tuple[str, int, float, float, float], ...]] = (
    ("single_run_best_internal", 1, 0.791, 0.0000, 0.94),
    ("single_run_mean_of_five", 1, 0.785, 0.0046, 0.95),
    ("five_run_probability_average", 5, 0.793, 0.0018, 0.97),
    ("five_run_gate_weighted_average", 5, 0.796, 0.0015, 0.98),
    ("ten_run_gate_weighted_average", 10, 0.797, 0.0011, 0.98),
)

# Ref: Table 5, computational cost.
COST_TABLE: Final[tuple[tuple[str, int, int, float], ...]] = (
    ("FM-MORPH (foundation backbone, full)", 218, 412, 0.786),
    ("FM-MORPH distilled variant (efficiency)", 34, 58, 0.782),
    ("Non-foundation concatenation fusion", 12, 96, 0.712),
    ("Transcriptome-only foundation model", 185, 388, 0.664),
    ("Gradient-boosted trees", 1, 21, 0.669),
)
COST_LATENCY_REPLICATES: Final[int] = 500

# Ref: Table S9, assay noise, coverage and platform sensitivity.
PERTURBATION_SWEEP: Final[tuple[tuple[str, str, float, float, float], ...]] = (
    ("expression_downsampling", "50% of reads", 0.779, -0.007, 0.94),
    ("expression_downsampling", "25% of reads", 0.768, -0.018, 0.92),
    ("noise_injection", "5% relative", 0.783, -0.003, 0.95),
    ("noise_injection", "15% relative", 0.772, -0.014, 0.93),
    ("driver_coverage", "70% of panel", 0.781, -0.005, 0.95),
    ("driver_coverage", "50% of panel", 0.774, -0.012, 0.94),
    ("platform_generation", "older generation", 0.769, -0.017, 0.92),
)

# Ref: Table 4, generalisation axes.
GENERALISATION_ROWS: Final[tuple[tuple[str, str, float, float], ...]] = (
    ("Leave-one-site-out", "Site A held out", 0.783, -0.003),
    ("Leave-one-site-out", "Site D held out", 0.771, -0.015),
    ("Cross-region", "Region III held out", 0.776, -0.010),
    ("Cross-platform", "Newer assay generation", 0.769, -0.017),
    ("Temporal", "Later accrual window", 0.774, -0.012),
    ("Population", "Independent external cohort", 0.786, -0.000),
)

# Ref: Table S2-S5, design analyses.
DESIGN_ANALYSIS: Final[tuple[tuple[str, str, float], ...]] = (
    ("core_modality", "Driver panel as core layer", 0.739),
    ("core_modality", "Methylation as core layer", 0.722),
    ("backbone", "Task-specific encoder from scratch", 0.739),
    ("backbone", "Two-stage supervised pretraining", 0.758),
    ("fusion", "Concatenation", 0.712),
    ("fusion", "Late fusion (mean of layer scores)", 0.702),
    ("fusion", "Plain cross-layer attention", 0.741),
    ("fusion", "Additive gating (bias rather than gate)", 0.752),
    ("fusion", "Gated attention, gating after attention", 0.761),
    ("fusion", "Gated attention, gating before attention", 0.786),
    ("tokenisation", "Raw dimensionality proportional", 0.761),
    ("tokenisation", "Equal tokens per layer", 0.774),
    ("tokenisation", "Intrinsic-dimension proportional", 0.786),
    ("tokenisation", "Single pooled token per layer", 0.767),
    ("reliability", "Reconstruction confidence only", 0.768),
    ("reliability", "Cross-layer agreement only", 0.772),
    ("reliability", "Both, combined", 0.786),
    ("reliability", "Uniform reliability (no estimation)", 0.741),
)

# Ref: Sec. 2.8 and Table S6, harm-aware operating point.
HARM_AWARE_SENSITIVITY: Final[float] = 0.681
HARM_AWARE_SPECIFICITY: Final[float] = 0.878

# Ref: Table 6, subgroup discrimination.
SUBGROUP_AUROC: Final[dict[str, float]] = {
    "imdc_favourable": 0.798,
    "imdc_intermediate": 0.791,
    "imdc_poor": 0.761,
    "regimen_io_tki": 0.788,
    "regimen_io_io": 0.780,
    "sarcomatoid": 0.764,
    "prior_nephrectomy": 0.789,
}
USEFULNESS_FLOOR: Final[float] = 0.75

# ENGINEERING_DEFAULT: the manuscript fixes the six-month window and the two
# response criteria but does not state the tumour-burden cut used for the
# interaction test. Table S16 names ">2 versus <=2" metastatic sites.
METASTATIC_SITE_CUT: Final[int] = 2
