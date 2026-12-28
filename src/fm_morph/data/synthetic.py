"""Schema-compatible cohort generator.

The study cohort is a private multi-centre clinical resource and is not
distributed, so the mechanisms of Sec. 4.4-4.7 run here on a generator whose
joint latent structure is known in closed form. The generator holds the
declared marginals exactly: site sizes and event counts of Table 1, the
regimen-stratum sizes of Table S16, the modality availability of Table 1 and
the programme effect sizes of Table S13. The stratified phenotype quantities
of Tables S13 and S14 are computed and reported as measured; they are not
matched, and the reason is recorded in the deviation log.

Ref: Sec. 2.1, Tables 1, S13, S14, S16.

The generator is a testbed. No cohort-level endpoint of the manuscript is
reported from it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fm_morph import registry
from fm_morph.data import schema
from fm_morph.data.deconvolution import programme_markers
from fm_morph.utils.numerics import logistic

_IMDC_PROBABILITY: dict[str, float] = {"favourable": 0.132, "intermediate": 0.616, "poor": 0.252}
_SARCOMATOID_PROBABILITY = 0.109
_METASTATIC_SITES_HIGH_PROBABILITY = 0.398
_NEPHRECTOMY_PROBABILITY = 0.45
_PROGRAMME_NOISE_SD = 0.8
_BASE_RISK_COEFFICIENTS = (-0.30, 0.45, -0.15)
_LATENT_COEFFICIENTS = (-0.35, 0.20, 0.9)
_RISK_NOISE_SD = 1.5
_CLINICAL_RISK_SCALE = 0.3


@dataclass(frozen=True)
class SyntheticCohortParameters:
    """Generator settings. Widths mirror the preprocessing configuration."""

    seed: int = 20260101
    retrospective_patients: int = registry.RETROSPECTIVE_PATIENTS
    prospective_patients: int = registry.PROSPECTIVE_PATIENTS
    external_patients: int = registry.EXTERNAL_PATIENTS
    genes: int = 480
    driver_genes: int = 450
    copy_number_segments: int = 320
    copy_number_states: int = 8
    methylation_probes: int = 100
    deconvolution_features: int = 40
    phenotype_stratum_event_rate: float = registry.STRATUM_EVENT_RATE[
        registry.MYELOID_HIGH_ANGIOGENIC_LOW
    ]
    latent_correlation: float = -0.30
    shift_iterations: int = 60


def standardise_column(values: np.ndarray) -> np.ndarray:
    """Centre a vector and scale it to unit sample variance."""
    centred = values - values.mean()
    scale = float(centred.std())
    scaled = centred / scale if scale > 0.0 else centred
    return np.asarray(scaled, dtype=np.float64)


def largest_remainder(total: int, weights: dict[str, int]) -> dict[str, int]:
    """Apportion ``total`` across keys in proportion to integer weights."""
    declared = sum(weights.values())
    if declared <= 0:
        raise ValueError("weights must carry a positive total")
    raw = {key: value / declared * total for key, value in weights.items()}
    integer = {key: int(np.floor(value)) for key, value in raw.items()}
    deficit = total - sum(integer.values())
    for key in sorted(raw, key=lambda item: (-(raw[item] - integer[item]), item)):
        if deficit == 0:
            break
        integer[key] += 1
        deficit -= 1
    return integer


def _draw_categorical(
    rng: np.random.Generator, size: int, labels: tuple[str, ...], probabilities: tuple[float, ...]
) -> np.ndarray:
    draws = rng.choice(len(labels), size=size, p=np.asarray(probabilities) / np.sum(probabilities))
    return np.asarray([labels[int(index)] for index in draws], dtype=object)


def _site_layout(
    patients: int, weights: tuple[float, ...], codes: tuple[str, ...], regions: dict[str, str]
) -> tuple[np.ndarray, np.ndarray]:
    scaled = np.asarray(weights, dtype=np.float64)
    scaled = scaled / scaled.sum()
    raw = scaled * patients
    integer = np.floor(raw).astype(np.int64)
    deficit = patients - int(integer.sum())
    for index in np.argsort(-(raw - integer), kind="mergesort")[:deficit]:
        integer[index] += 1
    site = np.empty(patients, dtype=object)
    region = np.empty(patients, dtype=object)
    offset = 0
    for code, count in zip(codes, integer):
        site[offset : offset + count] = code
        region[offset : offset + count] = regions[code]
        offset += count
    return site, region


def _observed_sets(
    rng: np.random.Generator, site: np.ndarray, availability: dict[str, float]
) -> dict[str, np.ndarray]:
    """Observed-modality indicators whose aggregate rates match Table 1."""
    total = site.shape[0]
    transcriptome = np.zeros(total, dtype=bool)
    driver = np.zeros(total, dtype=bool)
    copy_number = np.zeros(total, dtype=bool)
    methylation = np.zeros(total, dtype=bool)
    transcriptome[rng.permutation(total)[: round(availability[registry.TRANSCRIPTOME] * total)]] = (
        True
    )
    copy_number[rng.permutation(total)[: round(availability[registry.COPY_NUMBER] * total)]] = True

    driver[~(transcriptome | copy_number)] = True
    shortfall = round(availability[registry.DRIVER_PANEL] * total) - int(driver.sum())
    if shortfall > 0:
        driver[np.flatnonzero(~driver)[:shortfall]] = True

    eligible = np.flatnonzero(np.isin(site, ["A", "B", "C", "D"]))
    target = min(round(availability[registry.METHYLATION] * total), eligible.shape[0])
    methylation[eligible[:target]] = True
    return {
        registry.TRANSCRIPTOME: transcriptome,
        registry.DECONVOLUTION: transcriptome.copy(),
        registry.DRIVER_PANEL: driver,
        registry.COPY_NUMBER: copy_number,
        registry.METHYLATION: methylation,
    }


def _structured_latent(rng: np.random.Generator, size: int, correlation: float) -> np.ndarray:
    myeloid = rng.standard_normal(size)
    angiogenic = correlation * myeloid + np.sqrt(
        max(1.0 - correlation**2, 0.0)
    ) * rng.standard_normal(size)
    effector = (
        _LATENT_COEFFICIENTS[0] * myeloid
        + _LATENT_COEFFICIENTS[1] * angiogenic
        + _LATENT_COEFFICIENTS[2] * rng.standard_normal(size)
    )
    return np.stack(
        [
            standardise_column(angiogenic),
            standardise_column(myeloid),
            standardise_column(effector),
        ],
        axis=1,
    )


def _calibrate_label_shift(
    base: np.ndarray, label: np.ndarray, target: float, iterations: int
) -> np.ndarray:
    """Shift a latent by the label so its standardised group difference is exact.

    The label is assigned from a risk built on the latent, so it is not
    independent of it and the shift is found by bisection on the measured
    standardised difference.
    """
    low, high = -4.0, 4.0
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        shifted = base + mid * label
        scale = float(shifted.std())
        difference = (
            0.0
            if scale == 0.0
            else float(shifted[label == 1].mean() - shifted[label == 0].mean()) / scale
        )
        if difference < target:
            low = mid
        else:
            high = mid
    return base + 0.5 * (low + high) * label


def _assign_exact_labels(
    rng: np.random.Generator, site: np.ndarray, risk: np.ndarray, events: dict[str, int]
) -> np.ndarray:
    label = np.zeros(risk.shape[0], dtype=np.int64)
    for code, count in events.items():
        members = np.flatnonzero(site == code)
        if count > members.shape[0]:
            raise ValueError(f"site {code} declares {count} events over {members.shape[0]} records")
        ordering = members[np.argsort(-risk[members], kind="mergesort")]
        label[ordering[:count]] = 1
    return label


@dataclass(frozen=True)
class _CohortLatent:
    """Labels, programme scores and clinical descriptors before layer synthesis."""

    label: np.ndarray
    programmes: np.ndarray
    imdc: np.ndarray
    regimen: np.ndarray
    sarcomatoid: np.ndarray
    metastatic_sites: np.ndarray
    nephrectomy: np.ndarray


def _cohort_latent(
    rng: np.random.Generator,
    site: np.ndarray,
    events: dict[str, int],
    regimen_counts: dict[str, int],
    correlation: float,
    shift_iterations: int,
) -> _CohortLatent:
    total = site.shape[0]
    latent = _structured_latent(rng, total, correlation)
    imdc = _draw_categorical(
        rng, total, schema.IMDC_STRATA, tuple(_IMDC_PROBABILITY[key] for key in schema.IMDC_STRATA)
    )
    sarcomatoid = np.asarray(rng.random(total) < _SARCOMATOID_PROBABILITY, dtype=bool)
    metastatic_sites = np.where(
        rng.random(total) < _METASTATIC_SITES_HIGH_PROBABILITY,
        rng.integers(3, 6, size=total),
        rng.integers(1, 3, size=total),
    )
    nephrectomy = np.asarray(rng.random(total) < _NEPHRECTOMY_PROBABILITY, dtype=bool)
    regimen = _regimen_assignment(total, regimen_counts)

    poor = np.asarray(imdc == "poor", dtype=np.float64)
    favourable = np.asarray(imdc == "favourable", dtype=np.float64)
    sarcomatoid_flag = np.asarray(sarcomatoid, dtype=np.float64)
    high_burden = np.asarray(metastatic_sites > registry.METASTATIC_SITE_CUT, dtype=np.float64)
    nephrectomy_flag = np.asarray(nephrectomy, dtype=np.float64)
    clinical_term = (
        0.22 * poor
        - 0.16 * favourable
        + 0.18 * sarcomatoid_flag
        + 0.10 * high_burden
        - 0.08 * nephrectomy_flag
    )
    risk = (
        latent @ np.asarray(_BASE_RISK_COEFFICIENTS)
        + _CLINICAL_RISK_SCALE * clinical_term
        + _RISK_NOISE_SD * rng.standard_normal(total)
    )
    label = _assign_exact_labels(rng, site, risk, events)

    programmes = np.stack(
        [
            standardise_column(
                _calibrate_label_shift(
                    latent[:, index],
                    label,
                    registry.PROGRAMME_EFFECT_SD[programme],
                    shift_iterations,
                )
            )
            for index, programme in enumerate(registry.PROGRAMMES)
        ],
        axis=1,
    )
    return _CohortLatent(
        label,
        programmes,
        imdc,
        regimen,
        np.asarray(sarcomatoid, dtype=bool),
        metastatic_sites,
        np.asarray(nephrectomy, dtype=bool),
    )


def _regimen_assignment(total: int, counts: dict[str, int]) -> np.ndarray:
    weights = counts if sum(counts.values()) == total else largest_remainder(total, counts)
    regimen = np.empty(total, dtype=object)
    offset = 0
    for key, count in weights.items():
        regimen[offset : offset + count] = key
        offset += count
    return regimen


def _layer_features(
    rng: np.random.Generator,
    programmes: np.ndarray,
    observed: dict[str, np.ndarray],
    parameters: SyntheticCohortParameters,
) -> dict[str, np.ndarray]:
    total = programmes.shape[0]
    myeloid = programmes[:, 1]
    angiogenic = programmes[:, 0]
    effector = programmes[:, 2]

    expression_design = 0.25 * rng.standard_normal((parameters.genes, 3))
    # Programme signal is concentrated in each programme's own marker block, so
    # the deconvolution layer is a genuine inverse of the transcriptome.
    for programme_index, marker_index in enumerate(programme_markers(parameters.genes).values()):
        expression_design[marker_index, programme_index] += 1.0
    expression = programmes @ expression_design.T + _PROGRAMME_NOISE_SD * rng.standard_normal(
        (total, parameters.genes)
    )

    deconvolution_design = rng.standard_normal((parameters.deconvolution_features, 3)) / np.sqrt(
        3.0
    )
    deconvolution = programmes @ deconvolution_design.T + 0.35 * rng.standard_normal(
        (total, parameters.deconvolution_features)
    )

    driver_probability = logistic(1.15 * myeloid - 0.45 * angiogenic - 0.30 * effector)
    variants = (rng.random((total, parameters.driver_genes)) < driver_probability[:, None]).astype(
        np.float64
    )
    missingness = np.repeat(
        (~observed[registry.DRIVER_PANEL]).astype(np.float64)[:, None],
        parameters.driver_genes,
        axis=1,
    )

    copy_logit = (
        np.linspace(-1.0, 1.0, parameters.copy_number_segments)[None, :]
        * (0.9 * myeloid - 0.4 * angiogenic)[:, None]
    )
    states = logistic(
        copy_logit + 0.6 * rng.standard_normal((total, parameters.copy_number_segments))
    )
    ordered = np.clip(
        np.round((parameters.copy_number_states - 1) * states),
        0.0,
        float(parameters.copy_number_states - 1),
    )

    methylation_design = rng.standard_normal((parameters.methylation_probes, 3)) / np.sqrt(3.0)
    methylation = programmes @ methylation_design.T + 0.7 * rng.standard_normal(
        (total, parameters.methylation_probes)
    )
    return {
        registry.TRANSCRIPTOME: expression,
        registry.DECONVOLUTION: deconvolution,
        registry.DRIVER_PANEL: np.concatenate([variants, missingness], axis=1),
        registry.COPY_NUMBER: ordered,
        registry.METHYLATION: methylation,
    }


def _materialise(
    name: str,
    rng: np.random.Generator,
    site: np.ndarray,
    region: np.ndarray,
    latent: _CohortLatent,
    parameters: SyntheticCohortParameters,
) -> schema.Cohort:
    observed = _observed_sets(rng, site, registry.MODALITY_AVAILABILITY)
    layers = _layer_features(rng, latent.programmes, observed, parameters)
    records: list[schema.PatientRecord] = []
    for index in range(site.shape[0]):
        present = tuple(modality for modality in registry.MODALITIES if observed[modality][index])
        records.append(
            schema.PatientRecord(
                patient_id=f"{name[0].upper()}{index:05d}",
                cohort=name,
                site=str(site[index]),
                region=str(region[index]),
                label=int(latent.label[index]),
                regimen=str(latent.regimen[index]),
                imdc=str(latent.imdc[index]),
                sarcomatoid=bool(latent.sarcomatoid[index]),
                metastatic_sites=int(latent.metastatic_sites[index]),
                prior_nephrectomy=bool(latent.nephrectomy[index]),
                observed=present,
                layers={modality: layers[modality][index].copy() for modality in present},
                programme_scores=latent.programmes[index].copy(),
            )
        )
    return schema.Cohort(name, tuple(records))


def phenotype_mask(latent: _CohortLatent) -> np.ndarray:
    """Myeloid-high, angiogenic-low stratum, dichotomised at cohort medians."""
    angiogenic_median = float(np.median(latent.programmes[:, 0]))
    myeloid_median = float(np.median(latent.programmes[:, 1]))
    return (latent.programmes[:, 0] < angiogenic_median) & (
        latent.programmes[:, 1] > myeloid_median
    )


def stratum_event_rate_from_latent(latent: _CohortLatent) -> float:
    """Event rate of the myeloid-high, angiogenic-low stratum of Table S14."""
    member = phenotype_mask(latent)
    if not member.any():
        return 0.0
    return float((latent.label[member] == 1).mean())


def phenotype_prevalence_from_latent(latent: _CohortLatent) -> tuple[float, float]:
    """Combined-phenotype prevalence in refractory and control records.

    Ref: Table S13, "Combined phenotype prevalence".
    """
    member = phenotype_mask(latent)
    events = latent.label == 1
    controls = ~events
    refractory = float(member[events].mean()) if int(events.sum()) else 0.0
    non_refractory = float(member[controls].mean()) if int(controls.sum()) else 0.0
    return refractory, non_refractory


def calibrate_latent_correlation(parameters: SyntheticCohortParameters | None = None) -> float:
    """Return the latent correlation the generator is run with.

    The programme effect sizes of Table S13 are held exactly, so the correlation
    between the angiogenic and myeloid latents is the only free structural
    parameter. It is a declared engineering default rather than a value fitted
    to a reported stratum, because the Table S14 stratum sizes and event rates
    cannot be reproduced simultaneously with the Table S13 effect sizes under
    median dichotomisation (the arithmetic is recorded in the deviation log).
    """
    params = parameters or SyntheticCohortParameters()
    return params.latent_correlation


def _scaled_events(
    declared: dict[str, int], declared_total: int, present: dict[str, int], scale: bool
) -> dict[str, int]:
    """Declared per-site event counts, rescaled when the cohort is resized."""
    if not scale:
        return dict(declared)
    patients = sum(present.values())
    target = round(sum(declared.values()) * patients / declared_total)
    return largest_remainder(target, present)


def generate_cohort(
    parameters: SyntheticCohortParameters | None = None, correlation: float | None = None
) -> dict[str, schema.Cohort]:
    """Generate the retrospective, prospective and external testbed cohorts."""
    params = parameters or SyntheticCohortParameters()
    resolved = correlation if correlation is not None else calibrate_latent_correlation(params)

    rng = np.random.default_rng(params.seed)
    codes = tuple(site.code for site in registry.SITES)
    regions = {site.code: site.region for site in registry.SITES}
    site_weights = tuple(site.patients for site in registry.SITES)
    site, region = _site_layout(params.retrospective_patients, site_weights, codes, regions)
    retrospective_present = {code: int((site == code).sum()) for code in codes}
    retrospective_events = _scaled_events(
        {s.code: s.events for s in registry.SITES},
        registry.RETROSPECTIVE_PATIENTS,
        retrospective_present,
        params.retrospective_patients != registry.RETROSPECTIVE_PATIENTS,
    )
    retrospective = _materialise(
        "retrospective",
        rng,
        site,
        region,
        _cohort_latent(
            rng,
            site,
            retrospective_events,
            registry.REGIMEN_STRATUM_PATIENTS,
            resolved,
            params.shift_iterations,
        ),
        params,
    )

    rng = np.random.default_rng(params.seed + 17)
    prospective_site, prospective_region = _site_layout(
        params.prospective_patients, site_weights, codes, regions
    )
    prospective_present = {code: int((prospective_site == code).sum()) for code in codes}
    prospective_events = _scaled_events(
        largest_remainder(
            registry.PROSPECTIVE_EVENTS, {s.code: s.patients for s in registry.SITES}
        ),
        registry.PROSPECTIVE_PATIENTS,
        prospective_present,
        params.prospective_patients != registry.PROSPECTIVE_PATIENTS,
    )
    prospective = _materialise(
        "prospective",
        rng,
        prospective_site,
        prospective_region,
        _cohort_latent(
            rng,
            prospective_site,
            prospective_events,
            registry.PROSPECTIVE_REGIMEN_PATIENTS,
            resolved,
            params.shift_iterations,
        ),
        params,
    )

    rng = np.random.default_rng(params.seed + 31)
    external_codes = tuple(site.code for site in registry.EXTERNAL_SITES)
    external_regions = {site.code: "external" for site in registry.EXTERNAL_SITES}
    external_site, external_region = _site_layout(
        params.external_patients,
        tuple(site.patients for site in registry.EXTERNAL_SITES),
        external_codes,
        external_regions,
    )
    external_present = {code: int((external_site == code).sum()) for code in external_codes}
    external = _materialise(
        "external",
        rng,
        external_site,
        external_region,
        _cohort_latent(
            rng,
            external_site,
            _scaled_events(
                {s.code: s.events for s in registry.EXTERNAL_SITES},
                registry.EXTERNAL_PATIENTS,
                external_present,
                params.external_patients != registry.EXTERNAL_PATIENTS,
            ),
            largest_remainder(
                params.external_patients,
                {registry.IO_TKI: 62, registry.IO_IO: 38},
            ),
            resolved,
            params.shift_iterations,
        ),
        params,
    )
    return {"retrospective": retrospective, "prospective": prospective, "external": external}
