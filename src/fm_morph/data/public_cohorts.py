"""Public-cohort registry, eligibility, outcome construction and loaders.

The retrospective supporting cohort (4,712 records) and the independent external
cohort (1,084 records) are assembled from publicly available, openly accessible
data: TCGA-KIRC, CPTAC-CCRCC, ICGC RECA-EU, cBioPortal studies, public GEO and
ArrayExpress series, and published supplementary transcriptomes of eligible
first-line combination trials. This module records those sources with their
contributed counts, implements the inclusion criteria and the six-month primary
refractoriness rule of Sec. 4.1-4.2 and Notes 1-2, and reads or writes the
derived feature matrices and labels used by the pipeline.

Ref: Sec. 4.1-4.2, Note 1, Note 2, Tables 1 and 23, Data Availability.
"""

from __future__ import annotations

import calendar
import csv
import datetime as dt
import io
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, cast

import numpy as np

from fm_morph import registry
from fm_morph.data import schema
from fm_morph.utils.io import read_json, write_json_atomic, write_text_atomic

DERIVED_FORMAT: Final[str] = "fm-morph-derived-v1"


@dataclass(frozen=True)
class SourceAccession:
    """One named public accession or supplementary source."""

    accession: str
    collection: str
    repository: str
    records: int
    note: str = ""


@dataclass(frozen=True)
class SourceCollection:
    """One public source collection, with its declared record count."""

    key: str
    title: str
    repository_class: str
    cohort: str
    records: int


SOURCE_COLLECTIONS: Final[tuple[SourceCollection, ...]] = (
    SourceCollection(
        "collection_1",
        "TCGA-KIRC, CPTAC-CCRCC and additional open ccRCC series",
        "Open repository",
        "retrospective",
        1284,
    ),
    SourceCollection(
        "collection_2",
        "ICGC RECA-EU and cBioPortal clear-cell renal studies",
        "Open repository",
        "retrospective",
        1108,
    ),
    SourceCollection(
        "collection_3",
        "GEO clear-cell renal cell carcinoma series",
        "Public archived study",
        "retrospective",
        947,
    ),
    SourceCollection(
        "collection_4",
        "ArrayExpress clear-cell renal cell carcinoma series",
        "Public archived study",
        "retrospective",
        823,
    ),
    SourceCollection(
        "collection_5",
        "Published supplementary transcriptomes of eligible first-line combination trials",
        "Published supplementary dataset",
        "retrospective",
        550,
    ),
    SourceCollection(
        "external_F",
        "Independent external source F (three GEO ccRCC series)",
        "Open repository",
        "external",
        402,
    ),
    SourceCollection(
        "external_G",
        "Independent external source G (five GEO ccRCC series)",
        "Open repository",
        "external",
        371,
    ),
    SourceCollection(
        "external_H",
        "Independent external source H (ArrayExpress and GEO ccRCC series)",
        "Open repository",
        "external",
        311,
    ),
)

SOURCE_ACCESSIONS: Final[tuple[SourceAccession, ...]] = (
    SourceAccession("TCGA-KIRC", "collection_1", "GDC", 530, "open-tier gene-level matrices"),
    SourceAccession("CPTAC-CCRCC", "collection_1", "TCIA", 110, "open public release"),
    SourceAccession("GSE22541", "collection_1", "GEO", 68),
    SourceAccession("GSE68417", "collection_1", "GEO", 14),
    SourceAccession(
        "GSE105288", "collection_1", "GEO", 35, "SuperSeries accounting; see curation notes"
    ),
    SourceAccession("GSE11151", "collection_1", "GEO", 24),
    SourceAccession("GSE19949", "collection_1", "GEO", 24),
    SourceAccession("GSE86095", "collection_1", "GEO", 83),
    SourceAccession("GSE76207", "collection_1", "GEO", 59, "counted per patient; see notes"),
    SourceAccession("GSE781", "collection_1", "GEO", 24),
    SourceAccession("GSE14994", "collection_1", "GEO", 90),
    SourceAccession("GSE95239", "collection_1", "GEO", 48),
    SourceAccession("GSE11024", "collection_1", "GEO", 79, "eligible ccRCC tumours only"),
    SourceAccession("GSE14762", "collection_1", "GEO", 10),
    SourceAccession("GSE2109", "collection_1", "GEO", 86, "eligible ccRCC subset of pan-cancer"),
    SourceAccession(
        "JAVELIN Renal 101",
        "collection_5",
        "published supplementary transcriptome",
        442,
        "combination arm",
    ),
    SourceAccession(
        "Other eligible first-line combination trials",
        "collection_5",
        "published supplementary transcriptome",
        108,
        "complement of the 442 JAVELIN Renal 101 patients",
    ),
    SourceAccession("GSE73731", "external_F", "GEO", 265),
    SourceAccession("GSE53757", "external_F", "GEO", 72),
    SourceAccession("GSE40435", "external_F", "GEO", 65),
    SourceAccession("GSE17895", "external_G", "GEO", 138),
    SourceAccession("GSE65615", "external_G", "GEO", 122),
    SourceAccession("GSE46699", "external_G", "GEO", 65),
    SourceAccession("GSE66272", "external_G", "GEO", 26),
    SourceAccession("GSE6344", "external_G", "GEO", 20),
    SourceAccession("E-MTAB-1980", "external_H", "ArrayExpress", 101),
    SourceAccession(
        "GSE53000", "external_H", "GEO", 9, "9 patients despite 54 sampled tumour regions"
    ),
    SourceAccession(
        "GSE105261", "external_H", "GEO", 44, "SubSeries of GSE105288; deduplicated on patient"
    ),
    SourceAccession("GSE15641", "external_H", "GEO", 32),
    SourceAccession("GSE36895", "external_H", "GEO", 29),
    SourceAccession("GSE85258", "external_H", "GEO", 28, "paired patients counted once"),
    SourceAccession("GSE4125", "external_H", "GEO", 23),
    SourceAccession("GSE29609", "external_H", "GEO", 39),
    SourceAccession("GSE12606", "external_H", "GEO", 6),
)

CURATION_NOTES: Final[tuple[tuple[str, str], ...]] = (
    (
        "GSE105288 / GSE105261",
        "SuperSeries and SubSeries pair; GSE105261 is listed in External source H and "
        "GSE105288 in Collection 1. The loader deduplicates on patient/sample accession so a "
        "record cannot enter two cohorts.",
    ),
    ("GSE76207", "the series reports samples; 59 patients contribute one record each."),
    ("GSE85258", "primary and metastatic samples from paired patients count once per patient."),
    ("GSE11024", "mixed renal tumour histologies; only eligible clear-cell tumours contribute."),
    ("GSE2109", "pan-cancer series; only eligible clear-cell renal records contribute."),
    ("GSE53000", "9 patients despite 54 sampled tumour regions; counted per patient."),
    (
        "JAVELIN Renal 101",
        "442 combination-arm patients are counted; the other 108 Collection 5 records come "
        "from published supplementary transcriptomes of other eligible first-line trials.",
    ),
)

_SITE_CODES: Final[dict[str, str]] = {
    "collection_1": "A",
    "collection_2": "B",
    "collection_3": "C",
    "collection_4": "D",
    "collection_5": "E",
    "external_F": "F",
    "external_G": "G",
    "external_H": "H",
}
_REGIONS: Final[dict[str, str]] = {
    **{site.code: site.region for site in registry.SITES},
    **{site.code: "external" for site in registry.EXTERNAL_SITES},
}

INEFFECTIVENESS_REASONS: Final[frozenset[str]] = frozenset(
    {
        "inefficacy",
        "ineffectiveness",
        "ineffective",
        "progressive_disease",
        "primary_refractoriness",
        "treatment_failure",
    }
)
TOXICITY_REASONS: Final[frozenset[str]] = frozenset(
    {"toxicity", "adverse_event", "side_effect", "intolerance"}
)
UNKNOWN_REASONS: Final[frozenset[str]] = frozenset({"", "unknown", "missing", "not_documented"})


@dataclass(frozen=True)
class CuratedRecord:
    """Curated public-source metadata before eligibility and outcome construction."""

    patient_id: str
    accession: str
    collection: str
    index_date: dt.date
    regimen: str
    histology: str = "clear_cell_renal_cell_carcinoma"
    metastatic: bool = True
    first_line: bool = True
    prior_systemic_therapy: bool = False
    single_agent_first_line: bool = False
    follow_up_months: float = 6.0
    specimen_date: dt.date | None = None
    assay_qc_passed: bool = True
    response_first: str = ""
    response_second: str = ""
    subsequent_shrinkage: bool = False
    discontinuation_reason: str = ""
    discontinuation_date: dt.date | None = None
    imdc: str = "intermediate"
    sarcomatoid: bool = False
    metastatic_sites: int = 1
    prior_nephrectomy: bool = False
    observed: tuple[str, ...] = ()


def source_manifest() -> dict[str, object]:
    """Descriptors of every public source collection, accession and curation note."""
    return {
        "collections": [
            {
                "key": collection.key,
                "title": collection.title,
                "repository_class": collection.repository_class,
                "cohort": collection.cohort,
                "records": collection.records,
            }
            for collection in SOURCE_COLLECTIONS
        ],
        "accessions": [
            {
                "accession": accession.accession,
                "collection": accession.collection,
                "repository": accession.repository,
                "records": accession.records,
                "note": accession.note,
            }
            for accession in SOURCE_ACCESSIONS
        ],
        "curation_notes": [{"scope": scope, "note": note} for scope, note in CURATION_NOTES],
    }


def collection_totals() -> dict[str, int]:
    """Declared record count per collection, keyed by collection."""
    return {collection.key: collection.records for collection in SOURCE_COLLECTIONS}


def accession_record_sums() -> dict[str, int]:
    """Sum of named accessions per collection where accessions are itemised."""
    totals: dict[str, int] = {}
    for accession in SOURCE_ACCESSIONS:
        totals[accession.collection] = totals.get(accession.collection, 0) + accession.records
    return totals


def _add_months(value: dt.date, months: int) -> dt.date:
    month_index = value.month - 1 + months
    year = value.year + month_index // 12
    month = month_index % 12 + 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return dt.date(year, month, day)


def within_six_months(index_date: dt.date, event_date: dt.date) -> bool:
    """Whether ``event_date`` lies in the six-month outcome window."""
    return index_date <= event_date <= _add_months(index_date, registry.OUTCOME_WINDOW_MONTHS)


def _normalise(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def normalise_response(value: str) -> str:
    """Map a RECIST response field to its two-letter code."""
    raw = _normalise(value)
    aliases = {
        "progressive_disease": "PD",
        "stable_disease": "SD",
        "partial_response": "PR",
        "complete_response": "CR",
        "not_evaluable": "NE",
    }
    return aliases.get(raw, value.strip().upper())


def is_eligible(record: CuratedRecord) -> bool:
    """Apply the study inclusion criteria of Sec. 4.1."""
    if not record.first_line or record.prior_systemic_therapy or record.single_agent_first_line:
        return False
    if record.regimen not in registry.REGIMENS:
        return False
    if not record.metastatic:
        return False
    histology = _normalise(record.histology)
    if histology not in {"clear_cell_renal_cell_carcinoma", "ccrcc", "clear_cell_rcc"}:
        return False
    if record.specimen_date is None or record.specimen_date >= record.index_date:
        return False
    if not record.assay_qc_passed:
        return False
    if not record.observed or not set(record.observed) <= set(registry.MODALITIES):
        return False
    return record.follow_up_months >= registry.OUTCOME_WINDOW_MONTHS


def classify_outcome(record: CuratedRecord) -> dict[str, int | float | bool]:
    """Apply the six-month primary refractoriness rule of Note 2.

    A record is refractory when the first-restaging response is progressive
    disease, or stable disease without subsequent shrinkage validated at the
    second restaging, and the first-line treatment is stopped for
    ineffectiveness rather than toxicity within the six-month window. Records
    stopped for toxicity are not refractory and are flagged separately. When
    the discontinuation reason is unknown, the record is classified by the
    treatment end date only if that date lies inside the window.
    """
    first = normalise_response(record.response_first)
    second = normalise_response(record.response_second)
    if first == "PD":
        refractory_response = second not in {"PR", "CR"}
    elif first == "SD":
        refractory_response = second in {"SD", "PD"} and not record.subsequent_shrinkage
    elif first in {"PR", "CR"}:
        refractory_response = False
    else:
        raise ValueError(f"unrecognised first-restaging response {record.response_first!r}")

    reason = _normalise(record.discontinuation_reason)
    toxicity = reason in TOXICITY_REASONS
    if reason in INEFFECTIVENESS_REASONS:
        ineffective = True
    elif reason in UNKNOWN_REASONS:
        ineffective = record.discontinuation_date is not None
    else:
        ineffective = False
    if record.discontinuation_date is None:
        within_window = True
    else:
        within_window = within_six_months(record.index_date, record.discontinuation_date)
    label = int(refractory_response and ineffective and within_window and not toxicity)
    return {
        "label": label,
        "refractory_response": refractory_response,
        "ineffective_discontinuation": ineffective,
        "toxicity_discontinuation": toxicity,
        "within_six_months": within_window,
    }


def primary_refractory_label(record: CuratedRecord) -> int:
    """Binary six-month primary refractoriness label for one record."""
    return int(cast(int, classify_outcome(record)["label"]))


def _parse_bool(value: str, default: bool = False) -> bool:
    text = _normalise(value)
    if text == "":
        return default
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"cannot parse boolean {value!r}")


def _parse_date(value: str) -> dt.date:
    return dt.date.fromisoformat(value.strip())


def _parse_optional_date(value: str) -> dt.date | None:
    return None if value.strip() == "" else _parse_date(value)


def _parse_observed(value: str) -> tuple[str, ...]:
    tokens = [item.strip() for item in value.replace("|", ";").replace(",", ";").split(";")]
    return tuple(item for item in tokens if item)


def _parse_record(row: Mapping[str, str]) -> CuratedRecord:
    return CuratedRecord(
        patient_id=row["patient_id"].strip(),
        accession=row["accession"].strip(),
        collection=row["collection"].strip(),
        index_date=_parse_date(row["index_date"]),
        regimen=row["regimen"].strip(),
        histology=row.get("histology", "clear_cell_renal_cell_carcinoma").strip(),
        metastatic=_parse_bool(row.get("metastatic", ""), True),
        first_line=_parse_bool(row.get("first_line", ""), True),
        prior_systemic_therapy=_parse_bool(row.get("prior_systemic_therapy", ""), False),
        single_agent_first_line=_parse_bool(row.get("single_agent_first_line", ""), False),
        follow_up_months=float(row.get("follow_up_months", "6") or 6.0),
        specimen_date=_parse_optional_date(row.get("specimen_date", "")),
        assay_qc_passed=_parse_bool(row.get("assay_qc_passed", ""), True),
        response_first=row.get("response_first", "").strip(),
        response_second=row.get("response_second", "").strip(),
        subsequent_shrinkage=_parse_bool(row.get("subsequent_shrinkage", ""), False),
        discontinuation_reason=row.get("discontinuation_reason", "").strip(),
        discontinuation_date=_parse_optional_date(row.get("discontinuation_date", "")),
        imdc=row.get("imdc", "intermediate").strip() or "intermediate",
        sarcomatoid=_parse_bool(row.get("sarcomatoid", ""), False),
        metastatic_sites=int(row.get("metastatic_sites", "1") or 1),
        prior_nephrectomy=_parse_bool(row.get("prior_nephrectomy", ""), False),
        observed=_parse_observed(row.get("observed", "")),
    )


def _site_of(collection: str) -> str:
    return _SITE_CODES.get(collection, collection)


def _region_of(collection: str) -> str:
    site = _site_of(collection)
    return _REGIONS.get(site, "external")


def assemble_public_cohort(
    metadata_csv: pathlib.Path,
    features_npz: pathlib.Path,
    cohort_name: str,
) -> schema.Cohort:
    """Read curated public metadata and derived matrices, filter and label them.

    The CSV carries one row per curated record with the columns of
    :class:`CuratedRecord`. The ``.npz`` carries one array per modality aligned
    to the CSV row order (values for unobserved layers may be ``NaN``) and a
    ``programme_scores`` array of shape ``(n_records, 3)``. Eligibility and the
    outcome label are applied here, so the raw curation and the derived label
    stay separable.
    """
    with metadata_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with np.load(features_npz, allow_pickle=False) as payload:
        matrices = {
            modality: np.asarray(payload[modality], dtype=np.float64)
            for modality in registry.MODALITIES
            if modality in payload.files
        }
        programme = np.asarray(payload["programme_scores"], dtype=np.float64)
    records: list[schema.PatientRecord] = []
    for index, row in enumerate(rows):
        record = _parse_record(row)
        if not is_eligible(record):
            continue
        label = primary_refractory_label(record)
        missing = [modality for modality in record.observed if modality not in matrices]
        if missing:
            raise KeyError(f"feature file lacks observed modalities: {missing}")
        layers = {modality: matrices[modality][index].copy() for modality in record.observed}
        records.append(
            schema.PatientRecord(
                patient_id=record.patient_id,
                cohort=cohort_name,
                site=_site_of(record.collection),
                region=_region_of(record.collection),
                label=label,
                regimen=record.regimen,
                imdc=record.imdc,
                sarcomatoid=record.sarcomatoid,
                metastatic_sites=record.metastatic_sites,
                prior_nephrectomy=record.prior_nephrectomy,
                observed=record.observed,
                layers=layers,
                programme_scores=programme[index].copy(),
            )
        )
    return schema.Cohort(cohort_name, tuple(records))


def write_derived_cohorts(
    cohorts: Mapping[str, schema.Cohort], directory: pathlib.Path
) -> dict[str, object]:
    """Write derived feature matrices and labels in the released v1 layout."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest_cohorts: dict[str, object] = {}
    for name in sorted(cohorts):
        cohort = cohorts[name]
        labels_name = f"{name}_labels.csv"
        features_name = f"{name}_features.npz"
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            [
                "patient_id",
                "site",
                "region",
                "label",
                "regimen",
                "imdc",
                "sarcomatoid",
                "metastatic_sites",
                "prior_nephrectomy",
                "observed",
            ]
        )
        widths: dict[str, int] = {}
        for record in cohort.records:
            for modality, values in record.layers.items():
                width = int(np.asarray(values).shape[0])
                if modality in widths and widths[modality] != width:
                    raise ValueError(f"inconsistent width for {modality}")
                widths[modality] = width
            writer.writerow(
                [
                    record.patient_id,
                    record.site,
                    record.region,
                    record.label,
                    record.regimen,
                    record.imdc,
                    int(record.sarcomatoid),
                    record.metastatic_sites,
                    int(record.prior_nephrectomy),
                    ";".join(record.observed),
                ]
            )
        write_text_atomic(directory / labels_name, buffer.getvalue())
        arrays: dict[str, np.ndarray] = {}
        for modality in registry.MODALITIES:
            width = widths.get(modality, 0)
            block = np.full((len(cohort.records), width), np.nan, dtype=np.float64)
            for row_index, record in enumerate(cohort.records):
                layer_values = record.layers.get(modality)
                if layer_values is not None:
                    block[row_index] = np.asarray(layer_values, dtype=np.float64)
            arrays[modality] = block
        arrays["programme_scores"] = np.asarray(
            [record.programme_scores for record in cohort.records], dtype=np.float64
        )
        payload_arrays: dict[str, Any] = dict(arrays)
        with (directory / features_name).open("wb") as handle:
            np.savez_compressed(handle, **payload_arrays)
        manifest_cohorts[name] = {
            "labels": labels_name,
            "features": features_name,
            "patients": len(cohort.records),
        }
    manifest: dict[str, object] = {
        "format": DERIVED_FORMAT,
        "cohorts": manifest_cohorts,
    }
    write_json_atomic(directory / "manifest.json", manifest)
    return manifest


def read_derived_cohorts(directory: pathlib.Path) -> dict[str, schema.Cohort]:
    """Read the derived feature matrices and labels written by this module."""
    manifest = cast(dict[str, Any], read_json(directory / "manifest.json"))
    if manifest.get("format") != DERIVED_FORMAT:
        raise ValueError(f"unsupported derived cohort format {manifest.get('format')!r}")
    entries = cast(dict[str, Any], manifest["cohorts"])
    cohorts: dict[str, schema.Cohort] = {}
    for name in sorted(entries):
        entry = cast(dict[str, Any], entries[name])
        labels_path = directory / str(entry["labels"])
        features_path = directory / str(entry["features"])
        with labels_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        with np.load(features_path, allow_pickle=False) as payload:
            matrices = {
                modality: np.asarray(payload[modality], dtype=np.float64)
                for modality in registry.MODALITIES
                if modality in payload.files
            }
            programme = np.asarray(payload["programme_scores"], dtype=np.float64)
        if len(rows) != int(entry["patients"]):
            raise ValueError(f"patient count mismatch for cohort {name!r}")
        records: list[schema.PatientRecord] = []
        for index, row in enumerate(rows):
            observed = _parse_observed(row["observed"])
            layers = {modality: matrices[modality][index].copy() for modality in observed}
            records.append(
                schema.PatientRecord(
                    patient_id=row["patient_id"],
                    cohort=name,
                    site=row["site"],
                    region=row["region"],
                    label=int(row["label"]),
                    regimen=row["regimen"],
                    imdc=row["imdc"],
                    sarcomatoid=_parse_bool(row["sarcomatoid"]),
                    metastatic_sites=int(row["metastatic_sites"]),
                    prior_nephrectomy=_parse_bool(row["prior_nephrectomy"]),
                    observed=observed,
                    layers=layers,
                    programme_scores=programme[index].copy(),
                )
            )
        cohorts[name] = schema.Cohort(name, tuple(records))
    return cohorts
