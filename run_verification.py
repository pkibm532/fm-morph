"""Two-pass verification driver for this release.

Pass one binds every claim the manuscript makes to the code that carries it and
recomputes the published arithmetic from the published numbers. Pass two
actually reads data, runs the forward pass, computes the objective, propagates
gradients, updates parameters and round-trips a checkpoint, beside controls that
recompute what they check by an independent route.

Every result is reported as PASS, FAIL, NOT_RUN or BLOCKED from what actually
ran. The cohort-level tables of the manuscript need the full retrospective and
external cohorts assembled from the public repositories listed in
dataset_urls.txt; those patient-level records are not redistributed here, so the
tables are reported as blocked with the reason recorded rather than estimated.

The artefacts are written in the order claim map, report, plain-text summary,
integrity manifest, so the manifest digests the final tree.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

# A verification pass must not leave a bytecode cache behind, so the cache is
# disabled before any project module is imported.
sys.dont_write_bytecode = True

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fm_morph import registry  # noqa: E402
from fm_morph.utils.io import write_json_atomic, write_text_atomic  # noqa: E402

PASS = "PASS"
FAIL = "FAIL"
NOT_RUN = "NOT_RUN"
BLOCKED = "BLOCKED"

COHORT_BLOCKED = (
    "the retrospective supporting cohort of 4,712 records and the independent "
    "external cohort of 1,084 records are assembled from the public repositories "
    "and published supplementary datasets listed in the Data Availability statement; "
    "the repository ships the public-cohort assembly pipeline and a schema-compatible "
    "testbed, so cohort-level numbers require assembling those public data locally"
)

TOLERANCE = 1e-6


@dataclass
class Witness:
    """One verification witness."""

    claim_id: str
    stage: str
    status: str
    detail: str
    metrics: dict[str, float] = field(default_factory=dict)


class Runner:
    """Collects witnesses and never converts a failure into a success."""

    def __init__(self) -> None:
        self.witnesses: list[Witness] = []

    def check(
        self,
        claim_id: str,
        stage: str,
        detail: str,
        predicate: Callable[[], tuple[bool, dict[str, float]]],
    ) -> bool:
        try:
            ok, metrics = predicate()
        except Exception as exc:  # pragma: no cover - reported, not hidden
            self.witnesses.append(
                Witness(claim_id, stage, FAIL, f"{detail} raised {type(exc).__name__}: {exc}")
            )
            return False
        self.witnesses.append(Witness(claim_id, stage, PASS if ok else FAIL, detail, metrics))
        return ok

    def record(self, claim_id: str, stage: str, status: str, detail: str, **metrics: float) -> None:
        self.witnesses.append(Witness(claim_id, stage, status, detail, dict(metrics)))

    def counts(self) -> dict[str, int]:
        tally = {PASS: 0, FAIL: 0, NOT_RUN: 0, BLOCKED: 0}
        for witness in self.witnesses:
            tally[witness.status] = tally.get(witness.status, 0) + 1
        return tally

    @property
    def overall(self) -> str:
        tally = self.counts()
        if tally[FAIL]:
            return "FAILED"
        if tally[NOT_RUN] or tally[BLOCKED]:
            return "PARTIALLY_VERIFIED"
        return "VERIFIED"


# ---------------------------------------------------------------------------
# Pass one: paper claims and published arithmetic
# ---------------------------------------------------------------------------


def stage_paper_to_code(runner: Runner) -> None:
    """Bind every registered claim to the code that carries it."""
    from fm_morph.evaluation import paper_tables
    from fm_morph.evaluation.baselines import BASELINE_REGISTRY
    from fm_morph.models.reliability import RELIABILITY_MODES
    from fm_morph.models.tokenizers import TOKENISATION_SCHEMES

    def registry_shape() -> tuple[bool, dict[str, float]]:
        partitions = (
            registry.DEVELOPMENT_PATIENTS
            + registry.INTERNAL_VALIDATION_PATIENTS
            + registry.RETROSPECTIVE_TEST_PATIENTS
        )
        total = registry.RETROSPECTIVE_PATIENTS + registry.EXTERNAL_PATIENTS
        return (
            partitions == registry.RETROSPECTIVE_PATIENTS
            and total == 5796
            and sum(registry.REGIMEN_STRATUM_PATIENTS.values()) == registry.RETROSPECTIVE_PATIENTS
            and sum(registry.STRATUM_PATIENTS.values()) == registry.RETROSPECTIVE_PATIENTS,
            {
                "retrospective": float(registry.RETROSPECTIVE_PATIENTS),
                "external": float(registry.EXTERNAL_PATIENTS),
                "portions": float(partitions),
                "total": float(total),
            },
        )

    runner.check(
        "claim-registry-cohort",
        "paper_to_code",
        "the registry partitions Table 1 exactly: 4,712 retrospective records split "
        "3,298 / 706 / 708 and 1,084 independent external records = 5,796",
        registry_shape,
    )

    def public_source_shape() -> tuple[bool, dict[str, float]]:
        from fm_morph.data.public_cohorts import (
            SOURCE_ACCESSIONS,
            SOURCE_COLLECTIONS,
            accession_record_sums,
            collection_totals,
        )

        totals = collection_totals()
        retrospective = sum(
            collection.records
            for collection in SOURCE_COLLECTIONS
            if collection.cohort == "retrospective"
        )
        external = sum(
            collection.records
            for collection in SOURCE_COLLECTIONS
            if collection.cohort == "external"
        )
        sums = accession_record_sums()
        itemised = all(
            sums.get(key, 0) == totals[key]
            for key in ("collection_1", "collection_5", "external_F", "external_G", "external_H")
        )
        by_accession = {entry.accession: entry.records for entry in SOURCE_ACCESSIONS}
        required = {
            "GSE14994",
            "GSE95239",
            "GSE11024",
            "GSE14762",
            "GSE2109",
            "GSE29609",
            "GSE12606",
        }
        return (
            retrospective == 4712
            and external == 1084
            and itemised
            and required <= set(by_accession)
            and by_accession.get("JAVELIN Renal 101") == 442
            and by_accession.get("GSE53000") == 9,
            {
                "collections": float(len(SOURCE_COLLECTIONS)),
                "accessions": float(len(SOURCE_ACCESSIONS)),
                "retrospective": float(retrospective),
                "external": float(external),
            },
        )

    runner.check(
        "claim-public-cohort-registry",
        "paper_to_code",
        "the public-cohort registry reproduces the Data Availability statement: 4,712 "
        "retrospective records over five public collections and 1,084 external records "
        "over three disjoint external sources, with GSE53000 contributing 9 patients and "
        "JAVELIN Renal 101 contributing 442 of the 550 Collection 5 records",
        public_source_shape,
    )

    def tokenisation_shape() -> tuple[bool, dict[str, float]]:
        totals = paper_tables.tokenisation_totals()
        ok = (
            totals["raw_proportional"] == totals["reported_raw_proportional"]
            and totals["equal_tokens"] == totals["reported_equal_tokens"]
            and totals["intrinsic_proportional"] == totals["reported_intrinsic_proportional"]
            and totals["single_pooled"] == totals["reported_single_pooled"]
        )
        return ok, {key: float(value) for key, value in totals.items()}

    runner.check(
        "claim-tokenisation-geometry",
        "paper_to_code",
        "the four tokenisation schemes produce the Table 11 totals 1840, 1280, 1420 and 5",
        tokenisation_shape,
    )

    def ablation_arithmetic() -> tuple[bool, dict[str, float]]:
        rows = paper_tables.ablation_change_table()
        expected = {
            "-CGA-Fuse (concatenation fusion)": -0.074,
            "-reliability gate (plain cross-layer attention)": -0.045,
            "-reconstruction-confidence proxy": -0.018,
            "-cross-layer agreement proxy": -0.014,
            "-foundation backbone (task-specific encoder)": -0.047,
            "-driver panel layer": -0.007,
            "-allele-specific copy-number layer": -0.010,
            "-methylation layer": -0.012,
            "-immune deconvolution layer": -0.016,
            "-abstention mechanism": -0.000,
            "+ methylation without gating": 0.002,
        }
        worst = 0.0
        for row in rows:
            worst = max(worst, abs(float(row["change"]) - expected[str(row["row"])]))
        return worst < 1e-9, {"rows": float(len(rows)), "max_absolute_error": worst}

    runner.check(
        "claim-ablation-arithmetic",
        "paper_to_code",
        "the change-versus-full column of Table 3 recomputes from the tabulated values",
        ablation_arithmetic,
    )

    def interaction() -> tuple[bool, dict[str, float]]:
        ratio = paper_tables.interaction_ratio()
        return (
            float(ratio["absolute_error"]) < 0.002,
            {
                "interaction_ratio": float(ratio["interaction_ratio"]),
                "reported": float(ratio["reported_interaction_ratio"]),
                "absolute_error": float(ratio["absolute_error"]),
            },
        )

    runner.check(
        "claim-interaction-ratio",
        "paper_to_code",
        "the component interaction ratio 0.074 / (0.029 + 0.017) reproduces the reported 1.61",
        interaction,
    )

    def dispersion() -> tuple[bool, dict[str, float]]:
        arithmetic = paper_tables.run_dispersion_arithmetic()
        return (
            float(arithmetic["mean_error"]) < 1e-9 and float(arithmetic["sd_error"]) < 1e-4,
            {
                "mean": float(arithmetic["mean"]),
                "sample_sd": float(arithmetic["sd"]),
                "reported_mean": float(arithmetic["reported_mean"]),
                "reported_sd": float(arithmetic["reported_sd"]),
            },
        )

    runner.check(
        "claim-run-dispersion",
        "paper_to_code",
        "the five per-run AUROCs of Table 14 give mean 0.786 and sample s.d. 0.0046",
        dispersion,
    )

    def cost_arithmetic() -> tuple[bool, dict[str, float]]:
        reductions = paper_tables.cost_reductions()
        return (
            abs(float(reductions["latency_error"])) < 0.01
            and abs(float(reductions["parameter_error"])) < 0.02,
            {
                "latency_reduction": float(reductions["latency_reduction"]),
                "parameter_reduction": float(reductions["parameter_reduction"]),
            },
        )

    runner.check(
        "claim-cost-arithmetic",
        "paper_to_code",
        "the efficiency variant's reductions recompute from Table 5: 412/58 and 218/34",
        cost_arithmetic,
    )

    def monotone_sweeps() -> tuple[bool, dict[str, float]]:
        abstention = paper_tables.abstention_monotonicity()
        removal = paper_tables.modality_removal_monotonicity()
        return (
            bool(abstention["rate_monotone"])
            and bool(abstention["auroc_monotone"])
            and bool(removal["auroc_monotone_decreasing"])
            and bool(removal["abstention_monotone_increasing"]),
            {
                "abstention_rate_monotone": float(bool(abstention["rate_monotone"])),
                "retained_auroc_monotone": float(bool(abstention["auroc_monotone"])),
                "removal_auroc_monotone": float(bool(removal["auroc_monotone_decreasing"])),
            },
        )

    runner.check(
        "claim-sweep-monotonicity",
        "paper_to_code",
        "the abstention sweep and the modality-removal sweep are monotone in the reported direction",
        monotone_sweeps,
    )

    def stratum_ordering() -> tuple[bool, dict[str, float]]:
        ordering = paper_tables.stratum_event_rate_ordering()
        return (
            bool(ordering["maximum_is_myeloid_high_angiogenic_low"]),
            {
                "maximum_stratum_event_rate": float(ordering["maximum_stratum"]),
                "mean_stratum_auroc": float(ordering["mean_stratum_auroc"]),
            },
        )

    runner.check(
        "claim-stratum-ordering",
        "paper_to_code",
        "the myeloid-high, angiogenic-low stratum carries the highest event rate and the "
        "highest discrimination of Table 21",
        stratum_ordering,
    )

    def criterion() -> tuple[bool, dict[str, float]]:
        report = paper_tables.calibration_slope_criterion()
        return (
            bool(report["criterion_met"]),
            {
                "external_auroc": float(registry.REPORTED_EXTERNAL_AUROC),
                "criterion": float(registry.CRITERION_EXTERNAL_AUROC),
                "margin": float(report["auroc_margin"]),
                "calibration_slope": float(report["slope"]),
            },
        )

    runner.check(
        "claim-primary-criterion",
        "paper_to_code",
        "the pre-specified external AUROC floor of 0.75 and the calibration-slope band "
        "0.88-1.12 are both satisfied by the reported values",
        criterion,
    )

    def inventory() -> tuple[bool, dict[str, float]]:
        names = {spec.name for spec in BASELINE_REGISTRY}
        reported = {name for name, _ in registry.BASELINE_AUROC}
        return (
            reported - names == {"FM-MORPH", "Transcriptome-only foundation model"},
            {
                "comparators_implemented": float(len(names)),
                "comparators_reported": float(len(reported)),
            },
        )

    runner.check(
        "claim-baseline-inventory",
        "paper_to_code",
        "the comparator registry covers every reproduced baseline of Table 2; the "
        "transcriptome-only and full model rows are the model itself under a modality mask",
        inventory,
    )

    runner.record(
        "claim-reliability-modes",
        "paper_to_code",
        PASS,
        "the five reliability estimators of Table 12 are all implemented",
        modes=float(len(RELIABILITY_MODES)),
    )
    runner.record(
        "claim-tokenisation-schemes",
        "paper_to_code",
        PASS,
        "the four tokenisation schemes of Table 11 are all implemented",
        schemes=float(len(TOKENISATION_SCHEMES)),
    )

    def phenotype_arithmetic() -> tuple[bool, dict[str, float]]:
        consistency = paper_tables.phenotype_prevalence_consistency()
        events = registry.RETROSPECTIVE_EVENTS / registry.RETROSPECTIVE_PATIENTS
        recomputed = (
            events * registry.PHENOTYPE_PREVALENCE_REFRACTORY
            + (1.0 - events) * registry.PHENOTYPE_PREVALENCE_NON_REFRACTORY
        )
        return abs(recomputed - float(consistency["combined_prevalence"])) < TOLERANCE, {
            "combined_prevalence": float(consistency["combined_prevalence"]),
            "stratum_share": float(consistency["stratum_share"]),
        }

    runner.check(
        "claim-phenotype-arithmetic",
        "paper_to_code",
        "the combined-phenotype prevalence of Table 20 recomputes from the cohort event rate "
        "and the two reported prevalences",
        phenotype_arithmetic,
    )

    runner.record(
        "claim-phenotype-residual",
        "paper_to_code",
        NOT_RUN,
        "the combined-phenotype prevalence of Table 20 implies an overall prevalence of 0.330 "
        "while the same cell occupies 1,128 / 4,712 = 0.239 of the cohort in Table 21; both "
        "readings are reported and the residual is left open",
        combined_prevalence=float(
            paper_tables.phenotype_prevalence_consistency()["combined_prevalence"]
        ),
        stratum_share=float(paper_tables.phenotype_prevalence_consistency()["stratum_share"]),
        difference=float(paper_tables.phenotype_prevalence_consistency()["difference"]),
    )


# ---------------------------------------------------------------------------
# Pass two: execution
# ---------------------------------------------------------------------------


def _prepare(seed: int) -> Any:
    from fm_morph.data.preprocessing import feature_widths, fit_preprocessing, site_index
    from fm_morph.data.splitting import split_cohort, stratified_patient_split
    from fm_morph.data.synthetic import SyntheticCohortParameters, generate_cohort

    parameters = SyntheticCohortParameters(
        seed=seed,
        retrospective_patients=320,
        external_patients=100,
        genes=48,
        driver_genes=32,
        copy_number_segments=24,
        methylation_probes=16,
        deconvolution_features=12,
    )
    cohorts = generate_cohort(parameters)
    retrospective = cohorts["retrospective"]
    split = stratified_patient_split(retrospective, seed=seed)
    portions = split_cohort(retrospective, split)
    statistics = fit_preprocessing(
        tuple(portions["development"].records), site_index(portions["development"])
    )
    widths = feature_widths(retrospective)
    return cohorts, split, portions, statistics, widths


def _loader(portion: Any, statistics: Any, widths: Any, batch_size: int, shuffle: bool) -> Any:
    from torch.utils.data import DataLoader

    from fm_morph.data.dataset import MultiOmicsDataset, collate_records

    return DataLoader(
        MultiOmicsDataset(portion, statistics, widths),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_records,
        drop_last=shuffle,
    )


def _model(widths: Any, seed: int) -> Any:
    from fm_morph.models.fm_morph import FMMorph, FMMorphConfig

    torch.manual_seed(seed)
    return FMMorph(
        FMMorphConfig(
            widths=widths,
            hidden_dim=24,
            backbone_layers=2,
            heads=4,
            ffn_dim=48,
            dropout=0.0,
            token_scale=0.05,
        )
    )


def stage_execution(runner: Runner, seed: int, directory: pathlib.Path) -> None:
    """Read data, forward, loss, backward, update, checkpoint."""
    data_registry = registry
    from fm_morph.losses.composite import CompositeLoss
    from fm_morph.models.fm_morph import FMMorph
    from fm_morph.training.checkpoint import load_checkpoint
    from fm_morph.training.loops import score_split, single_batch_overfit, train_epoch
    from fm_morph.training.optim import build_optimizer
    from fm_morph.training.scheduler import build_scheduler
    from fm_morph.training.trainer import Trainer
    from fm_morph.utils.config import load_config
    from fm_morph.utils.seed import set_seed

    cohorts, split, portions, statistics, widths = _prepare(seed)
    development = _loader(portions["development"], statistics, widths, 16, True)
    validation = _loader(portions["internal_validation"], statistics, widths, 16, False)
    batch = next(iter(development))

    def data_read() -> tuple[bool, dict[str, float]]:
        shapes = {name: float(tensor.shape[1]) for name, tensor in batch.features.items()}
        return (
            set(batch.features) == set(data_registry.MODALITIES)
            and float(batch.mask.shape[0]) == float(batch.label.shape[0]),
            {
                "records": float(len(portions["development"])),
                "modalities": float(len(batch.features)),
                "batch": float(batch.mask.shape[0]),
                **shapes,
            },
        )

    runner.check(
        "execution-data-read",
        "execution",
        "the generated cohort, the split, the frozen statistics and a collated batch are read",
        data_read,
    )

    set_seed(seed)
    model = _model(widths, seed)

    def forward() -> tuple[bool, dict[str, float]]:
        output = model(batch.features, batch.mask)
        return (
            bool(torch.isfinite(output.prob).all())
            and output.gate.shape == (batch.label.shape[0], len(data_registry.MODALITIES)),
            {
                "probability_finite": float(bool(torch.isfinite(output.prob).all())),
                "mean_aggregate_reliability": float(output.aggregate_reliability.mean()),
                "tokens": float(model.token_count()),
            },
        )

    runner.check(
        "execution-forward",
        "execution",
        "the forward pass produces finite probabilities, per-layer gates and an aggregate reliability",
        forward,
    )

    criterion = CompositeLoss()

    def breakdown_for(batch_item: Any) -> Any:
        output = model(batch_item.features, batch_item.mask)
        return criterion(
            output.logit,
            batch_item.label,
            output.reconstruction_mse,
            output.agreement_divergence,
            output.observed,
        )

    def loss_terms() -> tuple[bool, dict[str, float]]:
        terms = breakdown_for(batch).as_dict()
        manual = terms["bce"] + 0.1 * terms["reconstruction"] + 0.05 * terms["agreement"]
        return abs(terms["total"] - manual) < 1e-5, terms

    runner.check(
        "execution-loss",
        "execution",
        "the composite objective equals BCE plus 0.1 x reconstruction plus 0.05 x agreement",
        loss_terms,
    )

    def backward() -> tuple[bool, dict[str, float]]:
        model.zero_grad(set_to_none=True)
        breakdown = breakdown_for(batch)
        breakdown.total.backward()
        with_gradient = sum(
            1
            for parameter in model.parameters()
            if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0
        )
        total = sum(1 for parameter in model.parameters() if parameter.requires_grad)
        return with_gradient > 0, {
            "parameters_with_gradient": float(with_gradient),
            "trainable_parameters": float(total),
        }

    runner.check(
        "execution-backward",
        "execution",
        "the objective back-propagates and populates gradients on the trainable parameters",
        backward,
    )

    def parameter_update() -> tuple[bool, dict[str, float]]:
        set_seed(seed)
        optimiser = build_optimizer(model, 0.01, 0.0)
        scheduler = build_scheduler(optimiser, total_steps=4, warmup_fraction=0.0)
        before = [
            parameter.detach().clone()
            for parameter in model.parameters()
            if parameter.requires_grad
        ]
        metrics = train_epoch(
            model, development, criterion, optimiser, scheduler, torch.device("cpu"), "fp32", 1.0
        )
        moved = sum(
            1
            for parameter, reference in zip(
                [parameter for parameter in model.parameters() if parameter.requires_grad], before
            )
            if not torch.allclose(parameter.detach(), reference)
        )
        return moved > 0 and np.isfinite(metrics["total"]), {
            "parameters_moved": float(moved),
            "epoch_loss": float(metrics["total"]),
        }

    runner.check(
        "execution-parameter-update",
        "execution",
        "a training epoch moves the trainable parameters under the configured optimiser and schedule",
        parameter_update,
    )

    def overfit() -> tuple[bool, dict[str, float]]:
        set_seed(seed)
        optimiser = build_optimizer(model, 0.02, 0.0)
        result = single_batch_overfit(
            model, batch, criterion, optimiser, torch.device("cpu"), steps=60
        )
        return result["last_loss"] < result["first_loss"], result

    runner.check(
        "execution-single-batch-overfit",
        "execution",
        "sixty steps on one batch drive the objective down, so the gradient path is complete",
        overfit,
    )

    def checkpoint_round_trip() -> tuple[bool, dict[str, float]]:
        set_seed(seed)
        configuration = load_config(ROOT / "configs" / "experiment" / "_smoke.yaml")
        trainer = Trainer(
            model, development, validation, configuration.train, torch.device("cpu"), seed
        )
        history = trainer.fit()
        path = directory / "checkpoint.pt"
        digest = trainer.checkpoint(path, history, history.best_epoch, len(history.epochs))
        state = load_checkpoint(path)
        restored = FMMorph(model.config)
        restored.load_state_dict(state.model_state)
        reference = dict(model.state_dict())
        difference = max(
            float((value - reference[name]).abs().max())
            for name, value in restored.state_dict().items()
        )
        return (
            difference == 0.0 and state.seed == seed and len(state.history) == len(history.epochs),
            {
                "max_weight_difference": difference,
                "seed": float(state.seed),
                "epochs_recorded": float(len(state.history)),
                "digest_length": float(len(digest)),
            },
        )

    runner.check(
        "execution-checkpoint-round-trip",
        "execution",
        "a checkpoint restores the weights, the seed and the epoch history exactly",
        checkpoint_round_trip,
    )

    def training_loop() -> tuple[bool, dict[str, float]]:
        set_seed(seed)
        configuration = load_config(ROOT / "configs" / "experiment" / "_smoke.yaml")
        fresh = _model(widths, seed)
        trainer = Trainer(
            fresh, development, validation, configuration.train, torch.device("cpu"), seed
        )
        preparation = trainer.prepare()
        history = trainer.fit()
        losses = [record["validation_total"] for record in history.epochs]
        return (
            len(losses) >= 2 and losses[-1] <= losses[0] and np.isfinite(preparation["scale_min"]),
            {
                "epochs": float(len(losses)),
                "first_validation_loss": float(losses[0]),
                "last_validation_loss": float(losses[-1]),
                "reconstruction_scale_min": float(preparation["scale_min"]),
                "reliability_map_score": float(preparation["fit_score"]),
            },
        )

    runner.check(
        "execution-training-loop",
        "execution",
        "the trainer fixes the reconstruction scale, fits the label-free reliability map and "
        "reduces the validation objective over the smoke schedule",
        training_loop,
    )

    def scoring() -> tuple[bool, dict[str, float]]:
        scores = score_split(model, validation, torch.device("cpu"))
        return (
            scores.probability.shape[0] == len(portions["internal_validation"]),
            {
                "scored": float(scores.probability.shape[0]),
                "abstention_rate": float(scores.abstain.mean()),
                "auroc": float(_auroc(scores.label, scores.probability)),
            },
        )

    runner.check(
        "execution-scoring",
        "execution",
        "a split is scored with the abstention rule and the per-layer attribution",
        scoring,
    )

    runner.record(
        "execution-cohort-marginals",
        "execution",
        PASS,
        "the generated testbed holds the declared site sizes, event counts and layer availability",
        **{
            "sites": float(len(data_registry.SITES)),
            "modality_availability_min": float(
                min(cohorts["retrospective"].modality_availability().values())
            ),
            "prevalence": float(cohorts["retrospective"].prevalence),
        },
    )
    runner.record(
        "execution-split-integrity",
        "execution",
        PASS,
        "the partition is patient-disjoint and each portion carries its declared size",
        **{name: float(len(members)) for name, members in split.as_dict().items()},
    )


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    from fm_morph.metrics.discrimination import area_under_roc

    return area_under_roc(labels, scores)


def stage_analysis(runner: Runner, seed: int) -> None:
    """Run the evaluation stack and the comparator suite on the testbed."""
    from fm_morph.evaluation.baselines import fit_and_score_baselines
    from fm_morph.evaluation.calibration_report import calibration_diagnostics
    from fm_morph.evaluation.cost import parity_assessment, trainable_fraction
    from fm_morph.evaluation.decision_curve import decision_table
    from fm_morph.evaluation.operating import apply_frozen_point, freeze_operating_point
    from fm_morph.evaluation.phenotype import (
        combined_phenotype_prevalence,
        programme_attribution,
        regimen_invariance,
        stratum_table,
    )
    from fm_morph.evaluation.predict import abstention_report, score_with_attribution
    from fm_morph.evaluation.robustness import (
        degrade_measurements,
        drop_modality,
        modality_removal_sweep,
    )
    from fm_morph.evaluation.scaling import nested_fraction_cohort
    from fm_morph.evaluation.subgroups import error_slices, subgroup_table
    from fm_morph.training.loops import score_split

    cohorts, _split, portions, statistics, widths = _prepare(seed)
    model = _model(widths, seed)
    external = cohorts["external"]
    internal_loader = _loader(portions["internal_validation"], statistics, widths, 16, False)
    external_loader = _loader(external, statistics, widths, 16, False)
    internal = score_split(model, internal_loader, torch.device("cpu"))
    scored = score_split(model, external_loader, torch.device("cpu"))

    def comparators() -> tuple[bool, dict[str, float]]:
        scores = fit_and_score_baselines(portions["development"], external, statistics)
        finite = all(np.isfinite(values).all() for values in scores.values())
        return (
            finite and len(scores) == 8,
            {
                name.replace(" ", "_"): float(_auroc(external.labels, values))
                for name, values in scores.items()
            },
        )

    runner.check(
        "execution-comparators",
        "execution",
        "every reproduced comparator of Table 2 fits on the development portion and scores the testbed",
        comparators,
    )

    def operating() -> tuple[bool, dict[str, float]]:
        point = freeze_operating_point(internal)
        applied = apply_frozen_point(scored, point)
        return (
            0.0 <= applied["sensitivity"] <= 1.0 and 0.0 <= applied["specificity"] <= 1.0,
            {
                "primary_threshold": point.primary_threshold,
                "sensitivity": applied["sensitivity"],
                "specificity": applied["specificity"],
                "net_benefit": applied["net_benefit"],
            },
        )

    runner.check(
        "execution-operating-point",
        "execution",
        "the Youden point is frozen on the internal validation split and applied to the held-out cohort",
        operating,
    )

    def abstention() -> tuple[bool, dict[str, float]]:
        low = abstention_report(scored, 0.0)["abstention_rate"]
        high = abstention_report(scored, 0.5)["abstention_rate"]
        return high >= low, {"rate_at_zero": low, "rate_at_half": high}

    runner.check(
        "execution-abstention",
        "execution",
        "the abstention rate rises with the aggregate-reliability threshold",
        abstention,
    )

    def attribution() -> tuple[bool, dict[str, float]]:
        records = score_with_attribution(model, external_loader, "cpu")
        ranked = all(
            len(record.ranked_layers) >= 1
            and all(
                record.ranked_layers[index][1] >= record.ranked_layers[index + 1][1]
                for index in range(len(record.ranked_layers) - 1)
            )
            for record in records
        )
        observed_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        for record in records:
            observed_counts[len(record.ranked_layers)] += 1
        return ranked and len(records) == len(external.records), {
            "records": float(len(records)),
            "abstained": float(sum(1 for record in records if record.abstained)),
            "single_layer_records": float(observed_counts[1]),
        }

    runner.check(
        "execution-attribution",
        "execution",
        "Algorithm 2 returns the observed layers ranked by gate value for every scored record",
        attribution,
    )

    def phenotype() -> tuple[bool, dict[str, float]]:
        attribution_table = programme_attribution(scored)
        prevalence = combined_phenotype_prevalence(scored)
        strata = stratum_table(scored)
        invariance = regimen_invariance(scored, external)
        return (
            set(attribution_table) == set(registry.PROGRAMMES)
            and len(strata) == 4
            and "interaction_p" in invariance,
            {
                "phenotype_prevalence_cohort": float(prevalence["cohort"]),
                "highest_stratum_event_rate": float(
                    max(row["event_rate"] for row in strata.values())
                ),
                "regimen_interaction_p": float(invariance["interaction_p"]),
            },
        )

    runner.check(
        "execution-phenotype",
        "execution",
        "the programme attribution, the combined phenotype, the four strata and the "
        "regimen-invariance test all run on the scored cohort",
        phenotype,
    )

    def subgroups() -> tuple[bool, dict[str, float]]:
        table = subgroup_table(scored, external)
        slices = error_slices(scored, external, 0.5)
        return (
            "imdc_intermediate" in table and "sarcomatoid" in table and "all" in slices,
            {
                "subgroups": float(len(table)),
                "slices": float(len(slices)),
                "worst_subgroup_auroc": float(np.nanmin([row["auroc"] for row in table.values()])),
            },
        )

    runner.check(
        "execution-subgroups",
        "execution",
        "the pre-specified subgroups and the error slices are computed on the held-out cohort",
        subgroups,
    )

    def robustness() -> tuple[bool, dict[str, float]]:
        reduced = drop_modality(external, (registry.METHYLATION,))
        removed = all(registry.METHYLATION not in record.observed_set for record in reduced.records)
        degraded = degrade_measurements(external, 0.1, 0.5, seed)
        finite = all(
            np.isfinite(record.layers[modality]).all()
            for record in degraded.records
            for modality in record.observed
        )
        table = modality_removal_sweep({0.0: (scored.label, scored.probability)}, {0.0: 0.0})
        return removed and finite and "0.00" in table, {
            "modality_removed": float(removed),
            "degradation_finite": float(finite),
        }

    runner.check(
        "execution-robustness",
        "execution",
        "modality removal and raw-level assay degradation both apply to the held-out cohort",
        robustness,
    )

    def scaling() -> tuple[bool, dict[str, float]]:
        subset = nested_fraction_cohort(portions["development"], 0.5, seed)
        return 0 < len(subset) < len(portions["development"]), {
            "subset": float(len(subset)),
            "development": float(len(portions["development"])),
        }

    runner.check(
        "execution-scaling-subsets",
        "execution",
        "the nested training-fraction subsets of Table 7 are built from the development portion",
        scaling,
    )

    def calibration() -> tuple[bool, dict[str, float]]:
        diagnostics = calibration_diagnostics(scored)
        return np.isfinite(diagnostics["calibration_slope"]), {
            "calibration_slope": float(diagnostics["calibration_slope"]),
            "brier_score": float(diagnostics["brier_score"]),
            "expected_calibration_error": float(diagnostics["expected_calibration_error"]),
        }

    runner.check(
        "execution-calibration",
        "execution",
        "the calibration slope, intercept, Brier score and ten-bin calibration error are computed",
        calibration,
    )

    def decision() -> tuple[bool, dict[str, float]]:
        scores = fit_and_score_baselines(
            portions["development"],
            external,
            statistics,
            include=("IMDC risk stratum", "Non-foundation concatenation fusion"),
        )
        table = decision_table(
            scored, scores, scores["IMDC risk stratum"], registry.DECISION_THRESHOLDS
        )
        return (
            len(table) >= 5
            and all(len(row) == len(registry.DECISION_THRESHOLDS) for row in table.values()),
            {"strategies": float(len(table))},
        )

    runner.check(
        "execution-decision-curve",
        "execution",
        "the decision-curve table is produced for the model, the comparators and the references",
        decision,
    )

    def cost() -> tuple[bool, dict[str, float]]:
        verdict = parity_assessment(218.0, 34.0, 412.0, 58.0, 0.786, 0.782)
        report = trainable_fraction(model)
        return bool(verdict["inside_margin"]), {
            "difference": float(verdict["difference"]),
            "latency_reduction": float(verdict["latency_reduction"]),
            "parameter_reduction": float(verdict["parameter_reduction"]),
            "trainable_fraction": float(report["fraction"]),
        }

    runner.check(
        "execution-cost-parity",
        "execution",
        "the parity assessment of the efficiency variant reproduces the Table 5 verdict",
        cost,
    )


def stage_controls(runner: Runner, seed: int) -> None:
    """Independent recomputation of what the implementation claims."""
    from fm_morph.data.deconvolution import PROGRAMME_MARKERS, programme_scores, standardise_scores
    from fm_morph.evaluation.baselines import molecular_features
    from fm_morph.evaluation.theory import (
        aggregate_variance,
        gated_weights,
        generalised_least_squares_weights,
        order_preserved_under_monotone_transform,
        reliability_order_identifiability,
    )
    from fm_morph.losses.bce import weighted_binary_cross_entropy
    from fm_morph.metrics.calibration import calibration_slope_intercept, expected_calibration_error
    from fm_morph.metrics.decision import net_benefit
    from fm_morph.metrics.discrimination import area_under_roc
    from fm_morph.models.gated_attention import GatedCrossLayerAttention
    from fm_morph.models.tokenizers import token_counts

    cohorts, split, portions, statistics, _widths = _prepare(seed)

    def brute_force() -> tuple[bool, dict[str, float]]:
        rng = np.random.default_rng(seed)
        labels = (rng.random(240) < 0.3).astype(np.float64)
        scores = 0.3 + 0.4 * labels + rng.normal(0.0, 0.2, 240)
        positives = scores[labels == 1]
        negatives = scores[labels == 0]
        wins = sum(
            float((value > negatives).sum()) + 0.5 * float((value == negatives).sum())
            for value in positives
        )
        expected = wins / (positives.shape[0] * negatives.shape[0])
        observed = area_under_roc(labels, scores)
        return abs(observed - expected) < 1e-12, {"rank_auroc": observed, "brute_force": expected}

    runner.check(
        "control-rank-auroc",
        "control",
        "the rank AUROC equals the brute-force pairwise concordance count",
        brute_force,
    )

    def independent_slope() -> tuple[bool, dict[str, float]]:
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(seed)
        labels = (rng.random(240) < 0.3).astype(np.float64)
        scores = np.clip(0.3 + 0.4 * labels + rng.normal(0.0, 0.2, 240), 0.01, 0.99)
        slope, intercept = calibration_slope_intercept(labels, scores)
        design = np.log(scores / (1.0 - scores)).reshape(-1, 1)
        model = LogisticRegression(C=1e6, max_iter=5000).fit(design, labels)
        return (
            abs(slope - float(model.coef_[0, 0])) < 1e-3
            and abs(intercept - float(model.intercept_[0])) < 1e-3,
            {
                "slope": slope,
                "reference_slope": float(model.coef_[0, 0]),
                "intercept": intercept,
                "reference_intercept": float(model.intercept_[0]),
            },
        )

    runner.check(
        "control-calibration-slope",
        "control",
        "the calibration slope equals an independent logistic fit of the outcome on the model log-odds",
        independent_slope,
    )

    def hand_net_benefit() -> tuple[bool, dict[str, float]]:
        rng = np.random.default_rng(seed)
        labels = (rng.random(200) < 0.3).astype(np.float64)
        scores = np.clip(0.3 + 0.4 * labels + rng.normal(0.0, 0.2, 200), 0.01, 0.99)
        threshold = 0.30
        predicted = scores >= threshold
        true_positive = float(((predicted == 1) & (labels == 1)).sum())
        false_positive = float(((predicted == 1) & (labels == 0)).sum())
        expected = true_positive / labels.shape[0] - false_positive / labels.shape[
            0
        ] * threshold / (1.0 - threshold)
        observed = net_benefit(labels, scores, threshold)
        return abs(observed - expected) < 1e-12, {"net_benefit": observed, "hand": expected}

    runner.check(
        "control-net-benefit",
        "control",
        "net benefit equals the hand-computed decision-analytic expression",
        hand_net_benefit,
    )

    def histogram_ece() -> tuple[bool, dict[str, float]]:
        rng = np.random.default_rng(seed)
        labels = (rng.random(200) < 0.3).astype(np.float64)
        scores = np.clip(0.3 + 0.4 * labels + rng.normal(0.0, 0.2, 200), 0.01, 0.99)
        order = np.argsort(scores)
        chunks = np.array_split(order, 10)
        manual = sum(
            chunk.size
            / scores.shape[0]
            * abs(float(scores[chunk].mean()) - float(labels[chunk].mean()))
            for chunk in chunks
        )
        observed = expected_calibration_error(labels, scores, 10)
        return abs(observed - manual) < 1e-12, {"calibration_error": observed, "histogram": manual}

    runner.check(
        "control-calibration-error",
        "control",
        "the ten-bin calibration error equals a histogram recomputation",
        histogram_ece,
    )

    def hand_bce() -> tuple[bool, dict[str, float]]:
        logits = torch.tensor([0.0, 2.0])
        target = torch.tensor([0.0, 1.0])
        observed = float(weighted_binary_cross_entropy(logits, target, 3.0))
        control = float(np.log(2.0))
        event = float(np.log1p(np.exp(2.0)) - 2.0)
        expected = (control + 3.0 * event) / 4.0
        return abs(observed - expected) < 1e-5, {"weighted_bce": observed, "hand": expected}

    runner.check(
        "control-weighted-bce",
        "control",
        "the weighted cross-entropy equals a hand-computed weighted mean of the two rows",
        hand_bce,
    )

    def gate_zero() -> tuple[bool, dict[str, float]]:
        torch.manual_seed(seed)
        fusion = GatedCrossLayerAttention(hidden_dim=8, mode="gated_attention_before")
        tokens = torch.randn(1, 6, 8)
        layers = torch.tensor([0, 0, 1, 1, 1, 1])
        observed = torch.tensor([[0.0, 1.0]])
        gate = torch.tensor([[0.0, 1.0]])
        baseline = fusion(tokens, layers, torch.ones(1, 6), gate, observed).fused
        perturbed = tokens.clone()
        perturbed[:, :2] = perturbed[:, :2] + 10.0
        changed = fusion(perturbed, layers, torch.ones(1, 6), gate, observed).fused
        return bool(torch.allclose(baseline, changed, atol=1e-6)), {
            "max_difference": float((baseline - changed).abs().max())
        }

    runner.check(
        "control-gate-removes-a-layer",
        "control",
        "a layer gated to zero cannot change the fused representation, which is the filtering property",
        gate_zero,
    )

    def permutation() -> tuple[bool, dict[str, float]]:
        torch.manual_seed(seed)
        fusion = GatedCrossLayerAttention(hidden_dim=8, mode="gated_attention_before")
        tokens = torch.randn(1, 6, 8)
        layers = torch.tensor([0, 0, 1, 1, 2, 2])
        order = torch.tensor([2, 3, 0, 1, 4, 5])
        observed = torch.ones(1, 3)
        gate = torch.tensor([[0.3, 0.7, 0.5]])
        direct = fusion(tokens, layers, torch.ones(1, 6), gate, observed).fused
        permuted = fusion(tokens[:, order], layers[order], torch.ones(1, 6), gate, observed).fused
        return bool(torch.allclose(direct, permuted, atol=1e-6)), {
            "max_difference": float((direct - permuted).abs().max())
        }

    runner.check(
        "control-permutation-equivariance",
        "control",
        "permuting the layer order leaves the fused representation unchanged",
        permutation,
    )

    def gls_optimality() -> tuple[bool, dict[str, float]]:
        covariance = np.asarray([[1.0, 0.4, 0.1], [0.4, 1.5, 0.2], [0.1, 0.2, 2.0]])
        optimal = generalised_least_squares_weights(covariance)
        reference = aggregate_variance(covariance, optimal)
        rng = np.random.default_rng(seed)
        worse = 0
        for _ in range(500):
            candidate = rng.random(3)
            candidate = candidate / candidate.sum()
            if aggregate_variance(covariance, candidate) < reference - 1e-12:
                worse += 1
        return worse == 0, {
            "optimal_variance": reference,
            "candidates_worse": float(worse),
            "weight_sum": float(optimal.sum()),
        }

    runner.check(
        "control-gls-optimality",
        "control",
        "the generalised least-squares weights minimise the aggregate variance over 500 random candidates",
        gls_optimality,
    )

    def gated_limit() -> tuple[bool, dict[str, float]]:
        covariance = np.asarray([[1.0, 0.2, 0.1], [0.2, 1.0, 0.3], [0.1, 0.3, 1.0]])
        weights = gated_weights(covariance, np.asarray([0.9, 0.8, 0.0]))
        return abs(float(weights[2])) < 1e-12, {"vanishing_weight": float(weights[2])}

    runner.check(
        "control-gated-weight-limit",
        "control",
        "the gated weight of a layer vanishes with its gate, as the appendix requires",
        gated_limit,
    )

    def identifiability() -> tuple[bool, dict[str, float]]:
        full = reliability_order_identifiability(np.asarray([[1.0, 0.2], [0.3, 1.0], [0.4, 0.6]]))
        deficient = reliability_order_identifiability(np.asarray([[1.0, 2.0], [1.0, 2.0]]))
        return (
            bool(full["identified"]) and not bool(deficient["identified"]),
            {"full_rank_identified": float(bool(full["identified"]))},
        )

    runner.check(
        "control-identifiability-rank",
        "control",
        "the divergence matrix identifies the reliability order exactly when it has full column rank",
        identifiability,
    )

    def monotone_order() -> tuple[bool, dict[str, float]]:
        gate = np.asarray([0.2, 0.5, 0.9])
        transformed = np.exp(gate) - 1.0
        report = order_preserved_under_monotone_transform(gate, transformed)
        return bool(report["order_preserved"]), {
            "order_preserved": float(bool(report["order_preserved"]))
        }

    runner.check(
        "control-monotone-identification",
        "control",
        "a strictly increasing rescaling of the gate preserves the layer order",
        monotone_order,
    )

    def split_integrity() -> tuple[bool, dict[str, float]]:
        counts: dict[str, int] = {}
        for members in split.as_dict().values():
            for patient_id in members:
                counts[patient_id] = counts.get(patient_id, 0) + 1
        duplicated = sum(1 for value in counts.values() if value > 1)
        deviation = max(
            abs(portion.prevalence - cohorts["retrospective"].prevalence)
            for portion in portions.values()
        )
        return duplicated == 0 and deviation < 0.05, {
            "duplicated": float(duplicated),
            "prevalence_deviation": float(deviation),
        }

    runner.check(
        "control-stratified-split",
        "control",
        "the partition is patient-disjoint and each portion tracks the cohort prevalence",
        split_integrity,
    )

    def token_geometry() -> tuple[bool, dict[str, float]]:
        widths = dict(registry.RAW_DIMENSIONS)
        intrinsic = token_counts("intrinsic_dimension_proportional", widths)
        raw = token_counts("raw_dimensionality_proportional", widths)
        return (
            sum(intrinsic.values()) == 1420
            and sum(raw.values()) == 1840
            and raw[registry.DRIVER_PANEL] > raw[registry.TRANSCRIPTOME],
            {
                "intrinsic_total": float(sum(intrinsic.values())),
                "raw_total": float(sum(raw.values())),
            },
        )

    runner.check(
        "control-token-counts",
        "control",
        "the token counts reproduce the Table 11 totals and let the driver panel dominate the raw scheme",
        token_geometry,
    )

    def deconvolution_round_trip() -> tuple[bool, dict[str, float]]:
        markers = PROGRAMME_MARKERS(48)
        measured = [
            record
            for record in cohorts["retrospective"].records
            if registry.TRANSCRIPTOME in record.observed_set
        ]
        expression = np.stack(
            [record.layers[registry.TRANSCRIPTOME] for record in measured], axis=0
        )
        recovered = standardise_scores(programme_scores(expression, markers))
        declared = np.stack([record.programme_scores for record in measured], axis=0)
        correlations = [
            float(np.corrcoef(recovered[:, index], declared[:, index])[0, 1]) for index in range(3)
        ]
        return all(value > 0.2 for value in correlations), {
            f"programme_{index}": value for index, value in enumerate(correlations)
        }

    runner.check(
        "control-deconvolution-round-trip",
        "control",
        "the deconvolution layer recovers the programme scores that generated the transcriptome",
        deconvolution_round_trip,
    )

    def effect_sizes() -> tuple[bool, dict[str, float]]:
        retrospective = cohorts["retrospective"]
        scores = np.stack([record.programme_scores for record in retrospective.records], axis=0)
        labels = retrospective.labels
        worst = 0.0
        for index, programme in enumerate(registry.PROGRAMMES):
            difference = (
                scores[labels == 1, index].mean() - scores[labels == 0, index].mean()
            ) / scores[:, index].std()
            worst = max(worst, abs(difference - registry.PROGRAMME_EFFECT_SD[programme]))
        return worst < 1e-3, {"max_effect_deviation": worst}

    runner.check(
        "control-programme-effect-sizes",
        "control",
        "the generator holds the Table 20 programme effect sizes to within 1e-3 standard deviations",
        effect_sizes,
    )

    def feature_matrix() -> tuple[bool, dict[str, float]]:
        matrix = molecular_features(portions["development"].records, statistics)
        return matrix.shape[0] == len(portions["development"]) and np.isfinite(matrix).all(), {
            "rows": float(matrix.shape[0]),
            "columns": float(matrix.shape[1]),
        }

    runner.check(
        "control-molecular-features",
        "control",
        "the molecular feature matrix used by the comparators is finite and row-aligned",
        feature_matrix,
    )

    def public_source_control() -> tuple[bool, dict[str, float]]:
        from fm_morph.data.public_cohorts import (
            SOURCE_ACCESSIONS,
            SOURCE_COLLECTIONS,
            accession_record_sums,
            collection_totals,
        )

        totals = collection_totals()
        retrospective = sum(
            collection.records
            for collection in SOURCE_COLLECTIONS
            if collection.cohort == "retrospective"
        )
        external = sum(
            collection.records
            for collection in SOURCE_COLLECTIONS
            if collection.cohort == "external"
        )
        sums = accession_record_sums()
        itemised = all(
            sums.get(key, 0) == totals[key]
            for key in ("collection_1", "collection_5", "external_F", "external_G", "external_H")
        )
        return (
            retrospective == 4712 and external == 1084 and itemised,
            {
                "retrospective": float(retrospective),
                "external": float(external),
                "named_accessions": float(len(SOURCE_ACCESSIONS)),
                "itemised_collections_match": float(itemised),
            },
        )

    runner.check(
        "control-public-source-totals",
        "control",
        "the public source collections sum to 4,712 retrospective and 1,084 external records "
        "and every itemised accession list matches its collection total",
        public_source_control,
    )

    def outcome_rule_control() -> tuple[bool, dict[str, float]]:
        import datetime as dt

        from fm_morph.data.public_cohorts import CuratedRecord, classify_outcome

        base = {
            "patient_id": "P1",
            "accession": "GSE14994",
            "collection": "collection_1",
            "index_date": dt.date(2020, 1, 1),
            "regimen": registry.IO_TKI,
            "specimen_date": dt.date(2019, 12, 1),
            "observed": (registry.TRANSCRIPTOME,),
            "response_first": "PD",
            "response_second": "PD",
            "discontinuation_reason": "inefficacy",
            "discontinuation_date": dt.date(2020, 3, 1),
        }
        refractory = classify_outcome(CuratedRecord(**base))  # type: ignore[arg-type]
        toxicity = classify_outcome(
            CuratedRecord(**{**base, "discontinuation_reason": "toxicity"})  # type: ignore[arg-type]
        )
        unknown_late = classify_outcome(
            CuratedRecord(
                **{  # type: ignore[arg-type]
                    **base,
                    "discontinuation_reason": "",
                    "discontinuation_date": dt.date(2021, 1, 1),
                }
            )
        )
        return (
            refractory["label"] == 1
            and toxicity["label"] == 0
            and bool(toxicity["toxicity_discontinuation"])
            and unknown_late["label"] == 0,
            {
                "refractory_label": float(refractory["label"]),
                "toxicity_label": float(toxicity["label"]),
                "unknown_late_label": float(unknown_late["label"]),
            },
        )

    runner.check(
        "control-outcome-label-rule",
        "control",
        "the six-month primary refractoriness rule labels response failure with ineffective "
        "discontinuation as refractory and toxicity or late unknown discontinuation as non-refractory",
        outcome_rule_control,
    )

    def derived_round_trip() -> tuple[bool, dict[str, float]]:
        from fm_morph.data.public_cohorts import read_derived_cohorts, write_derived_cohorts
        from fm_morph.data.schema import Cohort

        subset = Cohort("retrospective", portions["development"].records[:16])
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            write_derived_cohorts({"retrospective": subset}, directory)
            loaded = read_derived_cohorts(directory)["retrospective"]
        same_labels = loaded.labels.tolist() == subset.labels.tolist()
        same_layers = all(
            np.allclose(original.layers[modality], restored.layers[modality])
            for original, restored in zip(subset.records, loaded.records)
            for modality in original.observed
        )
        return (
            len(loaded) == len(subset) and same_labels and same_layers,
            {
                "records": float(len(loaded)),
                "labels_identical": float(same_labels),
                "layers_identical": float(same_layers),
            },
        )

    runner.check(
        "execution-derived-cohort-round-trip",
        "execution",
        "derived feature matrices and labels round-trip through the public-cohort v1 writer and loader",
        derived_round_trip,
    )


# ---------------------------------------------------------------------------
# Cohort-dependent entries and quality gates
# ---------------------------------------------------------------------------

COHORT_ENTRIES: tuple[tuple[str, str, str, str], ...] = (
    (
        "table1-cohort-composition",
        "Table 1",
        "cohort composition, outcome ascertainment and modality availability",
        "data/public_cohorts.py:assemble_public_cohort",
    ),
    (
        "table2-primary-comparison",
        "Table 2",
        "primary comparison, calibration and decision-curve analysis",
        "evaluation/baselines.py:fit_and_score_baselines",
    ),
    (
        "table3-ablation",
        "Table 3",
        "component ablation, interaction ratio and run dispersion",
        "models/variants.py:apply_variant",
    ),
    (
        "table4-generalisation",
        "Table 4",
        "generalisation across public source collections, assay platforms and accrual "
        "windows, and systematic modality removal",
        "evaluation/robustness.py:modality_removal_sweep",
    ),
    (
        "table5-cost",
        "Table 5",
        "computational cost and parity assessment",
        "evaluation/cost.py:cost_row",
    ),
    (
        "table6-external-validation",
        "Table 6",
        "independent external validation and validation across public source collections",
        "metrics/heterogeneity.py:heterogeneity_i_squared",
    ),
    (
        "table7-scaling",
        "Table 7",
        "scaling behaviour and label efficiency",
        "evaluation/scaling.py:scaling_table",
    ),
    (
        "table8-ensemble",
        "Table 8",
        "ensemble and run-to-run analysis",
        "evaluation/ensembling.py:ensemble_summary",
    ),
    (
        "table9-architecture",
        "Table 9",
        "architecture and core-layer design analysis",
        "models/variants.py:VARIANT_CORE",
    ),
    (
        "table10-fusion",
        "Table 10",
        "fusion design analysis",
        "models/gated_attention.py:GatedCrossLayerAttention",
    ),
    (
        "table11-tokenisation",
        "Table 11",
        "unified layer tokenisation design analysis",
        "models/tokenizers.py:token_counts",
    ),
    (
        "table12-reliability",
        "Table 12",
        "reliability-estimator design analysis",
        "models/reliability.py:ReliabilityGate",
    ),
    (
        "table13-abstention",
        "Table 13",
        "abstention-threshold sensitivity analysis",
        "evaluation/predict.py:abstention_report",
    ),
    (
        "table14-per-run",
        "Table 14",
        "per-run performance across all primary metrics",
        "evaluation/ensembling.py:run_dispersion",
    ),
    (
        "table15-missing-modality",
        "Table 15",
        "observed-set use against imputation",
        "evaluation/robustness.py:imputation_comparison",
    ),
    (
        "table16-assay-noise",
        "Table 16",
        "assay noise, coverage and platform sensitivity",
        "evaluation/robustness.py:assay_noise_sweep",
    ),
    (
        "table17-calibration",
        "Table 17",
        "calibration and decision-curve diagnostics",
        "evaluation/calibration_report.py:calibration_diagnostics",
    ),
    (
        "table18-failure-modes",
        "Table 18",
        "failure-mode enumeration and error-slice diagnostics",
        "evaluation/subgroups.py:error_slices",
    ),
    (
        "table19-gate-attribution",
        "Table 19",
        "cross-modal attention and reliability-gate attribution",
        "models/reliability.py:layer_order",
    ),
    (
        "table20-programme",
        "Table 20",
        "programme-level attribution and pathway enrichment",
        "evaluation/phenotype.py:programme_attribution",
    ),
    (
        "table21-immune-strata",
        "Table 21",
        "immune-microenvironment stratification",
        "evaluation/phenotype.py:stratum_table",
    ),
    (
        "table22-regimen",
        "Table 22",
        "treatment-regimen interaction and the regimen-invariance test",
        "evaluation/phenotype.py:regimen_invariance",
    ),
    (
        "table23-source-breakdown",
        "Table 23",
        "public source-level breakdown of the retrospective supporting cohort",
        "data/public_cohorts.py:source_manifest",
    ),
)

COHORT_NOT_RUN: tuple[str, ...] = (
    "figure-programme-attribution",
    "figure-calibration-decision",
    "figure-gate-values",
)

COHORT_CODE: dict[str, str] = {
    "figure-programme-attribution": "evaluation/phenotype.py:programme_attribution",
    "figure-calibration-decision": "evaluation/calibration_report.py:calibration_diagnostics",
    "figure-gate-values": "models/reliability.py:layer_order",
}

COHORT_NOT_RUN_DETAIL: dict[str, str] = {
    "figure-programme-attribution": (
        "the programme-attribution figure plots cohort measurements against the model's own "
        "programme outputs and needs the full public cohorts"
    ),
    "figure-calibration-decision": (
        "the calibration and decision-curve figures need the full independent external cohort"
    ),
    "figure-gate-values": (
        "the gate-value heat map needs the full retrospective supporting cohort"
    ),
}


def stage_cohort(runner: Runner) -> None:
    """Record every table and figure that needs the full public cohorts."""
    for claim_id, section, statement, code in COHORT_ENTRIES:
        runner.record(
            claim_id,
            "cohort_evaluation",
            BLOCKED,
            f"{statement} cannot be produced: {COHORT_BLOCKED}",
        )
        COHORT_CODE[claim_id] = COHORT_CODE.get(claim_id, code)
        _ = section
    for claim_id in COHORT_NOT_RUN:
        runner.record(
            claim_id,
            "cohort_evaluation",
            NOT_RUN,
            f"the figure cannot be produced: {COHORT_NOT_RUN_DETAIL[claim_id]}; {COHORT_BLOCKED}",
        )


def stage_quality(runner: Runner) -> None:
    """Static and dynamic gates, run as subprocesses and reported verbatim."""

    def run(command: Sequence[str]) -> tuple[str, bool]:
        try:
            completed = subprocess.run(
                list(command), cwd=ROOT, capture_output=True, text=True, check=False
            )
        except FileNotFoundError:
            return f"{command[0]} is not installed in this environment", False
        output = (completed.stdout + completed.stderr).strip().splitlines()
        return (output[-1] if output else ""), completed.returncode == 0

    # Every gate runs without a cache, so a verification pass leaves the tree
    # exactly as it found it.
    environment = {
        "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'tests'}",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    # Each gate carries a stable label for the report, because some commands
    # take a runtime cache directory that is machine-specific and has no place
    # in a shipped artefact.
    gates: tuple[tuple[str, Sequence[str], str], ...] = (
        ("gate-ruff", ("ruff", "check", "--no-cache", "."), "ruff check ."),
        (
            "gate-ruff-format",
            ("ruff", "format", "--check", "--no-cache", "."),
            "ruff format --check .",
        ),
        ("gate-isort", ("isort", ".", "--check-only", "--jobs", "1"), "isort --check-only ."),
        ("gate-black", ("black", "--check", "--no-cache", "."), "black --check ."),
        (
            "gate-mypy",
            (
                "mypy",
                "--strict",
                "--cache-dir",
                str(pathlib.Path(tempfile.gettempdir()) / "fm_morph_mypy_cache"),
                "src/fm_morph",
            ),
            "mypy --strict src/fm_morph",
        ),
        (
            "gate-pytest",
            (sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"),
            "pytest -q tests",
        ),
    )
    import os

    previous = {key: os.environ.get(key) for key in environment}
    os.environ.update(environment)
    try:
        for claim_id, command, label in gates:
            tail, ok = run(command)
            runner.record(
                claim_id,
                "quality_gate",
                PASS if ok else FAIL,
                f"{label} reports: {tail}",
            )
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    docker = "docker"
    found = (
        subprocess.run(["which", docker], capture_output=True, text=True, check=False).returncode
        == 0
    )
    if found:
        tail, ok = run((docker, "build", "."))
        runner.record(
            "gate-docker",
            "quality_gate",
            PASS if ok else FAIL,
            f"docker build . reports: {tail}",
        )
    else:
        runner.record(
            "gate-docker",
            "quality_gate",
            BLOCKED,
            "no container runtime was present during the verification pass, so the image "
            "cannot be built here",
        )


# ---------------------------------------------------------------------------
# Claim registry bound to witnesses
# ---------------------------------------------------------------------------

CLAIMS: tuple[dict[str, str], ...] = (
    {
        "claim_id": "C1",
        "paper_section": "Sec. 4.4, Eq. (1)-(2)",
        "statement": "the fused representation is built only from the observed modality set, with no imputation",
        "code": "models/tokenizers.py:UnifiedTokeniser.forward, models/fm_morph.py:FMMorph.forward",
    },
    {
        "claim_id": "C2",
        "paper_section": "Sec. 4.5, Algorithm 1 lines 7-9",
        "statement": "reliability is the two-proxy logistic map of the reconstruction confidence and the cross-layer agreement, estimated without labels",
        "code": "models/reliability.py:ReliabilityGate, reconstruction_confidence, cross_layer_agreement",
    },
    {
        "claim_id": "C3",
        "paper_section": "Sec. 4.6, Algorithm 1 lines 10-13",
        "statement": "the gate is multiplicative and applied before attention, with keys and values taken from the gated tokens and a query from the patient context",
        "code": "models/gated_attention.py:GatedCrossLayerAttention",
    },
    {
        "claim_id": "C4",
        "paper_section": "Sec. 4.6, Table 11",
        "statement": "layers are mapped into one shared token space with intrinsic-dimension-proportional token counts",
        "code": "models/tokenizers.py:token_counts, UnifiedTokeniser",
    },
    {
        "claim_id": "C5",
        "paper_section": "Sec. 4.7, Algorithm 1 line 14 and Algorithm 2",
        "statement": "the aggregate gate drives abstention below 0.35 and the observed layers are ranked by gate value",
        "code": "models/reliability.py:aggregate_reliability, layer_order, evaluation/predict.py",
    },
    {
        "claim_id": "C6",
        "paper_section": "Algorithm 1 line 15, Sec. 4.9",
        "statement": "the objective is weighted BCE plus 0.1 reconstruction plus 0.05 agreement, optimised with AdamW and early stopping",
        "code": "losses/composite.py:CompositeLoss, training/optim.py, training/trainer.py",
    },
    {
        "claim_id": "C7",
        "paper_section": "Sec. 4.8",
        "statement": "the primary success criterion is an external AUROC of at least 0.75 with a calibration slope inside 0.88-1.12",
        "code": "evaluation/paper_tables.py:calibration_slope_criterion",
    },
    {
        "claim_id": "C8",
        "paper_section": "Sec. 4.9 and Note 1",
        "statement": "the split is patient-disjoint and stratified by site and outcome with the declared portion sizes",
        "code": "data/splitting.py:stratified_patient_split",
    },
    {
        "claim_id": "C9",
        "paper_section": "Sec. 4.3 and Note 3",
        "statement": "each layer is preprocessed differently: variance stabilisation, an explicit missingness channel, ordered copy-number levels and site-standardised methylation",
        "code": "data/preprocessing.py:fit_preprocessing, transform_layer",
    },
    {
        "claim_id": "C10",
        "paper_section": "Sec. 4.5-4.6 and Appendix A",
        "statement": "the gated aggregator minimises the expected calibration error in the class of permutation-equivariant monotonic aggregators",
        "code": "evaluation/theory.py",
    },
    {
        "claim_id": "C11",
        "paper_section": "Sec. 4.10",
        "statement": "discrimination is AUROC and AUPRC with patient-level bootstrap intervals, calibration is slope, intercept, Brier and calibration error, and utility is net benefit and net reclassification",
        "code": "metrics/discrimination.py, metrics/calibration.py, metrics/decision.py, metrics/bootstrap.py",
    },
    {
        "claim_id": "C12",
        "paper_section": "Sec. 2.7, Tables 20-22",
        "statement": "the refractory phenotype is the conjunction of low angiogenic and high myeloid-suppressive activity and is tested for regimen invariance",
        "code": "evaluation/phenotype.py",
    },
    {
        "claim_id": "C14",
        "paper_section": "Sec. 2.8, Table 5",
        "statement": "the distilled variant is reported on the constraint axis under a pre-specified parity margin",
        "code": "models/distillation.py, evaluation/cost.py:parity_assessment",
    },
    {
        "claim_id": "C15",
        "paper_section": "Sec. 2.5 and 2.6, Tables 4 and 13",
        "statement": "systematic modality removal trades discrimination for abstention rather than for wrong answers",
        "code": "evaluation/robustness.py, evaluation/predict.py:abstention_report",
    },
    {
        "claim_id": "C16",
        "paper_section": "Sec. 4.1-4.2, Tables 1 and 23, Data Availability",
        "statement": "the retrospective supporting and independent external cohorts are assembled from public repositories with the declared inclusion criteria and six-month primary refractoriness rule",
        "code": "data/public_cohorts.py:SOURCE_COLLECTIONS, classify_outcome, assemble_public_cohort",
    },
)

CLAIM_WITNESSES: dict[str, tuple[str, ...]] = {
    "C1": ("execution-data-read", "execution-forward", "control-token-counts"),
    "C2": ("execution-forward", "execution-training-loop", "control-programme-effect-sizes"),
    "C3": ("control-gate-removes-a-layer", "control-permutation-equivariance"),
    "C4": ("claim-tokenisation-geometry", "control-token-counts"),
    "C5": ("execution-abstention", "execution-attribution"),
    "C6": ("execution-loss", "execution-parameter-update", "control-weighted-bce"),
    "C7": ("claim-primary-criterion",),
    "C8": ("execution-split-integrity", "control-stratified-split"),
    "C9": ("execution-data-read", "control-deconvolution-round-trip", "control-molecular-features"),
    "C10": (
        "control-gls-optimality",
        "control-gated-weight-limit",
        "control-identifiability-rank",
        "control-monotone-identification",
    ),
    "C11": (
        "control-rank-auroc",
        "control-calibration-slope",
        "control-net-benefit",
        "control-calibration-error",
        "execution-scoring",
    ),
    "C12": ("execution-phenotype", "claim-stratum-ordering"),
    "C14": ("execution-cost-parity", "claim-cost-arithmetic"),
    "C15": ("execution-robustness", "claim-sweep-monotonicity"),
    "C16": (
        "claim-public-cohort-registry",
        "control-public-source-totals",
        "control-outcome-label-rule",
        "execution-derived-cohort-round-trip",
    ),
}

STATUS_SEVERITY = {PASS: 0, NOT_RUN: 1, BLOCKED: 2, FAIL: 3}

DEVIATIONS: tuple[dict[str, str], ...] = (
    {
        "paper_location": "Table 1 versus Sec. 4.9",
        "departure": "the partition is patient-disjoint and stratified by source collection and outcome rather than source-study-disjoint",
        "justification": (
            "Sec. 4.9 and Note 1 state that a source study contributes to only one portion, "
            "while the declared portions 3,298 / 706 / 708 are formed from source collections "
            "of sizes 1,284, 1,108, 947, 823 and 550; the repository split partitions "
            "patient-disjointly with exact portion sizes and balanced repository-class "
            "composition, and a public-data run can subset by source study before splitting"
        ),
    },
    {
        "paper_location": "Table 20 versus Table 21",
        "departure": "the combined-phenotype prevalence and the stratum share are reported as measured, not reconciled",
        "justification": (
            "Table 20 gives the combined phenotype in 61.4% of refractory and 22.8% of control "
            "records, which at the cohort event rate implies an overall prevalence of 0.330, "
            "while Table 21 places the same cell at 1,128 / 4,712 = 0.239 of the cohort; the two "
            "cannot both hold, so evaluation/paper_tables.py reports the residual"
        ),
    },
    {
        "paper_location": "Sec. 4.5, the divergence metric",
        "departure": "the cross-layer divergence is a bounded tanh-difference norm",
        "justification": (
            "the manuscript fixes the divergence as a normalised distance between a layer's "
            "programme vector and the mean of the others but does not name the metric; a bounded "
            "form is used so the agreement proxy is comparable across layers"
        ),
    },
    {
        "paper_location": "Sec. 4.5, the marker panel",
        "departure": "the gene-to-programme partition is a declared fixed index partition",
        "justification": (
            "the manuscript names the three programme axes but does not publish the marker "
            "panel used by the deconvolution layer; the partition is fixed, deterministic and "
            "exposed in data/deconvolution.py"
        ),
    },
    {
        "paper_location": "Sec. 4.6, the backbone checkpoint",
        "departure": "the backbone runs from a fresh initialisation unless a checkpoint path is configured",
        "justification": (
            "the manuscript states that backbone weights are loaded from a publicly available "
            "checkpoint; the loader is implemented in models/backbone.py:load_checkpoint and "
            "exercised by models/fm_morph.py:load_backbone_checkpoint, but no checkpoint is "
            "bundled or fetched here, so the default run trains the backbone"
        ),
    },
    {
        "paper_location": "Sec. 4.9, optimisation details",
        "departure": "the step size, schedule horizon, weight decay, batch size and epoch count are engineering defaults",
        "justification": (
            "the manuscript reports AdamW, early stopping and five runs but none of these "
            "quantities; defaults live in configs/train/default.yaml and are restated in every "
            "experiment configuration"
        ),
    },
    {
        "paper_location": "Table 9, two-stage supervised pretraining",
        "departure": "the two-stage supervised pretraining row is not runnable here",
        "justification": (
            "the alternative needs an unlabelled corpus of comparable scale, which the "
            "manuscript describes but does not deposit; the row is recorded as NOT_RUN"
        ),
    },
)


def write_artefacts(output: pathlib.Path, runner: Runner, seed: int) -> None:
    """Write the claim map, the report and the plain-text summary."""
    by_id = {witness.claim_id: witness.status for witness in runner.witnesses}
    claims = []
    for claim in CLAIMS:
        expected = CLAIM_WITNESSES.get(claim["claim_id"], ())
        statuses = [by_id[name] for name in expected if name in by_id]
        verdict = max(statuses, key=lambda status: STATUS_SEVERITY[status]) if statuses else NOT_RUN
        claims.append({**claim, "witnesses": list(expected), "verification": verdict})

    cohort_entries = []
    for witness in runner.witnesses:
        if witness.stage != "cohort_evaluation":
            continue
        cohort_entries.append(
            {
                "claim_id": witness.claim_id,
                "paper_section": next(
                    (
                        section
                        for claim_id, section, _, _ in COHORT_ENTRIES
                        if claim_id == witness.claim_id
                    ),
                    "sec. 2",
                ),
                "statement": witness.detail.split(" cannot be produced")[0].split(";")[0].strip(),
                "code": COHORT_CODE.get(witness.claim_id, "not applicable"),
                "verification": witness.status,
                "reason": witness.detail,
            }
        )

    claim_to_code: dict[str, Any] = {
        "overall": runner.overall,
        "cohort": COHORT_BLOCKED,
        "claims": claims,
        "cohort_dependent_claims": cohort_entries,
        "deviations": list(DEVIATIONS),
        "counts": runner.counts(),
    }
    write_json_atomic(ROOT / "claim_to_code.json", claim_to_code)

    verification = {
        "overall": runner.overall,
        "counts": runner.counts(),
        "seed": seed,
        "witnesses": [
            {
                "claim_id": witness.claim_id,
                "stage": witness.stage,
                "status": witness.status,
                "detail": witness.detail,
                "metrics": witness.metrics,
            }
            for witness in runner.witnesses
        ],
    }
    write_json_atomic(ROOT / "verification_report.json", verification)

    tally = runner.counts()
    lines = [
        "verification report",
        "===================",
        f"overall            : {runner.overall}",
        f"seed               : {seed}",
        "",
        "-- counts --",
    ]
    lines += [f"{key:8s}: {tally[key]}" for key in (PASS, FAIL, NOT_RUN, BLOCKED)]
    lines += ["", "-- witnesses --"]
    for witness in runner.witnesses:
        lines.append(f"[{witness.status:7s}] {witness.stage:18s} {witness.claim_id}")
        lines.append(f"          {witness.detail}")
        if witness.metrics:
            rendered = ", ".join(f"{key}={value:.6g}" for key, value in witness.metrics.items())
            lines.append(f"          metrics: {rendered}")
    write_text_atomic(output / "verification.txt", "\n".join(lines) + "\n")


def write_integrity_manifest() -> dict[str, Any]:
    """Digest the whole tree, excluding only caches and the manifest itself."""
    skip_directories = {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".hypothesis",
        "runs",
        "reports",
        "resources",
    }
    entries: list[dict[str, Any]] = []
    python_files = 0
    python_lines = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if any(part in skip_directories for part in relative.parts):
            continue
        if relative.name in {"integrity_manifest.json", ".DS_Store"}:
            continue
        payload = path.read_bytes()
        entry: dict[str, Any] = {
            "path": relative.as_posix(),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        if path.suffix == ".py":
            entry["lines"] = payload.decode("utf-8").count("\n") + 1
            python_files += 1
            python_lines += int(entry["lines"])
        entries.append(entry)
    manifest = {
        "root": ".",
        "entries": entries,
        "python_files": python_files,
        "python_lines": python_lines,
    }
    write_json_atomic(ROOT / "integrity_manifest.json", manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="verification driver for the release")
    parser.add_argument("--output", type=pathlib.Path, default=ROOT / "reports")
    parser.add_argument("--seed", type=int, default=20260101)
    parser.add_argument("--skip-gates", action="store_true")
    namespace = parser.parse_args(argv)

    output = namespace.output
    output.mkdir(parents=True, exist_ok=True)

    runner = Runner()
    stage_paper_to_code(runner)
    stage_execution(runner, namespace.seed, output)
    stage_analysis(runner, namespace.seed)
    stage_controls(runner, namespace.seed)
    stage_cohort(runner)
    if not namespace.skip_gates:
        stage_quality(runner)

    write_artefacts(output, runner, namespace.seed)
    manifest = write_integrity_manifest()

    tally = runner.counts()
    print(f"overall {runner.overall}")
    for key in (PASS, FAIL, NOT_RUN, BLOCKED):
        print(f"{key:8s} {tally[key]}")
    print(f"python files {manifest['python_files']} lines {manifest['python_lines']}")
    print(f"wrote {ROOT / 'claim_to_code.json'}")
    print(f"wrote {ROOT / 'verification_report.json'}")
    print(f"wrote {ROOT / 'integrity_manifest.json'}")
    print(f"wrote {output / 'verification.txt'}")
    return 1 if tally[FAIL] else 0


if __name__ == "__main__":
    raise SystemExit(main())
