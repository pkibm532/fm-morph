# Foundation Model-Driven Multi-Omics Integration for Predicting Targeted Therapy Resistance in Metastatic Renal Cell Carcinoma

## Overview

This repository carries the code behind the manuscript above. FM-MORPH scores a
patient's molecular record on the index date of first-line IO-TKI therapy and
returns the probability of six-month primary refractoriness together with a
per-layer reliability attribution. Five molecular layers are mapped into one
shared token space: the transcriptome through a masked-token transformer
backbone, and the driver panel, allele-specific copy number, methylation and
immune-deconvolution layers through adapters whose token counts follow each
layer's intrinsic dimension. The load-bearing component is the fusion: each
layer is gated multiplicatively, before attention, by a reliability score
estimated from two proxies that use no outcome label - the confidence with which
the layer's masked input is reconstructed, and its agreement with the other
observed layers on the three programme axes. The gated tokens are then
aggregated by cross-layer attention whose query comes from the patient context,
and a shallow head maps the fused representation to the log-hazard of
refractoriness. When the mean gate over the observed layers falls below 0.35 the
record abstains and is escalated instead of being scored.

Alongside the model the repository ships the evaluation stack the manuscript
reports with (discrimination with patient-level bootstrap intervals,
calibration, decision-curve analysis, net reclassification, pre-specified
subgroups and error slices), the refractory-phenotype analysis with its
regimen-invariance test, the comparator suite, the efficiency variant and its
parity assessment, the two-pass verification driver, and the theory of the
appendix.

```text
fm-morph/
|-- src/fm_morph/                        importable package
|   |-- registry.py                      cohort shape, modality geometry, reported reference values
|   |-- data/                            schema, public-cohort registry and loaders, testbed generator, preprocessing, deconvolution, splitting, loaders
|   |-- models/                          backbone, tokenisers, reliability, gated attention, full model, variants, distillation
|   |-- losses/                          weighted BCE, masked reconstruction, cross-layer agreement, composite
|   |-- metrics/                         discrimination, calibration, decision, bootstrap, operating point, heterogeneity
|   |-- training/                        optimiser, schedule, precision, checkpointing, loops, trainer
|   |-- evaluation/                      scoring, operating point, calibration, decision curve, subgroups, phenotype,
|   |                                    scaling, robustness, cost, ensembling,
|   |                                    comparators, theory, reported-table arithmetic, plain-text reporting
|   |-- utils/                           configuration, seeding, logging, atomic I/O, numerics
|   `-- cli/                             train, evaluate, report entry points and the shared pipeline
|-- configs/                             model, data and training bases, plus one experiment per reported table
|-- scripts/                             data preparation and launch helpers
|-- tests/                               unit, control and minimal-training-loop suites
|-- run_verification.py                  the two-pass verification driver
|-- claim_to_code.json                   every registered claim bound to its code, with the deviation log
|-- verification_report.json             what actually ran, with PASS/FAIL/NOT_RUN/BLOCKED
|-- integrity_manifest.json              SHA-256 of every shipped file
|-- dataset_urls.txt                     resolved links for the external resources
|-- NOTICE                               attribution for every third-party input
\-- README.md
```

## Installation

Python 3.10 or newer is required. The package lives under `src/`, so either
install it or put that directory on the path.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Conda, with a pinned CUDA build:

```bash
conda env create -f environment.yml
conda activate fm-morph
pip install -e .
```

Docker:

```bash
docker build -t fm-morph .
docker run --rm -it fm-morph python -m fm_morph.cli.report --config configs/experiment/_smoke.yaml --output reports/reproducibility.txt
```

The image is built from `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime`, which
tracks the pinned torch release in `requirements.txt`. No container runtime was
present during the verification pass, so `docker build` is reported as BLOCKED
rather than as passing.

## Data

The study is a retrospective secondary analysis of publicly available,
openly accessible, de-identified data from open repositories with no access
restrictions. The retrospective supporting cohort (4,712 records: 3,298
development, 706 internal validation and 708 retrospective test) and the
independent external cohort (1,084 records) were assembled from TCGA-KIRC,
CPTAC-CCRCC, ICGC RECA-EU, cBioPortal, public GEO and ArrayExpress ccRCC series,
and the published supplementary transcriptomes of eligible first-line
combination trials (Collection 5 comprises 442 JAVELIN Renal 101 patients and
108 records from other eligible first-line combination trials). The public
source collections, accession numbers, contributed record counts and curation
notes are listed in `dataset_urls.txt`, in the manuscript Data Availability
statement and in `src/fm_morph/data/public_cohorts.py`.

`src/fm_morph/data/public_cohorts.py` records the public sources, applies the
study inclusion criteria and the six-month primary refractoriness rule, and
reads and writes the derived feature matrices and labels in a versioned layout
(`manifest.json`, per-cohort label CSV and compressed feature matrices).
`scripts/prepare_data.sh` writes the public-source manifest and assembles
`data/derived/` locally when the curated public-source tables are provided
through the `FM_MORPH_PUBLIC_*` environment variables; the derived records are
then consumed by `cohort_source: public` configurations. No patient-level
payload is redistributed in this repository.

A schema-compatible testbed generator (`src/fm_morph/data/synthetic.py`) is
kept for the unit, smoke and verification passes; no reported cohort-level
number is claimed from it.

## Training

The primary configuration is `configs/experiment/main.yaml`. The manuscript fixes
the two auxiliary objective weights at 0.1 and 0.05, the abstention threshold at
0.35, AdamW with early stopping on the internal validation fold, and five runs;
it does not report the step size, schedule horizon, weight decay, batch size,
gradient accumulation or epoch count, so those are engineering defaults exposed
in `configs/train/default.yaml` and restated in every experiment configuration.
The effective batch of the primary configuration is 32 x 4 x 1 = 128.

```bash
python -m fm_morph.cli.train --config configs/experiment/main.yaml --output runs/main/train.txt
scripts/launch_train.sh configs/experiment/main.yaml              # single process
FM_MORPH_GPUS=4 scripts/launch_train.sh configs/experiment/main.yaml   # four processes
```

Every reported ablation and design row has its own configuration. The Table 3
component ablations:

```bash
python -m fm_morph.cli.train --config configs/experiment/ablation_concat_fusion.yaml
python -m fm_morph.cli.train --config configs/experiment/ablation_no_reliability_gate.yaml
python -m fm_morph.cli.train --config configs/experiment/ablation_no_reconstruction_proxy.yaml
python -m fm_morph.cli.train --config configs/experiment/ablation_no_agreement_proxy.yaml
python -m fm_morph.cli.train --config configs/experiment/ablation_task_specific_encoder.yaml
python -m fm_morph.cli.train --config configs/experiment/ablation_no_driver_panel.yaml
python -m fm_morph.cli.train --config configs/experiment/ablation_no_copy_number.yaml
python -m fm_morph.cli.train --config configs/experiment/ablation_no_methylation.yaml
python -m fm_morph.cli.train --config configs/experiment/ablation_no_deconvolution.yaml
python -m fm_morph.cli.train --config configs/experiment/ablation_no_abstention.yaml
python -m fm_morph.cli.train --config configs/experiment/ablation_methylation_without_gating.yaml
```

The design analyses of Tables 9 to 12, the freezing schedule and transfer rows
of Table 7, the distilled variant of Table 5, the training-fraction sweeps of
Table 7, and the sweeps of Tables 4, 13, 15 and 16 are all under
`configs/experiment/`; run any of them with the same command.

### Training cost

The manuscript reports 218 million parameters and a median record latency of 412
ms for the full model, and 34 million parameters and 58 ms for the distilled
counterpart. It does not name the accelerator or the wall-clock, so neither is
asserted here. The arithmetic of the reported reductions is in
`reports/reproducibility.txt`, which the report command writes. A single-process
run on a smaller device is possible only by reducing `train.batch_size` together
with `train.grad_accumulation` so that their product is preserved, or by
accepting a smaller effective batch and recording the deviation.

`configs/experiment/_smoke.yaml` exists only so the test suite and the minimal
training loop can run on a laptop. It reduces the cohort, the layer widths, the
hidden width and the epoch count. It must not be used to produce any number that
appears in the manuscript, and `tests/test_training.py` asserts both that the
marker is present and that the smoke configuration differs from the primary one.

## Evaluation

```bash
python -m fm_morph.cli.evaluate --config configs/experiment/main.yaml --output reports/evaluate_main.txt
python -m fm_morph.cli.report   --config configs/experiment/main.yaml --output reports/reproducibility.txt
scripts/launch_eval.sh configs/experiment/main.yaml
scripts/launch_eval.sh configs/experiment/main.yaml runs/main/checkpoint.pt
```

The evaluation command scores every cohort of the testbed and emits
discrimination with stratified bootstrap intervals, the frozen operating point
with its harm-aware alternative, calibration slope and intercept, the Brier
score, the ten-bin calibration error, the decision-curve table for the model, the
comparators and the references, the pre-specified subgroups with their error
slices, the programme attribution, the combined phenotype, the four programme
strata, the regimen-invariance test, the abstention sweep, the modality-removal
and assay-degradation probes, the scaling curve, the per-record
layer attribution, the cost row and the parameter budget. The report command
emits the run configuration, the architecture, the tokenisation totals and the
arithmetic identities of the reported tables.

The exact numbers of the cohort-level tables require the full data assembled
from the public sources listed in `dataset_urls.txt` (see
`src/fm_morph/data/public_cohorts.py` and `scripts/prepare_data.sh`) and
therefore cannot be reproduced on the synthetic testbed; the verification
status below states which of them are blocked and why.

## Verification status

The release is `PARTIALLY_VERIFIED`. `verification_report.json` carries every
witness, `claim_to_code.json` binds each registered claim to its code and holds
the deviation log, and `integrity_manifest.json` digests the shipped tree.

```bash
python run_verification.py --output reports
scripts/launch_verify.sh
```

### What passed

Sixty-one witnesses pass. Pass one binds the fifteen registered claims to their
code and recomputes the published arithmetic from the published numbers: the
cohort partitions of Table 1 and the public source totals of Tables 1 and 23;
the tokenisation totals 1840, 1280, 1420 and 5 of Table 11; the whole
change-versus-full column of Table 3; the component interaction ratio
0.074 / (0.029 + 0.017) = 1.6087 against the reported 1.61; the five per-run
AUROCs giving mean 0.786 and sample s.d. 0.0046; the cost reductions
412/58 = 7.10 and 218/34 = 6.41; the monotonicity of the abstention and
modality-removal sweeps; the stratum ordering of Table 21; and the primary
success criterion of Sec. 4.8. The public-cohort registry, inclusion criteria,
six-month refractoriness rule and derived-matrix round trip are covered by
dedicated witnesses.

Pass two reads the testbed, runs the forward pass, computes the composite
objective, back-propagates, updates parameters and round-trips a checkpoint, then
runs the whole analysis stack and the comparator suite. The controls recompute
what they check by an independent route: the rank AUROC against a brute-force
pairwise concordance count, the calibration slope against an independent logistic
fit, net benefit against the hand-computed decision-analytic expression, the
ten-bin calibration error against a histogram recomputation, the weighted
cross-entropy against a hand-computed weighted mean, the generalised least-squares
weights against a Monte Carlo search over random candidates, the gated-weight
limit against the appendix's vanishing-gate requirement, the identifiability
condition against a rank-deficient counterexample, and the deconvolution layer
against the programme scores that generated the transcriptome.

Two real defects were found by the execution pass and fixed: the single-batch
overfit helper carried a decorator that disabled gradient tracking, so its
backward pass could never run, and the cross-entropy weight was applied to both
classes instead of to the refractory class alone, which made the configured
positive weight have no effect. Both are visible in the test suite.

The static gates `ruff`, `ruff format`, `isort`, `black`, `mypy --strict` and
`pytest` all pass.

### What is blocked

Every cohort-level table and figure is BLOCKED or NOT_RUN, with the reason
recorded in `verification_report.json`: the cohort composition and availability
table, the primary comparison with its calibration and decision-curve analysis,
the ablation table, the generalisation and modality-removal table, the cost
table, the external-validation and source-level consistency table, the scaling
table, the ensemble and per-run tables, the architecture, fusion, tokenisation
and reliability design tables, the abstention sensitivity table, the missing-modality
and assay-noise tables, the calibration diagnostics, the failure-mode and
error-slice table, the gate-attribution table, the programme attribution, the
immune stratification and the regimen-interaction table.

`docker build` is BLOCKED because no container runtime was present during the
verification pass.

### Residuals and engineering defaults

Three residuals are left open rather than reconciled, and each is recorded in
`claim_to_code.json` under `deviations`:

- **The phenotype prevalence and the stratum share.** The reported phenotype prevalence places the
  combined phenotype in 61.4% of refractory and 22.8% of control records, which
  at the cohort event rate implies an overall prevalence of 0.330, while the
  stratified table places the same cell, myeloid-high with angiogenic-low, at
  1,128 / 4,712 = 0.239 of the cohort. The generator therefore holds the reported
  programme effect sizes exactly and reports the stratified quantities as
  measured.
- **The partition.** Sec. 4.9 and Note 1 state that a source study contributes
  to only one portion, while the declared portions 3,298 / 706 / 708 are formed
  from source collections of sizes 1,284, 1,108, 947, 823 and 550. The split is
  patient-disjoint with exact portion sizes and balanced repository-class
  composition; a public-data run can additionally subset by source study before
  splitting.
- **The divergence metric and the marker panel.** Sec. 4.5 fixes a normalised
  divergence between a layer's programme vector and the mean of the others but
  does not name the metric, and names the three programme axes without publishing
  the marker panel. Both are declared engineering defaults, bounded
  tanh-difference and a fixed index partition respectively, and both are exposed
  in configuration.

Where the manuscript does not state a value it is an explicit engineering default
exposed in configuration: the step size, schedule horizon, weight decay, batch
size, gradient accumulation and epoch count; the within-layer allocation of the
token budgets whose aggregates the manuscript reports; the backbone hidden width,
block count and feed-forward width; the ordering of events against controls in
the Cox comparator and the target specificity of the harm-aware operating
point. `configs/experiment/main.yaml`
does not introduce a reduced quick-start alternative alongside the reported
setting; the only reduced configuration is `_smoke.yaml`, which is marked and
tested as test-only.

The two-stage supervised pretraining row of Table 9 is `NOT_RUN` because the
alternative needs an unlabelled corpus of comparable scale that the manuscript
describes but does not deposit.

## Compute budget

The manuscript reports the parameter counts and per-record latencies of Table 5
and does not report accelerator type, accelerator count, wall-clock or storage.
This repository therefore states the budget it was verified under rather than
asserting one: the whole verification pass, including the test suite, the
execution witnesses and the comparator suite, runs on a single CPU process in a
few minutes on the testbed cohort, and the CPU-only result is what
`verification_report.json` records. Reproducing the reported tables needs the
full cohorts assembled from the public sources in `dataset_urls.txt`, the
deployment hardware the latency table was measured on and the wall-clock the
table's configuration implies. A laptop can
run the architecture but cannot produce the reported results, and the reduced
`_smoke.yaml` shapes exist so that the mechanism is executable rather than so
that a number can be quoted.
