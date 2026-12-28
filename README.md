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
parity assessment, the reader study, the silent-mode implementation analysis,
the two-pass verification driver, and the theory of the appendix.

```text
fm-morph/
|-- src/fm_morph/                        importable package
|   |-- registry.py                      cohort shape, modality geometry, reported reference values
|   |-- data/                            schema, testbed generator, preprocessing, deconvolution, splitting, loaders
|   |-- models/                          backbone, tokenisers, reliability, gated attention, full model, variants, distillation
|   |-- losses/                          weighted BCE, masked reconstruction, cross-layer agreement, composite
|   |-- metrics/                         discrimination, calibration, decision, bootstrap, operating point, heterogeneity
|   |-- training/                        optimiser, schedule, precision, checkpointing, loops, trainer
|   |-- evaluation/                      scoring, operating point, calibration, decision curve, subgroups, phenotype,
|   |                                    reader study, implementation study, scaling, robustness, cost, ensembling,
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

### The multi-centre cohort

The study cohort is private. It is 4,712 de-identified retrospective records
across five sites in three regions, split into a 3,298-record development
portion, a 706-record internal validation portion and a 708-record retrospective
test portion, beside 768 prospectively accrued records and an independent
external cohort of 1,084 records from three further sites over a separate
accrual window. Each record carries five molecular layers - transcriptome,
driver panel, allele-specific copy number, methylation and immune deconvolution -
whose availability is 96.8%, 88.4%, 81.2%, 63.7% and 96.8% respectively; the
transcriptome and the deconvolution layer share a source assay, so their
availability is identical by construction. The cohort is held by the contributing
sites under their own data-sharing agreements, carries no public licence, has no
landing page and is not distributed through any repository. Nothing in this
release contains it or can reconstruct it.

Because the cohort cannot ship, the mechanisms of the manuscript run here on a
schema-compatible generator (`src/fm_morph/data/synthetic.py`) that holds the
declared marginals exactly: the site sizes and event counts of Table 1, the
regimen-stratum sizes of Table S16, the modality availability of Table 1 and the
programme effect sizes of Table S13. The phenotype quantities of Tables S13 and
S14 are computed and reported as measured rather than matched, because the two
tables cannot both hold for any correlation between the programme latents; the
residual is recorded in `claim_to_code.json` under `deviations`. The generator is
a testbed, not a substitute: no cohort-level endpoint is reported from it.

### The public resource

One public collection is read, for cross-omic consistency checking only. Its
identity, licence, access terms and the reason it contributes to no reported
discrimination figure are recorded in `dataset_urls.txt` and `NOTICE`.

```bash
scripts/prepare_data.sh
```

The script writes `resources/fm_morph/manifest.json` from the descriptors and
creates the working directories. It downloads no cohort.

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

The design analyses of Tables S2 to S5, the freezing schedule and transfer rows of
Table 7, the distilled variant of Table 5, the training-fraction sweeps of
Table 7, and the supplementary sweeps of Tables 4, S6, S8, S9, S15, S17 and S18
are all under `configs/experiment/`; run any of them with the same command.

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
and assay-degradation probes, the scaling curve, the reader study, the per-record
layer attribution, the cost row and the parameter budget. The report command
emits the run configuration, the architecture, the tokenisation totals and the
arithmetic identities of the reported tables.

The exact numbers of Tables 1 to 7 and of the supplementary tables require the
private cohort and therefore cannot be reproduced here; the verification status
below states which of them are blocked and why.

## Verification status

The release is `PARTIALLY_VERIFIED`. `verification_report.json` carries every
witness, `claim_to_code.json` binds each registered claim to its code and holds
the deviation log, and `integrity_manifest.json` digests the shipped tree.

```bash
python run_verification.py --output reports
scripts/launch_verify.sh
```

### What passed

Sixty witnesses pass. Pass one binds the fifteen registered claims to their
code and recomputes the published arithmetic from the published numbers: the
cohort partitions of Table 1; the tokenisation totals 1840, 1280, 1420 and 5 of
Table S4; the whole change-versus-full column of Table 3; the component
interaction ratio 0.074 / (0.029 + 0.017) = 1.6087 against the reported 1.61; the
five per-run AUROCs giving mean 0.785 and sample s.d. 0.0046; the cost
reductions 412/58 = 7.10 and 218/34 = 6.41; the monotonicity of the abstention and
modality-removal sweeps; the stratum ordering of Table S14; and the primary
success criterion of Sec. 4.8.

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
table, the external-validation and multi-centre consistency table, the scaling
table, the ensemble and per-run tables, the architecture, fusion, tokenisation
and reliability design tables, the abstention sensitivity table, the missing-modality
and assay-noise tables, the calibration diagnostics, the failure-mode and
error-slice table, the gate-attribution table, the programme attribution, the
immune stratification, the silent-mode table, the regimen-interaction table, the
reader tables, the site breakdown, the case analysis, the mechanistic table and
the three figures that depend on cohort measurements.

`docker build` is BLOCKED because no container runtime was present during the
verification pass.

### Residuals and engineering defaults

Four residuals are left open rather than reconciled, and each is recorded in
`claim_to_code.json` under `deviations`:

- **The operating point and the event rate.** The prospective arm reports
  sensitivity 0.711, specificity 0.842, PPV 0.667 and NPV 0.866. Inverting the two
  predictive-value definitions recovers prevalence 0.308 from the PPV and 0.311
  from the NPV, while the arm's own event rate is 182/768 = 0.237. The closed-form
  inversion is implemented and passes; the pair of reported prevalences and the
  reported event rate cannot both hold, so the residual is reported.
- **The phenotype prevalence and the stratum share.** Table S13 places the
  combined phenotype in 61.4% of refractory and 22.8% of control records, which at
  the cohort event rate implies an overall prevalence of 0.330. Table S14 places
  the same cell, myeloid-high with angiogenic-low, at 1,128 / 4,712 = 0.239 of
  the cohort. The generator therefore holds the Table S13 programme effect sizes
  exactly and reports the stratified quantities as measured.
- **The partition.** Sec. 4.9 states that a site contributes to only one portion,
  but the declared portions 3,298 / 706 / 708 cannot be formed from whole sites of
  sizes 1,284, 1,108, 947, 823 and 550. The split is patient-disjoint and
  stratified by site and outcome, which is the only scheme consistent with the
  reported sizes.
- **The divergence metric and the marker panel.** Sec. 4.5 fixes a normalised
  divergence between a layer's programme vector and the mean of the others but
  does not name the metric, and names the three programme axes without publishing
  the marker panel. Both are declared engineering defaults, bounded
  tanh-difference and a fixed index partition respectively, and both are exposed
  in configuration.

Where the manuscript is silent the value is an explicit engineering default
exposed in configuration: the step size, schedule horizon, weight decay, batch
size, gradient accumulation and epoch count; the within-layer allocation of the
token budgets whose aggregates the manuscript reports; the backbone hidden width,
block count and feed-forward width; the ordering of events against controls in
the Cox comparator; the target specificity of the harm-aware operating point; and
the surrogate reader scores the reader study runs on. `configs/experiment/main.yaml`
does not introduce a reduced quick-start alternative alongside the reported
setting; the only reduced configuration is `_smoke.yaml`, which is marked and
tested as test-only.

The two-stage supervised pretraining row of Table S2 is `NOT_RUN` because the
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
private multi-centre cohort, the deployment hardware the latency table was
measured on and the wall-clock the table's configuration implies. A laptop can
run the architecture but cannot produce the reported results, and the reduced
`_smoke.yaml` shapes exist so that the mechanism is executable rather than so
that a number can be quoted.
