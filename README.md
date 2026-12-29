# FM-MORPH

> A foundation-model-driven multi-omics integration pipeline for predicting six-month primary refractoriness to first-line IO-TKI therapy in metastatic clear-cell renal cell carcinoma.

## About

FM-MORPH combines five molecular layers for a patient into a single risk
estimate: a transcriptome encoded by a masked-token transformer backbone,
together with driver-panel, allele-specific copy-number, methylation and
immune-deconvolution layers represented through dimension-aware adapters. Each
layer is gated before cross-layer attention by a label-free reliability score
built from reconstruction confidence and cross-layer agreement. A shallow
prediction head maps the fused representation to the log-hazard of
refractoriness, and records whose mean gate falls below 0.35 abstain from
scoring.

The package also provides the analysis components used around the model:
patient-level bootstrap discrimination intervals, calibration and decision-curve
analysis, subgroup and error-slice evaluation, phenotype attribution with
regimen-invariance testing, comparator models, efficiency/variant support and a
plain-text reporting command.

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

A conda environment and a Dockerfile are also included for reproducible
environments.

## Data preparation

The study cohorts are assembled from publicly available resources listed in
`dataset_urls.txt`. The source registry, inclusion criteria and the six-month
primary refractoriness rule live in
`src/fm_morph/data/public_cohorts.py`.

Curated per-record tables and feature matrices are turned into the derived
cohort layout (`manifest.json`, `<cohort>_labels.csv` and
`<cohort>_features.npz`) under `data/derived/`:

```bash
FM_MORPH_PUBLIC_RETROSPECTIVE_CSV=... \
FM_MORPH_PUBLIC_RETROSPECTIVE_NPZ=... \
FM_MORPH_PUBLIC_EXTERNAL_CSV=... \
FM_MORPH_PUBLIC_EXTERNAL_NPZ=... \
scripts/prepare_data.sh
```

Running `scripts/prepare_data.sh` without those variables creates the working
directories and writes the public-resource descriptors only.

## Training and evaluation

The primary configuration is `configs/experiment/main.yaml`. Every reported
ablation, design variant and sweep has a dedicated configuration in
`configs/experiment/`.

```bash
python -m fm_morph.cli.train --config configs/experiment/main.yaml --output runs/main/train.txt
python -m fm_morph.cli.evaluate --config configs/experiment/main.yaml --output reports/evaluate_main.txt
python -m fm_morph.cli.report --config configs/experiment/main.yaml --output reports/reproducibility.txt
```

Convenience launchers are provided in `scripts/launch_train.sh` and
`scripts/launch_eval.sh`. The derived-data directory can be changed with
`--override data.derived_dir=<path>`.

## Configuration

Experiment settings are grouped into `data`, `model` and `train` sections in
YAML. Model geometry, fusion, tokenisation, reliability-estimation and
optimisation settings are declared in the configuration files; the data section
selects the derived cohort directory and feature widths. Model and training
base files live in `configs/model/` and `configs/train/`.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/fm_morph/` | Importable package: data, models, losses, metrics, training, evaluation, utilities and CLI |
| `configs/` | Model, training, data and per-experiment YAML configurations |
| `scripts/` | Data-preparation, training and evaluation launchers |
| `dataset_urls.txt` | Public-resource links, contributing accessions and record counts |
| `NOTICE` | Third-party attribution |
| `LICENSE` | MIT licence |

## Licensing and attribution

The code is released under the MIT licence. Third-party resources and package
attributions are listed in `NOTICE`; public data sources are documented in
`dataset_urls.txt`.
