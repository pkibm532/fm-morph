#!/usr/bin/env bash
# Train one configuration. Set FM_MORPH_GPUS to the process count for torchrun.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-configs/experiment/main.yaml}"
GPU_COUNT="${FM_MORPH_GPUS:-1}"
NAME="$(basename "${CONFIG%.yaml}")"

cd "$ROOT"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

if [ "$GPU_COUNT" -le 1 ]; then
  python -m fm_morph.cli.train --config "$CONFIG" --output "runs/${NAME}/train.txt"
else
  torchrun --standalone --nproc_per_node="$GPU_COUNT" -m fm_morph.cli.train \
    --config "$CONFIG" --output "runs/${NAME}/train.txt" --override "train.world_size=${GPU_COUNT}"
fi
