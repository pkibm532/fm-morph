#!/usr/bin/env bash
# Evaluate one configuration; pass a checkpoint path as the second argument to reuse one.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-configs/experiment/main.yaml}"
CHECKPOINT="${2:-}"
NAME="$(basename "${CONFIG%.yaml}")"

cd "$ROOT"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

if [ -n "$CHECKPOINT" ]; then
  python -m fm_morph.cli.evaluate --config "$CONFIG" --checkpoint "$CHECKPOINT" \
    --output "reports/evaluate_${NAME}.txt"
else
  python -m fm_morph.cli.evaluate --config "$CONFIG" --output "reports/evaluate_${NAME}.txt"
fi
