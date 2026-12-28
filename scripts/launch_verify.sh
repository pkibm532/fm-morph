#!/usr/bin/env bash
# Run the two-pass verification driver, then re-hash the tree against the manifest.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

python run_verification.py --output reports
echo "verification artefacts written under ${ROOT}"
