#!/usr/bin/env bash
# Resolve the external resource descriptors and create the working directories.
# No cohort is downloaded: the clinical cohort is private and is not distributed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p data runs reports resources/fm_morph
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

python - <<'PY'
import pathlib

from fm_morph.data.public_resources import write_resource_manifest

manifest = write_resource_manifest(
    pathlib.Path("resources/fm_morph/manifest.json"),
    "Descriptors only. No payload is redistributed by this repository.",
)
for resource in manifest["resources"]:
    print(f"{resource['key']:12s} {resource['landing_page']}")
PY

echo "prepared directories and resource manifest under ${ROOT}"
