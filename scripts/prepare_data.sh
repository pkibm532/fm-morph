#!/usr/bin/env bash
# Resolve the public resource descriptors and create the working directories.
# No patient-level payload is downloaded or redistributed. When the curated
# public-source tables are provided through FM_MORPH_PUBLIC_RETROSPECTIVE_CSV,
# FM_MORPH_PUBLIC_RETROSPECTIVE_NPZ, FM_MORPH_PUBLIC_EXTERNAL_CSV and
# FM_MORPH_PUBLIC_EXTERNAL_NPZ, the derived feature matrices and labels are
# assembled locally under data/derived/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p data runs reports resources/fm_morph
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

python - <<'PY'
import pathlib

from fm_morph.data.public_cohorts import source_manifest
from fm_morph.data.public_resources import write_resource_manifest
from fm_morph.utils.io import write_json_atomic

manifest = write_resource_manifest(
    pathlib.Path("resources/fm_morph/manifest.json"),
    "Descriptors only. No payload is redistributed by this repository.",
)
for resource in manifest["resources"]:
    print(f"{resource['key']:12s} {resource['landing_page']}")
write_json_atomic(pathlib.Path("resources/fm_morph/public_cohort_sources.json"), source_manifest())
PY

if [[ -n "${FM_MORPH_PUBLIC_RETROSPECTIVE_CSV:-}" && -n "${FM_MORPH_PUBLIC_RETROSPECTIVE_NPZ:-}" \
    && -n "${FM_MORPH_PUBLIC_EXTERNAL_CSV:-}" && -n "${FM_MORPH_PUBLIC_EXTERNAL_NPZ:-}" ]]; then
python - <<'PY'
import os
import pathlib

from fm_morph.data.public_cohorts import assemble_public_cohort, write_derived_cohorts

retrospective = assemble_public_cohort(
    pathlib.Path(os.environ["FM_MORPH_PUBLIC_RETROSPECTIVE_CSV"]),
    pathlib.Path(os.environ["FM_MORPH_PUBLIC_RETROSPECTIVE_NPZ"]),
    "retrospective",
)
external = assemble_public_cohort(
    pathlib.Path(os.environ["FM_MORPH_PUBLIC_EXTERNAL_CSV"]),
    pathlib.Path(os.environ["FM_MORPH_PUBLIC_EXTERNAL_NPZ"]),
    "external",
)
write_derived_cohorts(
    {"retrospective": retrospective, "external": external},
    pathlib.Path("data/derived"),
)
print(f"assembled {len(retrospective)} retrospective and {len(external)} external records")
PY
fi

echo "prepared directories and resource manifest under ${ROOT}"
