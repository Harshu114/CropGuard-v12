#!/usr/bin/env bash
# Rebuild the `ganrajlongadge/cropguard-v7-code` staging tree from the repo.
#
# Kaggle mounts a dataset built from a folder at the mount ROOT, so the tree is
# FLATTENED to the names the kernel drivers expect:
#   architecture/  training/  data_pipeline/  __init__.py
# (not model/architecture/ ...). The drivers also accept model/<sub>, but the
# flat layout is what every past version of this dataset used.
## Usage:  kaggle/build_code_dataset.sh [STAGE_DIR] [SLUG]  (default /tmp/v7code,
#         ganrajlongadge/cropguard-v7-code)
#         kaggle/launch.sh push-code                 (rebuild + push a version)
#
# SLUG is parameterised so a NEW experiment (v12 input normalisation) can ship its
# code in its own dataset. Never overwrite a code dataset an older published
# kernel imports -- that would silently change what re-running it executes.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE="${1:-/tmp/v7code}"
SLUG="${2:-ganrajlongadge/cropguard-v7-code}"
TITLE="${3:-CropGuard v7 Code}"

rm -rf "$STAGE"
mkdir -p "$STAGE/data_pipeline"

# --- python packages (flat) ---
cp -r "$REPO/model/architecture" "$STAGE/architecture"
cp -r "$REPO/model/training"     "$STAGE/training"
find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} +
cat > "$STAGE/__init__.py" <<'PY'
# CropGuard v7 code dataset (flat layout: architecture/, training/).
PY

# --- data pipeline (run by absolute path, not imported) ---
cp -r "$REPO/data_pipeline/scripts" "$STAGE/data_pipeline/scripts"
cp -r "$REPO/data_pipeline/configs" "$STAGE/data_pipeline/configs"

# --- plantseg driver kept alongside as a reference artefact ---
cp "$REPO/kaggle/plantseg/cropguard-v7-plantseg.py" "$STAGE/kernel_plantseg_driver.py"

# --- v12 driver (read by the smoke / seeds wrapper kernels, which must set env
# vars but cannot do so through Kaggle kernel metadata) ---
if [ -f "$REPO/kaggle/v12/cropguard-v12-norm.py" ]; then
  cp "$REPO/kaggle/v12/cropguard-v12-norm.py" "$STAGE/v12_driver.py"
fi

# --- dataset metadata ---
cat > "$STAGE/dataset-metadata.json" <<JSON
{
  "title": "$TITLE",
  "id": "$SLUG",
  "licenses": [{"name": "CC0-1.0"}]
}
JSON

echo "staged $STAGE for $SLUG:"
find "$STAGE" -type f | sed "s|$STAGE/||" | sort
