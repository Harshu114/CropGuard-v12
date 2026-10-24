#!/usr/bin/env bash
# CropGuard v7 kernel launcher.
#
#   push-code    rebuild /tmp/v7code FROM THE REPO and push a new code dataset
#                version. Always do this before pushing any kernel.
#   smoke        ~6 min, validates mount + v7 code path (run this first!)
#   train        full v7 on the SAME corpus as v6 (comparable numbers)
#   derive       PlantSeg -> corpus ONLY. NO GPU => burns ZERO GPU quota.
#                Publish its output as `cropguard-v7-plantseg-corpus`.
#   plantseg     full v7 on the PlantSeg single-dataset corpus. Attaches the
#                published corpus, so it skips the 3 GB download/derive.
#   status       status of every cropguard kernel on the account
#   out <name>   pull a kernel's output to /tmp/kout
#
# GPU note: a Kaggle account may run at most 2 GPU sessions at once. `derive`
# and `smoke` may overlap safely (derive takes no GPU slot).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-}" in
  push-code)
    "$REPO/kaggle/build_code_dataset.sh" /tmp/v7code
    kaggle datasets version -p /tmp/v7code -m "${2:-v7 code refresh}" --dir-mode zip ;;
  # v12: its own code dataset (see build_code_dataset.sh) so v11's kernel keeps
  # importing the exact code its published numbers came from. v12 runs under
  # harshalnandeshwar (see kaggle/v12/README.md for why); export its API token
  # (KAGGLE_API_TOKEN) or point KAGGLE_CONFIG_DIR at that account's config.
  push-code-v12)
    "$REPO/kaggle/build_code_dataset.sh" /tmp/v12code harshalnandeshwar/cropguard-v12-code \
        "CropGuard V12 Code"
    kaggle datasets version -p /tmp/v12code --dir-mode zip \
        -m "${2:-v12 input-norm code}" ;;
  v12)      kaggle kernels push -p "$REPO/kaggle/v12-seeds" ;;
  v12-smoke) kaggle kernels push -p "$REPO/kaggle/v12-smoke" ;;
  v12-out)  kaggle kernels output "harshalnandeshwar/cropguard-v12-seeds" -p /tmp/kout_v12 ;;
  v12-status) kaggle kernels status "harshalnandeshwar/cropguard-v12-seeds" ;;
  smoke)    kaggle kernels push -p "$REPO/kaggle/smoke" ;;
  train)    kaggle kernels push -p "$REPO/kaggle" ;;
  derive)   kaggle kernels push -p "$REPO/kaggle/plantseg-derive" ;;
  pack)     kaggle kernels push -p "$REPO/kaggle/plantseg-pack" ;;
  plantseg) kaggle kernels push -p "$REPO/kaggle/plantseg" ;;
  status)
    for k in smoke:ganrajlongadge/cropguard-v7-smoke \
             train:ganrajlongadge/cropguard-v7-train \
             derive:ganrajlongadge/cropguard-v7-plantseg-derive \
             pack:ganrajlongadge/cropguard-v7-plantseg-pack \
             plantseg:ganrajlongadge/cropguard-v7-plantseg; do
      printf "%-9s " "${k%%:*}"
      kaggle kernels status "${k##*:}" 2>&1 | tail -1
    done ;;
  out)
    kaggle kernels output "ganrajlongadge/cropguard-v7-${2:-smoke}" -p /tmp/kout ;;
  *)
    echo "usage: $0 {push-code [msg]|push-code-v12 [msg]|v12|v12-smoke|v12-status|v12-out|smoke|train|derive|pack|plantseg|status|out <name>}"
    exit 1 ;;
esac
