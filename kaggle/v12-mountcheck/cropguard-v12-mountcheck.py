"""CPU-only Kaggle mount + gate check for v12 (no GPU slot needed).

Validates, on Kaggle itself, everything that can break before the GPU run:
  * every dataset mounts and is COMPLETE (the corpus gate demands exactly
    715/156/150 masks and a repaired-mask fingerprint over sampled masks);
  * dataset.py is the pinned copy (sha256 gate);
  * the forced-geometry test passes;
  * the pretrained fasternet_t0 download works;
  * the NEW input-norm gate agrees with Kaggle's timm pretrained_cfg.

Dataset mounts are discovered by marker file/dir rather than hardcoded paths:
Kaggle exposes them as /kaggle/input/datasets/<owner>/<slug> and that owner
changes when the data is republished.
"""
import importlib.util
import json
import os
import sys

INPUT = "/kaggle/input"


def find_dir_with(rel, max_depth=5):
    """Deepest-safe search for a directory containing `rel` under /kaggle/input."""
    if not os.path.isdir(INPUT):
        return None
    for dp, dns, _fns in os.walk(INPUT):
        if dp.count(os.sep) - INPUT.count(os.sep) > max_depth:
            dns[:] = []
            continue
        if os.path.exists(os.path.join(dp, rel)):
            return dp
    return None


def find_filled_root(max_depth=5):
    """The FILLED-mask dataset: has masks_lesion/ and masks_leaf/, no images/.

    The v7 diagnostics corpus ALSO carries masks_lesion/train (the old 1-px
    outline masks), so matching on masks_lesion alone silently picks the
    outlines and the fill-fingerprint gate fails at 1.0x instead of ~20x.
    """
    if not os.path.isdir(INPUT):
        return None
    for dp, dns, _fns in os.walk(INPUT):
        if dp.count(os.sep) - INPUT.count(os.sep) > max_depth:
            dns[:] = []
            continue
        if (os.path.isdir(os.path.join(dp, "masks_lesion", "train"))
                and os.path.isdir(os.path.join(dp, "masks_leaf", "train"))
                and not os.path.isdir(os.path.join(dp, "images", "train"))):
            return dp
    return None


CODE_ROOT = find_dir_with("v12_driver.py")
DIAG_ROOT = find_dir_with(os.path.join("data", "images", "train"))
FILLED_ROOT = find_filled_root()
PD_ROOT = find_dir_with("manifest.csv")
print(f"[mountcheck] /kaggle/input={sorted(os.listdir(INPUT)) if os.path.isdir(INPUT) else 'MISSING'}",
      flush=True)
print(f"[mountcheck] code={CODE_ROOT}\n[mountcheck] diag={DIAG_ROOT}\n"
      f"[mountcheck] filled={FILLED_ROOT}\n[mountcheck] plantdoc={PD_ROOT}", flush=True)
if CODE_ROOT is None or DIAG_ROOT is None or FILLED_ROOT is None:
    raise SystemExit("a required dataset did not mount")

os.environ.setdefault("V8_WORK", "/kaggle/working")
os.environ["V8_CODE_ROOT"] = CODE_ROOT
os.environ["V8_INPUT_ROOT"] = DIAG_ROOT
os.environ["V9_FILLED_ROOT"] = FILLED_ROOT
if PD_ROOT:
    os.environ["V11_PD_ROOT"] = PD_ROOT

DRIVER = os.path.join(CODE_ROOT, "v12_driver.py")
spec = importlib.util.spec_from_file_location("v12_driver", DRIVER)
drv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(drv)

drv.setup_code()
drv.prepare_corpus()
root = drv.find_data_root()
print(f"[mountcheck] data root: {root}", flush=True)
if root is None:
    raise SystemExit("no corpus found")

exclusions = drv.stage0(root)   # sha256 + geometry + pretrained + input-norm + labels

summary = json.load(open("/kaggle/working/stage0_summary.json"))
print("[mountcheck] stage0 summary:", json.dumps(
    {k: v for k, v in summary.items() if k != "labels"}, indent=2), flush=True)
print("[mountcheck] label audit per split:",
      {s: {"images": v["images"], "excluded": v["excluded"]}
       for s, v in summary["labels"].items()}, flush=True)

norm = summary.get("input_norm") or {}
ok = (norm.get("tag") == "imagenet"
      and abs(norm.get("max_abs_err", 1.0)) < 1e-6
      and norm.get("state_dict_keys_unchanged") is True)
print(f"[mountcheck] INPUT-NORM GATE: {'PASS' if ok else 'FAIL'}", flush=True)
if not ok:
    raise SystemExit("input-norm gate failed on Kaggle")
print("[mountcheck] PASS: mounts, corpus, gates and normalisation contract are "
      "valid on Kaggle; the GPU smoke can be pushed next.", flush=True)
