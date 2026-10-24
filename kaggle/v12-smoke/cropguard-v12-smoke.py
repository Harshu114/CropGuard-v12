"""One-epoch smoke for the v12 normalisation run (fresh Kaggle account).

Kaggle kernel metadata cannot set environment variables, so this wrapper
discovers the dataset mounts, sets the overrides, and then runs the real v12
driver as a subprocess. It exercises, on the real corpus:

  STAGE 0  sha256 + geometry + pretrained + NEW input-norm gate + label audit
  STAGE 1  memorization gate, 500 steps (unchanged -- the real gate)
  STAGE 2  ONE epoch of cls+seg training, val every epoch, EMA
  STAGE 3  val summary of the selected checkpoint (test split never touched)

and proves the checkpoint records input_norm=imagenet. It is NOT a result: one
epoch, 64 training images, 32 val images.
"""
import os
import subprocess
import sys

INPUT = "/kaggle/input"


def find_dir_with(rel, max_depth=5):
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
print(f"[smoke] code={CODE_ROOT} diag={DIAG_ROOT} filled={FILLED_ROOT} "
      f"plantdoc={PD_ROOT}", flush=True)
if CODE_ROOT is None or DIAG_ROOT is None or FILLED_ROOT is None:
    raise SystemExit("a required dataset did not mount")

DRIVER = os.path.join(CODE_ROOT, "v12_driver.py")

env = dict(os.environ)
env.update({
    "V8_CODE_ROOT": CODE_ROOT,
    "V8_INPUT_ROOT": DIAG_ROOT,
    "V9_FILLED_ROOT": FILLED_ROOT,
    "V8_EPOCHS": "1",
    "V8_TRAIN_SUBSET": "64",
    "V8_VAL_SUBSET": "32",
    "V12_SEED": "1337",
    "V8_WORK": "/kaggle/working",
    "V8_DEADLINE_MIN": "55",
})
if PD_ROOT:
    env["V11_PD_ROOT"] = PD_ROOT

print("[smoke] env overrides: " + ", ".join(
    f"{k}={env[k]}" for k in ("V8_EPOCHS", "V8_TRAIN_SUBSET", "V8_VAL_SUBSET",
                             "V12_SEED", "V8_DEADLINE_MIN")), flush=True)
sys.exit(subprocess.call([sys.executable, DRIVER], env=env))
