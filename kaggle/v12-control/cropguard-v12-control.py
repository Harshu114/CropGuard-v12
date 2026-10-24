"""Control arm for Stage 0a: the v12 driver with INPUT_NORM forced to raw01.

Why this exists: the seeds run changes exactly ONE variable versus v11
(ImageNet input normalisation). This kernel runs the SAME v12 driver, code
dataset, data, schedule, sampler, EMA and selection rule, with only
`INPUT_NORM` flipped back to `raw01`, so:

  (i)  control vs imagenet arm  -> the pure effect of normalisation inside one
       identical kernel (same code, same data, same seed);
  (ii) control vs v11 seed 1337 -> whether the v12 machinery reproduces v11
       within rerun noise (if control drifts from v11, the isolation claim is
       broken and we must find out why before believing the comparison).

Mechanism mirrors `run_v11_seed.py` (the wrapper that produced v11's three
seeds): load the driver as a module, override the one module-level constant,
call main(). No code-dataset change -- every published kernel keeps executing
exactly the code it was pushed with.

Seeds: CONTROL_SEEDS env (default "1337"; 42 and 2024 added while GPU budget
allows). Artifacts land in /kaggle/working/control/seed_<s>/ and every
checkpoint records input_norm=raw01, so evaluators build the raw01 contract.

The sealed test split is not touched (stage3 is a val summary only).
"""
import importlib.util
import json
import os
import sys
import time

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
print(f"[control] code={CODE_ROOT} diag={DIAG_ROOT} filled={FILLED_ROOT} "
      f"plantdoc={PD_ROOT}", flush=True)
if CODE_ROOT is None or DIAG_ROOT is None or FILLED_ROOT is None:
    raise SystemExit("a required dataset did not mount")

DRIVER = os.path.join(CODE_ROOT, "v12_driver.py")
SEEDS = tuple(int(s) for s in os.environ.get("CONTROL_SEEDS", "1337").split(","))
ARM = "raw01-control"

print(f"[control] driver={DRIVER} seeds={SEEDS} arm={ARM}", flush=True)
rows = []
for seed in SEEDS:
    work = f"/kaggle/working/control/seed_{seed}"
    os.makedirs(work, exist_ok=True)
    os.environ.update({
        "V8_CODE_ROOT": CODE_ROOT,
        "V8_INPUT_ROOT": DIAG_ROOT,
        "V9_FILLED_ROOT": FILLED_ROOT,
        "V12_SEED": str(seed),
        "V8_WORK": work,
        "V8_DEADLINE_MIN": "170",
    })
    if PD_ROOT:
        os.environ["V11_PD_ROOT"] = PD_ROOT

    t0 = time.time()
    print(f"[control] === seed {seed} -> {work} ===", flush=True)
    rec = {"seed": seed, "arm": ARM, "input_norm_forced": "raw01"}
    try:
        # Fresh module load per seed: WORK/SEED are module-level constants.
        spec = importlib.util.spec_from_file_location(
            f"v12_driver_control_{seed}", DRIVER)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        # ---- THE single flipped variable -----------------------------------
        mod.INPUT_NORM = "raw01"
        assert mod.INPUT_NORM == "raw01" and mod.SEED == seed
        print(f"[control] loaded: SEED={mod.SEED} INPUT_NORM={mod.INPUT_NORM} "
              f"WORK={mod.WORK} EPOCHS={mod.EPOCHS} BATCH={mod.BATCH} "
              f"LR={mod.LR} PD_WEIGHT={mod.PD_WEIGHT}", flush=True)
        mod.main()
        rec["returncode"] = 0
    except SystemExit as e:
        rec["returncode"] = int(e.code or 0)
    except Exception as e:  # noqa: BLE001
        rec["returncode"] = 1
        rec["error"] = repr(e)
        import traceback
        traceback.print_exc()
    rec["minutes"] = round((time.time() - t0) / 60.0, 1)
    for name in ("config.json", "stage0_summary.json", "stage1_memorize.json",
                 "stage2_training.json", "stage_summary.json"):
        p = os.path.join(work, name)
        if os.path.exists(p):
            with open(p) as f:
                rec[name] = json.load(f)
    with open(os.path.join(work, "control_record.json"), "w") as f:
        json.dump(rec, f, indent=2, default=str)
    rows.append(rec)
    print(f"[control] seed {seed} rc={rec['returncode']} "
          f"in {rec['minutes']:.1f} min", flush=True)

with open("/kaggle/working/control_all_seeds.json", "w") as f:
    json.dump(rows, f, indent=2, default=str)

for r in rows:
    s = r.get("stage_summary.json", {})
    print(f"[control] seed {r['seed']:>4} rc={r['returncode']} "
          f"acc={s.get('acc')} f1={s.get('macro_f1')} "
          f"iou={s.get('lesion_iou')} sev={s.get('sev_mae_predmasks')} "
          f"norm={s.get('input_norm')} ({r['minutes']:.0f} min)", flush=True)
