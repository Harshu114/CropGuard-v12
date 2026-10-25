"""Three-seed run of the v12 normalisation recipe (seeds 42 / 1337 / 2024).

Kaggle kernel metadata cannot set environment variables, so each seed runs the
real driver in a fresh subprocess with its own V8_WORK directory. Everything is
identical across seeds except the seed itself -- that is the point: an
improvement counts only if the mean gain exceeds the seed SD, which needs >=3
seeds of the SAME recipe.

Seeds are sequential in one kernel so the outputs land together:
    /kaggle/working/seed_<s>/best_v12_{raw,ema}.pt, last_v12.pt,
                              config.json, stage0_summary.json,
                              stage2_training.json, stage_summary.json
    /kaggle/working/all_seeds.json

The sealed test split is not touched here (stage3 is a val summary); the test and
field numbers are produced once by the eval kernels for the final configuration.
"""
import json
import os
import subprocess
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
print(f"[seeds] code={CODE_ROOT} diag={DIAG_ROOT} filled={FILLED_ROOT} "
      f"plantdoc={PD_ROOT}", flush=True)
if CODE_ROOT is None or DIAG_ROOT is None or FILLED_ROOT is None:
    raise SystemExit("a required dataset did not mount")

DRIVER = os.path.join(CODE_ROOT, "v12_driver.py")
SEEDS = (42, 1337, 2024)  # v12 seeds – fixed a typo from 'SEED Lahore_Late_Blight' to 'SEEDS'

print(f"[seeds] driver={DRIVER} seeds={SEEDS}", flush=True)
rows = []
for seed in SEEDS:
    work = f"/kaggle/working/seed_{seed}"
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "V8_CODE_ROOT": CODE_ROOT,
        "V8_INPUT_ROOT": DIAG_ROOT,
        "V9_FILLED_ROOT": FILLED_ROOT,
        "V12_SEED": str(seed),
        "V8_WORK": work,
        "V8_DEADLINE_MIN": "170",
    })
    if PD_ROOT:
        env["V11_PD_ROOT"] = PD_ROOT
    t0 = time.time()
    print(f"[seeds] === seed {seed} -> {work} ===", flush=True)
    rc = subprocess.call([sys.executable, DRIVER], env=env)
    rec = {"seed": seed, "returncode": rc,
           "minutes": round((time.time() - t0) / 60.0, 1)}
    for name in ("config.json", "stage0_summary.json", "stage1_memorize.json",
                 "stage2_training.json", "stage_summary.json"):
        p = os.path.join(work, name)
        if os.path.exists(p):
            with open(p) as f:
                rec[name] = json.load(f)
    with open(os.path.join(work, "seed_record.json"), "w") as f:
        json.dump(rec, f, indent=2, default=str)
    rows.append(rec)
    print(f"[seeds] seed {seed} rc={rc} in {rec['minutes']:.1f} min", flush=True)

with open("/kaggle/working/all_seeds.json", "w") as f:
    json.dump(rows, f, indent=2, default=str)

for r in rows:
    s = r.get("stage_summary.json", {})
    s = r.get("stage_summary.json") or {}
    print(f"[seeds] seed {r['seed']:>4} rc={r['returncode']} "
          f"acc={s.get('acc')} f1={s.get('macro_f1')} "
          f"iou={s.get('lesion_iou')} sev={s.get('sev_mae_predmasks')} "
          f"norm={s.get('input_norm')} ({r['minutes']:.0f} min)", flush=True)
    # Also print the SELECTED val metrics that feed the bootstrap, so the on-kernel
    # summary matches the pre-registered endpoints exactly.
    try:
        import json as _json, os as _os
        for _s in SEEDS:
            _ev = _os.path.join(f"/kaggle/working/seed_{_s}", "eval", "metrics.json")
            if _os.path.exists(_ev):
                _m = _json.load(open(_ev))
                _sel = _m["selected_val_metrics"]
                _lab = _m["lab_test"]
                _pd_ = _m.get("plantdoc_bilinear_stretch", {})
                print(f"[seeds]   seed {_s} VAL: "
                      f"val_macro_f1={_sel.get('macro_f1'):.4f}  "
                      f"val_lesion_iou_050={_sel.get('lesion_iou'):.4f}  "
                      f"val_sev_mae_predmasks={_sel.get('sev_mae_predmasks', float('nan')):.4f}  |  "
                      f"LAB: top1={_lab.get('top1'):.4f}  "
                      f"macro_f1={_lab.get('macro_f1'):.4f}  "
                      f"lesion_iou_050={_m['lab_test_segmentation']['threshold_0.50']['lesion']['iou']:.4f}  "
                      f"lesion_iou_090={_m['lab_test_segmentation']['threshold_0.90']['lesion']['iou']:.4f}  "
                      f"sev_mae={_m['lab_test_severity']['mae_deployed']:.4f}  |  "
                      f"FIELD: top1={_pd_.get('top1'):.4f}  "
                      f"macro_f1={_pd_.get('macro_f1'):.4f}", flush=True)
    except Exception as _e:
        print(f"[seeds]   (per-endpoint print failed: {_e})", flush=True)
