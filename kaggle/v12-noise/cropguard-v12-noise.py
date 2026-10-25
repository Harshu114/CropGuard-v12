"""Rerun-noise floor for the v12 raw01 arm (same code, same seed, twice).

Why: the Stage 0a comparison says "gain must exceed seed SD", but seed SD is
across DIFFERENT seeds. This kernel measures the other half of that noise --
the spread you get from re-running the *identical* configuration (same code
dataset, same corpus build, same seed, same GPU type). Anything smaller than
this is not a result, it is rerun variance (cudnn kernel choice, atomics,
non-deterministic DataLoader ordering of equal-length jobs, T4 clock state).

It runs the SAME driver in the SAME way as `kaggle/v12-control`, once per
repetition, each into its own V8_WORK, with INPUT_NORM forced to raw01. No
code-dataset change; the only addition is a temporary monkeypatch of the
driver's `evaluate` that, when it is called for the SELECTED checkpoint
(tag "selected:*", i.e. stage 3), writes `val_predictions.npz` with the raw
per-image logits/labels/lesion intersections+unions so the noise can be
recomputed per image rather than only from the summary JSON.

Repetitions are sequential because Kaggle allows 2 concurrent GPU sessions and
the second slot is used by the v11 rerun. Each takes ~85 min.
"""
import importlib.util
import json
import os
import sys
import time
import traceback

INPUT = "/kaggle/input"
REPS = int(os.environ.get("NOISE_REPS", "2"))
SEED = int(os.environ.get("NOISE_SEED", "1337"))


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
    """The FILLED-mask dataset: masks_lesion/ + masks_leaf/, no images/train."""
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
print(f"[noise] code={CODE_ROOT} diag={DIAG_ROOT} filled={FILLED_ROOT} "
      f"plantdoc={PD_ROOT}", flush=True)
if CODE_ROOT is None or DIAG_ROOT is None or FILLED_ROOT is None:
    raise SystemExit("a required dataset did not mount")

DRIVER = os.path.join(CODE_ROOT, "v12_driver.py")


def make_dumper(work):
    """Return an evaluate() wrapper that also saves per-image val arrays."""
    import numpy as np
    import torch

    def _dump(model, loader, device):
        model.eval()
        cols = {k: [] for k in ("logits", "labels", "lesion_inter_050",
                                "lesion_union_050", "lesion_inter_070",
                                "lesion_union_070", "lesion_inter_090",
                                "lesion_union_090", "sev_pred", "sev_gt")}
        with torch.no_grad():
            for batch in loader:
                img = batch["image"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    out = model(img, active_tasks={"cls", "seg"},
                                with_analysis=True)
                logits = out["cls_logits"].float().cpu()
                cols["logits"].append(logits.numpy())
                cols["labels"].append(batch["cls"].numpy())
                p_les = torch.sigmoid(out["seg_logits"][:, 0:1].float()).cpu()
                p_leaf = torch.sigmoid(out["seg_logits"][:, 1:2].float()).cpu()
                g_les = batch["mask"][:, None].float().cpu()
                pl = p_les.sum(dim=(1, 2, 3))
                lf = p_leaf.sum(dim=(1, 2, 3)).clamp(min=1e-3)
                cols["sev_pred"].append((pl / lf).clamp(0, 1).numpy())
                cols["sev_gt"].append(batch["sev_cont"].numpy())
                for thr, tag in ((0.5, "050"), (0.7, "070"), (0.9, "090")):
                    pb = (p_les > thr).float()
                    cols[f"lesion_inter_{tag}"].append(
                        (pb * g_les).sum(dim=(1, 2, 3)).numpy())
                    cols[f"lesion_union_{tag}"].append(
                        ((pb + g_les) > 0).sum(dim=(1, 2, 3)).numpy())
        out = {k: np.concatenate(v) for k, v in cols.items()}
        out["preds"] = out["logits"].argmax(1)
        return out

    def evaluate(model, loader, device, tag=""):
        m = ORIG[0](model, loader, device, tag=tag)
        if str(tag).startswith("selected"):
            try:
                arr = _dump(model, loader, device)
                path = os.path.join(work, "val_predictions.npz")
                np.savez_compressed(path, **arr)
                print(f"[noise] wrote {path} "
                      f"(n={len(arr['labels'])}, keys={sorted(arr)})",
                      flush=True)
            except Exception:  # noqa: BLE001
                print("[noise] npz dump FAILED:\n" + traceback.format_exc(),
                      flush=True)
        return m

    return evaluate


ORIG = [None]
rows = []
for rep in range(1, REPS + 1):
    work = f"/kaggle/working/noise/rep{rep}/seed_{SEED}"
    os.makedirs(work, exist_ok=True)
    os.environ.update({
        "V8_CODE_ROOT": CODE_ROOT,
        "V8_INPUT_ROOT": DIAG_ROOT,
        "V9_FILLED_ROOT": FILLED_ROOT,
        "V12_SEED": str(SEED),
        "V8_WORK": work,
        "V8_DEADLINE_MIN": "170",
    })
    if PD_ROOT:
        os.environ["V11_PD_ROOT"] = PD_ROOT

    t0 = time.time()
    print(f"[noise] === rep {rep}/{REPS} seed {SEED} -> {work} ===", flush=True)
    rec = {"rep": rep, "seed": SEED, "arm": "raw01-rerun",
           "input_norm_forced": "raw01"}
    try:
        spec = importlib.util.spec_from_file_location(
            f"v12_driver_noise_rep{rep}", DRIVER)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        mod.INPUT_NORM = "raw01"
        assert mod.INPUT_NORM == "raw01" and mod.SEED == SEED
        ORIG[0] = mod.evaluate
        mod.evaluate = make_dumper(work)
        print(f"[noise] loaded: SEED={mod.SEED} INPUT_NORM={mod.INPUT_NORM} "
              f"WORK={mod.WORK} EPOCHS={mod.EPOCHS}", flush=True)
        mod.main()
        rec["returncode"] = 0
    except SystemExit as e:
        rec["returncode"] = int(e.code or 0)
    except Exception as e:  # noqa: BLE001
        rec["returncode"] = 1
        rec["error"] = repr(e)
        traceback.print_exc()
    rec["minutes"] = round((time.time() - t0) / 60.0, 1)
    for name in ("config.json", "stage0_summary.json", "stage1_memorize.json",
                 "stage2_training.json", "stage_summary.json"):
        p = os.path.join(work, name)
        if os.path.exists(p):
            with open(p) as f:
                rec[name] = json.load(f)
    for extra in ("val_predictions.npz",):
        rec[extra] = os.path.exists(os.path.join(work, extra))
    with open(os.path.join(work, "noise_record.json"), "w") as f:
        json.dump(rec, f, indent=2, default=str)
    rows.append(rec)
    print(f"[noise] rep {rep} rc={rec['returncode']} in "
          f"{rec['minutes']:.1f} min", flush=True)

with open("/kaggle/working/noise_all_reps.json", "w") as f:
    json.dump(rows, f, indent=2, default=str)

for r in rows:
    s = r.get("stage_summary.json", {})
    print(f"[noise] rep {r['rep']} rc={r['returncode']} "
          f"acc={s.get('acc')} f1={s.get('macro_f1')} "
          f"iou={s.get('lesion_iou')} ep={s.get('selected_epoch')} "
          f"npz={r['val_predictions.npz']} ({r['minutes']:.0f} min)",
          flush=True)
