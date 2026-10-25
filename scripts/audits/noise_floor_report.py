#!/usr/bin/env python3
"""Same-seed rerun (noise-floor) report from saved per-image predictions.

Reads one directory per run. Each directory must contain
`val_predictions.npz` (keys: logits/labels/preds, lesion_inter_050/070/090,
lesion_union_050/070/090) and optionally `stage_summary.json`.

Recomputes the three endpoints on the SAME val images from the saved arrays, so
the spread is per-image and not read off the training log:

  macro-F1 : driver definition (kaggle/v12/cropguard-v12-norm.py:487 `macro_f1`)
  top-1    : fraction argmax(logits) == label
  lesion IoU @0.5/@0.7/@0.9 : sum(inter) / sum(union)   (dataset-level)

Output: one JSON with per-run values, per-arm mean/SD/range, and pairwise deltas.
"""
import argparse
import glob
import json
import os

import numpy as np


def macro_f1(y_true, y_pred, nc=8):
    f1s = []
    for c in range(nc):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        den = 2 * tp + fp + fn
        if int(np.sum(y_true == c)) > 0:
            f1s.append((2 * tp / den) if den > 0 else 0.0)
    return float(sum(f1s) / len(f1s)) if f1s else 0.0


def stats(vals):
    a = np.asarray(vals, dtype="float64")
    return {"values": [round(float(v), 6) for v in a],
            "mean": round(float(a.mean()), 6),
            "sd": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 6),
            "range": round(float(a.max() - a.min()), 6),
            "n": int(len(a))}


def one(npz_path):
    z = np.load(npz_path, allow_pickle=True)
    labels = z["labels"].astype(int)
    logits = z["logits"] if "logits" in z else None
    preds = (logits.argmax(1) if logits is not None else z["preds"]).astype(int)
    valid = labels >= 0
    y, p = labels[valid], preds[valid]
    rec = {"n_val": int(valid.sum()),
           "macro_f1": round(macro_f1(y, p), 6),
           "top1": round(float((y == p).mean()), 6)}
    for tag in ("050", "070", "090"):
        ik, uk = f"lesion_inter_{tag}", f"lesion_union_{tag}"
        if ik in z and uk in z:
            inter = float(np.asarray(z[ik]).sum())
            union = float(np.asarray(z[uk]).sum())
            rec[f"lesion_iou_{tag}"] = round(inter / union, 6) if union else 0.0
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True,
                    metavar="NAME=GLOB",
                    help="repeatable, e.g. v12_raw01=/tmp/noise/v12/rep*/seed_1337")
    ap.add_argument("--out", default="artifacts/audit/noise_floor_report.json")
    ap.add_argument("--reference", action="append", default=[],
                    metavar="NAME=PATH",
                    help="published run dir (stage_summary.json or npz) to compare")
    args = ap.parse_args()

    report = {"arms": {}, "references": {}}
    for spec in args.arm:
        name, pattern = spec.split("=", 1)
        runs = []
        for d in sorted(glob.glob(pattern)):
            npz = os.path.join(d, "val_predictions.npz")
            if not os.path.isfile(npz):
                runs.append({"dir": d, "missing": "val_predictions.npz"})
                continue
            rec = one(npz)
            rec["dir"] = d
            ss = os.path.join(d, "stage_summary.json")
            if os.path.isfile(ss):
                with open(ss) as f:
                    s = json.load(f)
                rec["reported"] = {k: s.get(k) for k in
                                   ("macro_f1", "acc", "lesion_iou",
                                    "selected_epoch", "seed", "input_norm")}
            runs.append(rec)
        ok = [r for r in runs if "macro_f1" in r]
        arm = {"runs": runs, "n_ok": len(ok)}
        for key in ("macro_f1", "top1", "lesion_iou_050", "lesion_iou_070",
                    "lesion_iou_090"):
            vals = [r[key] for r in ok if key in r]
            if vals:
                arm[key] = stats(vals)
        if len(ok) > 1:
            arm["pairwise_abs_delta"] = {
                k: round(abs(ok[0][k] - ok[1][k]), 6)
                for k in ("macro_f1", "top1") if k in ok[0] and k in ok[1]}
        report["arms"][name] = arm

    for spec in args.reference:
        name, path = spec.split("=", 1)
        npz = path if path.endswith(".npz") else os.path.join(
            path, "val_predictions.npz")
        if os.path.isfile(npz):
            report["references"][name] = one(npz)
            report["references"][name]["source"] = npz
        else:
            report["references"][name] = {"missing": npz}

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    for name, arm in report["arms"].items():
        line = {"arm": name, "n_ok": arm["n_ok"]}
        for key in ("macro_f1", "top1", "lesion_iou_050"):
            if key in arm:
                line[key] = {"values": arm[key]["values"],
                             "sd": arm[key]["sd"],
                             "range": arm[key]["range"]}
        print(json.dumps(line))
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
