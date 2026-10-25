#!/usr/bin/env python3
"""Evaluate one trained CropGuard v11 checkpoint on the sealed test and field splits.

Uses the project's cgeval library so the metric definitions match the paper:
stretch-bilinear inputs, dataset-level IoU, deployed soft-intersection severity,
driver macro-F1, 10-bin ECE, and image-resample bootstrap CIs.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cg_common as _C

V8_CODE = _C.V8_CODE
CGEVAL = os.environ.get("CGEVAL") or str(
    Path(_C.resolve_input("cropguard-baselines-code")) / "cgeval.py")
PD_TEST = _C.PD_TEST
NC = 8


def load_cgeval():
    _C.setup_code()
    for p in (V8_CODE, os.path.join(V8_CODE, "training")):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("cgeval", CGEVAL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def boot(cgeval, fn, n, seed=1337):
    r = cgeval.bootstrap_ci(fn, n, n_boot=1000, seed=seed)
    r.pop("resamples", None)
    return r


def tkey(res, target):
    for k in res["thr"]:
        if abs(float(k) - target) < 1e-9:
            return k
    raise KeyError(f"threshold {target} not found in {list(res['thr'])}")


def cls_metrics(cgeval, probs, labels):
    labels = np.asarray(labels)
    valid = labels >= 0
    pred = probs.argmax(1)
    y = labels[valid]
    p = pred[valid]
    acc = float((p == y).mean())
    f1, per_class = cgeval.macro_f1_driver(y, p)
    from sklearn.metrics import cohen_kappa_score
    kappa = float(cohen_kappa_score(y, p))
    ece = cgeval.ece(probs, labels, 10)
    n = int(valid.sum())
    return {
        "n": n,
        "top1": round(acc, 6),
        "macro_f1": round(float(f1), 6),
        "cohen_kappa": round(kappa, 6),
        "ece_10bins": ece,
        "per_class": per_class,
        "ci95": {
            "top1": boot(cgeval, lambda idx: float((p[idx] == y[idx]).mean()), n),
            "macro_f1": boot(cgeval, lambda idx: float(
                cgeval.macro_f1_driver(y[idx], p[idx])[0]), n),
            "cohen_kappa": boot(cgeval, lambda idx: float(
                cohen_kappa_score(y[idx], p[idx])), n),
        },
    }


def seg_metrics(cgeval, res):
    out = {}
    for label, target in (("0.50", 0.5), ("0.90", 0.9)):
        a = res["thr"][tkey(res, target)]
        out[f"threshold_{label}"] = {
            "lesion": cgeval.iou_dice_dataset(a["li"], a["lu"]),
            "leaf": cgeval.iou_dice_dataset(a["fi"], a["fu"]),
            "lesion_mean_per_image": cgeval.perimage_iou(a["li"], a["lu"]),
            "leaf_mean_per_image": cgeval.perimage_iou(a["fi"], a["fu"]),
        }
    a = res["thr"][tkey(res, 0.9)]
    n = int(res["n"])
    out["ci95"] = {
        "lesion_iou_0.90": boot(cgeval, lambda idx: cgeval.iou_dataset(
            a["li"][idx], a["lu"][idx]), n),
        "lesion_iou_0.50": boot(cgeval, lambda idx: cgeval.iou_dataset(
            res["thr"][tkey(res, 0.5)]["li"][idx],
            res["thr"][tkey(res, 0.5)]["lu"][idx]), n),
    }
    return out


def sev_metrics(cgeval, res):
    pred = np.asarray(res["sev_canvas"], "float64")
    gt = np.asarray(res["sev_gt"], "float64")
    valid = gt >= 0
    pred, gt = pred[valid], gt[valid]
    mae = float(np.abs(pred - gt).mean())
    corr = cgeval.corr(pred, gt)
    qwk = cgeval.qwk(cgeval.sev_grade(gt), cgeval.sev_grade(pred))
    n = int(valid.sum())
    return {
        "n": n,
        "mae_deployed": round(mae, 6),
        "mae_ci95": boot(cgeval, lambda idx: float(
            np.abs(pred[idx] - gt[idx]).mean()), n),
        "correlation": corr,
        "qwk_4grade": round(float(qwk), 6),
        "pred_mean": round(float(pred.mean()), 6),
        "gt_mean": round(float(gt.mean()), 6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()

    t0 = time.time()
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out) if args.out else run_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    code_cwd = run_dir / "code"
    if code_cwd.is_dir():
        os.chdir(code_cwd)

    cgeval = load_cgeval()
    cgeval.set_threads(4)
    corpus = run_dir / "corpus_v9"
    if not (corpus / "images" / "test").is_dir():
        raise RuntimeError(f"corpus not found: {corpus}")
    cgeval.CORPUS = str(corpus)
    cgeval.PLANTDOC_TEST = PD_TEST

    stage2 = json.load(open(run_dir / "stage2_training.json"))
    best = stage2.get("best") or {}
    ckpt = Path(args.checkpoint) if args.checkpoint else (
        run_dir / f"best_v11_{best.get('which', 'raw')}.pt")
    if not ckpt.is_file():
        raise RuntimeError(f"checkpoint not found: {ckpt}")

    model, ck_meta = cgeval.load_ckpt(str(ckpt))
    import torch
    device = "cpu"  # cgeval.predict feeds CPU tensors; CPU eval is deterministic
    model.to(device)

    from PIL import Image
    lab = cgeval.lab_samples("test", audit_filter=False,
                             need_stretch=True, need_letterbox=False)
    res = cgeval.predict(model, lab, mode="stretch", batch=8)
    cls = cls_metrics(cgeval, res["probs"], res["cls"])
    seg = seg_metrics(cgeval, res)
    sev = sev_metrics(cgeval, res)

    field = cgeval.plantdoc_samples(Image.BILINEAR, root=PD_TEST,
                                    need_letterbox=True)
    fres = cgeval.predict(model, field, mode="stretch", batch=8)
    flb = cgeval.predict(model, field, mode="letterbox", batch=8)
    field_stretch = cls_metrics(cgeval, fres["probs"], fres["cls"])
    field_letterbox = {
        "n": int(len(flb["cls"])),
        "top1": round(float((flb["probs"].argmax(1) == flb["cls"]).mean()), 6),
        "macro_f1": round(float(cgeval.macro_f1_driver(
            flb["cls"], flb["probs"].argmax(1))[0]), 6),
    }

    metrics = {
        "run_id": run_dir.name,
        "checkpoint": str(ckpt),
        "checkpoint_meta": ck_meta,
        "selected_epoch": best.get("epoch"),
        "selected_which": best.get("which"),
        "selected_val_metrics": best.get("metrics"),
        "lab_test": cls,
        "lab_test_segmentation": seg,
        "lab_test_severity": sev,
        "plantdoc_bilinear_stretch": field_stretch,
        "plantdoc_letterbox": field_letterbox,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(cgeval.clean(metrics), f, indent=2)

    a05 = res["thr"][tkey(res, 0.5)]
    a09 = res["thr"][tkey(res, 0.9)]
    np.savez_compressed(
        out_dir / "predictions.npz",
        probs=res["probs"], logits=res["logits"], labels=res["cls"],
        preds=res["probs"].argmax(1), stems=np.array(res["stems"]),
        sev_pred=res["sev_canvas"], sev_gt=res["sev_gt"],
        sev_ord_gt=res["sev_ord_gt"],
        lesion_inter_050=a05["li"], lesion_union_050=a05["lu"],
        lesion_inter_090=a09["li"], lesion_union_090=a09["lu"],
        leaf_inter_050=a05["fi"], leaf_union_050=a05["fu"],
        leaf_inter_090=a09["fi"], leaf_union_090=a09["fu"],
        gf_probs=fres["probs"], gf_labels=fres["cls"],
        gf_stems=np.array([s["stem"] for s in field]),
        gfl_probs=flb["probs"], gfl_labels=flb["cls"],
    )

    config = {
        "run_id": run_dir.name,
        "seed": args.seed,
        "corpus": str(corpus),
        "checkpoint": str(ckpt),
        "selected_epoch": best.get("epoch"),
        "selected_which": best.get("which"),
        "n_lab_test": len(lab),
        "n_field_test": len(field),
        "input_pipeline": "PIL bilinear stretch 320x320, [0,1] RGB",
        "seg_thresholds": ["0.50", "0.90"],
        "metric_library": CGEVAL,
        "code_root": V8_CODE,
        "device": device,
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(json.dumps({
        "run_id": run_dir.name,
        "top1": cls["top1"], "macro_f1": cls["macro_f1"],
        "lesion_iou_050": seg["threshold_0.50"]["lesion"]["iou"],
        "lesion_iou_090": seg["threshold_0.90"]["lesion"]["iou"],
        "severity_mae": sev["mae_deployed"],
        "field_top1": field_stretch["top1"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
