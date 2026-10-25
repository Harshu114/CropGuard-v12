"""v11 rerun of seed 1337: same code, same seed, once more (noise floor).

Identical to `cropguard-r1-three-seeds` except seeds=[1337], and the sealed-test
evaluation is SKIPPED (SKIP_TEST_EVAL=1) so this measurement costs no extra
touches of the 150-image test split. Only the validation metrics in
/kaggle/working/runs/seed_1337/stage_summary.json are used: compare them to the
already-published seed 1337 run to get the same-seed rerun spread.
"""
import json, os, subprocess, sys, time
DRIVERS = "/kaggle/input/datasets/ganrajlongadge/cropguard-v2-drivers"
EVAL_SRC = '#!/usr/bin/env python3\n"""Evaluate one trained CropGuard v11 checkpoint on the sealed test and field splits.\n\nUses the project\'s cgeval library so the metric definitions match the paper:\nstretch-bilinear inputs, dataset-level IoU, deployed soft-intersection severity,\ndriver macro-F1, 10-bin ECE, and image-resample bootstrap CIs.\n"""\nimport argparse\nimport importlib.util\nimport json\nimport os\nimport sys\nimport time\nfrom pathlib import Path\n\nimport numpy as np\n\nsys.path.insert(0, str(Path(__file__).resolve().parent))\nimport cg_common as _C\n\nV8_CODE = _C.V8_CODE\nCGEVAL = os.environ.get("CGEVAL") or str(\n    Path(_C.resolve_input("cropguard-baselines-code")) / "cgeval.py")\nPD_TEST = _C.PD_TEST\nNC = 8\n\n\ndef load_cgeval():\n    _C.setup_code()\n    for p in (V8_CODE, os.path.join(V8_CODE, "training")):\n        if p not in sys.path:\n            sys.path.insert(0, p)\n    spec = importlib.util.spec_from_file_location("cgeval", CGEVAL)\n    mod = importlib.util.module_from_spec(spec)\n    sys.modules[spec.name] = mod\n    spec.loader.exec_module(mod)\n    return mod\n\n\ndef boot(cgeval, fn, n, seed=1337):\n    r = cgeval.bootstrap_ci(fn, n, n_boot=1000, seed=seed)\n    r.pop("resamples", None)\n    return r\n\n\ndef tkey(res, target):\n    for k in res["thr"]:\n        if abs(float(k) - target) < 1e-9:\n            return k\n    raise KeyError(f"threshold {target} not found in {list(res[\'thr\'])}")\n\n\ndef cls_metrics(cgeval, probs, labels):\n    labels = np.asarray(labels)\n    valid = labels >= 0\n    pred = probs.argmax(1)\n    y = labels[valid]\n    p = pred[valid]\n    acc = float((p == y).mean())\n    f1, per_class = cgeval.macro_f1_driver(y, p)\n    from sklearn.metrics import cohen_kappa_score\n    kappa = float(cohen_kappa_score(y, p))\n    ece = cgeval.ece(probs, labels, 10)\n    n = int(valid.sum())\n    return {\n        "n": n,\n        "top1": round(acc, 6),\n        "macro_f1": round(float(f1), 6),\n        "cohen_kappa": round(kappa, 6),\n        "ece_10bins": ece,\n        "per_class": per_class,\n        "ci95": {\n            "top1": boot(cgeval, lambda idx: float((p[idx] == y[idx]).mean()), n),\n            "macro_f1": boot(cgeval, lambda idx: float(\n                cgeval.macro_f1_driver(y[idx], p[idx])[0]), n),\n            "cohen_kappa": boot(cgeval, lambda idx: float(\n                cohen_kappa_score(y[idx], p[idx])), n),\n        },\n    }\n\n\ndef seg_metrics(cgeval, res):\n    out = {}\n    for label, target in (("0.50", 0.5), ("0.90", 0.9)):\n        a = res["thr"][tkey(res, target)]\n        out[f"threshold_{label}"] = {\n            "lesion": cgeval.iou_dice_dataset(a["li"], a["lu"]),\n            "leaf": cgeval.iou_dice_dataset(a["fi"], a["fu"]),\n            "lesion_mean_per_image": cgeval.perimage_iou(a["li"], a["lu"]),\n            "leaf_mean_per_image": cgeval.perimage_iou(a["fi"], a["fu"]),\n        }\n    a = res["thr"][tkey(res, 0.9)]\n    n = int(res["n"])\n    out["ci95"] = {\n        "lesion_iou_0.90": boot(cgeval, lambda idx: cgeval.iou_dataset(\n            a["li"][idx], a["lu"][idx]), n),\n        "lesion_iou_0.50": boot(cgeval, lambda idx: cgeval.iou_dataset(\n            res["thr"][tkey(res, 0.5)]["li"][idx],\n            res["thr"][tkey(res, 0.5)]["lu"][idx]), n),\n    }\n    return out\n\n\ndef sev_metrics(cgeval, res):\n    pred = np.asarray(res["sev_canvas"], "float64")\n    gt = np.asarray(res["sev_gt"], "float64")\n    valid = gt >= 0\n    pred, gt = pred[valid], gt[valid]\n    mae = float(np.abs(pred - gt).mean())\n    corr = cgeval.corr(pred, gt)\n    qwk = cgeval.qwk(cgeval.sev_grade(gt), cgeval.sev_grade(pred))\n    n = int(valid.sum())\n    return {\n        "n": n,\n        "mae_deployed": round(mae, 6),\n        "mae_ci95": boot(cgeval, lambda idx: float(\n            np.abs(pred[idx] - gt[idx]).mean()), n),\n        "correlation": corr,\n        "qwk_4grade": round(float(qwk), 6),\n        "pred_mean": round(float(pred.mean()), 6),\n        "gt_mean": round(float(gt.mean()), 6),\n    }\n\n\ndef main():\n    ap = argparse.ArgumentParser()\n    ap.add_argument("--run-dir", required=True)\n    ap.add_argument("--seed", type=int, required=True)\n    ap.add_argument("--out", default=None)\n    ap.add_argument("--checkpoint", default=None)\n    args = ap.parse_args()\n\n    t0 = time.time()\n    run_dir = Path(args.run_dir)\n    out_dir = Path(args.out) if args.out else run_dir / "eval"\n    out_dir.mkdir(parents=True, exist_ok=True)\n    code_cwd = run_dir / "code"\n    if code_cwd.is_dir():\n        os.chdir(code_cwd)\n\n    cgeval = load_cgeval()\n    cgeval.set_threads(4)\n    corpus = run_dir / "corpus_v9"\n    if not (corpus / "images" / "test").is_dir():\n        raise RuntimeError(f"corpus not found: {corpus}")\n    cgeval.CORPUS = str(corpus)\n    cgeval.PLANTDOC_TEST = PD_TEST\n\n    stage2 = json.load(open(run_dir / "stage2_training.json"))\n    best = stage2.get("best") or {}\n    ckpt = Path(args.checkpoint) if args.checkpoint else (\n        run_dir / f"best_v11_{best.get(\'which\', \'raw\')}.pt")\n    if not ckpt.is_file():\n        raise RuntimeError(f"checkpoint not found: {ckpt}")\n\n    model, ck_meta = cgeval.load_ckpt(str(ckpt))\n    import torch\n    device = "cpu"  # cgeval.predict feeds CPU tensors; CPU eval is deterministic\n    model.to(device)\n\n    from PIL import Image\n    lab = cgeval.lab_samples("test", audit_filter=False,\n                             need_stretch=True, need_letterbox=False)\n    res = cgeval.predict(model, lab, mode="stretch", batch=8)\n    cls = cls_metrics(cgeval, res["probs"], res["cls"])\n    seg = seg_metrics(cgeval, res)\n    sev = sev_metrics(cgeval, res)\n\n    field = cgeval.plantdoc_samples(Image.BILINEAR, root=PD_TEST,\n                                    need_letterbox=True)\n    fres = cgeval.predict(model, field, mode="stretch", batch=8)\n    flb = cgeval.predict(model, field, mode="letterbox", batch=8)\n    field_stretch = cls_metrics(cgeval, fres["probs"], fres["cls"])\n    field_letterbox = {\n        "n": int(len(flb["cls"])),\n        "top1": round(float((flb["probs"].argmax(1) == flb["cls"]).mean()), 6),\n        "macro_f1": round(float(cgeval.macro_f1_driver(\n            flb["cls"], flb["probs"].argmax(1))[0]), 6),\n    }\n\n    metrics = {\n        "run_id": run_dir.name,\n        "checkpoint": str(ckpt),\n        "checkpoint_meta": ck_meta,\n        "selected_epoch": best.get("epoch"),\n        "selected_which": best.get("which"),\n        "selected_val_metrics": best.get("metrics"),\n        "lab_test": cls,\n        "lab_test_segmentation": seg,\n        "lab_test_severity": sev,\n        "plantdoc_bilinear_stretch": field_stretch,\n        "plantdoc_letterbox": field_letterbox,\n        "elapsed_seconds": round(time.time() - t0, 2),\n    }\n    with open(out_dir / "metrics.json", "w") as f:\n        json.dump(cgeval.clean(metrics), f, indent=2)\n\n    a05 = res["thr"][tkey(res, 0.5)]\n    a09 = res["thr"][tkey(res, 0.9)]\n    np.savez_compressed(\n        out_dir / "predictions.npz",\n        probs=res["probs"], logits=res["logits"], labels=res["cls"],\n        preds=res["probs"].argmax(1), stems=np.array(res["stems"]),\n        sev_pred=res["sev_canvas"], sev_gt=res["sev_gt"],\n        sev_ord_gt=res["sev_ord_gt"],\n        lesion_inter_050=a05["li"], lesion_union_050=a05["lu"],\n        lesion_inter_090=a09["li"], lesion_union_090=a09["lu"],\n        leaf_inter_050=a05["fi"], leaf_union_050=a05["fu"],\n        leaf_inter_090=a09["fi"], leaf_union_090=a09["fu"],\n        gf_probs=fres["probs"], gf_labels=fres["cls"],\n        gf_stems=np.array([s["stem"] for s in field]),\n        gfl_probs=flb["probs"], gfl_labels=flb["cls"],\n    )\n\n    config = {\n        "run_id": run_dir.name,\n        "seed": args.seed,\n        "corpus": str(corpus),\n        "checkpoint": str(ckpt),\n        "selected_epoch": best.get("epoch"),\n        "selected_which": best.get("which"),\n        "n_lab_test": len(lab),\n        "n_field_test": len(field),\n        "input_pipeline": "PIL bilinear stretch 320x320, [0,1] RGB",\n        "seg_thresholds": ["0.50", "0.90"],\n        "metric_library": CGEVAL,\n        "code_root": V8_CODE,\n        "device": device,\n    }\n    with open(out_dir / "config.json", "w") as f:\n        json.dump(config, f, indent=2)\n    print(json.dumps({\n        "run_id": run_dir.name,\n        "top1": cls["top1"], "macro_f1": cls["macro_f1"],\n        "lesion_iou_050": seg["threshold_0.50"]["lesion"]["iou"],\n        "lesion_iou_090": seg["threshold_0.90"]["lesion"]["iou"],\n        "severity_mae": sev["mae_deployed"],\n        "field_top1": field_stretch["top1"],\n    }, indent=2), flush=True)\n\n\nif __name__ == "__main__":\n    main()\n'
EVAL_PATH = "/kaggle/working/eval_fixed.py"
open(EVAL_PATH, "w").write(EVAL_SRC)
PD_TRAIN = "/kaggle/input/datasets/ganrajlongadge/cropguard-plantdoc-tomato-train"
PD_TEST = "/kaggle/input/datasets/ganrajlongadge/cropguard-plantdoc-test"
seeds = [1337]  # rerun of an already-published seed: noise, not a new result
SKIP_TEST_EVAL = True  # no extra touches of the sealed 150-image test split
summary = {"seeds": {}, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
base_env = os.environ.copy()
base_env.update({"V8_EPOCHS": "120", "V8_DEADLINE_MIN": "600",
                 "V11_PD_ROOT": PD_TRAIN, "PYTHONUNBUFFERED": "1",
                 "PYTHONPATH": DRIVERS + (":" + base_env["PYTHONPATH"] if base_env.get("PYTHONPATH") else "")})
for seed in seeds:
    work = f"/kaggle/working/runs/seed_{seed}"
    env = dict(base_env); env.update({"V8_WORK": work, "CROP_SEED": str(seed)})
    os.makedirs(work, exist_ok=True)
    t0 = time.time()
    print("=" * 70, flush=True)
    print(f"R1 SEED {seed} TRAIN", flush=True)
    rc = subprocess.run([sys.executable, f"{DRIVERS}/run_v11_seed.py",
                         "--seed", str(seed)], env=env).returncode
    row = {"train_rc": rc, "train_seconds": round(time.time() - t0, 1)}
    print(f"R1 SEED {seed} TRAIN RC {rc}", flush=True)
    if rc == 0 and not SKIP_TEST_EVAL:
        t1 = time.time()
        erc = subprocess.run([sys.executable, EVAL_PATH,
                              "--run-dir", work, "--seed", str(seed)], env=env).returncode
        row["eval_rc"] = erc
        row["eval_seconds"] = round(time.time() - t1, 1)
        mp = os.path.join(work, "eval", "metrics.json")
        if erc == 0 and os.path.exists(mp):
            m = json.load(open(mp))
            row["lab_top1"] = m["lab_test"]["top1"]
            row["lab_macro_f1"] = m["lab_test"]["macro_f1"]
            row["lab_lesion_iou_050"] = m["lab_test_segmentation"]["threshold_0.50"]["lesion"]["iou"]
            row["lab_lesion_iou_090"] = m["lab_test_segmentation"]["threshold_0.90"]["lesion"]["iou"]
            row["sev_mae"] = m["lab_test_severity"]["mae_deployed"]
            row["field_top1"] = m["plantdoc_bilinear_stretch"]["top1"]
    summary["seeds"][str(seed)] = row
    with open("/kaggle/working/r1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(row, indent=2), flush=True)
try:
    work = "/kaggle/working/runs/seed_1337"
    st2 = json.load(open(os.path.join(work, "stage2_training.json")))
    which = st2["best"]["which"]
    ck = os.path.join(work, f"best_v11_{which}.pt")
    rc = subprocess.run([sys.executable, f"{DRIVERS}/box_map_from_masks.py",
                         "--corpus-dir", os.path.join(work, "corpus_v9"),
                         "--checkpoint", ck,
                         "--out-dir", os.path.join(work, "box_map"),
                         "--run-id", "seed_1337", "--seed", "1337"],
                        env=base_env).returncode
    summary["box_map_rc"] = rc
except Exception as e:
    summary["box_map_error"] = repr(e)
try:
    lab = "/kaggle/working/runs/seed_1337/corpus_v9/images/train"
    rc = subprocess.run([sys.executable, f"{DRIVERS}/leakage_audit.py",
                         "--train-dir", os.path.join(PD_TRAIN, "images"),
                         "--test-dir", PD_TEST,
                         "--lab-train-dir", lab,
                         "--out", "/kaggle/working/leakage_audit.json"],
                        env=base_env).returncode
    summary["leakage_rc"] = rc
except Exception as e:
    summary["leakage_error"] = repr(e)
summary["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
with open("/kaggle/working/r1_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2), flush=True)
