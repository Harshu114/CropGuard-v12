"""Gather every working checkpoint into model/weights/, named <model>_<version>_<accuracy>.

The checkpoints for this project accumulated across a dozen folders (CropGuard_Final/
app/api, ClaudeCropGuard/code_work/v5_run/runs, runs/teachers, CropGuardOrganized/...),
so it was impossible to tell which file was the model actually being served. This
copies the real ones into one place, names them by version + measured score, and
writes WEIGHTS_MANIFEST.json recording origin, hashes and metrics.

Duplicates are detected by md5 and copied once (the v5 checkpoint alone exists in
three places). Nothing outside model/weights/ is modified or deleted.

Run:
    python3 model/weights/organize_weights.py --dry-run   # inventory only
    python3 model/weights/organize_weights.py             # copy + manifest
"""
import argparse
import hashlib
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
CROP = "/home/logiclocus/HarshalPrivate/Projects/collegeProjects/All tries of cropguard"
RUNS = "/home/logiclocus/HarshalPrivate/Projects/collegeProjects/runs"

# (source path, version label, note)
SOURCES = [
    # --- v5: the model this repo serves (11 classes, 2.63M params) ---
    (f"{CROP}/CropGuard_Final/app/api/cropguard_model_v5.pt", "v5",
     "SERVED model. Bare state_dict, nc=11."),
    (f"{CROP}/ClaudeCropGuard/code_work/v5_run/runs/student_best.pt", "v5",
     "canonical copy of the served checkpoint"),
    (f"{CROP}/WebsiteCropgurad/api/cropguard_model_v5.pt", "v5",
     "older website copy"),
    (f"{CROP}/ClaudeCropGuard/code_work/v5_run/runs/checkpoints/best_stage1.pt", "v5-s1",
     "staged training checkpoint (detector only)"),
    (f"{CROP}/ClaudeCropGuard/code_work/v5_run/runs/checkpoints/best_stage2.pt", "v5-s2",
     "staged training checkpoint (+cls head)"),
    (f"{CROP}/ClaudeCropGuard/code_work/v5_run/runs/checkpoints/best_stage3.pt", "v5-s3",
     "staged training checkpoint (+seg head)"),
    (f"{CROP}/ClaudeCropGuard/code_work/v5_run/runs/checkpoints/best_stage4.pt", "v5-s4",
     "staged training checkpoint (joint, no severity)"),
    (f"{CROP}/ClaudeCropGuard/code_work/v5_run/runs/checkpoints/best_stage5.pt", "v5-s5",
     "staged training checkpoint (full + severity)"),
    (f"{CROP}/ClaudeCropGuard/code_work/v5_run/runs/checkpoints/last.pt", "v5-last",
     "last epoch, carries optimizer/scaler state"),
    # --- v2: the old 16-class model (still referenced by _old_v2) ---
    (f"{CROP}/CropGuard_Final/app/api/cropguard_model_final.pt", "v2-16cls",
     "previous generation; 16 classes, incompatible with the v5 loader"),
    (f"{CROP}/CropGuard_Final/app/api/cropguard_model_v1_backup.pt", "v1",
     "earliest checkpoint"),
    (f"{CROP}/CropGuard_Final/app/api/cropguard_model_hybrid.pt", "hybrid",
     "no current code references this file"),
    (f"{CROP}/CropGuardOrganized/KaggleTrainingPipeline/v3_hybrid/student_best.pt", "v3-hybrid",
     "v3 hybrid training run"),
    # --- distillation teachers (no metrics recorded locally) ---
    (f"{RUNS}/teachers/efficientnet_b3_best.pt", "teacher-effnetb3", "distillation teacher"),
    (f"{RUNS}/teachers/efficientnet_b3_final.pt", "teacher-effnetb3-final", "distillation teacher"),
    (f"{RUNS}/teachers/swin_b_best.pt", "teacher-swinb", "distillation teacher"),
    (f"{RUNS}/teachers/convnext_b_best.pt", "teacher-convnextb", "distillation teacher"),
    (f"{RUNS}/student/student_final.pt", "distill-student", "distilled student"),
]

# md5 -> measured metrics (from metrics.json files authored by the real eval runs)
METRICS_BY_VERSION = {
    "v5": {"split": "test", "n_images": 1286, "cls_top1": 0.8527, "mAP@0.5": 0.5114,
           "mAP@0.5:0.95": 0.4311, "seg_mIoU": 0.8797, "sev_r2": -1.4091,
           "source": "app/api/metrics.json"},
    "v2-16cls": {"split": "test", "n_images": 4407, "cls_top1": 0.9514,
                 "mAP@0.5": 0.0203, "seg_mIoU": 0.4292, "sev_r2": 0.6316,
                 "source": "_old_v2/metrics.json"},
}


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def acc_tag(version, metrics):
    m = metrics.get(version)
    if not m:
        return "unscored"
    return f"cls{m['cls_top1']:.3f}_map{m['mAP@0.5']:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()

    seen, manifest, total = {}, [], 0
    for src, ver, note in SOURCES:
        if not os.path.exists(src):
            print(f"  MISSING  {src}")
            continue
        digest = md5(src)
        size = os.path.getsize(src)
        acc = acc_tag(ver, METRICS_BY_VERSION)
        name = f"cropguard_{ver}_{acc}.pt" if not ver.startswith(("teacher", "distill")) \
            else f"{ver}_{acc}.pt"

        if digest in seen:
            print(f"  DUP      {name}  (== {seen[digest]})")
            manifest.append({"file": seen[digest], "duplicate_of": src,
                             "md5": digest, "bytes": size, "version": ver})
            continue

        seen[digest] = name
        total += size
        manifest.append({
            "file": name, "version": ver, "source": src, "md5": digest,
            "bytes": size, "metrics": METRICS_BY_VERSION.get(ver), "note": note,
        })
        print(f"  {'WOULD COPY' if args.dry_run else 'COPY'} {name:46s} "
              f"{size/1e6:7.1f}MB  <- {src}")
        if not args.dry_run:
            shutil.copy2(src, os.path.join(args.out, name))

    uniq = len({m['md5'] for m in manifest})
    print(f"\n  unique checkpoints: {uniq} | total size: {total/1e6:.0f} MB")
    if args.dry_run:
        print("  (dry run -- nothing written)")
        return

    with open(os.path.join(args.out, "WEIGHTS_MANIFEST.json"), "w") as f:
        json.dump({"checkpoints": manifest}, f, indent=2)
    print(f"  wrote {os.path.join(args.out, 'WEIGHTS_MANIFEST.json')}")


if __name__ == "__main__":
    main()
