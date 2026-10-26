#!/usr/bin/env python3
"""1-Epoch Smoke Test for CropGuard Student (Baseline, Seed 1337).

Verifies:
1. dataset.py SHA-256 gate (ff0102ed...96db).
2. GPU availability and CUDA tensor execution (NvidiaTeslaT4).
3. Flat code dataset import: architecture.v7_model -> CropGuardMultiTaskV7.
4. Dataset loading from harshuu114 mounts.
5. Field validation evaluation loop (151 images, letterbox).
6. Output artifacts generation (predictions.npz, metrics.json, config.json).
"""

import os
import sys
import hashlib
import json
import time
import torch

EXPECTED_DATASET_SHA256 = "ff0102ed509d595abe08b79b8e1902fd6756cb7404f5efd102d1a507b90696db"

def find_first_existing(candidates):
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None

# Find code mount
code_root = find_first_existing([
    "/kaggle/input/cropguard-kd-code",
    "/kaggle/input/datasets/harshalnandeshwar/cropguard-kd-code",
    "/home/logichub/.cache/staging_harshalnandeshwar/cropguard-kd-code"
])
assert code_root is not None, "Code dataset not found!"
sys.path.insert(0, code_root)
sys.path.insert(0, os.path.join(code_root, "architecture"))
sys.path.insert(0, os.path.join(code_root, "training"))

# 1. SHA-256 Gate Check
dataset_py = os.path.join(code_root, "training", "dataset.py")
assert os.path.exists(dataset_py), f"dataset.py not found at {dataset_py}"
with open(dataset_py, "rb") as f:
    h = hashlib.sha256(f.read()).hexdigest()

print(f"[GATE] dataset.py SHA-256: {h}")
assert h == EXPECTED_DATASET_SHA256, f"SHA-256 MISMATCH! Expected {EXPECTED_DATASET_SHA256}, got {h}"
print("[GATE] SHA-256 Gate: PASS")

# 2. CUDA Check
cuda_ok = torch.cuda.is_available()
print(f"[DEVICE] CUDA available: {cuda_ok}")
if cuda_ok:
    print("Device: cuda")
    print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
else:
    print("Device: cpu")
    print("[DEVICE] WARNING: Running on CPU worker!")
    if os.environ.get("CROPGUARD_REQUIRE_GPU", "1") == "1":
        sys.exit("[FATAL] CROPGUARD_REQUIRE_GPU=1 is set, but CUDA is not available. Exiting.")

# 3. Import Check for CropGuardMultiTaskV7
from architecture.v7_model import CropGuardMultiTaskV7
test_model = CropGuardMultiTaskV7(nc=8, pretrained=False)
p_count = sum(p.numel() for p in test_model.parameters())
print(f"[MODEL CHECK] CropGuardMultiTaskV7 initialized successfully. Total params: {p_count}")
assert p_count == 2533254, f"Expected 2533254 params, got {p_count}"

# 4. Import and run 1 epoch on Seed 1337
from train_student_kd import run_seed
import argparse

parser = argparse.ArgumentParser()
args = parser.parse_args([])
args.epochs = 1
args.batch_size = 32
args.lr = 1e-3
args.size = 320
args.alpha = 0.0
args.temperature = 3.0
args.teacher_weights = None
args.teacher_logits = None
args.out_dir = "/kaggle/working/smoke_output"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

corpus_root = find_first_existing([
    "/kaggle/input/cropguard-benchmark-corpus",
    "/kaggle/input/datasets/harshalnandeshwar/cropguard-benchmark-corpus",
    "/home/logichub/.cache/staging_harshalnandeshwar/cropguard-benchmark-corpus",
    "/tmp/diag_dl/data"
])
field_split_csv = find_first_existing([
    "/kaggle/input/cropguard-field-split/split.csv",
    "/kaggle/input/datasets/harshalnandeshwar/cropguard-field-split/split.csv",
    "/home/logichub/.cache/staging_harshalnandeshwar/cropguard-field-split/split.csv",
    "artifacts/field_val_split_v1/split.csv"
])
field_img_dir = find_first_existing([
    "/kaggle/input/cropguard-plantdoc-tomato-train",
    "/kaggle/input/datasets/harshalnandeshwar/cropguard-plantdoc-tomato-train",
    "/home/logichub/.cache/staging_harshalnandeshwar/cropguard-plantdoc-tomato-train",
    "/tmp/pdtrain_dl"
])

print(f"[PATHS] corpus_root={corpus_root}")
print(f"[PATHS] field_split_csv={field_split_csv}")
print(f"[PATHS] field_img_dir={field_img_dir}")
assert corpus_root is not None, "Corpus root directory not found!"
assert field_split_csv is not None, "Field split CSV not found!"
assert field_img_dir is not None, "Field image directory not found!"

start_t = time.time()
metrics = run_seed(1337, kd_active=False, args=args,
                   corpus_root=corpus_root,
                   field_split_csv=field_split_csv,
                   field_img_dir=field_img_dir,
                   device=device)
elapsed = time.time() - start_t

print(f"\n=======================================================")
print(f"[SMOKE TEST RESULT] COMPLETED in {elapsed:.1f}s")
print(f"  Field Val Accuracy: {metrics['field_val_accuracy']:.4f}")
print(f"  Field Val Macro-F1: {metrics['field_val_macro_f1']:.4f}")
print(f"=======================================================")

# Verify artifacts exist
seed_dir = os.path.join(args.out_dir, "seed_1337")
assert os.path.exists(os.path.join(seed_dir, "predictions.npz")), "predictions.npz missing!"
assert os.path.exists(os.path.join(seed_dir, "metrics.json")), "metrics.json missing!"
assert os.path.exists(os.path.join(seed_dir, "config.json")), "config.json missing!"
print("[SMOKE ARTIFACTS] All output files verified successfully.")
