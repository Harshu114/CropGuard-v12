#!/usr/bin/env python3
"""CropGuard Student: Distillation Arm (KD ON) Runner across 5 seeds.

Follows the v12-seeds.py pattern using environment variables and fresh subprocesses.
Seeds: 42, 1337, 2024, 777, 9999.
Distillation loss active: tau = 3.0, alpha = 0.5.
"""
import os
import sys
import subprocess
import json
import time

SEEDS = [42, 1337, 2024, 777, 9999]
WORK_ROOT = "/kaggle/working/kd"
os.makedirs(WORK_ROOT, exist_ok=True)

driver = None
for p in [
    os.path.join(os.path.dirname(__file__), "train_student_kd.py"),
    "/kaggle/input/cropguard-kd-code/train_student_kd.py",
    "/kaggle/input/datasets/harshalnandeshwar/cropguard-kd-code/train_student_kd.py",
    "/kaggle/working/train_student_kd.py",
    "experiments/distill/train_student_kd.py",
]:
    if os.path.exists(p):
        driver = p
        break

assert driver is not None, "train_student_kd.py not found!"

print(f"[DISTILL RUNNER] Starting Distillation Arm (KD ON, tau=3.0, alpha=0.5) across seeds: {SEEDS}", flush=True)
print(f"[DISTILL RUNNER] Using driver: {driver}", flush=True)

results = []
t_start = time.time()
for seed in SEEDS:
    seed_work = os.path.join(WORK_ROOT, f"seed_{seed}")
    os.makedirs(seed_work, exist_ok=True)
    env = dict(os.environ)
    env["CROPGUARD_KD_MODE"] = "ON"
    env["CROPGUARD_SEED"] = str(seed)
    env["CROPGUARD_WORK_DIR"] = seed_work
    env["CROPGUARD_REQUIRE_GPU"] = "1"

    print(f"\n[DISTILL] === Starting Seed {seed} ===", flush=True)
    t0 = time.time()
    rc = subprocess.call([
        sys.executable, driver,
        "--kd",
        "--epochs", "120",
        "--alpha", "0.5",
        "--temperature", "3.0"
    ], env=env)
    elapsed_m = (time.time() - t0) / 60.0
    print(f"[DISTILL] Seed {seed} exited with code {rc} in {elapsed_m:.1f} min", flush=True)

    rec = {"seed": seed, "returncode": rc, "minutes": round(elapsed_m, 2), "kd_active": True}
    metrics_file = os.path.join(seed_work, "metrics.json")
    if os.path.exists(metrics_file):
        with open(metrics_file) as f:
            rec["metrics"] = json.load(f)
    results.append(rec)

total_min = (time.time() - t_start) / 60.0
summary_file = "/kaggle/working/kd_summary.json"
with open(summary_file, "w") as f:
    json.dump({"arm": "kd", "total_minutes": round(total_min, 2), "seeds": results}, f, indent=2)

print(f"\n[DISTILL RUNNER] COMPLETED all 5 seeds in {total_min:.1f} min. Summary written to {summary_file}", flush=True)
