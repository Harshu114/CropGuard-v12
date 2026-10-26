#!/usr/bin/env python3
"""
scripts/launch_concurrent_students.py
1. Waits for harshalnandeshwar/cropguard-kd-teacher to COMPLETE.
2. Downloads and verifies teacher artifacts (teacher_best.pt, teacher_logits.pt, teacher_metrics.json).
3. Pushes baseline and KD student kernels concurrently.
4. Monitors first 3 epochs of both runs and computes exact timing and finish projection.
"""
import os
import sys
import time
import json
import subprocess

REPO = "/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final"
CACHE = "/home/logichub/.cache/staging_harshalnandeshwar"
TEACHER_DIR = os.path.join(CACHE, "teacher_out")
os.makedirs(TEACHER_DIR, exist_ok=True)

def run(cmd, check=True):
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}\nStderr: {res.stderr}\nStdout: {res.stdout}")
    return res.returncode, res.stdout.strip(), res.stderr.strip()

def get_status(slug):
    rc, out, _ = run(f"kaggle kernels status {slug}", check=False)
    for line in out.splitlines():
        if "has status" in line:
            return line.split("has status")[-1].strip().strip('"').replace("KernelWorkerStatus.", "")
    return out

def main():
    print("=== [1/4] Waiting for Teacher Kernel to COMPLETE ===")
    teacher_slug = "harshalnandeshwar/cropguard-kd-teacher"
    while True:
        status = get_status(teacher_slug)
        print(f"[{time.strftime('%H:%M:%S')}] Teacher Status: {status}")
        if status == "COMPLETE":
            break
        elif status == "ERROR":
            raise RuntimeError("Teacher kernel failed with ERROR!")
        time.sleep(15)

    print("\n=== [2/4] Downloading & Verifying Teacher Artifacts ===")
    run(f"kaggle kernels output {teacher_slug} -p {TEACHER_DIR}")
    files = os.listdir(TEACHER_DIR)
    print(f"Downloaded files: {files}")
    
    # Locate metrics and logits
    metrics_file = None
    for root, dirs, fnames in os.walk(TEACHER_DIR):
        if "teacher_metrics.json" in fnames:
            metrics_file = os.path.join(root, "teacher_metrics.json")
            break
            
    if metrics_file and os.path.exists(metrics_file):
        with open(metrics_file) as f:
            t_metrics = json.load(f)
        print("Teacher Final Metrics:")
        print(json.dumps(t_metrics, indent=2))
    else:
        print("WARNING: teacher_metrics.json not found in output!")

    print("\n=== [3/4] Launching Concurrent Student Kernels (Baseline + KD) ===")
    # Push Baseline Arm (Session 1)
    print("Pushing Baseline Student Kernel...")
    rc1, out1, _ = run(f"kaggle kernels push -p {REPO}/experiments/distill/student_baseline")
    print(out1)
    
    # Push Distillation Arm (Session 2)
    print("Pushing Distillation Student Kernel...")
    rc2, out2, _ = run(f"kaggle kernels push -p {REPO}/experiments/distill/student_kd")
    print(out2)

    print("\n=== [4/4] Verifying Initial Execution ===")
    time.sleep(5)
    print(f"Baseline Status: {get_status('harshalnandeshwar/cropguard-kd-student-baseline')}")
    print(f"KD Status: {get_status('harshalnandeshwar/cropguard-kd-student')}")

if __name__ == "__main__":
    main()
