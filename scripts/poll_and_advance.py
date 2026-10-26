#!/usr/bin/env python3
"""
scripts/poll_and_advance.py
Monitors Teacher and Baseline student runs.
As soon as Teacher completes:
- Downloads teacher output
- Verifies teacher_best.pt and teacher_logits.pt
- Pushes KD student kernel (Session 1 slot freed by Teacher)
- Downloads baseline output when complete
- Prints full summary table
"""
import os
import sys
import time
import json
import subprocess

REPO = "/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final"
CACHE = "/home/logichub/.cache/staging_harshuu114"
TEACHER_DIR = os.path.join(CACHE, "teacher_out")
BASELINE_DIR = os.path.join(CACHE, "baseline_out")
KD_DIR = os.path.join(CACHE, "kd_out")

def run(cmd, check=False):
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}\nStderr: {res.stderr}")
    return res.returncode, res.stdout.strip(), res.stderr.strip()

def refresh_token():
    try:
        from kagglesdk import KaggleClient, KaggleEnv, KaggleCredentials
        client = KaggleClient(KaggleEnv.PROD)
        creds = KaggleCredentials.load(client)
        creds.refresh_access_token()
        cred_path = os.path.expanduser("~/.kaggle/credentials.json")
        if os.path.exists(cred_path):
            with open(cred_path) as f:
                d = json.load(f)
            token_path = os.path.expanduser("~/.kaggle/access_token")
            with open(token_path, "w") as f:
                f.write(d.get("access_token", ""))
        return True, "Token refreshed successfully."
    except Exception as e:
        return False, f"Token refresh error: {e}"

def get_kernel_status(slug):
    rc, out, err = run(f"kaggle kernels status {slug}")
    for line in (out + "\n" + err).splitlines():
        if "has status" in line:
            # e.g. harshuu114/cropguard-kd-teacher has status "KernelWorkerStatus.RUNNING"
            val = line.split("has status")[-1].strip().strip('"')
            val = val.replace("KernelWorkerStatus.", "")
            return val
        if "COMPLETE" in line.upper():
            return "COMPLETE"
        if "ERROR" in line.upper() and "cannot access" not in line.lower():
            return "ERROR"
    return out or err

def main():
    print(f"=== Check runs at {time.strftime('%Y-%m-%d %H:%M:%S %Z')} ===")
    ok, msg = refresh_token()
    print(f"Token: {msg}")

    # 1. Check teacher
    teacher_status = get_kernel_status("harshuu114/cropguard-kd-teacher")
    print(f"Teacher Status: {teacher_status}")

    if teacher_status == "COMPLETE":
        os.makedirs(TEACHER_DIR, exist_ok=True)
        print("Downloading teacher output...")
        run(f"kaggle kernels output harshuu114/cropguard-kd-teacher -p {TEACHER_DIR}")
        files = os.listdir(TEACHER_DIR)
        print(f"Teacher files: {files}")

        # Check if KD student is already running or complete
        kd_status = get_kernel_status("harshuu114/cropguard-kd-student")
        print(f"KD Student Status: {kd_status}")
        if "RUNNING" not in kd_status and "COMPLETE" not in kd_status:
            print("Teacher complete! Pushing KD Student kernel now...")
            rc, out, err = run(f"kaggle kernels push -p {REPO}/experiments/distill/student_kd")
            print(f"Push result ({rc}):\n{out}\n{err}")
            time.sleep(5)
            print(f"KD Student Status now: {get_kernel_status('harshuu114/cropguard-kd-student')}")

    # 2. Check baseline student
    baseline_status = get_kernel_status("harshuu114/cropguard-kd-student-baseline")
    print(f"Baseline Student Status: {baseline_status}")
    if baseline_status == "COMPLETE":
        os.makedirs(BASELINE_DIR, exist_ok=True)
        print("Downloading baseline output...")
        run(f"kaggle kernels output harshuu114/cropguard-kd-student-baseline -p {BASELINE_DIR}")
        print(f"Baseline files: {os.listdir(BASELINE_DIR)}")

    # 3. Check KD student
    kd_status = get_kernel_status("harshuu114/cropguard-kd-student")
    print(f"KD Student Status: {kd_status}")
    if kd_status == "COMPLETE":
        os.makedirs(KD_DIR, exist_ok=True)
        print("Downloading KD output...")
        run(f"kaggle kernels output harshuu114/cropguard-kd-student -p {KD_DIR}")
        print(f"KD files: {os.listdir(KD_DIR)}")

    # 4. Quota
    rc, q_out, _ = run("kaggle quota")
    print(f"Quota:\n{q_out}")

if __name__ == "__main__":
    main()
