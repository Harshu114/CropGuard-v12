#!/usr/bin/env python3
"""
scripts/manage_kaggle_runs.py
Automated management and monitoring of distillation experiment kernels on Kaggle.
"""
import json
import os
import subprocess
import sys
import time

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
        return True, "Token successfully refreshed."
    except Exception as e:
        return False, f"Token refresh exception: {e}"

def run_cmd(cmd_list):
    res = subprocess.run(cmd_list, capture_output=True, text=True)
    return res.returncode, res.stdout.strip(), res.stderr.strip()

def get_quota():
    rc, out, err = run_cmd(["kaggle", "quota"])
    return out if rc == 0 else f"ERROR: {err}"

def get_kernel_status(slug):
    rc, out, err = run_cmd(["kaggle", "kernels", "status", slug])
    return out if rc == 0 else f"ERROR: {err}"

def main():
    print(f"=== Kaggle Experiment Manager at {time.strftime('%Y-%m-%d %H:%M:%S %Z')} ===")
    
    # 1. Token Refresh
    refreshed, msg = refresh_token()
    print(f"Token Refresh: {msg}")
    
    # 2. Quota Check
    quota = get_quota()
    print(f"Kaggle Quota:\n{quota}\n")
    
    # 3. Kernel Statuses
    kernels = [
        "harshuu114/cropguard-kd-teacher",
        "harshuu114/cropguard-kd-student-baseline",
        "harshuu114/cropguard-kd-student"
    ]
    statuses = {}
    for k in kernels:
        status = get_kernel_status(k)
        statuses[k] = status
        print(f"Kernel [{k}]: {status}")
        
    return statuses

if __name__ == "__main__":
    main()
