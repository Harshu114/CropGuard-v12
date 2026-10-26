#!/usr/bin/env python3
"""
scripts/check_accounts_readonly.py
Performs read-only quota and accelerator checks on:
1. ganrajlongadge
2. harshalnandeshwar
Restores and verifies harshuu114 active config at the end.
"""
import os
import sys
import shutil
import subprocess
import json

ACCOUNTS = {
    "ganrajlongadge": "/home/logichub/Downloads/kaggle.json",
    "harshalnandeshwar": "/home/logichub/.kaggle-harshal/kaggle.json"
}

def check_account(name, json_src):
    print(f"\n=======================================================")
    print(f"CHECKING ACCOUNT: {name}")
    print(f"=======================================================")
    
    tmp_dir = f"/tmp/kaggle_{name}"
    os.makedirs(tmp_dir, exist_ok=True)
    dest_json = os.path.join(tmp_dir, "kaggle.json")
    shutil.copy(json_src, dest_json)
    os.chmod(dest_json, 0o600)
    
    env = dict(os.environ)
    env["KAGGLE_CONFIG_DIR"] = tmp_dir
    # Remove any access token env vars
    env.pop("KAGGLE_ACCESS_TOKEN", None)
    
    # 1. Config view
    res = subprocess.run(["kaggle", "config", "view"], env=env, capture_output=True, text=True)
    print("Config view:")
    print(res.stdout.strip())
    
    # 2. Quota check
    res_q = subprocess.run(["kaggle", "quota"], env=env, capture_output=True, text=True)
    print("\nQuota:")
    print(res_q.stdout.strip() if res_q.returncode == 0 else f"ERR: {res_q.stderr.strip()}")
    
    # 3. Accelerator statistics via KaggleApi / kagglesdk
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest
    
    api = KaggleApi()
    # Ensure config path is tmp_dir
    api.config_path = tmp_dir
    try:
        api.authenticate()
        with api.build_kaggle_client() as kaggle:
            stats = kaggle.kernels.kernels_api_client.get_accelerator_quota_statistics(
                ApiGetAcceleratorQuotaStatisticsRequest()
            )
            print("\nAccelerator Statistics (via kagglesdk):")
            print(f"  Quota Refresh Time: {stats._quota_refresh_time}")
            print(f"  GPU Quota: {stats._gpu_quota}")
            print(f"  TPU Quota: {stats._tpu_quota}")
    except Exception as e:
        print(f"\nAccelerator Stats Error: {e}")
        
    # Clean up
    shutil.rmtree(tmp_dir, ignore_errors=True)

def main():
    for name, src in ACCOUNTS.items():
        check_account(name, src)
        
    print("\n=======================================================")
    print("VERIFYING ACTIVE DEFAULT CREDENTIALS (harshuu114)")
    print("=======================================================")
    # Run kaggle config view with standard environment
    clean_env = dict(os.environ)
    clean_env.pop("KAGGLE_CONFIG_DIR", None)
    res = subprocess.run(["kaggle", "config", "view"], env=clean_env, capture_output=True, text=True)
    print(res.stdout.strip())

if __name__ == "__main__":
    main()
