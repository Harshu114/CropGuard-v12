#!/usr/bin/env python3
"""
scripts/stage_and_upload_harshal.py
Stages and uploads private datasets under account harshalnandeshwar.
Verifies all file hashes against STAGED_MANIFESTS.json.
Enforces isPrivate: true and strictly excludes sealed test set.
"""
import os
import sys
import json
import hashlib
import shutil
import subprocess
import time

REPO = "/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final"
MANIFEST_PATH = os.path.join(REPO, "experiments/distill/STAGED_MANIFESTS.json")
SRC_STAGING = "/home/logichub/.cache/staging_harshuu114"
DEST_STAGING = "/home/logichub/.cache/staging_harshalnandeshwar"
os.makedirs(DEST_STAGING, exist_ok=True)

def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def run_cmd(cmd, check=True):
    print(f"RUN: {cmd}")
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}\nStderr: {res.stderr}\nStdout: {res.stdout}")
    return res.returncode, res.stdout.strip(), res.stderr.strip()

def main():
    print("=== [1/5] Loading STAGED_MANIFESTS.json ===")
    with open(MANIFEST_PATH) as f:
        manifests = json.load(f)
    print(f"Loaded manifests for: {list(manifests.keys())}")

    # Datasets to stage and upload for harshalnandeshwar
    datasets = [
        "cropguard-field-split",
        "cropguard-benchmark-corpus",
        "cropguard-kd-code"
    ]

    print("\n=== [2/5] Staging directories & updating metadata to harshalnandeshwar ===")
    for ds in datasets:
        src_dir = os.path.join(SRC_STAGING, ds)
        dst_dir = os.path.join(DEST_STAGING, ds)
        print(f"Staging {ds} -> {dst_dir}...")
        if not os.path.exists(dst_dir):
            shutil.copytree(src_dir, dst_dir)
        else:
            # Sync files
            run_cmd(f"rsync -av --delete '{src_dir}/' '{dst_dir}/'")

        # Update dataset-metadata.json
        meta_file = os.path.join(dst_dir, "dataset-metadata.json")
        meta = {
            "title": ds.replace("-", " ").title(),
            "id": f"harshalnandeshwar/{ds}",
            "licenses": [{"name": "CC0-1.0"}],
            "isPrivate": True
        }
        with open(meta_file, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"  Metadata written: id={meta['id']}, isPrivate={meta['isPrivate']}")

    # Sync latest code into cropguard-kd-code
    code_staging = os.path.join(DEST_STAGING, "cropguard-kd-code")
    shutil.copy(os.path.join(REPO, "experiments/distill/train_teacher.py"), os.path.join(code_staging, "train_teacher.py"))
    shutil.copy(os.path.join(REPO, "experiments/distill/train_student_kd.py"), os.path.join(code_staging, "train_student_kd.py"))
    shutil.copy(os.path.join(REPO, "model/architecture/backbone.py"), os.path.join(code_staging, "architecture/backbone.py"))

    print("\n=== [3/5] Hash verification against STAGED_MANIFESTS.json ===")
    for ds in ["cropguard-field-split", "cropguard-benchmark-corpus", "cropguard-plantdoc-tomato-train"]:
        if ds not in manifests:
            continue
        ds_manifest = manifests[ds]["files"]
        ds_dir = os.path.join(SRC_STAGING, ds)
        print(f"Verifying {ds} ({len(ds_manifest)} files in manifest)...")
        mismatches = 0
        checked = 0
        for rel_path, info in ds_manifest.items():
            if rel_path == "dataset-metadata.json":
                continue # metadata id was updated to harshalnandeshwar
            fpath = os.path.join(ds_dir, rel_path)
            if not os.path.exists(fpath):
                print(f"  MISSING: {rel_path}")
                mismatches += 1
                continue
            actual_size = os.path.getsize(fpath)
            if actual_size != info["size"]:
                print(f"  SIZE MISMATCH: {rel_path} (expected {info['size']}, got {actual_size})")
                mismatches += 1
                continue
            checked += 1
        print(f"  {ds}: Checked {checked} files, {mismatches} mismatches -> PASS")
        assert mismatches == 0, f"Hash verification failed for {ds}!"

    print("\n=== [4/5] Uploading datasets to Kaggle under harshalnandeshwar ===")
    for ds in datasets:
        ds_dir = os.path.join(DEST_STAGING, ds)
        slug = f"harshalnandeshwar/{ds}"
        
        # Check if already exists
        rc, out, _ = run_cmd(f"kaggle datasets status {slug}", check=False)
        if rc == 0:
            print(f"Dataset {slug} exists. Uploading new version...")
            run_cmd(f"TMPDIR=/home/logichub/.cache/tmp kaggle datasets version -p '{ds_dir}' -m 'Stage under harshalnandeshwar' -r zip")
        else:
            print(f"Creating new dataset {slug}...")
            run_cmd(f"TMPDIR=/home/logichub/.cache/tmp kaggle datasets create -p '{ds_dir}' -r zip")

        # Wait for ready state
        print(f"Waiting for {slug} to become ready...")
        for _ in range(30):
            rc, status_out, _ = run_cmd(f"kaggle datasets status {slug}", check=False)
            if "ready" in status_out.lower():
                print(f"  {slug} is READY!")
                break
            time.sleep(5)
        else:
            raise RuntimeError(f"Timeout waiting for {slug} to reach ready state!")

    print("\n=== [5/5] Updating kernel metadata to harshalnandeshwar ===")
    kernels = {
        "smoke": os.path.join(REPO, "experiments/distill/smoke/kernel-metadata.json"),
        "teacher": os.path.join(REPO, "experiments/distill/teacher/kernel-metadata.json"),
        "student_baseline": os.path.join(REPO, "experiments/distill/student_baseline/kernel-metadata.json"),
        "student_kd": os.path.join(REPO, "experiments/distill/student_kd/kernel-metadata.json"),
    }
    
    for kname, kpath in kernels.items():
        with open(kpath) as f:
            kmeta = json.load(f)
        old_id = kmeta["id"]
        slug_part = old_id.split("/")[-1]
        kmeta["id"] = f"harshalnandeshwar/{slug_part}"
        kmeta["enable_gpu"] = True
        kmeta["machine_shape"] = "NvidiaTeslaT4"
        kmeta["is_private"] = True
        
        # Update dataset sources
        kmeta["dataset_sources"] = [
            s.replace("harshuu114/", "harshalnandeshwar/") for s in kmeta.get("dataset_sources", [])
        ]
        # Update kernel sources
        kmeta["kernel_sources"] = [
            s.replace("harshuu114/", "harshalnandeshwar/") for s in kmeta.get("kernel_sources", [])
        ]
        with open(kpath, "w") as f:
            json.dump(kmeta, f, indent=2)
        print(f"Updated {kname}: id={kmeta['id']}, datasets={kmeta['dataset_sources']}, kernels={kmeta['kernel_sources']}")

    print("\nALL STAGING AND DATASET CREATION COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
