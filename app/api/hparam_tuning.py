#!/usr/bin/env python3
"""
hparam_tuning.py
================
Phase 3 Hyperparameter Tuning & Ablation Study for CropGuard + VascuDiff-Net.
Evaluates 4 configurations on a 25% subset over 12 epochs:
  - Config A: Baseline BiFPNLite (neck-mode=bifpn, pde-steps=0, lr=1e-4)
  - Config B: Linear Diffusion (init-m=1.0, lr=3e-4, subset=0.25)
  - Config C: ADPME Steps=2 (pde-steps=2, lr=3e-4, subset=0.25)
  - Config D: ADPME Steps=4 Golden (pde-steps=4, lr=3e-4, subset=0.25)
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="CropGuard VascuDiff Hyperparameter Tuning")
    parser.add_argument("--epochs", type=int, default=12, help="Number of tuning epochs per config")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size")
    parser.add_argument("--data-dir", type=str, default="./data", help="Data directory")
    parser.add_argument("--train-manifest", type=str, default=None, help="Train manifest")
    parser.add_argument("--val-manifest", type=str, default=None, help="Val manifest")
    parser.add_argument("--output-dir", type=str, default="./ablation_outputs", help="Output directory")
    parser.add_argument("--results-json", type=str, default="./ablation_results.json", help="Results JSON file")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    configs = {
        "A": {  # Baseline BiFPNLite
            "cmd": ["--neck-mode", "bifpn", "--lr", "1e-4", "--pde-steps", "0", "--epochs", str(args.epochs), "--subset-fraction", "0.25"]
        },
        "B": {  # Linear Diffusion (m=1.0)
            "cmd": ["--lr", "3e-4", "--init-m", "1.0", "--pde-steps", "4", "--epochs", str(args.epochs), "--subset-fraction", "0.25"]
        },
        "C": {  # ADPME Steps=2
            "cmd": ["--lr", "3e-4", "--pde-steps", "2", "--epochs", str(args.epochs), "--subset-fraction", "0.25"]
        },
        "D": {  # ADPME Steps=4 (Golden)
            "cmd": ["--lr", "3e-4", "--pde-steps", "4", "--epochs", str(args.epochs), "--subset-fraction", "0.25"]
        },
    }

    results = {}

    for name, config in configs.items():
        cmd = [
            sys.executable,
            "train_vascudiff.py",
            "--output-dir",
            args.output_dir,
            "--output-name",
            f"exp_{name}",
            "--batch-size",
            str(args.batch_size),
        ]
        if args.train_manifest and os.path.exists(args.train_manifest):
            cmd.extend(["--train-manifest", args.train_manifest])
        if args.val_manifest and os.path.exists(args.val_manifest):
            cmd.extend(["--val-manifest", args.val_manifest])
        if args.data_dir:
            cmd.extend(["--data-dir", args.data_dir])

        cmd.extend(config["cmd"])

        print(f"\n========================================================")
        print(f"Running config {name}...")
        print(f"Command: {' '.join(cmd)}")
        print(f"========================================================")

        result = subprocess.run(cmd, shell=False, capture_output=True, text=True)

        metrics = {}
        for line in result.stdout.split("\n"):
            if "mAP@0.5=" in line:
                try:
                    metrics["mAP"] = float(line.split("mAP@0.5=")[1].split()[0])
                except Exception:
                    pass
            if "mIoU=" in line:
                try:
                    metrics["mIoU"] = float(line.split("mIoU=")[1].split()[0])
                except Exception:
                    pass
            if "cls_acc=" in line:
                try:
                    metrics["cls_acc"] = float(line.split("cls_acc=")[1].split()[0])
                except Exception:
                    pass
            if "Train Loss:" in line and "Val Loss:" in line:
                try:
                    metrics["final_train_loss"] = float(line.split("Train Loss:")[1].split("|")[0].strip())
                    metrics["final_val_loss"] = float(line.split("Val Loss:")[1].split("|")[0].strip())
                except Exception:
                    pass

        # If metrics were not parsed (e.g. error or empty output), record defaults/status
        if not metrics:
            print(f"[WARN] Config {name} finished without parsed metrics. Stderr:\n{result.stderr[-400:]}")
            metrics = {"status": "error" if result.returncode != 0 else "complete", "returncode": result.returncode}

        results[f"config_{name}"] = metrics
        print(f"Config {name} results: {metrics}")

    # Save ablation table
    out_json = Path(args.results_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nAblation results successfully written to {out_json}")


if __name__ == "__main__":
    main()
