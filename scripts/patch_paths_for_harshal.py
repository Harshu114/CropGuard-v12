#!/usr/bin/env python3
"""
scripts/patch_paths_for_harshal.py
Updates all script path discovery lists to prioritize harshalnandeshwar mounts.
"""
import os
import re

FILES = [
    "experiments/distill/train_teacher.py",
    "experiments/distill/train_student_kd.py",
    "experiments/distill/smoke/smoke_driver.py",
    "experiments/distill/teacher/train_teacher.py",
    "experiments/distill/student_kd/train_student_kd.py",
    "experiments/distill/student_kd/run_kd.py",
    "experiments/distill/student_baseline/run_baseline.py",
]

for rel_path in FILES:
    full_path = os.path.join("/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final", rel_path)
    if not os.path.exists(full_path):
        continue
    with open(full_path) as f:
        content = f.read()

    # Add harshalnandeshwar dataset paths right above harshuu114 dataset paths
    content = content.replace(
        '"/kaggle/input/datasets/harshuu114/',
        '"/kaggle/input/datasets/harshalnandeshwar/'
    )
    content = content.replace(
        '"/home/logichub/.cache/staging_harshuu114/',
        '"/home/logichub/.cache/staging_harshalnandeshwar/'
    )

    with open(full_path, "w") as f:
        f.write(content)
    print(f"Patched: {rel_path}")

print("Path patching completed.")
