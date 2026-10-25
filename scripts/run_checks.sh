#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final"
cd "$REPO_DIR"

echo "=== 1. Git Status & Recent Log ==="
git status
git log -n 5 --oneline

echo -e "\n=== 2. Check v11 predictions.npz contents ==="
python3 - << 'EOF'
import os
import numpy as np

for seed in [42, 1337, 2024]:
    p = f"/home/logichub/.cache/cg_dl/r1out/runs/seed_{seed}/eval/predictions.npz"
    if os.path.exists(p):
        data = np.load(p, allow_pickle=True)
        print(f"Seed {seed} keys:", list(data.keys()))
        for k in data.keys():
            arr = data[k]
            if hasattr(arr, "shape"):
                print(f"  {k}: shape {arr.shape}, dtype {arr.dtype}")
            else:
                print(f"  {k}: type {type(arr)}")
        for key in ["filenames", "names", "files", "stems", "field_names", "field_preds", "plantdoc_preds"]:
            if key in data:
                print(f"  Found key '{key}': length {len(data[key])}")
    else:
        print(f"Seed {seed}: {p} not found")
EOF

echo -e "\n=== 3. Search for 742 and 472 in specified folders ==="
python3 - << 'EOF'
import os

target_dirs = [
    "/home/logichub/.cache/cg_dl/r1out",
    "/home/logichub/.cache/cg_dl/r12evals3",
    "/home/logichub/.cache/cg_dl/r12control",
    "/home/logichub/.cache/cg_dl/pd_field_splits",
    "/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final/kaggle",
    "/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final/docs",
]

max_bytes = 5 * 1024 * 1024

for td in target_dirs:
    if not os.path.exists(td):
        print(f"Directory not found: {td}")
        continue
    for root, dirs, files in os.walk(td):
        if ".git" in dirs:
            dirs.remove(".git")
        for fn in sorted(files):
            fp = os.path.join(root, fn)
            try:
                if os.path.getsize(fp) > max_bytes:
                    continue
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                matches = []
                if "742" in content:
                    matches.append("742")
                if "472" in content:
                    matches.append("472")
                if matches:
                    rel = os.path.relpath(fp, "/home/logichub")
                    print(f"[{','.join(matches)}] ~/{rel}")
                    for line_idx, line in enumerate(content.splitlines(), 1):
                        for m in matches:
                            if m in line:
                                print(f"    L{line_idx}: {line.strip()[:110]}")
            except Exception as e:
                pass
EOF
