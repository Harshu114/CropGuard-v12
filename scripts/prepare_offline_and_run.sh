#!/usr/bin/env bash
set -euo pipefail

REPO="/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final"
STAGING="/home/logichub/.cache/staging_harshuu114/cropguard-kd-code"
WEIGHTS_DIR="$STAGING/weights"
mkdir -p "$WEIGHTS_DIR"

echo "=== [1/6] Staging offline model weights ==="
# 1. FasterNet-T0 weights
SRC_FASTERNET="/home/logichub/.cache/huggingface/hub/models--timm--fasternet_t0.in1k/snapshots/a8c465730c7896ba51d860a6e384fad94e7cfb44/model.safetensors"
if [ -f "$SRC_FASTERNET" ]; then
    cp "$SRC_FASTERNET" "$WEIGHTS_DIR/fasternet_t0.safetensors"
    echo "Staged fasternet_t0.safetensors ($(ls -lh "$WEIGHTS_DIR/fasternet_t0.safetensors" | awk '{print $5}'))"
else
    echo "ERROR: Local fasternet weights not found at $SRC_FASTERNET"
    exit 1
fi

# 2. EfficientNetV2-S weights
EFF_URL="https://download.pytorch.org/models/efficientnet_v2_s-dd5fe13b.pth"
EFF_DEST="$WEIGHTS_DIR/efficientnet_v2_s-dd5fe13b.pth"
if [ ! -f "$EFF_DEST" ]; then
    echo "Downloading EfficientNetV2-S weights from PyTorch..."
    curl -sSL "$EFF_URL" -o "$EFF_DEST"
    echo "Downloaded efficientnet_v2_s-dd5fe13b.pth ($(ls -lh "$EFF_DEST" | awk '{print $5}'))"
else
    echo "EfficientNetV2-S weights already present ($(ls -lh "$EFF_DEST" | awk '{print $5}'))"
fi

echo "=== [2/6] Syncing updated code files into staging ==="
cp "$REPO/model/architecture/backbone.py" "$STAGING/architecture/backbone.py"
cp "$REPO/experiments/distill/train_teacher.py" "$STAGING/train_teacher.py"
cp "$REPO/experiments/distill/train_student_kd.py" "$STAGING/train_student_kd.py"
cp "$REPO/experiments/distill/train_teacher.py" "$REPO/experiments/distill/teacher/train_teacher.py"
cp "$REPO/experiments/distill/train_student_kd.py" "$REPO/experiments/distill/student/train_student_kd.py"

echo "=== [3/6] Uploading new version of harshuu114/cropguard-kd-code dataset ==="
TMPDIR=/home/logichub/.cache/tmp kaggle datasets version -p "$STAGING" -m "Bundle offline pretrained weights (fasternet_t0 + efficientnet_v2_s)" -r zip

echo "Waiting for dataset to reach 'ready' state..."
for i in {1..20}; do
    STATUS=$(kaggle datasets status harshuu114/cropguard-kd-code 2>/dev/null || true)
    echo "Dataset status: $STATUS"
    if echo "$STATUS" | grep -qi "ready"; then
        echo "Dataset is READY!"
        break
    fi
    sleep 6
done

echo "=== [4/6] Pushing 1-epoch Smoke Kernel ==="
kaggle kernels push -p "$REPO/experiments/distill/smoke"

echo "Waiting for smoke kernel to complete..."
for i in {1..30}; do
    KSTATUS=$(kaggle kernels status harshuu114/cropguard-kd-smoke 2>/dev/null || true)
    echo "Smoke kernel status: $KSTATUS"
    if echo "$KSTATUS" | grep -qi "complete"; then
        echo "SMOKE TEST PASSED (status: COMPLETE)!"
        break
    elif echo "$KSTATUS" | grep -qi "error"; then
        echo "SMOKE TEST FAILED! Downloading logs..."
        mkdir -p /home/logichub/.cache/staging_harshuu114/smoke_fail_log
        kaggle kernels output harshuu114/cropguard-kd-smoke -p /home/logichub/.cache/staging_harshuu114/smoke_fail_log
        tail -n 30 /home/logichub/.cache/staging_harshuu114/smoke_fail_log/cropguard-kd-smoke.log
        exit 1
    fi
    sleep 10
done

echo "=== [5/6] Pushing Teacher Kernel (Session 1) ==="
kaggle kernels push -p "$REPO/experiments/distill/teacher"
echo "Teacher kernel pushed successfully."

echo "=== [6/6] Pushing Student Baseline Kernel (Session 2, KD OFF) ==="
kaggle kernels push -p "$REPO/experiments/distill/student_baseline"
echo "Student Baseline kernel pushed successfully."

echo "=== CURRENT ACTIVE KERNELS ==="
kaggle kernels list --mine
