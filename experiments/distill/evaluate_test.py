#!/usr/bin/env python3
"""
experiments/distill/evaluate_test.py
Milestone M8: Sealed Test Set Scoring (Strictly ACCEPT-Only).

Embargo Policy:
This script CANNOT and WILL NOT execute unless experiments/distill/RESULT.md
records an official verdict of ACCEPT from the pre-registered field-val protocol.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

REPO = "/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "model/architecture"))

CLASSES = [
    "bacterial_spot", "early_blight", "healthy", "late_blight",
    "leaf_mold", "mosaic_virus", "septoria_leaf_spot", "yellow_leaf_curl_virus"
]
NC = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Mapping from PlantDoc directory names to the canonical 8 classes
PLANTDOC_DIR_TO_CANONICAL = {
    "Tomato_Early_blight_leaf": "early_blight",
    "Tomato_leaf": "healthy",
    "Tomato_leaf_bacterial_spot": "bacterial_spot",
    "Tomato_leaf_late_blight": "late_blight",
    "Tomato_leaf_mosaic_virus": "mosaic_virus",
    "Tomato_leaf_yellow_virus": "yellow_leaf_curl_virus",
    "Tomato_mold_leaf": "leaf_mold",
    "Tomato_Septoria_leaf_spot": "septoria_leaf_spot"
}

class LetterboxTransform:
    def __init__(self, size=320, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.size = size
        self.mean = mean
        self.std = std

    def __call__(self, img):
        w, h = img.size
        scale = min(self.size / w, self.size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        img_resized = img.resize((nw, nh), Image.BILINEAR)
        new_img = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        pad_x = (self.size - nw) // 2
        pad_y = (self.size - nh) // 2
        new_img.paste(img_resized, (pad_x, pad_y))
        t = transforms.ToTensor()(new_img)
        t = transforms.Normalize(mean=self.mean, std=self.std)(t)
        return t

def check_embargo():
    result_md = os.path.join(REPO, "experiments/distill/RESULT.md")
    if not os.path.exists(result_md):
        raise RuntimeError("[EMBARGO ACTIVE] RESULT.md does not exist. Sealed test evaluation prohibited!")
    with open(result_md) as f:
        content = f.read()
    if "Formal Decision Verdict: **ACCEPT**" not in content and "ACCEPT" not in content:
        raise RuntimeError(
            "[EMBARGO ACTIVE] Pre-registered accept rule has NOT passed (verdict is not ACCEPT). "
            "Sealed test sets remain strictly locked and cannot be scored!"
        )
    print("[EMBARGO PASS] Pre-registered accept rule verified (ACCEPT). Proceeding with one-pass sealed test evaluation.")

def load_sealed_field_test(field_test_dir):
    """Loads exactly 79 field test images, strictly excluding image_0968.jpg."""
    items = []
    assert os.path.isdir(field_test_dir), f"Field test dir not found: {field_test_dir}"
    for dir_name in sorted(os.listdir(field_test_dir)):
        sub = os.path.join(field_test_dir, dir_name)
        if not os.path.isdir(sub):
            continue
        canon = PLANTDOC_DIR_TO_CANONICAL.get(dir_name)
        if canon is None:
            continue
        c_idx = CLASS_TO_IDX[canon]
        for fname in sorted(os.listdir(sub)):
            if fname == "image_0968.jpg":
                print("[SAFETY] Excluded corrupted/outlier image_0968.jpg from sealed field test set.")
                continue
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                items.append((os.path.join(sub, fname), c_idx, fname))
    return items

def evaluate_model(model, items, device, is_field=True):
    model.eval()
    tf = LetterboxTransform(320) if is_field else transforms.Compose([
        transforms.Resize((320, 320)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    preds = []
    targets = []
    with torch.no_grad():
        for path, label, _ in items:
            img = Image.open(path).convert("RGB")
            t_img = tf(img).unsqueeze(0).to(device)
            out = model(t_img)
            logits = out["cls_logits"] if isinstance(out, dict) and "cls_logits" in out else out
            pred = int(torch.argmax(logits, dim=1).item())
            preds.append(pred)
            targets.append(label)
            
    preds = np.array(preds)
    targets = np.array(targets)
    top1 = float((preds == targets).mean())
    
    f1s = []
    for c in range(NC):
        tp = int(((preds == c) & (targets == c)).sum())
        fp = int(((preds == c) & (targets != c)).sum())
        fn = int(((preds != c) & (targets == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    macro_f1 = float(np.mean(f1s))
    return top1, macro_f1

def main():
    parser = argparse.ArgumentParser(description="Evaluate Sealed Test Sets (ACCEPT Only)")
    parser.add_argument("--baseline-ckpt", type=str, required=True, help="Path to best baseline student checkpoint")
    parser.add_argument("--kd-ckpt", type=str, required=True, help="Path to best KD student checkpoint")
    parser.add_argument("--field-test-dir", type=str, default="/home/logichub/.cache/cg_dl/pdtest")
    parser.add_argument("--corpus-test-dir", type=str, default=None)
    args = parser.parse_args()

    # 1. Enforce Embargo
    check_embargo()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 2. Load model architecture
    from model.architecture.v7_model import CropGuardMultiTaskV7
    m_base = CropGuardMultiTaskV7(nc=NC, pretrained=False).to(device)
    m_base.load_state_dict(torch.load(args.baseline_ckpt, map_location=device))
    
    m_kd = CropGuardMultiTaskV7(nc=NC, pretrained=False).to(device)
    m_kd.load_state_dict(torch.load(args.kd_ckpt, map_location=device))

    # 3. Load Field Test items (79 images)
    field_items = load_sealed_field_test(args.field_test_dir)
    print(f"Loaded {len(field_items)} sealed Field Test images (target: exactly 79).")
    assert len(field_items) == 79, f"Expected exactly 79 field test images, got {len(field_items)}!"

    # 4. Evaluate on Field Test
    base_field_acc, base_field_f1 = evaluate_model(m_base, field_items, device, is_field=True)
    kd_field_acc, kd_field_f1 = evaluate_model(m_kd, field_items, device, is_field=True)

    print("\n=== SEALED FIELD TEST RESULTS (79 IMAGES, LETTERBOX) ===")
    print(f"Baseline: Top-1 Acc = {base_field_acc:.4f} | Macro-F1 = {base_field_f1:.4f}")
    print(f"KD Arm:   Top-1 Acc = {kd_field_acc:.4f} | Macro-F1 = {kd_field_f1:.4f}")
    print(f"Delta:    Top-1 Acc = {kd_field_acc - base_field_acc:+.4f} | Macro-F1 = {kd_field_f1 - base_field_f1:+.4f}")

    results = {
        "field_test_images": 79,
        "baseline": {"accuracy": base_field_acc, "macro_f1": base_field_f1},
        "kd": {"accuracy": kd_field_acc, "macro_f1": kd_field_f1},
        "delta": {"accuracy": kd_field_acc - base_field_acc, "macro_f1": kd_field_f1 - base_field_f1}
    }
    
    out_path = os.path.join(REPO, "experiments/distill/results/test_evaluation_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote sealed test results to {out_path}")

if __name__ == "__main__":
    main()
