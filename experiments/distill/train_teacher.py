#!/usr/bin/env python3
"""Teacher model training and logit extraction for CropGuard Knowledge Distillation.

Architecture: EfficientNetV2-S (torchvision, ImageNet-1k pretrained weights).
Resolution: 320x320.
Strict Split Isolation Contract:
  - Teacher Training Data: Lab Train (683 pathology-labelled) + 591 Field Train (from split.csv, where split=='train').
  - Teacher Checkpoint Selection: Evaluated strictly on Lab Validation (151 images).
  - Embargoed: Field Validation (151 images) and Field Test (79 images) are strictly EXCLUDED
    from teacher training and teacher checkpoint selection to prevent validation leakage.
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

CLASSES = [
    "bacterial_spot", "early_blight", "healthy", "late_blight",
    "leaf_mold", "mosaic_virus", "septoria_leaf_spot", "yellow_leaf_curl_virus"
]
NC = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class ImageDataset(Dataset):
    def __init__(self, items, transform=None):
        """items: list of (path, label_idx, stem)"""
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label, stem = self.items[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label, stem


def build_teacher_datasets(lab_manifest_path, field_split_csv_path, field_image_dir):
    """Constructs training and validation lists with strict split isolation."""
    train_items = []
    val_items = []

    # 1. Load Lab Data (Corpus B)
    if os.path.exists(lab_manifest_path):
        with open(lab_manifest_path) as f:
            manifest = json.load(f)
        # Add lab train
        for item in manifest.get("train", []):
            if item.get("valid_label", True):
                train_items.append((item["image_path"], item["class_idx"], item["stem"]))
        # Add lab val (for teacher checkpoint selection)
        for item in manifest.get("val", []):
            if item.get("valid_label", True):
                val_items.append((item["image_path"], item["class_idx"], item["stem"]))

    # 2. Load Field Data (591 train images only from split.csv)
    field_train_count = 0
    field_val_count = 0
    with open(field_split_csv_path) as f:
        import csv
        reader = csv.DictReader(f)
        for row in reader:
            stem = row["file"]
            img_path = os.path.join(field_image_dir, row["class_name"], stem)
            if not os.path.exists(img_path):
                img_path = os.path.join(field_image_dir, stem)
            cls_idx = int(row["class_index"])
            
            # STRICT CHECK: Include ONLY rows where split == 'train'
            if row["split"] == "train":
                # Ensure image_0968 is never present
                assert "0968" not in stem, f"Leakage detected: {stem} in field train!"
                train_items.append((img_path, cls_idx, stem))
                field_train_count += 1
            elif row["split"] == "val":
                field_val_count += 1

    # Verify split counts
    print(f"[DATA INTEGRITY] Field train loaded: {field_train_count} (must be exactly 591)")
    print(f"[DATA INTEGRITY] Field val identified: {field_val_count} (strictly excluded from teacher)")
    assert field_train_count == 591, f"Expected 591 field train images, got {field_train_count}"
    assert field_val_count == 151, f"Expected 151 field val images, got {field_val_count}"

    # Verify 79 test set is nowhere in train or val items
    for _, _, stem in train_items + val_items:
        assert not stem.startswith("test_"), f"Test image detected in teacher dataset: {stem}"

    print(f"[DATA INTEGRITY] Total teacher training items: {len(train_items)}")
    print(f"[DATA INTEGRITY] Total teacher checkpoint-selection items (Lab val only): {len(val_items)}")

    return train_items, val_items


def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    acc = float((all_preds == all_targets).mean())
    f1s = []
    for c in range(NC):
        tp = int(((all_preds == c) & (all_targets == c)).sum())
        fp = int(((all_preds == c) & (all_targets != c)).sum())
        fn = int(((all_preds != c) & (all_targets == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    macro_f1 = float(np.mean(f1s))
    return acc, macro_f1


def extract_unaugmented_logits(model, train_items, device, out_path, img_size=320):
    """Computes teacher logits on un-augmented images and saves to dictionary."""
    model.eval()
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    dataset = ImageDataset(train_items, transform=eval_tf)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)

    logits_dict = {}
    print(f"Extracting un-augmented teacher logits for {len(train_items)} images...")
    with torch.no_grad():
        for imgs, _, stems in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            for stem, logit in zip(stems, logits.cpu()):
                logits_dict[stem] = logit

    torch.save(logits_dict, out_path)
    print(f"Saved {len(logits_dict)} teacher logits to {out_path}")
    return logits_dict


def main():
    parser = argparse.ArgumentParser(description="Train EfficientNetV2-S Teacher")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/teacher")
    parser.add_argument("--lab-manifest", type=str, default="/kaggle/input/cropguard-v7-diagnostics-input/manifest.json")
    parser.add_argument("--field-split-csv", type=str, default="/kaggle/input/cropguard-field-split/split.csv")
    parser.add_argument("--field-img-dir", type=str, default="/kaggle/input/cropguard-plantdoc-tomato-train")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Build model (EfficientNetV2-S, ImageNet-1k pretrained)
    model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, NC)
    model = model.to(device)

    # Dataset transforms
    train_tf = transforms.Compose([
        transforms.Resize((args.size, args.size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((args.size, args.size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_items, val_items = build_teacher_datasets(
        args.lab_manifest, args.field_split_csv, args.field_img_dir
    )

    train_loader = DataLoader(ImageDataset(train_items, transform=train_tf), batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(ImageDataset(val_items, transform=val_tf), batch_size=args.batch_size, shuffle=False, num_workers=2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_f1 = -1.0
    best_weights_path = os.path.join(args.out_dir, "teacher_best.pt")

    print(f"Starting teacher training for {args.epochs} epochs. Checkpoint selection strictly on Lab Val Macro-F1.")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, targets, _ in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        val_acc, val_f1 = evaluate(model, val_loader, device)
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {total_loss/len(train_loader):.4f} | Lab Val Acc: {val_acc:.4f} | Lab Val Macro-F1: {val_f1:.4f}")

        # Checkpoint selection: Lab Val Macro-F1 only
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_weights_path)
            print(f"  -> Saved new best teacher checkpoint (Lab Val Macro-F1: {val_f1:.4f})")

    # Load best checkpoint and extract un-augmented logits
    model.load_state_dict(torch.load(best_weights_path))
    logits_out_path = os.path.join(args.out_dir, "teacher_logits.pt")
    extract_unaugmented_logits(model, train_items, device, logits_out_path, img_size=args.size)

    metrics = {
        "teacher_architecture": "EfficientNetV2-S",
        "input_resolution": f"{args.size}x{args.size}",
        "best_lab_val_macro_f1": best_val_f1,
        "n_train_items": len(train_items),
        "n_field_train": 591,
        "n_lab_val_items": len(val_items),
        "field_val_in_teacher": False,
        "field_test_in_teacher": False,
    }
    with open(os.path.join(args.out_dir, "teacher_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
