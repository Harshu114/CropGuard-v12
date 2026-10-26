#!/usr/bin/env python3
"""Teacher model training and logit extraction for CropGuard Knowledge Distillation.

Architecture: EfficientNetV2-S (torchvision, ImageNet-1k pretrained weights).
Resolution: 320x320.
Strict Split Isolation Contract:
  - Teacher Training Data: Lab Train (683 pathology-labelled) + 591 Field Train (from split.csv, where split=='train').
  - Teacher Checkpoint Selection: Evaluated strictly on Lab Validation (151 images).
  - Embargoed: Field Validation (151 images) and Field Test (79 images) are strictly EXCLUDED
    from teacher training and teacher checkpoint selection to prevent validation leakage.
  - Held-out Evaluation: At the conclusion of training, the selected best teacher model is
    evaluated on Field Validation (151 images, letterbox) to record teacher_field_val_macro_f1.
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


class LetterboxTransform:
    """Standard letterbox resize to target_size x target_size with border padding."""
    def __init__(self, size=320, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.size = size
        self.mean = mean
        self.std = std

    def __call__(self, img):
        w, h = img.size
        scale = min(self.size / w, self.size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        img_resized = img.resize((nw, nh), Image.BILINEAR)
        
        # Paste onto grey background (114, 114, 114)
        new_img = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        pad_x = (self.size - nw) // 2
        pad_y = (self.size - nh) // 2
        new_img.paste(img_resized, (pad_x, pad_y))
        
        # Normalize
        t = transforms.ToTensor()(new_img)
        t = transforms.Normalize(mean=self.mean, std=self.std)(t)
        return t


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


def build_teacher_datasets(corpus_root, field_split_csv_path, field_image_dir):
    """Constructs training, checkpoint-selection, and held-out validation lists."""
    train_items = []
    lab_val_items = []
    field_val_items = []

    # 1. Load Lab Data (Corpus B: 683 train, 151 val)
    for split, target_list in [("train", train_items), ("val", lab_val_items)]:
        idir = os.path.join(corpus_root, "images", split)
        ldir = os.path.join(corpus_root, "labels", split)
        if not (os.path.isdir(idir) and os.path.isdir(ldir)):
            # Check nested data/ subfolder
            idir = os.path.join(corpus_root, "data", "images", split)
            ldir = os.path.join(corpus_root, "data", "labels", split)
        assert os.path.isdir(idir), f"Lab image directory not found under {corpus_root}"
        assert os.path.isdir(ldir), f"Lab label directory not found under {corpus_root}"

        for fn in sorted(os.listdir(ldir)):
            if not fn.endswith(".txt"):
                continue
            stem = fn[:-4]
            img_path = None
            for ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                candidate = os.path.join(idir, stem + ext)
                if os.path.exists(candidate):
                    img_path = candidate
                    break
            if not img_path:
                continue

            classes = []
            with open(os.path.join(ldir, fn)) as f:
                for line in f:
                    p = line.split()
                    if len(p) >= 5:
                        try:
                            c = int(float(p[0]))
                            if 0 <= c < NC:
                                classes.append(c)
                        except ValueError:
                            pass
            if classes:
                cls_idx = int(np.bincount(classes, minlength=NC).argmax())
                target_list.append((img_path, cls_idx, stem))

    lab_train_count = len(train_items)
    lab_val_count = len(lab_val_items)
    print(f"[DATA INTEGRITY] Lab train loaded: {lab_train_count} (must be exactly 683)")
    print(f"[DATA INTEGRITY] Lab val loaded: {lab_val_count} (must be exactly 151)")
    assert lab_train_count == 683, f"Expected 683 lab train images, got {lab_train_count}"
    assert lab_val_count == 151, f"Expected 151 lab val images, got {lab_val_count}"

    # 2. Load Field Data (591 train images into train_items, 151 val into field_val_items)
    field_train_count = 0
    field_val_count = 0
    with open(field_split_csv_path) as f:
        import csv
        reader = csv.DictReader(f)
        for row in reader:
            stem = row["file"]
            cand_paths = [
                os.path.join(field_image_dir, "images", stem),
                os.path.join(field_image_dir, row["class_name"], stem),
                os.path.join(field_image_dir, stem)
            ]
            img_path = next((p for p in cand_paths if os.path.exists(p)), None)
            assert img_path is not None, f"Field image file not found: {stem}"
            cls_idx = int(row["class_index"])
            
            # STRICT CHECK: Include ONLY rows where split == 'train' in teacher training
            if row["split"] == "train":
                assert "0968" not in stem, f"Leakage detected: {stem} in field train!"
                train_items.append((img_path, cls_idx, stem))
                field_train_count += 1
            elif row["split"] == "val":
                field_val_items.append((img_path, cls_idx, stem))
                field_val_count += 1

    # Verify split counts
    print(f"[DATA INTEGRITY] Field train loaded: {field_train_count} (must be exactly 591)")
    print(f"[DATA INTEGRITY] Field val identified: {field_val_count} (strictly excluded from teacher training/selection)")
    assert field_train_count == 591, f"Expected 591 field train images, got {field_train_count}"
    assert field_val_count == 151, f"Expected 151 field val images, got {field_val_count}"

    # Verify 79 test set is nowhere in train or val items
    for _, _, stem in train_items + lab_val_items + field_val_items:
        assert not stem.startswith("test_"), f"Test image detected in teacher dataset: {stem}"

    print(f"[DATA INTEGRITY] Total teacher training items: {len(train_items)} (683 lab + 591 field)")
    print(f"[DATA INTEGRITY] Total teacher checkpoint-selection items (Lab val only): {len(lab_val_items)}")
    print(f"[DATA INTEGRITY] Total teacher held-out evaluation items (Field val only): {len(field_val_items)}")

    return train_items, lab_val_items, field_val_items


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


def find_first_existing(candidates):
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


def main():
    parser = argparse.ArgumentParser(description="Train EfficientNetV2-S Teacher")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/teacher")
    parser.add_argument("--corpus-root", type=str, default=None)
    parser.add_argument("--field-split-csv", type=str, default=None)
    parser.add_argument("--field-img-dir", type=str, default=None)
    args = parser.parse_args()

    # Discover roots
    corpus_root = find_first_existing([
        args.corpus_root,
        os.environ.get("CROPGUARD_CORPUS_ROOT"),
        "/kaggle/input/cropguard-benchmark-corpus",
        "/kaggle/input/datasets/harshalnandeshwar/cropguard-benchmark-corpus",
        "/kaggle/input/cropguard-v7-diagnostics-input",
        "/home/logichub/.cache/staging_harshalnandeshwar/cropguard-benchmark-corpus",
        "/tmp/diag_dl/data"
    ])
    field_split_csv = find_first_existing([
        args.field_split_csv,
        os.environ.get("CROPGUARD_SPLIT_CSV"),
        "/kaggle/input/cropguard-field-split/split.csv",
        "/kaggle/input/datasets/harshalnandeshwar/cropguard-field-split/split.csv",
        "/home/logichub/.cache/staging_harshalnandeshwar/cropguard-field-split/split.csv",
        "artifacts/field_val_split_v1/split.csv"
    ])
    field_img_dir = find_first_existing([
        args.field_img_dir,
        os.environ.get("CROPGUARD_PD_ROOT"),
        "/kaggle/input/cropguard-plantdoc-tomato-train",
        "/kaggle/input/datasets/harshalnandeshwar/cropguard-plantdoc-tomato-train",
        "/home/logichub/.cache/staging_harshalnandeshwar/cropguard-plantdoc-tomato-train",
        "/tmp/pdtrain_dl"
    ])

    print(f"[PATHS] corpus_root={corpus_root}")
    print(f"[PATHS] field_split_csv={field_split_csv}")
    print(f"[PATHS] field_img_dir={field_img_dir}")
    assert corpus_root is not None, "Corpus root directory not found!"
    assert field_split_csv is not None, "Field split CSV not found!"
    assert field_img_dir is not None, "Field image directory not found!"

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
    if os.environ.get("CROPGUARD_REQUIRE_GPU") == "1" and device.type == "cpu":
        sys.exit("[FATAL] CROPGUARD_REQUIRE_GPU=1 is set, but device is CPU. Exiting.")

    # Build model (EfficientNetV2-S, ImageNet-1k pretrained, offline-first)
    local_teacher_weights = find_first_existing([
        "/kaggle/input/cropguard-kd-code/weights/efficientnet_v2_s-dd5fe13b.pth",
        "/kaggle/input/datasets/harshalnandeshwar/cropguard-kd-code/weights/efficientnet_v2_s-dd5fe13b.pth",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights/efficientnet_v2_s-dd5fe13b.pth"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "../weights/efficientnet_v2_s-dd5fe13b.pth"),
        "/home/logichub/.cache/staging_harshalnandeshwar/cropguard-kd-code/weights/efficientnet_v2_s-dd5fe13b.pth"
    ])
    if local_teacher_weights and os.path.exists(local_teacher_weights):
        print(f"[TEACHER] Loading pretrained EfficientNetV2-S offline from {local_teacher_weights}...")
        model = models.efficientnet_v2_s(weights=None)
        state_dict = torch.load(local_teacher_weights, map_location="cpu")
        model.load_state_dict(state_dict)
    else:
        try:
            model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        except Exception as e:
            print(f"[TEACHER] Online weights download failed ({e}); falling back to uninitialized weights")
            model = models.efficientnet_v2_s(weights=None)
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
    letterbox_tf = LetterboxTransform(size=args.size)

    train_items, lab_val_items, field_val_items = build_teacher_datasets(
        corpus_root, field_split_csv, field_img_dir
    )

    train_loader = DataLoader(ImageDataset(train_items, transform=train_tf), batch_size=args.batch_size, shuffle=True, num_workers=2)
    lab_val_loader = DataLoader(ImageDataset(lab_val_items, transform=val_tf), batch_size=args.batch_size, shuffle=False, num_workers=2)
    field_val_loader = DataLoader(ImageDataset(field_val_items, transform=letterbox_tf), batch_size=args.batch_size, shuffle=False, num_workers=2)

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

        lab_acc, lab_f1 = evaluate(model, lab_val_loader, device)
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {total_loss/len(train_loader):.4f} | Lab Val Acc: {lab_acc:.4f} | Lab Val Macro-F1: {lab_f1:.4f}")

        # Checkpoint selection: Lab Val Macro-F1 only
        if lab_f1 > best_val_f1:
            best_val_f1 = lab_f1
            torch.save(model.state_dict(), best_weights_path)
            print(f"  -> Saved new best teacher checkpoint (Lab Val Macro-F1: {lab_f1:.4f})")

    # Load best checkpoint
    model.load_state_dict(torch.load(best_weights_path))

    # Evaluate best teacher on held-out Field Validation split (151 images, letterbox)
    print("Evaluating best teacher on held-out Field Validation split (151 images, letterbox)...")
    field_val_acc, field_val_f1 = evaluate(model, field_val_loader, device)
    print(f"[TEACHER FIELD-VAL BENCHMARK] Acc: {field_val_acc:.4f} | Macro-F1: {field_val_f1:.4f}")

    # Extract un-augmented logits for the training set
    logits_out_path = os.path.join(args.out_dir, "teacher_logits.pt")
    extract_unaugmented_logits(model, train_items, device, logits_out_path, img_size=args.size)

    metrics = {
        "teacher_architecture": "EfficientNetV2-S",
        "input_resolution": f"{args.size}x{args.size}",
        "best_lab_val_macro_f1": best_val_f1,
        "teacher_field_val_accuracy": field_val_acc,
        "teacher_field_val_macro_f1": field_val_f1,
        "n_train_items": len(train_items),
        "n_lab_train": 683,
        "n_field_train": 591,
        "n_lab_val": len(lab_val_items),
        "n_field_val": len(field_val_items),
        "field_val_in_teacher_training": False,
        "field_val_in_teacher_checkpoint_selection": False,
        "field_test_in_teacher": False,
    }
    metrics_path = os.path.join(args.out_dir, "teacher_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Wrote teacher metrics to {metrics_path}")


if __name__ == "__main__":
    main()
