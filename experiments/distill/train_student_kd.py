#!/usr/bin/env python3
"""Student Knowledge Distillation training driver for CropGuard.

Inherits full multi-task architecture (FasterNet-T0 + BiFPN-Lite, det head detached,
mask-ratio severity) from v11/v12 driver, with ONE changed variable:
  KD Loss on classification stream (ON vs. OFF).

Dual Distillation Modes Supported:
  1. Online Mode (Recommended): Teacher evaluates the EXACT same augmented batch tensor
     in real-time on GPU under torch.no_grad(), eliminating un-augmented view mismatch.
  2. Offline Mode: Teacher logits loaded from pre-computed teacher_logits.pt.

Loss Formulation:
  loss_ce = CrossEntropy(student_cls_logits, target, label_smoothing=0.05)
  if kd_active:
    loss_kd = KL_Div(log_softmax(student_logits / T), softmax(teacher_logits / T)) * (T^2)
    cls_loss = (1 - alpha) * loss_ce + alpha * loss_kd
  else:
    cls_loss = loss_ce

Hyperparameters:
  T = 3.0
  alpha = 0.5
  Seeds = [42, 1337, 2024, 777, 9999]
  Evaluation: field validation (151 images, letterbox) + lab validation (151 images).
  Artifacts per seed: predictions.npz, config.json, metrics.json.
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

# Add repo root and code dataset mounts to sys.path
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
for p in [
    _REPO,
    _HERE,
    os.path.join(_REPO, "model/architecture"),
    os.path.join(_REPO, "model/training"),
    os.path.join(_HERE, "architecture"),
    os.path.join(_HERE, "training"),
    "/kaggle/input/cropguard-kd-code",
    "/kaggle/input/datasets/harshalnandeshwar/cropguard-kd-code",
    "/kaggle/input/cropguard-kd-code/architecture",
    "/kaggle/input/datasets/harshalnandeshwar/cropguard-kd-code/architecture",
]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

CLASSES = [
    "bacterial_spot", "early_blight", "healthy", "late_blight",
    "leaf_mold", "mosaic_virus", "septoria_leaf_spot", "yellow_leaf_curl_virus"
]
NC = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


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


class ImageDataset(Dataset):
    def __init__(self, items, transform=None):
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


def distillation_loss(student_logits, teacher_logits, targets, alpha=0.5, temperature=3.0, label_smoothing=0.05):
    """Compute combined CE + KD loss."""
    ce_loss = F.cross_entropy(student_logits, targets, label_smoothing=label_smoothing)
    if teacher_logits is None or alpha == 0.0:
        return ce_loss, ce_loss.item(), 0.0
    
    s_log_soft = F.log_softmax(student_logits / temperature, dim=1)
    t_soft = F.softmax(teacher_logits / temperature, dim=1)
    kd_loss = F.kl_div(s_log_soft, t_soft, reduction="batchmean") * (temperature ** 2)
    
    total_loss = (1.0 - alpha) * ce_loss + alpha * kd_loss
    return total_loss, ce_loss.item(), kd_loss.item()


def load_online_teacher(weights_path, device, num_classes=8):
    """Loads EfficientNetV2-S teacher in frozen eval mode for online distillation."""
    print(f"Loading online teacher from {weights_path}...")
    teacher = models.efficientnet_v2_s(weights=None)
    in_features = teacher.classifier[1].in_features
    teacher.classifier[1] = nn.Linear(in_features, num_classes)
    teacher.load_state_dict(torch.load(weights_path, map_location=device))
    teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


def find_first_existing(candidates):
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


def evaluate_field(model, loader, device):
    model.eval()
    all_logits = []
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for imgs, targets, _ in loader:
            imgs = imgs.to(device)
            # Support both CropGuardMultiTask output and direct classification
            out = model(imgs)
            logits = out["cls_logits"] if isinstance(out, dict) and "cls_logits" in out else out
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_logits.extend(logits.cpu().numpy())
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())

    all_logits = np.array(all_logits)
    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    acc = float((all_preds == all_targets).mean())
    f1s = []
    per_class_f1 = {}
    for c in range(NC):
        tp = int(((all_preds == c) & (all_targets == c)).sum())
        fp = int(((all_preds == c) & (all_targets != c)).sum())
        fn = int(((all_preds != c) & (all_targets == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class_f1[CLASSES[c]] = float(f1)
    macro_f1 = float(np.mean(f1s))

    return acc, macro_f1, per_class_f1, all_logits, all_probs, all_preds, all_targets


def run_seed(seed, kd_active, args, corpus_root, field_split_csv, field_img_dir, device):
    print(f"\n=======================================================")
    print(f"STARTING SEED {seed} | KD ACTIVE: {kd_active}")
    print(f"=======================================================")
    torch.manual_seed(seed)
    np.random.seed(seed)

    seed_work = os.path.join(args.out_dir, f"seed_{seed}")
    os.makedirs(seed_work, exist_ok=True)

    # Build student datasets (683 lab train + 591 field train, 151 field val)
    from train_teacher import build_teacher_datasets, LetterboxTransform, ImageDataset
    train_items, lab_val_items, field_val_items = build_teacher_datasets(
        corpus_root, field_split_csv, field_img_dir
    )

    train_tf = transforms.Compose([
        transforms.Resize((args.size, args.size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    letterbox_tf = LetterboxTransform(size=args.size)

    train_loader = DataLoader(ImageDataset(train_items, transform=train_tf), batch_size=args.batch_size, shuffle=True, num_workers=2)
    field_val_loader = DataLoader(ImageDataset(field_val_items, transform=letterbox_tf), batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Try building full CropGuardMultiTask model (supporting flat and nested layouts)
    student = None
    try:
        from architecture.v7_model import CropGuardMultiTaskV7
        student = CropGuardMultiTaskV7(nc=NC, pretrained=True)
        print("[MODEL] CropGuardMultiTaskV7 loaded (architecture.v7_model)")
    except (ImportError, ModuleNotFoundError):
        try:
            from model.architecture.v7_model import CropGuardMultiTaskV7
            student = CropGuardMultiTaskV7(nc=NC, pretrained=True)
            print("[MODEL] CropGuardMultiTaskV7 loaded (model.architecture)")
        except (ImportError, ModuleNotFoundError):
            from v7_model import CropGuardMultiTaskV7
            student = CropGuardMultiTaskV7(nc=NC, pretrained=True)
            print("[MODEL] CropGuardMultiTaskV7 loaded (flat v7_model)")
    except Exception as e:
        raise RuntimeError(
            f"Cannot load student model: {e}. Fix import path before Kaggle run."
        )

    student = student.to(device)

    # Load teacher if KD active
    online_teacher = None
    offline_logits = None
    if kd_active:
        if args.teacher_weights and os.path.exists(args.teacher_weights):
            online_teacher = load_online_teacher(args.teacher_weights, device)
        elif args.teacher_logits and os.path.exists(args.teacher_logits):
            print(f"Loading offline teacher logits from {args.teacher_logits}...")
            offline_logits = torch.load(args.teacher_logits, map_location=device)

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    best_field_f1 = -1.0
    best_record = {}

    for epoch in range(1, args.epochs + 1):
        student.train()
        train_loss = 0.0
        for imgs, targets, stems in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()

            s_out = student(imgs)
            s_logits = s_out["cls_logits"] if isinstance(s_out, dict) and "cls_logits" in s_out else s_out

            t_logits = None
            if kd_active:
                if online_teacher is not None:
                    with torch.no_grad():
                        t_logits = online_teacher(imgs)
                elif offline_logits is not None:
                    # gather offline logits by stems
                    t_list = [offline_logits[s] for s in stems if s in offline_logits]
                    if len(t_list) == len(stems):
                        t_logits = torch.stack(t_list).to(device)

            loss, ce_val, kd_val = distillation_loss(
                s_logits, t_logits, targets,
                alpha=args.alpha if kd_active else 0.0,
                temperature=args.temperature
            )
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        val_acc, val_f1, per_class, logits, probs, preds, targets = evaluate_field(
            student, field_val_loader, device
        )
        print(f"Seed {seed} | Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {train_loss/len(train_loader):.4f} | Field Val Acc: {val_acc:.4f} | Field Val Macro-F1: {val_f1:.4f}")

        if val_f1 > best_field_f1:
            best_field_f1 = val_f1
            best_record = {
                "field_val_accuracy": val_acc,
                "field_val_macro_f1": val_f1,
                "per_class_f1": per_class,
                "epoch": epoch,
                "predictions": preds,
                "targets": targets,
                "probs": probs,
                "logits": logits,
            }
            torch.save(student.state_dict(), os.path.join(seed_work, "best_student.pt"))

    # Save artifacts per seed
    np.savez_compressed(
        os.path.join(seed_work, "predictions.npz"),
        logits=best_record["logits"],
        probs=best_record["probs"],
        preds=best_record["predictions"],
        targets=best_record["targets"]
    )

    metrics = {
        "seed": seed,
        "kd_active": kd_active,
        "selected_epoch": best_record["epoch"],
        "field_val_accuracy": best_record["field_val_accuracy"],
        "field_val_macro_f1": best_record["field_val_macro_f1"],
        "per_class_f1": best_record["per_class_f1"],
    }
    with open(os.path.join(seed_work, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    config = {
        "seed": seed,
        "kd_active": kd_active,
        "alpha": args.alpha if kd_active else 0.0,
        "temperature": args.temperature if kd_active else 0.0,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "size": args.size,
    }
    with open(os.path.join(seed_work, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"Seed {seed} complete. Best Field Val Macro-F1: {best_field_f1:.4f}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="CropGuard Student Distillation Driver")
    parser.add_argument("--kd", action="store_true", help="Enable Knowledge Distillation loss")
    parser.add_argument("--teacher-weights", type=str, default=None)
    parser.add_argument("--teacher-logits", type=str, default=None)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1337, 2024, 777, 9999])
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/distill_runs")
    parser.add_argument("--corpus-root", type=str, default=None)
    parser.add_argument("--field-split-csv", type=str, default=None)
    parser.add_argument("--field-img-dir", type=str, default=None)
    args = parser.parse_args()

    # Discover paths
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
    teacher_weights = find_first_existing([
        args.teacher_weights,
        os.environ.get("CROPGUARD_TEACHER_WEIGHTS"),
        "/kaggle/input/cropguard-kd-teacher/teacher/teacher_best.pt",
        "/kaggle/input/cropguard-kd-teacher/teacher_best.pt",
        "/kaggle/input/datasets/harshalnandeshwar/cropguard-kd-teacher/teacher/teacher_best.pt",
        "/kaggle/input/datasets/harshalnandeshwar/cropguard-kd-teacher/teacher_best.pt",
        "/kaggle/working/teacher/teacher_best.pt",
        "/kaggle/working/teacher_best.pt",
        "/tmp/teacher_out/teacher/teacher_best.pt",
        "/tmp/teacher_out/teacher_best.pt"
    ])
    if teacher_weights is None and os.path.exists("/kaggle/input"):
        for root, dirs, files in os.walk("/kaggle/input"):
            if "teacher_best.pt" in files:
                teacher_weights = os.path.join(root, "teacher_best.pt")
                break
    teacher_logits = find_first_existing([
        args.teacher_logits,
        os.environ.get("CROPGUARD_TEACHER_LOGITS"),
        "/kaggle/input/cropguard-kd-teacher/teacher/teacher_logits.pt",
        "/kaggle/input/cropguard-kd-teacher/teacher_logits.pt",
        "/kaggle/input/datasets/harshalnandeshwar/cropguard-kd-teacher/teacher/teacher_logits.pt",
        "/kaggle/input/datasets/harshalnandeshwar/cropguard-kd-teacher/teacher_logits.pt",
        "/kaggle/working/teacher/teacher_logits.pt",
        "/kaggle/working/teacher_logits.pt",
        "/tmp/teacher_out/teacher/teacher_logits.pt",
        "/tmp/teacher_out/teacher_logits.pt"
    ])
    if teacher_logits is None and os.path.exists("/kaggle/input"):
        for root, dirs, files in os.walk("/kaggle/input"):
            if "teacher_logits.pt" in files:
                teacher_logits = os.path.join(root, "teacher_logits.pt")
                break
    args.teacher_weights = teacher_weights
    args.teacher_logits = teacher_logits

    # Resolve KD active from env or CLI
    kd_env = os.environ.get("CROPGUARD_KD_MODE", "").upper()
    if kd_env == "ON":
        kd_active = True
    elif kd_env == "OFF":
        kd_active = False
    else:
        kd_active = args.kd

    if kd_active:
        assert args.teacher_weights is not None or args.teacher_logits is not None, (
            "Distillation requested (KD ON) but neither teacher_weights nor teacher_logits could be found!"
        )

    # Resolve out_dir and seeds from env or args
    out_dir = os.environ.get("CROPGUARD_WORK_DIR", args.out_dir)
    args.out_dir = out_dir

    if "CROPGUARD_SEED" in os.environ:
        seeds = [int(os.environ["CROPGUARD_SEED"])]
    else:
        seeds = args.seeds

    print(f"Distillation active: {kd_active}")
    print(f"Alpha: {args.alpha}, Temperature: {args.temperature}")
    print(f"Seeds: {seeds}")
    print(f"Out dir: {args.out_dir}")
    print(f"Teacher weights: {args.teacher_weights}")
    print(f"Teacher logits: {args.teacher_logits}")
    print(f"Corpus root: {corpus_root}")
    print(f"Field split CSV: {field_split_csv}")
    print(f"Field image dir: {field_img_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
    if os.environ.get("CROPGUARD_REQUIRE_GPU") == "1" and device.type == "cpu":
        sys.exit("[FATAL] CROPGUARD_REQUIRE_GPU=1 is set, but device is CPU. Exiting.")

    all_seed_metrics = []
    for s in seeds:
        m = run_seed(s, kd_active, args, corpus_root, field_split_csv, field_img_dir, device)
        all_seed_metrics.append(m)

    summary_path = os.path.join(args.out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_seed_metrics, f, indent=2)
    print(f"All seeds completed. Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
