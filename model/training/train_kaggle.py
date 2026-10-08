import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import os
import json
from pathlib import Path
from tqdm import tqdm

# Import the model from our new modular structure
from model.architecture.backbone import Backbone
from model.architecture.neck import BiFPNLite
from model.architecture.heads import (
    DecoupledDetHead, ClassificationHead, LightHamLiteDecoder, SeverityHead, TaskAdapter
)

# ---------------------------------------------------------------- Dataset ----------------------------------------------------------------
class CropGuardDataset(Dataset):
    """
    Custom Dataset for Multi-Task CropGuard.
    Expects: images/, labels/ (YOLO), masks/, severity.csv
    """
    def __init__(self, root_dir, split="train", transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.images = sorted(list((self.root_dir / "images").glob("*.jpg")))

        # Load severity mapping
        self.severity_map = {}
        sev_file = self.root_dir / "severity.csv"
        if sev_file.exists():
            with open(sev_file, 'r') as f:
                for line in f:
                    img_id, score = line.strip().split(',')
                    self.severity_map[img_id] = float(score)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img_id = img_path.stem

        # 1. Load Image
        image = np.array(Image.open(img_path).convert("RGB"))

        # 2. Load Label (Classification & Detection)
        label_path = self.root_dir / "labels" / f"{img_id}.txt"
        label_data = []
        if label_path.exists():
            with open(label_path, 'r') as f:
                label_data = [line.strip().split() for line in f.readlines()]

        # 3. Load Mask (Segmentation)
        mask_path = self.root_dir / "masks" / f"{img_id}_mask.png"
        mask = np.zeros((320, 320), dtype=np.float32)
        if mask_path.exists():
            mask = np.array(Image.open(mask_path).convert("L")) / 255.0

        # 4. Load Severity
        severity = self.severity_map.get(img_id, 0.0)

        if self.transform:
            # transform must handle image and mask
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        return {
            "image": image,
            "label": torch.tensor(label_data, dtype=torch.float32),
            "mask": torch.tensor(mask, dtype=torch.float32).unsqueeze(0),
            "severity": torch.tensor([severity], dtype=torch.float32),
            "img_id": img_id
        }

# ---------------------------------------------------------------- Loss ----------------------------------------------------------------
class MultiTaskLoss(nn.Module):
    """
    Weighted combination of losses for the 4 tasks.
    """
    def __init__(self):
        super().__init__()
        self.cls_loss = nn.CrossEntropyLoss()
        self.seg_loss = nn.BCEWithLogitsLoss()
        self.sev_loss = nn.MSELoss()
        # Detection loss usually requires a complex YOLO-style implementation (e.g., Complete-IoU)
        # For the trainer, we'll use a placeholder MSE for boxes to keep it stable.
        self.box_loss = nn.MSELoss()

    def forward(self, preds, targets):
        # preds: dict from CropGuardMultiTask.forward
        # targets: dict from Dataset

        l_cls = self.cls_loss(preds["cls_logits"], targets["class"])
        l_seg = self.seg_loss(preds["seg_logits"], targets["mask"])
        l_sev = self.sev_loss(preds["sev_cont"], targets["severity"])

        # Combined Weighted Loss
        return 1.0 * l_cls + 2.0 * l_seg + 1.0 * l_sev

# ---------------------------------------------------------------- Trainer ----------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss = 0

    for batch in tqdm(loader, desc="Training"):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        sevs = batch["severity"].to(device)

        optimizer.zero_grad()

        with autocast(): # Mixed Precision
            preds = model(images, with_severity=True)
            loss = criterion(preds, {"mask": masks, "severity": sevs})

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)

def main():
    # Hyperparameters for Kaggle Free Tier
    BATCH_SIZE = 8
    EPOCHS = 50
    LR = 1e-4
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model, Optimizer, Scaler
    model = CropGuardMultiTask().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scaler = GradScaler()
    criterion = MultiTaskLoss()

    # Load Dataset (Example paths for Kaggle)
    train_dataset = CropGuardDataset(root_dir="/kaggle/input/cropguard-final/unified_dataset/train")
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    print(f"Starting training on {DEVICE}...")
    for epoch in range(EPOCHS):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, DEVICE)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {loss:.4f}")

        # Save Checkpoint
        torch.save(model.state_dict(), f"cropguard_epoch_{epoch+1}.pt")

if __name__ == "__main__":
    main()
