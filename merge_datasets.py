#!/usr/bin/env python3
"""
merge_datasets.py
=================
Unifies PlantVillage, PlantDoc, and PlantSeg into canonical train/val JSONL manifests
for the CropGuard + VascuDiff-Net multi-task training pipeline.

Inputs (default local paths):
  - PlantVillage : /home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/data/plantvillage/
  - PlantDoc     : /home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/data/plantdoc_det/
  - PlantSeg     : /home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/data/plantseg/

Outputs:
  - /home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/data/train_manifest.jsonl
  - /home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/data/val_manifest.jsonl
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None


# =============================================================================
# 1. CANONICAL 10-CLASS TOMATO TAXONOMY
# =============================================================================

CANONICAL_CLASSES: Dict[int, str] = {
    0: "healthy",
    1: "early_blight",
    2: "late_blight",
    3: "bacterial_spot",
    4: "septoria_leaf_spot",
    5: "leaf_mold",
    6: "target_spot",
    7: "spider_mites",
    8: "yellow_leaf_curl_virus",
    9: "mosaic_virus",
}

# PlantVillage folder names -> Canonical class ID (all 10 classes present)
PLANTVILLAGE_CLASS_MAP: Dict[str, int] = {
    "Tomato___healthy": 0,
    "Tomato___Early_blight": 1,
    "Tomato___Late_blight": 2,
    "Tomato___Bacterial_spot": 3,
    "Tomato___Septoria_leaf_spot": 4,
    "Tomato___Leaf_Mold": 5,
    "Tomato___Target_Spot": 6,
    "Tomato___Spider_mites Two-spotted_spider_mite": 7,
    "Tomato___Spider_mites_Two-spotted_spider_mite": 7,
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": 8,
    "Tomato___Tomato_mosaic_virus": 9,
}

# PlantDoc CSV/XML class strings -> Canonical class ID
# Note: "Target Spot" (ID 6) does not exist in PlantDoc;
#       "Tomato two spotted spider mites leaf" (ID 7) has only 2 train images.
PLANTDOC_CLASS_MAP: Dict[str, int] = {
    "tomato leaf": 0,
    "tomato early blight leaf": 1,
    "tomato leaf late blight": 2,
    "tomato leaf bacterial spot": 3,
    "tomato septoria leaf spot": 4,
    "tomato mold leaf": 5,
    "tomato two spotted spider mites leaf": 7,
    "tomato leaf yellow virus": 8,
    "tomato leaf mosaic virus": 9,
}

# PlantSeg class strings / normalized tokens -> Canonical class ID
PLANTSEG_CLASS_MAP: Dict[str, int] = {
    "tomato_healthy": 0,
    "tomato healthy": 0,
    "tomato_early_blight": 1,
    "tomato early blight": 1,
    "tomato_late_blight": 2,
    "tomato late blight": 2,
    "tomato_bacterial_spot": 3,
    "tomato bacterial spot": 3,
    "tomato_septoria_leaf_spot": 4,
    "tomato septoria leaf spot": 4,
    "tomato_leaf_mold": 5,
    "tomato leaf mold": 5,
    "tomato_target_spot": 6,
    "tomato target spot": 6,
    "tomato_spider_mites": 7,
    "tomato spider mites": 7,
    "tomato two spotted spider mite": 7,
    "tomato_yellow_leaf_curl_virus": 8,
    "tomato yellow leaf curl virus": 8,
    "tomato_mosaic_virus": 9,
    "tomato mosaic virus": 9,
}

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# =============================================================================
# 2. IMAGE, MASK, BOUNDING BOX & SEVERITY UTILITIES
# =============================================================================


def safe_open_rgb(path: Path) -> Optional[Image.Image]:
    """Safely opens and verifies an RGB image, returning None if missing or corrupt."""
    if not path.is_file():
        return None
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            return img.convert("RGB")
    except Exception as exc:
        print(f"[WARN] Corrupt or unreadable image skipped ({path}): {exc}", file=sys.stderr)
        return None


def safe_open_mask(path: Path) -> Optional[np.ndarray]:
    """Safely opens an annotation mask as a 2D uint8 numpy array."""
    if not path.is_file():
        return None
    try:
        with Image.open(path) as img:
            arr = np.array(img)
        if arr.ndim == 3:
            # Convert RGB/RGBA annotation mask to single-channel foreground mask
            arr = np.any(arr[:, :, :3] > 0, axis=-1).astype(np.uint8) * 255
        else:
            arr = (arr > 0).astype(np.uint8) * 255
        return arr
    except Exception as exc:
        print(f"[WARN] Corrupt or unreadable mask skipped ({path}): {exc}", file=sys.stderr)
        return None


def compute_severity_bin(lesion_ratio: float, cls_label: int) -> int:
    """
    Maps continuous lesion_ratio in [0.0, 1.0] to 4-bin Horsfall-Barratt ordinal severity:
      0 : Healthy / trace (< 1% area)
      1 : Mild (1% - 10% area)
      2 : Moderate (10% - 25% area)
      3 : Severe (>= 25% area)
    """
    if cls_label == 0 or lesion_ratio < 0.01:
        return 0
    if lesion_ratio < 0.10:
        return 1
    if lesion_ratio < 0.25:
        return 2
    return 3


def extract_boxes_from_binary_mask(
    mask_u8: np.ndarray,
    min_area: int = 36,
    fallback_full_box: Optional[List[float]] = None,
) -> List[List[float]]:
    """
    Extracts normalized [cx, cy, w, h] bounding boxes from connected components
    of a binary uint8 mask (values > 0).
    """
    h, w = mask_u8.shape[:2]
    if h == 0 or w == 0:
        return [fallback_full_box] if fallback_full_box else []

    bin_mask = (mask_u8 > 0).astype(np.uint8)
    if int(bin_mask.sum()) < min_area:
        return [fallback_full_box] if fallback_full_box else []

    boxes: List[List[float]] = []

    if cv2 is not None:
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
        for idx in range(1, num_labels):
            x, y, bw, bh, area = stats[idx]
            if int(area) < min_area:
                continue
            cx = round(float(np.clip((x + 0.5 * bw) / w, 0.0, 1.0)), 4)
            cy = round(float(np.clip((y + 0.5 * bh) / h, 0.0, 1.0)), 4)
            nw = round(float(np.clip(bw / w, 1e-4, 1.0)), 4)
            nh = round(float(np.clip(bh / h, 1e-4, 1.0)), 4)
            boxes.append([cx, cy, nw, nh])
    else:
        ys, xs = np.nonzero(bin_mask)
        if ys.size >= min_area:
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            cx = round(float(np.clip(0.5 * (x0 + x1) / w, 0.0, 1.0)), 4)
            cy = round(float(np.clip(0.5 * (y0 + y1) / h, 0.0, 1.0)), 4)
            nw = round(float(np.clip((x1 - x0) / w, 1e-4, 1.0)), 4)
            nh = round(float(np.clip((y1 - y0) / h, 1e-4, 1.0)), 4)
            boxes.append([cx, cy, nw, nh])

    if not boxes and fallback_full_box is not None:
        boxes.append(fallback_full_box)
    return boxes


def derive_plantvillage_leaf_and_lesion_masks(
    rgb_img: Image.Image,
    seg_rgb_img: Optional[Image.Image],
    cls_label: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Derives binary leaf_mask (0 or 255) and lesion_mask (0 or 255) for PlantVillage:
      1. leaf_mask is extracted from raw/segmented/ non-black pixels (luminance > 12).
         If raw/segmented pair is missing, falls back to Otsu/saturation foreground mask.
      2. lesion_mask is extracted inside leaf_mask via CIE-LAB color thresholding:
         necrotic/chlorotic pixels exhibit elevated a* (red-brown shift from green)
         or depressed L* (dark necrotic core) or high yellow-chlorosis b* with low greenness.
    """
    rgb_np = np.array(rgb_img, dtype=np.uint8)
    h, w = rgb_np.shape[:2]

    if seg_rgb_img is not None:
        if seg_rgb_img.size != (w, h):
            seg_rgb_img = seg_rgb_img.resize((w, h), resample=Image.BILINEAR)
        seg_np = np.array(seg_rgb_img, dtype=np.uint8)
        leaf_bool = seg_np.max(axis=-1) > 12
    else:
        # Fallback foreground leaf segmentation if raw/segmented pair is absent
        r, g, b = rgb_np[:, :, 0].astype(np.float32), rgb_np[:, :, 1].astype(np.float32), rgb_np[:, :, 2].astype(np.float32)
        exg = 2.0 * g - r - b
        leaf_bool = (exg > -15.0) & (rgb_np.max(axis=-1) > 25)

    if cv2 is not None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        leaf_u8 = cv2.morphologyEx(
            (leaf_bool.astype(np.uint8) * 255), cv2.MORPH_CLOSE, kernel
        )
        leaf_bool = leaf_u8 > 0
    else:
        leaf_u8 = leaf_bool.astype(np.uint8) * 255

    leaf_area = int(leaf_bool.sum())
    if leaf_area == 0:
        leaf_bool = np.ones((h, w), dtype=bool)
        leaf_u8 = np.full((h, w), 255, dtype=np.uint8)
        leaf_area = h * w

    # Healthy leaves (cls_label == 0) have zero lesion pixels
    if cls_label == 0:
        lesion_u8 = np.zeros((h, w), dtype=np.uint8)
        return leaf_u8, lesion_u8, 0.0

    if cv2 is not None:
        lab = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    else:
        # Approximate CIE-LAB channels from RGB when OpenCV is unavailable
        r_f = rgb_np[:, :, 0].astype(np.float32)
        g_f = rgb_np[:, :, 1].astype(np.float32)
        b_f = rgb_np[:, :, 2].astype(np.float32)
        l_ch = 0.299 * r_f + 0.587 * g_f + 0.114 * b_f
        a_ch = 128.0 + 0.5 * (r_f - g_f)
        b_ch = 128.0 + 0.25 * (r_f + g_f - 2.0 * b_f)

    leaf_a = a_ch[leaf_bool]
    leaf_l = l_ch[leaf_bool]
    leaf_b = b_ch[leaf_bool]

    mean_a, std_a = float(leaf_a.mean()), float(leaf_a.std() + 1e-5)
    mean_l, std_l = float(leaf_l.mean()), float(leaf_l.std() + 1e-5)
    mean_b, std_b = float(leaf_b.mean()), float(leaf_b.std() + 1e-5)

    # Necrotic brown/black spots (elevated a* or dark L*) + chlorotic yellow halos (elevated b* + a*)
    necrotic = (a_ch > max(126.0, mean_a + 1.15 * std_a)) | (l_ch < max(35.0, mean_l - 1.65 * std_l))
    chlorotic = (b_ch > mean_b + 1.25 * std_b) & (a_ch > mean_a + 0.35 * std_a)
    lesion_bool = leaf_bool & (necrotic | chlorotic)

    # Ensure systemic viral / mold classes capture subtle chlorotic mottling if threshold is too strict
    if int(lesion_bool.sum()) < max(16, int(0.005 * leaf_area)):
        a_thresh = float(np.percentile(leaf_a, 88.0))
        lesion_bool = leaf_bool & (a_ch >= a_thresh)

    lesion_u8 = (lesion_bool.astype(np.uint8)) * 255
    if cv2 is not None:
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        lesion_u8 = cv2.morphologyEx(lesion_u8, cv2.MORPH_OPEN, k3)
        if int((lesion_u8 > 0).sum()) == 0:
            lesion_u8 = (lesion_bool.astype(np.uint8)) * 255

    lesion_pixels = int((lesion_u8 > 0).sum())
    lesion_ratio = float(np.clip(lesion_pixels / float(max(1, leaf_area)), 0.0, 1.0))
    return leaf_u8, lesion_u8, round(lesion_ratio, 4)


def rel_path_str(path: Path, data_root: Path) -> str:
    """Returns POSIX relative path from data_root if possible, else POSIX path."""
    try:
        return path.resolve().relative_to(data_root.resolve()).as_posix()
    except Exception:
        return path.as_posix()


# =============================================================================
# 3. SOURCE 1: PLANTVILLAGE PROCESSOR (85% Train / 15% Val Stratified)
# =============================================================================


def locate_plantvillage_dirs(pv_root: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """Finds raw/color and raw/segmented directories inside plantvillage root."""
    candidates = [
        (pv_root / "raw" / "color", pv_root / "raw" / "segmented"),
        (pv_root / "PlantVillage-Dataset" / "raw" / "color", pv_root / "PlantVillage-Dataset" / "raw" / "segmented"),
        (pv_root / "color", pv_root / "segmented"),
    ]
    for color_dir, seg_dir in candidates:
        if color_dir.is_dir():
            return color_dir, (seg_dir if seg_dir.is_dir() else None)

    # Search up to depth 3 for a folder containing Tomato___* subdirectories
    for sub in pv_root.rglob("Tomato___healthy"):
        if sub.is_dir() and "segmented" not in sub.parent.name.lower():
            color_dir = sub.parent
            seg_candidate = color_dir.parent / "segmented"
            return color_dir, (seg_candidate if seg_candidate.is_dir() else None)

    return None, None


def process_plantvillage(
    pv_root: Path,
    data_root: Path,
    derived_mask_root: Path,
    train_ratio: float = 0.85,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    color_root, seg_root = locate_plantvillage_dirs(pv_root)
    if color_root is None:
        print(f"[WARN] PlantVillage color directory not found under {pv_root}. Skipping PlantVillage.")
        return [], []

    print(f"[INFO] Processing PlantVillage from: {color_root} (segmented: {seg_root})")
    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []

    leaf_out_root = derived_mask_root / "plantvillage" / "leaf_masks"
    lesion_out_root = derived_mask_root / "plantvillage" / "lesion_masks"
    leaf_out_root.mkdir(parents=True, exist_ok=True)
    lesion_out_root.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)

    for folder_name, cls_id in sorted(PLANTVILLAGE_CLASS_MAP.items(), key=lambda x: x[0]):
        cls_dir = color_root / folder_name
        if not cls_dir.is_dir():
            continue

        img_files = sorted(
            p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS
        )
        if not img_files:
            continue

        # Index segmented folder by normalized stem for fast lookup
        seg_lookup: Dict[str, Path] = {}
        if seg_root is not None and (seg_root / folder_name).is_dir():
            for sp in (seg_root / folder_name).iterdir():
                if sp.is_file() and sp.suffix.lower() in VALID_IMAGE_EXTS:
                    clean_stem = sp.stem.lower().replace("_final_masked", "")
                    seg_lookup[clean_stem] = sp
                    seg_lookup[sp.stem.lower()] = sp

        # Deterministic stratified 85/15 shuffle per class
        shuffled = list(img_files)
        rng.shuffle(shuffled)
        n_train = int(round(len(shuffled) * train_ratio))
        n_train = max(1, min(len(shuffled) - 1, n_train)) if len(shuffled) > 1 else len(shuffled)

        cls_slug = CANONICAL_CLASSES[cls_id]
        print(
            f"  [PlantVillage] Class {cls_id} ({cls_slug:22s}): {len(shuffled):5d} images "
            f"-> {n_train:5d} train / {len(shuffled) - n_train:4d} val"
        )

        for idx, img_path in enumerate(shuffled):
            split = "train" if idx < n_train else "val"
            rgb_img = safe_open_rgb(img_path)
            if rgb_img is None:
                continue

            w, h = rgb_img.size
            stem_key = img_path.stem.lower()
            seg_path = seg_lookup.get(stem_key)
            seg_img = safe_open_rgb(seg_path) if seg_path is not None else None

            leaf_u8, lesion_u8, lesion_ratio = derive_plantvillage_leaf_and_lesion_masks(
                rgb_img, seg_img, cls_id
            )
            severity = compute_severity_bin(lesion_ratio, cls_id)

            sample_id = f"plantvillage_tomato_{cls_slug}_{idx:05d}"
            leaf_mask_file = leaf_out_root / split / cls_slug / f"{sample_id}_leaf.png"
            lesion_mask_file = lesion_out_root / split / cls_slug / f"{sample_id}_lesion.png"
            leaf_mask_file.parent.mkdir(parents=True, exist_ok=True)
            lesion_mask_file.parent.mkdir(parents=True, exist_ok=True)

            Image.fromarray(leaf_u8, mode="L").save(leaf_mask_file)
            Image.fromarray(lesion_u8, mode="L").save(lesion_mask_file)

            # Fallback box is whole-leaf bounding box; for diseased leaves, extract lesion boxes
            leaf_boxes = extract_boxes_from_binary_mask(
                leaf_u8, min_area=64, fallback_full_box=[0.5, 0.5, 0.8, 0.8]
            )
            if cls_id == 0:
                det_boxes = leaf_boxes[:1]
            else:
                det_boxes = extract_boxes_from_binary_mask(
                    lesion_u8,
                    min_area=36,
                    fallback_full_box=leaf_boxes[0] if leaf_boxes else [0.5, 0.5, 0.8, 0.8],
                )
            det_labels = [cls_id] * len(det_boxes)

            record = {
                "sample_id": sample_id,
                "source": "plantvillage",
                "split": split,
                "image_path": rel_path_str(img_path, data_root),
                "orig_size": [h, w],
                "cls_label": cls_id,
                "leaf_mask_path": rel_path_str(leaf_mask_file, data_root),
                "lesion_mask_path": rel_path_str(lesion_mask_file, data_root),
                "det_boxes": det_boxes,
                "det_labels": det_labels,
                "lesion_ratio": lesion_ratio,
                "severity": severity,
                "active_tasks": ["cls", "det", "seg", "severity", "xai"],
            }
            if split == "train":
                train_records.append(record)
            else:
                val_records.append(record)

    return train_records, val_records


# =============================================================================
# 4. SOURCE 2: PLANTDOC PROCESSOR (CSV + XML Bounding Boxes, Native Split)
# =============================================================================


def normalize_plantdoc_class(raw_cls: str) -> Optional[int]:
    cleaned = re.sub(r"\s+", " ", raw_cls.strip().lower())
    return PLANTDOC_CLASS_MAP.get(cleaned)


def parse_plantdoc_csv(csv_path: Path) -> Dict[str, List[Tuple[int, float, float, float, float]]]:
    """
    Parses PlantDoc train_labels.csv / test_labels.csv with columns:
      filename, width, height, class, xmin, ymin, xmax, ymax
    Returns mapping: filename -> list of (cls_id, xmin, ymin, xmax, ymax)
    """
    grouped: Dict[str, List[Tuple[int, float, float, float, float]]] = defaultdict(list)
    if not csv_path.is_file():
        return grouped

    with open(csv_path, mode="r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_cls = row.get("class", "")
            cls_id = normalize_plantdoc_class(raw_cls)
            if cls_id is None:
                continue
            fname = (row.get("filename") or "").strip()
            if not fname:
                continue
            try:
                xmin = float(row["xmin"])
                ymin = float(row["ymin"])
                xmax = float(row["xmax"])
                ymax = float(row["ymax"])
            except (KeyError, ValueError, TypeError):
                continue
            if xmax <= xmin or ymax <= ymin:
                continue
            grouped[fname].append((cls_id, xmin, ymin, xmax, ymax))
    return grouped


def parse_plantdoc_xmls(split_dir: Path) -> Dict[str, List[Tuple[int, float, float, float, float]]]:
    """Fallback Pascal VOC XML parser if CSV annotations are missing entries."""
    grouped: Dict[str, List[Tuple[int, float, float, float, float]]] = defaultdict(list)
    if not split_dir.is_dir():
        return grouped

    for xml_path in sorted(split_dir.glob("*.xml")):
        try:
            root = ET.parse(xml_path).getroot()
            fname_node = root.find("filename")
            fname = fname_node.text.strip() if (fname_node is not None and fname_node.text) else f"{xml_path.stem}.jpg"
            for obj in root.findall("object"):
                name_node = obj.find("name")
                if name_node is None or not name_node.text:
                    continue
                cls_id = normalize_plantdoc_class(name_node.text)
                if cls_id is None:
                    continue
                bnd = obj.find("bndbox")
                if bnd is None:
                    continue
                xmin = float(bnd.findtext("xmin", "0"))
                ymin = float(bnd.findtext("ymin", "0"))
                xmax = float(bnd.findtext("xmax", "0"))
                ymax = float(bnd.findtext("ymax", "0"))
                if xmax > xmin and ymax > ymin:
                    grouped[fname].append((cls_id, xmin, ymin, xmax, ymax))
        except Exception:
            continue
    return grouped


def resolve_image_in_dir(split_dir: Path, filename: str) -> Optional[Path]:
    direct = split_dir / filename
    if direct.is_file():
        return direct
    stem = Path(filename).stem.lower()
    for candidate in split_dir.iterdir():
        if candidate.is_file() and candidate.suffix.lower() in VALID_IMAGE_EXTS:
            if candidate.name.lower() == filename.lower() or candidate.stem.lower() == stem:
                return candidate
    return None


def process_plantdoc(
    pd_root: Path,
    data_root: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not pd_root.is_dir():
        print(f"[WARN] PlantDoc directory not found at {pd_root}. Skipping PlantDoc.")
        return [], []

    print(f"[INFO] Processing PlantDoc from: {pd_root}")
    print(
        "  [PlantDoc Note] Class 6 ('target_spot') is absent in PlantDoc taxonomy; "
        "covered by PlantVillage and PlantSeg."
    )

    train_dir = pd_root / "TRAIN" if (pd_root / "TRAIN").is_dir() else (pd_root / "train")
    test_dir = pd_root / "TEST" if (pd_root / "TEST").is_dir() else (pd_root / "test")

    train_ann = parse_plantdoc_csv(pd_root / "train_labels.csv")
    test_ann = parse_plantdoc_csv(pd_root / "test_labels.csv")

    # Merge any XML annotations in TRAIN/ and TEST/
    for k, v in parse_plantdoc_xmls(train_dir).items():
        if k not in train_ann:
            train_ann[k] = v
    for k, v in parse_plantdoc_xmls(test_dir).items():
        if k not in test_ann:
            test_ann[k] = v

    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []
    spider_mites_train_records: List[Dict[str, Any]] = []

    for native_split, split_dir, ann_map, target_list in [
        ("train", train_dir, train_ann, train_records),
        ("val", test_dir, test_ann, val_records),
    ]:
        if not split_dir.is_dir():
            continue

        for idx, (fname, boxes_raw) in enumerate(sorted(ann_map.items(), key=lambda x: x[0])):
            if not boxes_raw:
                continue
            img_path = resolve_image_in_dir(split_dir, fname)
            if img_path is None:
                continue
            rgb_img = safe_open_rgb(img_path)
            if rgb_img is None:
                continue

            w, h = rgb_img.size
            if w <= 0 or h <= 0:
                continue

            det_boxes: List[List[float]] = []
            det_labels: List[int] = []
            for cls_id, xmin, ymin, xmax, ymax in boxes_raw:
                x0 = float(np.clip(xmin, 0.0, float(w)))
                y0 = float(np.clip(ymin, 0.0, float(h)))
                x1 = float(np.clip(xmax, 0.0, float(w)))
                y1 = float(np.clip(ymax, 0.0, float(h)))
                if x1 - x0 < 2.0 or y1 - y0 < 2.0:
                    continue
                cx = round(float(np.clip(0.5 * (x0 + x1) / w, 0.0, 1.0)), 4)
                cy = round(float(np.clip(0.5 * (y0 + y1) / h, 0.0, 1.0)), 4)
                bw = round(float(np.clip((x1 - x0) / w, 1e-4, 1.0)), 4)
                bh = round(float(np.clip((y1 - y0) / h, 1e-4, 1.0)), 4)
                det_boxes.append([cx, cy, bw, bh])
                det_labels.append(cls_id)

            if not det_boxes:
                continue

            # Dominant class label in image
            dominant_cls = Counter(det_labels).most_common(1)[0][0]
            cls_slug = CANONICAL_CLASSES[dominant_cls]
            sample_id = f"plantdoc_tomato_{cls_slug}_{native_split}_{idx:05d}"

            record = {
                "sample_id": sample_id,
                "source": "plantdoc",
                "split": native_split,
                "image_path": rel_path_str(img_path, data_root),
                "orig_size": [h, w],
                "cls_label": dominant_cls,
                "leaf_mask_path": None,
                "lesion_mask_path": None,
                "det_boxes": det_boxes,
                "det_labels": det_labels,
                "lesion_ratio": None,
                "severity": None,
                "active_tasks": ["cls", "det"],
            }
            target_list.append(record)
            if native_split == "train" and dominant_cls == 7:
                spider_mites_train_records.append(record)

    # Handle PlantDoc "Spider Mites" (Class 7) edge case: only 2 train images and 0 test images
    val_has_spider_mites = any(r["cls_label"] == 7 for r in val_records)
    if not val_has_spider_mites and len(spider_mites_train_records) >= 2:
        moved_record = spider_mites_train_records[-1]
        train_records.remove(moved_record)
        moved_copy = dict(moved_record)
        moved_copy["split"] = "val"
        moved_copy["sample_id"] = moved_copy["sample_id"].replace("_train_", "_val_")
        val_records.append(moved_copy)
        print(
            "  [PlantDoc Edge-Case Fix] 'spider_mites' (class 7) had 0 test images and "
            f"{len(spider_mites_train_records)} train images; reassigned 1 sample to val split."
        )

    return train_records, val_records


# =============================================================================
# 5. SOURCE 3: PLANTSEG PROCESSOR (Pixel Lesion Masks + Severity + XAI)
# =============================================================================


def load_plantseg_label_index(ps_root: Path) -> Dict[str, int]:
    """
    Builds a lookup from image stem / relative path -> canonical tomato cls_label (0..9)
    by scanning optional PlantSeg metadata files (JSON/CSV/TXT) and folder/file names.
    """
    stem_to_cls: Dict[str, int] = {}

    # Check JSON/CSV/TXT metadata files at root or under annotations/
    for meta_file in list(ps_root.glob("*.json")) + list(ps_root.glob("*.csv")) + list(ps_root.glob("*.txt")):
        try:
            if meta_file.suffix.lower() == ".json":
                data = json.loads(meta_file.read_text(encoding="utf-8", errors="replace"))
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict):
                            img_name = str(item.get("image") or item.get("file_name") or item.get("id") or "")
                            raw_cls = str(item.get("class") or item.get("category") or item.get("label_name") or "")
                            norm_cls = re.sub(r"[-_\s]+", " ", raw_cls.strip().lower())
                            for k, cid in PLANTSEG_CLASS_MAP.items():
                                if k in norm_cls:
                                    stem_to_cls[Path(img_name).stem.lower()] = cid
                                    break
            elif meta_file.suffix.lower() in {".csv", ".txt"}:
                with open(meta_file, mode="r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        line_low = line.strip().lower()
                        if "tomato" not in line_low:
                            continue
                        norm_line = re.sub(r"[-_\s]+", " ", line_low)
                        for k, cid in PLANTSEG_CLASS_MAP.items():
                            if k in norm_line:
                                parts = re.split(r"[,\t; ]+", line.strip())
                                if parts:
                                    stem_to_cls[Path(parts[0]).stem.lower()] = cid
                                break
        except Exception:
            continue

    return stem_to_cls


def infer_plantseg_tomato_class(img_path: Path, stem_to_cls: Dict[str, int]) -> Optional[int]:
    stem_low = img_path.stem.lower()
    if stem_low in stem_to_cls:
        return stem_to_cls[stem_low]

    # Match against parent folder name or image filename
    combined = f"{img_path.parent.name.lower()} {stem_low}"
    norm_text = re.sub(r"[-_\s]+", " ", combined)
    if "tomato" not in norm_text:
        return None

    for key_phrase, cls_id in PLANTSEG_CLASS_MAP.items():
        norm_key = re.sub(r"[-_\s]+", " ", key_phrase)
        if norm_key in norm_text:
            return cls_id
    return None


def compute_plantseg_lesion_ratio(lesion_mask_u8: np.ndarray, cls_label: int) -> float:
    """
    Computes lesion_ratio in [0.0, 1.0] from human-annotated lesion mask:
      - Normalizes lesion pixel count by the convex hull area of the infected leaf region
        (or total image area if convex hull is degenerate).
    """
    if cls_label == 0:
        return 0.0
    bin_mask = (lesion_mask_u8 > 0).astype(np.uint8)
    lesion_pixels = int(bin_mask.sum())
    if lesion_pixels == 0:
        return 0.0

    h, w = bin_mask.shape[:2]
    denom = float(h * w)
    if cv2 is not None:
        ys, xs = np.nonzero(bin_mask)
        if ys.size >= 3:
            pts = np.stack([xs, ys], axis=-1).astype(np.int32)
            hull = cv2.convexHull(pts)
            hull_area = float(cv2.contourArea(hull))
            # Scale hull area with a minimum leaf footprint of 25% of the frame
            denom = max(hull_area * 1.35, 0.25 * float(h * w))

    return round(float(np.clip(lesion_pixels / max(1.0, denom), 0.0, 1.0)), 4)


def process_plantseg(
    ps_root: Path,
    data_root: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not ps_root.is_dir():
        print(f"[WARN] PlantSeg directory not found at {ps_root}. Skipping PlantSeg.")
        return [], []

    print(f"[INFO] Processing PlantSeg from: {ps_root}")
    images_root = ps_root / "images"
    ann_root = ps_root / "annotations"
    if not images_root.is_dir() or not ann_root.is_dir():
        print(
            f"[WARN] PlantSeg expected 'images/' and 'annotations/' under {ps_root}. Skipping PlantSeg."
        )
        return [], []

    stem_to_cls = load_plantseg_label_index(ps_root)
    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []

    split_mappings = [
        ("train", images_root / "train", ann_root / "train", train_records),
        ("val", images_root / "val", ann_root / "val", val_records),
        ("val", images_root / "test", ann_root / "test", val_records),
    ]

    found_split_dirs = False
    for split_name, img_split_dir, ann_split_dir, target_list in split_mappings:
        if not img_split_dir.is_dir():
            continue
        found_split_dirs = True

        # Index all annotation .png masks by stem
        mask_index: Dict[str, Path] = {}
        if ann_split_dir.is_dir():
            for mp in ann_split_dir.rglob("*.png"):
                mask_index[mp.stem.lower()] = mp

        img_files = sorted(
            p for p in img_split_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS
        )

        for idx, img_path in enumerate(img_files):
            cls_id = infer_plantseg_tomato_class(img_path, stem_to_cls)
            if cls_id is None:
                continue

            mask_path = mask_index.get(img_path.stem.lower())
            if mask_path is None:
                candidate = ann_split_dir / f"{img_path.stem}.png"
                if candidate.is_file():
                    mask_path = candidate

            if mask_path is None:
                continue

            rgb_img = safe_open_rgb(img_path)
            lesion_u8 = safe_open_mask(mask_path)
            if rgb_img is None or lesion_u8 is None:
                continue

            w, h = rgb_img.size
            det_boxes = extract_boxes_from_binary_mask(
                lesion_u8, min_area=36, fallback_full_box=[0.5, 0.5, 0.75, 0.75]
            )
            det_labels = [cls_id] * len(det_boxes)
            lesion_ratio = compute_plantseg_lesion_ratio(lesion_u8, cls_id)
            severity = compute_severity_bin(lesion_ratio, cls_id)

            cls_slug = CANONICAL_CLASSES[cls_id]
            sample_id = f"plantseg_tomato_{cls_slug}_{idx:05d}"

            record = {
                "sample_id": sample_id,
                "source": "plantseg",
                "split": split_name,
                "image_path": rel_path_str(img_path, data_root),
                "orig_size": [h, w],
                "cls_label": cls_id,
                "leaf_mask_path": None,
                "lesion_mask_path": rel_path_str(mask_path, data_root),
                "det_boxes": det_boxes,
                "det_labels": det_labels,
                "lesion_ratio": lesion_ratio,
                "severity": severity,
                "active_tasks": ["cls", "det", "seg", "severity", "xai"],
            }
            target_list.append(record)

    # Fallback if images/ and annotations/ are flat (not split into train/ and val/ subdirs)
    if not found_split_dirs:
        mask_index = {mp.stem.lower(): mp for mp in ann_root.rglob("*.png")}
        flat_records: List[Dict[str, Any]] = []
        img_files = sorted(
            p for p in images_root.rglob("*") if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS
        )
        for idx, img_path in enumerate(img_files):
            cls_id = infer_plantseg_tomato_class(img_path, stem_to_cls)
            if cls_id is None:
                continue
            mask_path = mask_index.get(img_path.stem.lower())
            if mask_path is None:
                continue
            rgb_img = safe_open_rgb(img_path)
            lesion_u8 = safe_open_mask(mask_path)
            if rgb_img is None or lesion_u8 is None:
                continue

            w, h = rgb_img.size
            det_boxes = extract_boxes_from_binary_mask(
                lesion_u8, min_area=36, fallback_full_box=[0.5, 0.5, 0.75, 0.75]
            )
            lesion_ratio = compute_plantseg_lesion_ratio(lesion_u8, cls_id)
            severity = compute_severity_bin(lesion_ratio, cls_id)
            cls_slug = CANONICAL_CLASSES[cls_id]
            flat_records.append(
                {
                    "sample_id": f"plantseg_tomato_{cls_slug}_{idx:05d}",
                    "source": "plantseg",
                    "split": "train",
                    "image_path": rel_path_str(img_path, data_root),
                    "orig_size": [h, w],
                    "cls_label": cls_id,
                    "leaf_mask_path": None,
                    "lesion_mask_path": rel_path_str(mask_path, data_root),
                    "det_boxes": det_boxes,
                    "det_labels": [cls_id] * len(det_boxes),
                    "lesion_ratio": lesion_ratio,
                    "severity": severity,
                    "active_tasks": ["cls", "det", "seg", "severity", "xai"],
                }
            )
        random.Random(42).shuffle(flat_records)
        n_tr = int(round(0.85 * len(flat_records)))
        for i, rec in enumerate(flat_records):
            if i < n_tr:
                rec["split"] = "train"
                train_records.append(rec)
            else:
                rec["split"] = "val"
                val_records.append(rec)

    return train_records, val_records


# =============================================================================
# 6. MANIFEST WRITER & SUMMARY STATISTICS REPORTER
# =============================================================================


def write_jsonl(records: Sequence[Dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, mode="w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def print_summary_statistics(
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    train_out: Path,
    val_out: Path,
) -> None:
    print("\n" + "=" * 78)
    print("UNIFIED DATASET MERGE SUMMARY (PlantVillage + PlantDoc + PlantSeg)")
    print("=" * 78)

    for split_label, records in [("TRAIN", train_records), ("VAL", val_records)]:
        src_counts = Counter(r["source"] for r in records)
        print(
            f"{split_label:5s} Total: {len(records):6,d} | "
            f"plantvillage: {src_counts.get('plantvillage', 0):6,d} | "
            f"plantdoc: {src_counts.get('plantdoc', 0):5,d} | "
            f"plantseg: {src_counts.get('plantseg', 0):5,d}"
        )

    print("-" * 78)
    print(f"{'ID':>2s} | {'Canonical Class':24s} | {'Train':>7s} | {'Val':>7s} | {'Total':>7s} | {'Sources Present'}")
    print("-" * 78)

    tr_cls = Counter(r["cls_label"] for r in train_records)
    va_cls = Counter(r["cls_label"] for r in val_records)
    cls_sources: Dict[int, set] = defaultdict(set)
    for r in list(train_records) + list(val_records):
        cls_sources[r["cls_label"]].add(r["source"])

    for cid, cname in sorted(CANONICAL_CLASSES.items()):
        ntr = tr_cls.get(cid, 0)
        nva = va_cls.get(cid, 0)
        srcs = ", ".join(sorted(cls_sources.get(cid, set()))) or "none"
        print(f"{cid:2d} | {cname:24s} | {ntr:7,d} | {nva:7,d} | {ntr + nva:7,d} | {srcs}")

    print("-" * 78)
    print(f"Saved Train Manifest -> {train_out} ({len(train_records):,} samples)")
    print(f"Saved Val Manifest   -> {val_out} ({len(val_records):,} samples)")
    print("=" * 78)


def parse_args() -> argparse.Namespace:
    default_root = Path(
        "/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/data"
    )
    parser = argparse.ArgumentParser(
        description="Merge PlantVillage, PlantDoc, and PlantSeg into unified JSONL manifests."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=default_root,
        help="Base data directory containing the 3 datasets and output manifests.",
    )
    parser.add_argument(
        "--plantvillage-dir",
        type=Path,
        default=default_root / "plantvillage",
        help="Path to PlantVillage directory (containing raw/color and raw/segmented).",
    )
    parser.add_argument(
        "--plantdoc-dir",
        type=Path,
        default=default_root / "plantdoc_det",
        help="Path to PlantDoc Object Detection directory (containing TRAIN/, TEST/, train_labels.csv).",
    )
    parser.add_argument(
        "--plantseg-dir",
        type=Path,
        default=default_root / "plantseg",
        help="Path to PlantSeg directory (containing images/ and annotations/).",
    )
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=default_root / "train_manifest.jsonl",
        help="Output path for train_manifest.jsonl.",
    )
    parser.add_argument(
        "--val-manifest",
        type=Path,
        default=default_root / "val_manifest.jsonl",
        help="Output path for val_manifest.jsonl.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified PlantVillage 85/15 split.",
    )
    return parser.parse_args()


def resolve_dataset_dir(explicit_path: Path, data_root: Path, candidates: List[str]) -> Path:
    if explicit_path.is_dir():
        return explicit_path
    for c in candidates:
        cand_p = data_root / c
        if cand_p.is_dir():
            return cand_p
    if data_root.parent != data_root:
        for c in candidates:
            cand_p = data_root.parent / c
            if cand_p.is_dir():
                return cand_p
    return explicit_path


def main() -> None:
    args = parse_args()
    data_root: Path = args.data_root
    derived_mask_root = data_root / "derived_masks"

    pv_dir = resolve_dataset_dir(
        args.plantvillage_dir,
        data_root,
        ["plantvillage", "plantvillage-dataset", "plantvillage-tomato-leaf-dataset", "cropguard-fully-annotated/plantvillage"],
    )
    pd_dir = resolve_dataset_dir(
        args.plantdoc_dir,
        data_root,
        ["plantdoc_det", "plantdoc-dataset", "cropguard-plantdoc-tomato-train", "plantdoc-dataset-for-image-classification", "cropguard-benchmark-corpus"],
    )
    ps_dir = resolve_dataset_dir(
        args.plantseg_dir,
        data_root,
        ["plantseg", "plantseg-dataset", "cropguard-fully-annotated/plantseg"],
    )

    pv_train, pv_val = process_plantvillage(
        pv_root=pv_dir,
        data_root=data_root,
        derived_mask_root=derived_mask_root,
        train_ratio=0.85,
        seed=args.seed,
    )
    pd_train, pd_val = process_plantdoc(
        pd_root=pd_dir,
        data_root=data_root,
    )
    ps_train, ps_val = process_plantseg(
        ps_root=ps_dir,
        data_root=data_root,
    )

    all_train = pv_train + pd_train + ps_train
    all_val = pv_val + pd_val + ps_val

    rng = random.Random(args.seed)
    rng.shuffle(all_train)

    write_jsonl(all_train, args.train_manifest)
    write_jsonl(all_val, args.val_manifest)

    print_summary_statistics(
        train_records=all_train,
        val_records=all_val,
        train_out=args.train_manifest,
        val_out=args.val_manifest,
    )


if __name__ == "__main__":
    main()
