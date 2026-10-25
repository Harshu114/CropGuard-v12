#!/usr/bin/env python3
"""Mask -> box ORACLE on the sealed test split (140 class-valid images).

Same protocol as cropguard-v2-drivers/box_map_from_masks.py, but the mask that
enters the box path is the GROUND-TRUTH filled lesion mask instead of the
model's predicted one. That isolates the post-processing path (320 connected
components -> axis-aligned box -> stretch back to original pixels -> 101-point
COCO AP against the original YOLO test boxes) from segmentation quality.

Two class assignments are reported:
  * class = the image's YOLO class ("oracle+gt-class"), i.e. the box path alone;
  * class-agnostic (class ignored), which needs no classifier at all.

Only numpy+PIL are available on this machine, so connected components are a
BFS over the 320x320 binary mask with 8-connectivity (cv2's default here) and
the AP code is copied verbatim from the real driver.
"""
import argparse
import json
import os
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

NC, SIZE = 8, 320


def load_yolo_labels(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            out.append((int(float(p[0])), float(p[1]), float(p[2]),
                        float(p[3]), float(p[4])))
    return out


def components(binary, min_area):
    """8-connected components of a 2-D uint8 mask; returns (x, y, w, h, area)."""
    h, w = binary.shape
    seen = np.zeros_like(binary, dtype=bool)
    comps = []
    for y0 in range(h):
        row = binary[y0]
        for x0 in range(w):
            if not row[x0] or seen[y0, x0]:
                continue
            q = deque([(y0, x0)])
            seen[y0, x0] = True
            xmin = xmax = x0
            ymin = ymax = y0
            area = 0
            while q:
                y, x = q.popleft()
                area += 1
                if x < xmin:
                    xmin = x
                if x > xmax:
                    xmax = x
                if y < ymin:
                    ymin = y
                if y > ymax:
                    ymax = y
                for dy in (-1, 0, 1):
                    yy = y + dy
                    if yy < 0 or yy >= h:
                        continue
                    for dx in (-1, 0, 1):
                        xx = x + dx
                        if xx < 0 or xx >= w or seen[yy, xx] or not binary[yy, xx]:
                            continue
                        seen[yy, xx] = True
                        q.append((yy, xx))
            if area >= min_area:
                comps.append((xmin, ymin, xmax - xmin + 1, ymax - ymin + 1, area))
    return comps


def box_iou(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def ap_101(gt_by_img, preds, iou_thr, class_aware, nc=NC):
    classes = list(range(nc)) if class_aware else [None]
    aps, per_class = [], {}
    for c in classes:
        gt_c = {}
        for img, boxes in gt_by_img.items():
            selected = [b for b in boxes if (not class_aware or b["class"] == c)]
            if selected:
                gt_c[img] = selected
        n_gt = sum(len(v) for v in gt_c.values())
        if n_gt == 0:
            continue
        pc = [p for p in preds if (not class_aware or p["class"] == c)]
        pc.sort(key=lambda p: p["score"], reverse=True)
        matched = {img: set() for img in gt_c}
        tp, fp = [], []
        for p in pc:
            gts = gt_c.get(p["image_id"], [])
            best_iou, best_j = 0.0, -1
            for j, g in enumerate(gts):
                iou = box_iou(p["bbox"], g["bbox"])
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if (best_iou >= iou_thr and best_j >= 0
                    and best_j not in matched[p["image_id"]]):
                tp.append(1)
                fp.append(0)
                matched[p["image_id"]].add(best_j)
            else:
                tp.append(0)
                fp.append(1)
        if not tp:
            ap = 0.0
        else:
            tp_c = np.cumsum(tp)
            fp_c = np.cumsum(fp)
            rec = tp_c / n_gt
            prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
            for i in range(len(prec) - 2, -1, -1):
                prec[i] = max(prec[i], prec[i + 1])
            mrec = np.linspace(0, 1, 101)
            ap = float(np.mean(np.interp(mrec, rec, prec, left=0.0, right=0.0)))
        aps.append(ap)
        per_class[str(c) if c is not None else "agnostic"] = ap
    return (float(np.mean(aps)) if aps else 0.0), per_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-area", type=int, default=10)
    ap.add_argument("--max-det", type=int, default=100)
    args = ap.parse_args()

    img_dir, lbl_dir, msk_dir = (Path(args.images), Path(args.labels),
                                 Path(args.masks))
    gt_by_img, preds, meta = {}, [], []
    stems = sorted(p.stem for p in img_dir.iterdir()
                   if p.suffix.lower() in (".jpg", ".png", ".jpeg"))
    n_valid = 0
    for stem in stems:
        img_path = next(p for p in img_dir.iterdir() if p.stem == stem)
        boxes = [b for b in load_yolo_labels(str(lbl_dir / f"{stem}.txt"))
                 if 0 <= int(b[0]) < NC]
        if not boxes:
            continue
        n_valid += 1
        with Image.open(img_path) as im:
            orig_w, orig_h = im.size
        recs = []
        for c, cx, cy, w, h in boxes:
            x = max(0.0, (cx - w / 2) * orig_w)
            y = max(0.0, (cy - h / 2) * orig_h)
            bw = max(0.0, w * orig_w)
            bh = max(0.0, h * orig_h)
            recs.append({"image_id": stem, "class": int(c),
                         "bbox": [x, y, bw, bh]})
        gt_by_img[stem] = recs
        cls = int(recs[0]["class"])

        mpath = None
        for cand in (msk_dir / f"{stem}.png", msk_dir / f"{stem}.jpg"):
            if cand.exists():
                mpath = cand
                break
        if mpath is None:
            meta.append({"stem": stem, "mask": None})
            continue
        with Image.open(mpath) as m:
            m = m.convert("L").resize((SIZE, SIZE), Image.NEAREST)
            binary = (np.asarray(m) > 127).astype(np.uint8)
        sx, sy = orig_w / SIZE, orig_h / SIZE
        comps = components(binary, args.min_area)
        comps.sort(key=lambda c: c[4], reverse=True)
        for xx, yy, ww, hh, area in comps[:args.max_det]:
            preds.append({"image_id": stem, "class": cls,
                          "bbox": [xx * sx, yy * sy, ww * sx, hh * sy],
                          "score": float(1.0)})
        meta.append({"stem": stem, "mask": str(mpath), "n_comp": len(comps),
                     "gt_class": cls})

    maps = {}
    for iou_thr in [round(0.5 + 0.05 * i, 2) for i in range(10)]:
        maps[str(iou_thr)], _ = ap_101(gt_by_img, preds, iou_thr, True)
    map50, pc50 = ap_101(gt_by_img, preds, 0.5, True)
    map50_agn, _ = ap_101(gt_by_img, preds, 0.5, False)
    result = {
        "oracle": "GT filled lesion mask -> 320 connected components -> "
                  "axis-aligned box -> stretch to original px",
        "n_images": n_valid, "n_gt_boxes": sum(len(v) for v in gt_by_img.values()),
        "n_pred_boxes": len(preds),
        "mAP_0.50_class_aware_gtclass": map50,
        "mAP_0.50_class_agnostic": map50_agn,
        "mAP_0.50_0.95_class_aware_gtclass": float(np.mean(list(maps.values()))),
        "ap50_per_class": pc50, "ap_per_iou": maps,
        "min_area_px_320": args.min_area, "max_det_per_image": args.max_det,
        "per_image": meta,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("per_image",)}, indent=2))


if __name__ == "__main__":
    main()
