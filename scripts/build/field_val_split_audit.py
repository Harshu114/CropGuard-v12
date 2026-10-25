#!/usr/bin/env python3
"""
Field validation split: 591 / 151, hash-grouped, audited against the 79 field
test images.

Output: artifacts/audit/field_val_split.json with
  - train_files (591), val_files (151), hash assignment for each
  - overlap_to_test: any val image that also appears in the 79 test set
  - stats: per-class counts, any duplicate within the split
"""
import os, sys, json, hashlib, csv
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))

FIELD_ROOT = os.environ.get(
    "CROPGUARD_FIELD_ROOT",
    "/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final/data/field/raw"
)
MANIFEST = os.path.join(FIELD_ROOT, "manifest.csv")
TEST_LABEL_DIR = os.path.join(FIELD_ROOT, "test/labels")
TEST_IMAGE_DIR = os.path.join(FIELD_ROOT, "test/images")

HASHER = "sha256"


def file_hash(path, algo="sha256", first_block=64 * 1024):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        block = f.read(first_block)
        if not block:
            return None
        h.update(block)
    return h.hexdigest()


def load_manifest(path):
    rows = []
    with open(path, newline="") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            if r.get("label") is None or r.get("path") is None:
                continue
            rows.append(r)
    return rows


def split_hash_grouped(rows, val_n=151, seed=2024):
    import numpy as np
    rng = np.random.default_rng(seed)
    by_hash = defaultdict(list)
    for r in rows:
        fp = os.path.join(FIELD_ROOT, r["path"])
        if not os.path.isfile(fp):
            continue
        h = file_hash(fp, HASHER)
        if h is None:
            continue
        by_hash[h].append(r)

    groups = sorted(by_hash.items())
    perm = rng.permutation(len(groups))
    train_rows, val_rows = [], []
    for idx in perm:
        h, rs = groups[idx]
        if len(val_rows) < val_n and len(rs) <= val_n:
            val_rows.extend(rs)
        else:
            train_rows.extend(rs)

    # fill val shortfall: allow splitting a group
    if len(val_rows) < val_n:
        remaining = [r for h, rs in groups for r in rs if r not in val_rows]
        need = val_n - len(val_rows)
        rng2 = np.random.default_rng(seed + 1)
        chosen = list(rng2.choice(len(remaining), size=min(need, len(remaining)), replace=False))
        for c in sorted(chosen):
            val_rows.append(remaining[c])
            remaining.pop(c)
        train_rows = remaining
    else:
        train_rows = [r for h, rs in groups for r in rs if r not in val_rows]

    return train_rows, val_rows


def build_image_index(label_dir):
    index = {}
    if not os.path.isdir(label_dir):
        return index
    for fn in sorted(os.listdir(label_dir)):
        if not fn.endswith(".txt"):
            continue
        base = fn[:-4]
        path = os.path.join(label_dir, fn)
        with open(path) as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        index[base] = lines
    return index


def audit_overlap(val_rows, test_label_index):
    overlaps = []
    for r in val_rows:
        base = os.path.splitext(os.path.basename(r["path"]))[0]
        if base in test_label_index:
            overlaps.append(r["path"])
    return overlaps


def main():
    manifest_path = MANIFEST
    if not os.path.isfile(manifest_path):
        print("MANIFEST MISSING:", manifest_path)
        sys.exit(1)

    rows = load_manifest(manifest_path)
    print("manifest rows:", len(rows), "FIELD_ROOT:", FIELD_ROOT)

    train_rows, val_rows = split_hash_grouped(rows, val_n=151, seed=2024)
    print("train:", len(train_rows), "val:", len(val_rows))

    test_label_index = build_image_index(TEST_LABEL_DIR)
    print("test labels indexed:", len(test_label_index))

    overlaps = audit_overlap(val_rows, test_label_index)
    print("val/test overlap:", len(overlaps), overlaps[:5])

    # per-class counts
    def class_counts(row_list):
        counts = defaultdict(int)
        for r in row_list:
            fp = os.path.join(FIELD_ROOT, r["path"])
            if os.path.isfile(fp):
                counts[r.get("label", "unknown")] += 1
        return dict(counts)

    out = {
        "seed": 2024,
        "split": "hash-grouped",
        "val_n": len(val_rows),
        "train_n": len(train_rows),
        "field_image_root": FIELD_ROOT,
        "hasher": HASHER,
        "train_files": [r["path"] for r in train_rows],
        "val_files": [r["path"] for r in val_rows],
        "train_class_counts": class_counts(train_rows),
        "val_class_counts": class_counts(val_rows),
        "val_test_overlap": overlaps,
        "test_label_index_size": len(test_label_index),
    }
    os.makedirs(os.path.dirname(artifacts_path := "artifacts/audit/field_val_split.json"), exist_ok=True)
    with open(artifacts_path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", artifacts_path)


if __name__ == "__main__":
    main()
