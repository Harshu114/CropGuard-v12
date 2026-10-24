#!/usr/bin/env python3
"""Group-aware field validation split + hash audit against the sealed field test.

Splits the 742 PlantDoc field TRAIN images into train/val WITHOUT letting
near-duplicates, exact duplicates or crops of the same source photo straddle the
boundary, and audits the result against the 79 sealed field TEST images.

Grouping (union-find, all links are transitive):
  1. identical MD5                        -> exact duplicate
  2. dHash Hamming distance <= --max-hamming -> near-duplicate (same threshold
     the project's leakage_audit.py uses for train-vs-test contamination)
  3. same source key derived from the filename: variant crops such as
     "Tomato leaf yellow virus_11_3.jpg" share the key "..._11" with
     "Tomato leaf yellow virus_11.jpg", so crops of one source photo cannot be
     split across train and val even when they hash differently.

Any train image that collides (MD5 or dHash <= threshold) with a SEALED TEST
image is excluded from both splits (it would leak the test set); the audit
reports them.

Split rule (deterministic, no RNG state outside --seed):
  per class, order whole groups by sha256(f"{seed}:{class}:{group_key}") and
  greedily fill val groups until the class reaches the target val fraction.

Outputs in --out-dir:
  split.csv   file,class_name,class_index,split,group
  audit.json  counts, component stats, cross-split and vs-test hash audit, verdict
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
from collections import defaultdict

from PIL import Image

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def dhash64(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as im:
        g = im.convert("L").resize((9, 8), Image.BILINEAR)
        px = list(g.tobytes())
    bits = 0
    for r in range(8):
        row = px[r * 9:(r + 1) * 9]
        for c in range(8):
            bits = (bits << 1) | (1 if row[c] < row[c + 1] else 0)
    return bits


def hamming(a, b):
    return bin(a ^ b).count("1")


def source_key(stem):
    """'..._11_3' -> '..._11';  '..._11' -> '..._11'  (strip variant index only)."""
    s = stem
    while re.search(r"_\d+_\d+$", s):
        s = re.sub(r"_\d+$", "", s)
    return s


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def collect(root):
    out = []
    for dp, _, files in os.walk(root):
        for f in sorted(files):
            if f.lower().endswith(IMG_EXT):
                out.append(os.path.join(dp, f))
    return sorted(out)


def hash_files(paths):
    rows = []
    for p in paths:
        with open(p, "rb") as f:
            b = f.read()
        rows.append({"path": p, "name": os.path.basename(p),
                     "stem": os.path.splitext(os.path.basename(p))[0],
                     "md5": hashlib.md5(b).hexdigest(),
                     "dhash": dhash64(b), "bytes": len(b)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-images", required=True,
                    help="folder with the 742 field train images (or its parent)")
    ap.add_argument("--manifest", required=True,
                    help="manifest.csv with file,class_name,class_index")
    ap.add_argument("--test-dir", required=True,
                    help="the 79 sealed field test images")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-hamming", type=int, default=6)
    ap.add_argument("--val-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=20261024)
    args = ap.parse_args()

    train_paths = collect(args.train_images)
    test_paths = collect(args.test_dir)
    manifest = {}
    with open(args.manifest, newline="") as f:
        for row in csv.DictReader(f):
            manifest[row["file"]] = row
    if not train_paths:
        raise SystemExit(f"no train images under {args.train_images}")

    print(f"train={len(train_paths)} test={len(test_paths)} "
          f"manifest_rows={len(manifest)}", flush=True)
    train = hash_files(train_paths)
    test = hash_files(test_paths)

    # ---- manifest sanity -----------------------------------------------------
    missing = [r["name"] for r in train if r["name"] not in manifest]
    if missing:
        raise SystemExit(f"{len(missing)} train files absent from manifest: "
                         f"{missing[:5]}")

    # ---- 1. group train images ---------------------------------------------
    n = len(train)
    dsu = DSU(n)
    by_md5 = defaultdict(list)
    for i, r in enumerate(train):
        by_md5[r["md5"]].append(i)
    exact_groups = [v for v in by_md5.values() if len(v) > 1]
    for v in exact_groups:
        for i in v[1:]:
            dsu.union(v[0], i)
    near_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if train[i]["md5"] == train[j]["md5"]:
                continue
            d = hamming(train[i]["dhash"], train[j]["dhash"])
            if d <= args.max_hamming:
                near_pairs.append((i, j, d))
                dsu.union(i, j)
    src_map = defaultdict(list)
    for i, r in enumerate(train):
        src_map[(manifest[r["name"]]["class_name"], source_key(r["stem"]))].append(i)
    src_groups = [v for v in src_map.values() if len(v) > 1]
    for v in src_groups:
        for i in v[1:]:
            dsu.union(v[0], i)

    groups = defaultdict(list)
    for i in range(n):
        groups[dsu.find(i)].append(i)

    # ---- 2. audit vs the sealed test ---------------------------------------
    md5_test = defaultdict(list)
    for t in test:
        md5_test[t["md5"]].append(t)
    md5_hits, dhash_hits = [], []
    min_ham_test = 65
    min_pair = None
    for i, r in enumerate(train):
        for t in md5_test.get(r["md5"], []):
            md5_hits.append({"train": r["name"], "test": t["name"], "md5": r["md5"]})
        for t in test:
            d = hamming(r["dhash"], t["dhash"])
            if d < min_ham_test:
                min_ham_test, min_pair = d, (r["name"], t["name"])
            if d <= args.max_hamming:
                dhash_hits.append({"train": r["name"], "test": t["name"],
                                   "hamming": d})
    leaked = {i for i in range(n)
              if train[i]["md5"] in md5_test
              or any(hamming(train[i]["dhash"], t["dhash"]) <= args.max_hamming
                     for t in test)}

    # ---- 3. deterministic group-aware split --------------------------------
    by_class = defaultdict(list)
    for g in groups.values():
        cls = manifest[train[g[0]]["name"]]["class_name"]
        by_class[cls].append(g)
    rows, split_of = [], {}
    for cls in sorted(by_class):
        gl = by_class[cls]
        cls_n = sum(len(g) for g in gl)
        target = args.val_frac * cls_n
        gl.sort(key=lambda g: hashlib.sha256(
            f"{args.seed}:{cls}:{source_key(train[g[0]]['stem'])}".encode()
        ).hexdigest())
        val_n = 0
        for g in gl:
            members = [i for i in g if i not in leaked]
            split = "val" if val_n < target and members else "train"
            if split == "val":
                val_n += len(members)
            for i in g:
                split_of[i] = ("excluded_leak" if i in leaked else split)
    for i, r in enumerate(train):
        m = manifest[r["name"]]
        rows.append({"file": r["name"], "class_name": m["class_name"],
                     "class_index": m["class_index"],
                     "split": split_of[i],
                     "group": f"{m['class_name']}::{source_key(r['stem'])}"})

    # ---- 4. cross-split audit ------------------------------------------------
    def side(i):
        return split_of[i]
    cross_md5, cross_near = [], []
    idx = list(range(n))
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            si, sj = side(i), side(j)
            if si == sj or "excluded" in (si, sj):
                continue
            if train[i]["md5"] == train[j]["md5"]:
                cross_md5.append((train[i]["name"], train[j]["name"]))
            d = hamming(train[i]["dhash"], train[j]["dhash"])
            if d <= args.max_hamming:
                cross_near.append((train[i]["name"], train[j]["name"], d))

    def counts(sel):
        c = defaultdict(int)
        for r in rows:
            if sel(r["split"]):
                c[r["class_name"]] += 1
        return dict(sorted(c.items()))

    sizes = sorted((len(g) for g in groups.values()), reverse=True)
    out = {
        "inputs": {"train_images": args.train_images, "manifest": args.manifest,
                   "test_dir": args.test_dir, "n_train": n, "n_test": len(test)},
        "params": {"max_hamming": args.max_hamming,
                   "val_frac": args.val_frac, "seed": args.seed},
        "grouping": {
            "exact_md5_duplicate_groups": len(exact_groups),
            "near_dup_pairs_ham_le_t": len(near_pairs),
            "same_source_groups": len(src_groups),
            "n_components": len(groups),
            "largest_component": sizes[0],
            "components_gt1": sum(1 for s in sizes if s > 1),
        },
        "splits": {
            "train": {"n": sum(1 for r in rows if r["split"] == "train"),
                      "per_class": counts(lambda s: s == "train")},
            "val": {"n": sum(1 for r in rows if r["split"] == "val"),
                    "per_class": counts(lambda s: s == "val")},
            "excluded_leak": sum(1 for r in rows
                                 if r["split"] == "excluded_leak"),
        },
        "vs_sealed_test": {
            "md5_collisions": md5_hits,
            "dhash_le_t_collisions": dhash_hits,
            "min_hamming": min_ham_test,
            "min_hamming_pair": min_pair,
        },
        "cross_split": {
            "md5_collisions": cross_md5,
            "dhash_le_t_pairs": cross_near,
        },
    }
    ok = (not md5_hits and not dhash_hits and not cross_md5 and not cross_near
          and not leaked)
    out["verdict"] = "PASS" if ok else "FAIL"

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "split.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "class_name", "class_index",
                                          "split", "group"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["split"], r["class_name"],
                                                r["file"])))
    with open(os.path.join(args.out_dir, "audit.json"), "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps({"grouping": out["grouping"],
                      "splits": {k: (v["n"] if isinstance(v, dict) else v)
                                 for k, v in out["splits"].items()},
                      "vs_test_min_hamming": min_ham_test,
                      "md5_vs_test": len(md5_hits),
                      "dhash_vs_test": len(dhash_hits),
                      "cross_md5": len(cross_md5),
                      "cross_dhash": len(cross_near),
                      "verdict": out["verdict"]}, indent=2), flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
