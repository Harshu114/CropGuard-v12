#!/usr/bin/env python3
"""Live MD5 + dHash(<=6) leakage audit over every benchmark split we publish.

Splits covered (paths are arguments, nothing is hardcoded to a host):
  * lab corpus   : train / val / test  (PlantSeg-derived, 715 / 156 / 150)
  * field train  : 742 PlantDoc tomato train images
  * field test   : the 79 sealed PlantDoc tomato test images

Pairs reported:
  lab_train|val, lab_train|test, lab_val|test      -- cross-split contamination
  lab_train|field_test                              -- the LEAK_STEMS question
  lab_val|field_test, lab_test|field_test           -- for completeness
  field_train|field_test                            -- must be 0/0

Every collision is written with both filenames. Exit code is non-zero if any
lab cross-split pair or the field train|test pair is contaminated; lab-vs-field
hits are reported (and checked against the driver's LEAK_STEMS) rather than
fatal, because those stems are dropped at training time by design.
"""
import argparse
import hashlib
import io
import json
import os
import time
from pathlib import Path

from PIL import Image

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Must equal LEAK_STEMS in kaggle/v12/cropguard-v12-norm.py:129-131.
LEAK_STEMS = {
    "tomato_early_blight_google_0043", "tomato_early_blight_google_0235",
    "tomato_late_blight_google_0091", "tomato_leaf_mold_google_0104",
    "tomato_septoria_leaf_spot_google_0223",
}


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


def collect(root):
    out = []
    for dp, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                out.append(os.path.join(dp, f))
    return sorted(out)


def hash_files(paths):
    rows = []
    for p in paths:
        with open(p, "rb") as f:
            b = f.read()
        try:
            dh = dhash64(b)
        except Exception:
            dh = None
        rows.append({"path": p, "name": os.path.basename(p),
                     "stem": os.path.splitext(os.path.basename(p))[0],
                     "md5": hashlib.md5(b).hexdigest(), "dhash": dh})
    return rows


def compare(left, right, max_hamming):
    md5_inv = {}
    for r in left:
        md5_inv.setdefault(r["md5"], []).append(r)
    md5_hits = []
    for t in right:
        for r in md5_inv.get(t["md5"], []):
            md5_hits.append({"left": r["path"], "right": t["path"],
                             "left_name": r["name"], "right_name": t["name"],
                             "md5": t["md5"]})
    dhash_hits = []
    for t in right:
        if t["dhash"] is None:
            continue
        for r in left:
            if r["dhash"] is None:
                continue
            d = hamming(t["dhash"], r["dhash"])
            if d <= max_hamming:
                dhash_hits.append({"left": r["path"], "right": t["path"],
                                   "left_name": r["name"], "right_name": t["name"],
                                   "hamming": d})
    return md5_hits, dhash_hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab-root", required=True,
                    help="dir holding images/{train,val,test}")
    ap.add_argument("--field-train-dir", required=True)
    ap.add_argument("--field-test-dir", required=True)
    ap.add_argument("--out", default="artifacts/audit/leakage_audit.json")
    ap.add_argument("--max-hamming", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()

    lab = {}
    for split in ("train", "val", "test"):
        p = collect(os.path.join(args.lab_root, "images", split))
        lab[split] = hash_files(p) if p else []
        print(f"lab {split}: {len(lab[split])} images", flush=True)
    ftr = hash_files(collect(args.field_train_dir))
    fte = hash_files(collect(args.field_test_dir))
    print(f"field train: {len(ftr)}  field test: {len(fte)}", flush=True)

    pairs = [
        ("lab_train", lab["train"], "lab_val", lab["val"], True),
        ("lab_train", lab["train"], "lab_test", lab["test"], True),
        ("lab_val", lab["val"], "lab_test", lab["test"], True),
        ("lab_train", lab["train"], "field_test", fte, False),
        ("lab_val", lab["val"], "field_test", fte, False),
        ("lab_test", lab["test"], "field_test", fte, False),
        ("field_train", ftr, "field_test", fte, True),
    ]
    results = {}
    fatal = False
    for lname, lrows, rname, rrows, must_be_clean in pairs:
        md5_hits, dhash_hits = compare(lrows, rrows, args.max_hamming)
        stems = sorted({h["left_name"].rsplit(".", 1)[0] for h in dhash_hits}
                       | {h["left_name"].rsplit(".", 1)[0] for h in md5_hits})
        key = f"{lname}__vs__{rname}"
        results[key] = {
            "left_n": len(lrows), "right_n": len(rrows),
            "md5_collisions": md5_hits,
            "dhash_le_max_collisions": dhash_hits,
            "colliding_left_stems": stems,
            "stems_all_in_LEAK_STEMS": all(s in LEAK_STEMS for s in stems)
            if stems else None,
            "verdict": "CLEAN" if not md5_hits and not dhash_hits else "COLLISIONS",
        }
        if must_be_clean and (md5_hits or dhash_hits):
            fatal = True
        print(f"{key}: md5={len(md5_hits)} dhash<={args.max_hamming}={len(dhash_hits)}"
              f" stems={stems}", flush=True)

    lab_field = results["lab_train__vs__field_test"]
    unexplained = [s for s in lab_field["colliding_left_stems"]
                   if s not in LEAK_STEMS]
    out = {
        "protocol": f"MD5 exact + 64-bit dHash (9x8 gray) Hamming <= {args.max_hamming}",
        "inputs": {"lab_root": args.lab_root,
                   "field_train_dir": args.field_train_dir,
                   "field_test_dir": args.field_test_dir,
                   "lab_counts": {k: len(v) for k, v in lab.items()},
                   "field_train_n": len(ftr), "field_test_n": len(fte)},
        "LEAK_STEMS_checked": sorted(LEAK_STEMS),
        "lab_field_test_collisions_not_in_LEAK_STEMS": unexplained,
        "pairs": results,
        "verdict": ("CONTAMINATED" if fatal or unexplained else "PASS"),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"verdict": out["verdict"],
                      "unexplained_lab_vs_field": unexplained,
                      "pairs": {k: v["verdict"] for k, v in results.items()}},
                     indent=2))
    print(f"[saved] {args.out}")
    if out["verdict"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
