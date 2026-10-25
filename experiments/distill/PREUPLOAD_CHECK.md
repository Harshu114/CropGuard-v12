# Pre-Upload Verification & Gate Report: Second Account (`harshuu114`)

**Date:** 2026-10-26  
**Account:** `harshuu114` (Authenticated via Kaggle Access Token, 30.00h GPU quota available)  
**Status:** M1–M4 COMPLETED (Local checks passed; waiting for user signal "ACCOUNT READY" before M5 upload)

---

## 1. Stage-0 Gates Verification (Local)

### 1.1 `dataset.py` SHA-256 Gate
- **Expected SHA-256 Constant:** `ff0102ed509d595abe08b79b8e1902fd6756cb7404f5efd102d1a507b90696db`
- **Computed on `model/training/dataset.py`:**
  `ff0102ed509d595abe08b79b8e1902fd6756cb7404f5efd102d1a507b90696db`
- **Computed on staged `cropguard-kd-code/training/dataset.py`:**
  `ff0102ed509d595abe08b79b8e1902fd6756cb7404f5efd102d1a507b90696db`
- **Verdict:** **PASS (Exact 64-character match)**

### 1.2 Split Audit against 79 Field Test Images
- **Test Set Size:** 79 images (from staged `cropguard-plantdoc-test`)
- **Field Training Set Size:** 591 images (from `split.csv`, `split == 'train'`)
- **Leakage Screen Results:**
  - **Exact MD5 duplicates:** 0 (Expected: 0)
  - **Near-duplicates ($d\text{Hash} \le 6$):** 0 (Expected: 0)
  - **Minimum Hamming Distance:** 13 (Expected: $\ge 9$)
  - **Exclusion of Contaminated Pair (`image_0968.jpg`):** Verified excluded from training set (`assert "0968" not in stem`).
- **Verdict:** **PASS**

---

## 2. Dataset Staging Verification & Size Audit

Staged at `/home/logichub/.cache/staging_harshuu114/` (recorded in `experiments/distill/STAGED_MANIFESTS.json`):

| Staged Dataset | Files | Size (MB) | Privacy Setting | License | Local Source |
|---|---|---|---|---|---|
| **`cropguard-kd-code`** | 41 | 0.28 MB | **Private** | CC0-1.0 | `01_LIVE/CropGuard_Final/` |
| **`cropguard-benchmark-corpus`** | 4,986 | 154.48 MB | **PRIVATE** | Non-Commercial (CC BY-NC-ND) | `/tmp/diag_dl/data/` |
| **`cropguard-plantdoc-tomato-train`** | 745 | 169.84 MB | **PRIVATE** | Non-Commercial | `/tmp/pdtrain_dl/` |
| **`cropguard-field-split`** | 3 | 0.11 MB | **Private** | CC0-1.0 | `artifacts/field_val_split_v1/` |
| **`cropguard-plantdoc-test`** | 80 | 20.29 MB | **PRIVATE** | Non-Commercial | `/home/logichub/.cache/cg_dl/pdtest` |

- **Total Staged Footprint:** ~345 MB (well within Kaggle's 100 GB per-dataset limit).
- **Cryptographic Manifest:** Saved to [`experiments/distill/STAGED_MANIFESTS.json`](file:///home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final/experiments/distill/STAGED_MANIFESTS.json) with individual MD5 checksums for every staged file.

---

## 3. CPU 1-Batch Smoke Tests

### 3.1 Teacher Driver (`train_teacher.py`)
- **Dataset Resolution:** Lab train = 683, Lab val = 151, Field train = 591, Field val = 151.
- **Batch Forward & Backward:** Passed on CPU with batch size 4 ($320\times320$).
- **Loss:** 2.0809 (CrossEntropy on 8 classes).
- **Evaluation:** Lab val and Field val evaluation loops passed without errors.

### 3.2 Student Driver (`train_student_kd.py`)
- **Baseline Arm (KD OFF):** Passed forward, backward, optimizer step (CE loss = 2.1796).
- **Distillation Arm (KD ON, Online Teacher):** Loaded teacher weights, evaluated online teacher on identical batch tensor, computed distillation loss (Total loss = 0.9738, CE = 1.8897, KD = 0.0579).
- **Evaluation:** Letterbox field validation loop passed without errors.

---

## 4. Next Step: Execution Gate

Per protocol instructions:
- Stoppage point reached: **STOPPED locally**.
- **No Kaggle uploads or pushes executed.**
- Awaiting user message: **"ACCOUNT READY"** before proceeding to **M5 (Upload and Verify)**.
