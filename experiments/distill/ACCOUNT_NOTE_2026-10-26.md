# Account Note: Re-homing to Second Kaggle Account (`harshuu114`)

**Date:** 2026-10-26  
**Status:** DATED ADDENDUM / MIGRATION RECORD  
**File:** `experiments/distill/ACCOUNT_NOTE_2026-10-26.md`  
**Branch:** `paper-fixes`

---

## 1. Reason for Migration

The primary Kaggle account (`ganrajlongadge`, and associated `harshalnandeshwar`) has **27.44h / 30.00h** weekly GPU quota consumed, leaving only **2.56h remaining** until the weekly refresh on 2026-10-31T00:00:00 UTC. The pre-registered distillation experiment requires approximately 14.8 GPU-hours (10 student runs of ~88 minutes each plus teacher fine-tuning). Attempting to run on the primary account triggers Hard Rule 7 and risks mid-run execution kill.

The user has provisioned a fresh, authenticated second Kaggle account:
- **Account Username:** `harshuu114`
- **Authentication Method:** Kaggle API Access Token (`KGAT_...`)
- **GPU Quota Available:** **30.00h / 30.00h remaining** (0.00h used)

---

## 2. Invariance of Science & Pre-Registration

> **Formal Statement:**  
> The pre-registration (`experiments/distill/prereg.md`) and pre-registered accept rule remain **COMPLETELY UNCHANGED**.  
> The scientific hypothesis, model architectures (FasterNet-T0 student, EfficientNetV2-S teacher), resolution ($320\times320$), loss formulation ($\tau=3.0, \alpha=0.5$), dataset splits (683 lab train, 151 lab val, 591 field train, 151 field val, 79 sealed field test), 5 evaluation seeds (`[42, 1337, 2024, 777, 9999]`), and accept rule ($\bar{\Delta} \ge +0.020$, $\ge 4/5$ seeds improve, no seed loses $>0.020$) are **100% identical**. Only the hosting account slug changes.

---

## 3. Dataset & Kernel Slug Mapping

| Component | Old Slug | New Slug (`harshuu114`) | Kaggle Input Mount Path |
|---|---|---|---|
| **Code Dataset** | `ganrajlongadge/cropguard-v12-code` | `harshuu114/cropguard-kd-code` | `/kaggle/input/cropguard-kd-code` |
| **Benchmark Corpus** | `ganrajlongadge/cropguard-v7-diagnostics-input` | `harshuu114/cropguard-benchmark-corpus` | `/kaggle/input/cropguard-benchmark-corpus` |
| **PlantDoc Field Train** | `ganrajlongadge/cropguard-plantdoc-tomato-train` | `harshuu114/cropguard-plantdoc-tomato-train` | `/kaggle/input/cropguard-plantdoc-tomato-train` |
| **Field Validation Split** | *New Standalone* | `harshuu114/cropguard-field-split` | `/kaggle/input/cropguard-field-split` |
| **PlantDoc Field Test** | `ganrajlongadge/cropguard-plantdoc-test` | `harshuu114/cropguard-plantdoc-test` | `/kaggle/input/cropguard-plantdoc-test` |
| **Teacher Kernel** | `ganrajlongadge/cropguard-kd-teacher` | `harshuu114/cropguard-kd-teacher` | Executed as `harshuu114/cropguard-kd-teacher` |
| **Student Kernel** | `ganrajlongadge/cropguard-kd-student` | `harshuu114/cropguard-kd-student` | Executed as `harshuu114/cropguard-kd-student` |

---

## 4. Script Mount Resolution Protocol

The driver scripts (`train_teacher.py` and `train_student_kd.py`) have been updated to support robust path discovery via environment variables:
- `CROPGUARD_CORPUS_ROOT`: Defaults to `/kaggle/input/cropguard-benchmark-corpus`, falls back to old mount paths, then local staging.
- `CROPGUARD_PD_ROOT`: Defaults to `/kaggle/input/cropguard-plantdoc-tomato-train`, falls back to old mount paths, then local staging.
- `CROPGUARD_SPLIT_CSV`: Defaults to `/kaggle/input/cropguard-field-split/split.csv`, falls back to local `artifacts/field_val_split_v1/split.csv`.
No training or loss logic is altered.

---

## 5. Technical Note: Minimum Hamming Distance Reconciliation (9 vs 13)

The difference in minimum dHash Hamming distance reported between `artifacts/field_val_split_v1/audit.json` (min Hamming = 9) and `PREUPLOAD_CHECK.md` (min Hamming = 13) on the nearest pair (`septoria_leaf_spot__train_Tomato Septoria leaf spot_57.jpg` $\leftrightarrow$ `test_Tomato leaf late blight_2.jpg`) is strictly attributable to PIL's downsampling filter during $9\times8$ image reduction:
- **BILINEAR resampling:** yields horizontal dHash distance = **9** (exact match to `audit.json`).
- **LANCZOS / high-order antialiased resampling:** yields horizontal dHash distance = **13** / 17.

In both implementations, zero pairs have Hamming distance $\le 6$ (contamination threshold), and zero exact MD5 collisions exist between the 591 field training images and the 79 field test images.

