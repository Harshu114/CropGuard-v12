# Move Plan & Dependency Inventory: Second Account (`harshuu114`)

**Date:** 2026-10-26  
**Account:** `harshuu114`  
**Purpose:** Re-home datasets and kernels to `harshuu114` to complete pre-registered Knowledge Distillation (Track 1) following primary account GPU quota exhaustion (2.56h remaining).  
**Pre-Registration Policy:** Preregistration (`prereg.md`) and pre-registered accept rule remain completely unaltered.

---

## 1. Dataset & Kernel Dependency Inventory

| Item | Old Slug | New Slug (`harshuu114/`) | Mount Path (`/kaggle/input/...`) | Local Source Folder | Contains Licensed Data (Y/N) | Visibility | Purpose |
|---|---|---|---|---|---|---|---|
| **Code Dataset** | `ganrajlongadge/cropguard-v12-code` | `harshuu114/cropguard-kd-code` | `/kaggle/input/cropguard-kd-code` | Staged from `01_LIVE/CropGuard_Final/` | N (code only) | **Private** | Provides architecture, training modules, and driver wrappers |
| **Benchmark Corpus** | `ganrajlongadge/cropguard-v7-diagnostics-input` + `ganrajlongadge/cropguard-v9-filled-masks` | `harshuu114/cropguard-benchmark-corpus` | `/kaggle/input/cropguard-benchmark-corpus` | `/tmp/diag_dl/data` | **Y** (PlantSeg-derived benchmark corpus, CC BY-NC-ND) | **PRIVATE (Strictly Enforced)** | 683 lab train + 151 lab val pathology-labelled images with filled lesion & leaf masks |
| **PlantDoc Field Train** | `ganrajlongadge/cropguard-plantdoc-tomato-train` | `harshuu114/cropguard-plantdoc-tomato-train` | `/kaggle/input/cropguard-plantdoc-tomato-train` | `/tmp/pdtrain_dl` | **Y** (PlantDoc research dataset) | **PRIVATE (Strictly Enforced)** | 742 field tomato images and `manifest.csv` |
| **Field Validation Split** | *New Standalone Dataset* | `harshuu114/cropguard-field-split` | `/kaggle/input/cropguard-field-split` | `artifacts/field_val_split_v1/` | N (split definitions & hash audit) | **Private** | `split.csv` (591 train / 151 val) and `audit.json` |
| **PlantDoc Field Test** | `ganrajlongadge/cropguard-plantdoc-test` | `harshuu114/cropguard-plantdoc-test` | `/kaggle/input/cropguard-plantdoc-test` | `/home/logichub/.cache/cg_dl/pdtest` | **Y** (PlantDoc test images) | **PRIVATE (Strictly Enforced)** | 79 sealed field test images (embargoed until accept rule evaluates) |
| **Teacher Kernel** | `ganrajlongadge/cropguard-kd-teacher` | `harshuu114/cropguard-kd-teacher` | `/kaggle/working/teacher` | `experiments/distill/teacher/` | N (script) | **Private** | Trains EfficientNetV2-S teacher on 683 lab + 591 field train; exports `teacher_best.pt` & `teacher_logits.pt` |
| **Student Kernel** | `ganrajlongadge/cropguard-kd-student` | `harshuu114/cropguard-kd-student` | `/kaggle/working/` | `experiments/distill/student/` | N (script) | **Private** | Runs 5 seeds under Baseline (KD OFF) and Distillation (KD ON) |

---

## 2. Licensing Compliance Statement (Rule R6)

1. The benchmark corpus derived from PlantSeg contains data subject to CC BY-NC-ND non-commercial, no-derivatives licensing and is not redistributable publicly.
2. Every Kaggle dataset containing benchmark images or masks (`cropguard-benchmark-corpus`), PlantDoc field training images (`cropguard-plantdoc-tomato-train`), or PlantDoc field test images (`cropguard-plantdoc-test`) **MUST BE CREATED WITH `"isPrivate": true`**.
3. Under no circumstances will any of these datasets be published or toggled to public.
