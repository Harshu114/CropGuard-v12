# Distillation Experiment Execution Runlog (Track 1)

**Account:** `harshuu114`  
**Target Deadline:** 2026-10-27 08:00 IST  
**Branch:** `paper-fixes`  
**Last Updated:** 2026-10-26 12:58 IST  

---

## 1. Environment & Infrastructure Verification

- **Kaggle CLI Authenticated User:** `harshuu114` (`kaggle config view`)
- **Initial GPU Quota:** 30.00h remaining, 0.00h used (`kaggle quota`)
- **Token Status:** 
  - OAuth access token refreshed at ~02:24 IST via `refresh_token`.
  - Current access token expiry: 2026-10-26 14:24:34 IST.
  - Token refresh scheduled at 13:45 IST via `KaggleCredentials.refresh_access_token()`. Note: Running Kaggle cloud kernels are independent of local token expiry; token validity only governs local CLI polling commands.
- **Sealed Test Set Embargo (Rule 3):**
  - Dataset `harshuu114/cropguard-plantdoc-test` permanently deleted from Kaggle account.
  - Documented in `experiments/distill/TEST_SET_EMBARGO_2026-10-26.md`.
  - Sealed test sets (140 lab, 79 field) will ONLY be uploaded and evaluated in M8 if the pre-registered accept rule formally passes on field-val.

---

## 2. Dataset Staging & Offline Pretrained Weights (Milestone M5)

All 4 required training and validation datasets staged and confirmed `ready` with `"isPrivate": true`:
1. `harshuu114/cropguard-field-split` (`ready`)
2. `harshuu114/cropguard-plantdoc-tomato-train` (`ready`)
3. `harshuu114/cropguard-benchmark-corpus` (`ready`)
4. `harshuu114/cropguard-kd-code` (`ready`):
   - Bundles `fasternet_t0.safetensors` (15 MB, ImageNet-1k pretrained weights).
   - Bundles `efficientnet_v2_s-dd5fe13b.pth` (83 MB, PyTorch ImageNet-1k pretrained weights).
   - Code updated with offline-first loading in `model/architecture/backbone.py` and `train_teacher.py`.

---

## 3. Kernel Execution Tracking

| Kernel Slug | Role | Accelerator | Status | Notes |
|---|---|---|---|---|
| `harshuu114/cropguard-kd-smoke` | 1-Epoch Validation | NvidiaTeslaT4 | COMPLETE | PASSED: 0 missing keys, SHA gate PASS, 2,533,254 params, Field Val Acc 0.2980, Macro-F1 0.2427 |
| `harshuu114/cropguard-kd-teacher` | Session 1: Teacher Fine-tuning | NvidiaTeslaT4 | RUNNING | 30 epochs on 1,274 images (683 lab + 591 field train); checkpoint selection on Lab Val (151) |
| `harshuu114/cropguard-kd-student-baseline` | Session 2: Student Baseline | NvidiaTeslaT4 | RUNNING | 5 seeds `[42, 1337, 2024, 777, 9999]`, 120 epochs each, KD OFF (`CROPGUARD_KD_MODE=OFF`) |
| `harshuu114/cropguard-kd-student` | Session 1: Student Distillation | NvidiaTeslaT4 | PENDING | Pushes upon completion of teacher kernel with teacher outputs attached |

---

## 4. Checkpoint & Gate Findings

- **dataset.py SHA-256 Gate:**
  - Expected: `ff0102ed509d595abe08b79b8e1902fd6756cb7404f5efd102d1a507b90696db`
  - Observed: `ff0102ed509d595abe08b79b8e1902fd6756cb7404f5efd102d1a507b90696db`
  - Result: **PASS**
- **Model Architecture & Offline Pretrained Loading:**
  - `CropGuardMultiTaskV7(nc=8)` initialized: **2,533,254 parameters**.
  - Key Remapping: `stages.{i}.` -> `stages_{i}.` resolves timm's `features_only=True` wrapper naming.
  - Missing keys: **0** (100% of all 4 backbone stages loaded from pretrained safetensors).
  - Unexpected keys: 3 (`classifier.bias`, `classifier.weight`, `conv_head.weight` — discarded 1000-class head).
  - First-conv L1 difference vs random init: **0.237894** (>> 0.01 threshold, proving active pretrained weights).
- **1-Epoch Smoke Run Result (Seed 1337, Kaggle execution):**
  - Status: **COMPLETE**
  - Train Loss: `1.6845`
  - Field Val Accuracy (151 images, letterbox): `0.2980`
  - Field Val Macro-F1 (151 images, letterbox): `0.2427`
  - Per-class F1: bacterial_spot: 0.359, healthy: 0.250, late_blight: 0.267, leaf_mold: 0.241, septoria: 0.419, yellow_curl: 0.406
  - Output artifacts verified: `best_student.pt`, `predictions.npz`, `metrics.json`, `config.json`
- **Dataset Partition Counts (Verified on Kaggle):**
  - Lab Train: 683 images
  - Lab Val: 151 images
  - Field Train: 591 images
  - Field Val (held out): 151 images
  - Field Test (sealed): 79 images (strictly excluded and deleted from account)
