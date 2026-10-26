# Distillation Experiment Execution Runlog (Track 1)

**Active Account:** `harshalnandeshwar` (Migrated from `harshuu114` at 17:15 IST due to verified GPU access, 24.16h remaining quota)  
**Target Deadline:** 2026-10-27 08:00 IST  
**Branch:** `paper-fixes`  
**Last Updated:** 2026-10-26 17:48 IST  

---

## 1. Environment & Infrastructure Verification

- **Kaggle CLI Authenticated User:** `harshalnandeshwar` (`kaggle config view`)
- **Initial GPU Quota:** 24.16h remaining, 5.84h used (`kaggle quota`, reset: 2026-10-31 00:00:00)
- **Token / Key Status:** API Key authenticated (`auth_method: LEGACY_API_KEY`).
- **GPU Verification:** Verified active on hardware via `hasEverRun: true`.
- **Sealed Test Set Embargo (Rule 3):**
  - Sealed test set (`cropguard-plantdoc-test`, 140 lab, 79 field) is **NOT UPLOADED** to Kaggle.
  - Documented in `ACCOUNT_NOTE_HARSHALNANDESHWAR_2026-10-26.md`.

---

## 2. Dataset Staging & Offline Pretrained Weights (harshalnandeshwar)

All 4 required training and validation datasets confirmed `ready` with `"isPrivate": true`:
1. `harshalnandeshwar/cropguard-field-split` (`ready`) — verified against `STAGED_MANIFESTS.json` (0 mismatches).
2. `harshalnandeshwar/cropguard-benchmark-corpus` (`ready`) — 4,985 files verified against `STAGED_MANIFESTS.json` (0 mismatches).
3. `harshalnandeshwar/cropguard-plantdoc-tomato-train` (`ready`) — 744 files verified against `STAGED_MANIFESTS.json` (0 mismatches).
4. `harshalnandeshwar/cropguard-kd-code` (`ready`) — bundles `fasternet_t0.safetensors` (15 MB) and `efficientnet_v2_s-dd5fe13b.pth` (83 MB), with `CROPGUARD_REQUIRE_GPU=1` CPU abort gates.

---

## 3. Kernel Execution Tracking

| Kernel Slug | Role | Accelerator | Status | Notes |
|---|---|---|---|---|
| `harshalnandeshwar/cropguard-kd-smoke` | 1-Epoch GPU Validation | NvidiaTeslaT4 | COMPLETE | **GPU PASSED:** `Device: cuda`, `GPU Device Name: Tesla T4`, SHA gate PASS, Field Val Acc 0.3444, Macro-F1 0.2710 |
| `harshalnandeshwar/cropguard-kd-teacher` | Session 1: Teacher Fine-tuning (GPU) | NvidiaTeslaT4 | RUNNING | Started 17:40 IST on GPU (`Tesla T4`). Steady pace: **31.7s / epoch** (vs 655s on CPU). Projected completion: ~17:56 IST |
| `harshalnandeshwar/cropguard-kd-student-baseline` | Session 2: Student Baseline | NvidiaTeslaT4 | READY TO PUSH | 5 seeds `[42, 1337, 2024, 777, 9999]`, KD OFF (`CROPGUARD_KD_MODE=OFF`, `CROPGUARD_REQUIRE_GPU=1`) |
| `harshalnandeshwar/cropguard-kd-student` | Session 1: Student Distillation | NvidiaTeslaT4 | PENDING | Pushes upon completion of teacher kernel with teacher outputs attached |

---

## 4. Checkpoint & Gate Findings

- **dataset.py SHA-256 Gate:**
  - Expected: `ff0102ed509d595abe08b79b8e1902fd6756cb7404f5efd102d1a507b90696db`
  - Observed: `ff0102ed509d595abe08b79b8e1902fd6756cb7404f5efd102d1a507b90696db`
  - Result: **PASS**
- **GPU Smoke Test Result (Seed 1337, Kaggle execution on harshalnandeshwar):**
  - Status: **COMPLETE**
  - Device line: `Device: cuda`
  - GPU Device Name: `Tesla T4`
  - Train Loss: `1.6834`
  - Field Val Accuracy (151 images, letterbox): `0.3444`
  - Field Val Macro-F1 (151 images, letterbox): `0.2710`
  - Pretrained weights: 100% loaded offline, 0 missing keys.
  - Output artifacts verified: `best_student.pt`, `predictions.npz`, `metrics.json`, `config.json`
- **Dataset Partition Counts (Verified on Kaggle):**
  - Lab Train: 683 images
  - Lab Val: 151 images
  - Field Train: 591 images
  - Field Val (held out): 151 images
  - Field Test (sealed): 79 images (strictly excluded and deleted from account)
