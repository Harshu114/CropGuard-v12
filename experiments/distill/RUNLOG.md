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
| `harshalnandeshwar/cropguard-kd-teacher` | Session 1: Teacher Fine-tuning (GPU) | NvidiaTeslaT4 | COMPLETE | **COMPLETE:** 30 epochs in ~19.5 min. Best Lab Val Macro-F1: **0.7703**, Field Val Acc: **0.6556**, Field Val Macro-F1: **0.5976**. Exported 1,274 unaugmented logits. |
| `harshalnandeshwar/cropguard-kd-student-baseline` | Session 1: Student Baseline | NvidiaTeslaT4 | RUNNING | **RUNNING ON GPU:** `Tesla T4`. Real pace: **17.57s / epoch** (~35.1 min / seed). Seed 42 at Epoch 20+. Projected arm completion: **~20:55 IST**. |
| `harshalnandeshwar/cropguard-kd-student` | Session 2: Student Distillation | NvidiaTeslaT4 | RUNNING | **RUNNING ON GPU:** `Tesla T4` with teacher outputs attached. Real pace: **20.27s / epoch** (~40.5 min / seed). Seed 42 at Epoch 22+. Projected arm completion: **~21:23 IST**. |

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

---

## 5. Live Student Progress & Per-Seed Milestones

| Timestamp (IST) | Arm | Current Seed | Current Epoch | Best Field Val Macro-F1 | Status / Milestone |
|---|---|---|---|---|---|
| 18:33 | Baseline | Seed 42 | 100 / 120 | 0.5891 (live epoch) | Progressing |
| 18:33 | KD | Seed 42 | 87 / 120 | 0.6232 (live epoch) | Progressing |
| 18:39 | Baseline | Seed 42 | 120 / 120 | **0.6684** | **Seed 42 Complete** (Saved to `/kaggle/working/baseline/seed_42/summary.json`) |
| 18:45 | KD | Seed 42 | 120 / 120 | **0.6601** | **Seed 42 Complete** (Saved to `/kaggle/working/kd/seed_42/summary.json`) |
| 19:14 | Baseline | Seed 1337 | 120 / 120 | **0.6507** | **Seed 1337 Complete** (Saved to `/kaggle/working/baseline/seed_1337/summary.json`) |
| 19:21 | KD | Seed 1337 | 108 / 120 | In progress | Epoch 108/120 (Train Loss: 0.2313, Val Acc: 0.5695, Val Macro-F1: 0.5240) |
| 19:21 | Baseline | Seed 2024 | 23 / 120 | In progress | Epoch 23/120 (Train Loss: 0.4494, Val Acc: 0.4437, Val Macro-F1: 0.4579) |
| 19:26 | KD | Seed 1337 | 120 / 120 | **0.6249** | **Seed 1337 Complete** (Saved to `/kaggle/working/kd/seed_1337/summary.json`) |
| 19:33 | Baseline | Seed 2024 | 62 / 120 | In progress | Epoch 62/120 (Train Loss: 0.3342, Val Acc: 0.6490, Val Macro-F1: 0.5978) |
| 19:33 | KD | Seed 2024 | 21 / 120 | In progress | Epoch 21/120 (Train Loss: 0.3971, Val Acc: 0.5828, Val Macro-F1: 0.5633) |
| 19:48 | Baseline | Seed 2024 | 120 / 120 | **0.6403** | **Seed 2024 Complete** (Saved to `/kaggle/working/baseline/seed_2024/summary.json`) |
| 19:50 | Baseline | Seed 777 | 1 / 120 | In progress | Epoch 1/120 (Train Loss: 1.6822, Val Acc: 0.4238, Val Macro-F1: 0.2808) |
| 19:50 | KD | Seed 2024 | 72 / 120 | In progress | Epoch 72/120 (Train Loss: 0.2478, Val Acc: 0.6291, Val Macro-F1: 0.5816) |
| 20:07 | KD | Seed 2024 | 120 / 120 | **0.6701** | **Seed 2024 Complete** (Saved to `/kaggle/working/kd/seed_2024/summary.json`) |
| 20:08 | Baseline | Seed 777 | 62 / 120 | In progress | Epoch 62/120 (Train Loss: 0.3182, Val Acc: 0.5563, Val Macro-F1: 0.5340) |
| 20:08 | KD | Seed 777 | 4 / 120 | In progress | Epoch 4/120 (Train Loss: 1.0896, Val Acc: 0.6093, Val Macro-F1: 0.5023) |
| 20:25 | Baseline | Seed 777 | 120 / 120 | **0.6334** | **Seed 777 Complete** (Saved to `/kaggle/working/baseline/seed_777/summary.json`) |
| 20:26 | Baseline | Seed 9999 | 12 / 120 | In progress | Epoch 12/120 (Train Loss: 0.6493, Val Acc: 0.5960, Val Macro-F1: 0.5310) |
| 20:29 | KD | Seed 777 | 65 / 120 | In progress | Epoch 65/120 (Train Loss: 0.2204, Val Acc: 0.6159, Val Macro-F1: 0.5831) |
| 20:47 | KD | Seed 777 | 120 / 120 | **0.6378** | **Seed 777 Complete** (Saved to `/kaggle/working/kd/seed_777/summary.json`) |
| 20:48 | KD | Seed 9999 | 7 / 120 | In progress | Epoch 7/120 (Train Loss: 0.8726, Val Acc: 0.6424, Val Macro-F1: 0.5477) |
| 20:50 | Baseline | Seed 9999 | 85 / 120 | In progress | Epoch 85/120 (Train Loss: 0.3361, Val Acc: 0.6093, Val Macro-F1: 0.5754) |
| 20:59 | Baseline | Seed 9999 | 120 / 120 | **0.6356** | **Seed 9999 Complete** (Saved to `/kaggle/working/baseline/seed_9999/summary.json`) |
| 21:00 | Baseline | All Seeds | - | **Mean: 0.6457** | **Baseline Arm COMPLETE** (5/5 seeds in 180.4 min) |
| 21:29 | KD | Seed 9999 | 120 / 120 | **0.6482** | **Seed 9999 Complete** (Saved to `/kaggle/working/kd/seed_9999/summary.json`) |
| 21:30 | KD | All Seeds | - | **Mean: 0.6482** | **KD Arm COMPLETE** (5/5 seeds in 209.3 min) |

---

## 6. Final Pre-Registered M7 Evaluation & Decision Verdict

**Decision Verdict: REJECT** (Evaluated by `experiments/distill/m7_paired_analysis.py`)

| Pre-Registered Condition | Required Threshold | Empirical Result | Status |
|---|---|---|---|
| **1. Meaningful Gain** | $\bar{\Delta} \ge +0.020$ | **+0.0025** | **FAIL** |
| **2. Seed Consistency** | $\ge 4/5$ seeds $\Delta_s > 0$ | **3 / 5** | **FAIL** |
| **3. Bounded Downside** | $\min_s \Delta_s \ge -0.020$ | **-0.0258** | **FAIL** |

- **Sample Standard Deviation ($ddof=1$):** `0.0211`
- **95% Paired Bootstrap CI (10,000 resamples):** `[-0.0146, +0.0179]`

### Full 5-Seed Paired Evidence Table (Held-Out Field Validation, 151 Images)

| Seed | Baseline Acc | Baseline Macro-$F_1$ | KD Acc | KD Macro-$F_1$ | $\Delta$ Macro-$F_1$ | Sign ($>0$) |
|---|---|---|---|---|---|---|
| **42** | 0.7285 | 0.6684 | 0.6887 | 0.6601 | **-0.0083** | NO |
| **1337** | 0.6954 | 0.6507 | 0.6821 | 0.6249 | **-0.0258** | NO |
| **2024** | 0.6887 | 0.6403 | 0.7285 | 0.6701 | **+0.0299** | YES |
| **777** | 0.6556 | 0.6334 | 0.6887 | 0.6378 | **+0.0044** | YES |
| **9999** | 0.6755 | 0.6356 | 0.7086 | 0.6482 | **+0.0126** | YES |
| **Mean** | **0.6887** | **0.6457** | **0.6993** | **0.6482** | **+0.0025** | **3/5** |

### Sealed Test Set Embargo Enforced (Rule 3)
As the verdict is **REJECT**, Milestone M8 test evaluation is strictly bypassed: the 140 lab test and 79 field test images remain untouched and unexamined. Zero cherry-picking is enforced.

### Final GPU Quota Accounting
- **Initial Quota (17:15 IST):** 24.16h remaining
- **Post-Teacher Run (17:48 IST):** 23.64h remaining (0.52h consumed)
- **Final Quota at Run Conclusion (21:56 IST):** 17.26h remaining, 12.74h used out of 30.00h (6.38h consumed by concurrent student runs).

