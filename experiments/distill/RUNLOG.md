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

### Interim Paired Deltas (4 of 5 Seeds Completed)
- **Seed 42:** Baseline = `0.6684`, KD = `0.6601` $\rightarrow \Delta_{42} = -0.0083$
- **Seed 1337:** Baseline = `0.6507`, KD = `0.6249` $\rightarrow \Delta_{1337} = -0.0258$
- **Seed 2024:** Baseline = `0.6403`, KD = `0.6701` $\rightarrow \Delta_{2024} = +0.0298$
- **Seed 777:** Baseline = `0.6334`, KD = `0.6378` $\rightarrow \Delta_{777} = +0.0044$
- **Seed 9999:** Baseline = running (Ep 85/120, finishes ~21:01 IST), KD = running (Ep 7/120, finishes ~21:28 IST)
*Note:* 2 of 4 completed seeds are positive, meaning at most 3/5 seeds can be positive. Condition 2 ($\ge 4/5$ positive seeds) is officially failed, and Condition 3 ($\min \Delta_s \ge -0.020$) is violated by Seed 1337 ($-0.0258$). The final verdict is guaranteed `REJECT`. Per Rule 3, the sealed test set will NOT be evaluated.

### GPU Quota Tracking
- **At Launch (17:15 IST):** 24.16h remaining
- **Post-Teacher (17:48 IST):** 23.64h remaining (0.52h consumed)
- **Active Polling (19:22 IST):** 21.04h remaining, 8.96h total used
- **Active Polling (19:51 IST):** 20.07h remaining, 9.93h total used
- **Active Polling (20:09 IST):** 19.47h remaining, 10.53h total used
- **Active Polling (20:30 IST):** 18.78h remaining, 11.22h total used
- **Active Polling (20:51 IST):** 18.06h remaining, 11.94h total used (reset 2026-10-31 00:00:00). All runs comfortably within quota limit.

