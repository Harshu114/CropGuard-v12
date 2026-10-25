# PROGRESS.md: CropGuard Research & Paper Fixes

**Last Updated:** 2026-10-26 01:31 IST  
**Current Git Branch:** `paper-fixes`  
**Current HEAD:** `e092f3c`  
**Working Directory:** `01_LIVE/CropGuard_Final` (with top-level layout in `CropGuard/`)

---

## 1. Completed Tasks Summary

| Task | Status | Proof / Artifact | Key Numbers / Outcome |
|---|---|---|---|
| **Part A: Tidy Workspace Layout** | **DONE** | Commit `bca1527` | Clean directory structure: `experiments/`, `experiments/_archive/`, `paper/`, `results/`, `docs/`, `WORKSPACE_MAP.md`. Canonical copies in `results/`. |
| **B1: Field Split & Leakage Audit** | **DONE** | `artifacts/field_val_split_v1/audit.json` | 591 train / 151 val split. `image_0968.jpg` excluded. Min Hamming to 79 test set = 9 ($\ge 6$). Verdict: PASS. |
| **B2: Pre-registration (Track 1 KD)** | **DONE** | Commit `bdbc600`, `experiments/distill/prereg.md` | Primary: Field val macro-$F_1$ (letterbox). Seeds: 42, 1337, 2024, 777, 9999. Accept iff mean gain $\ge +0.020$, $\ge 4/5$ seeds improve, max loss $\le -0.020$. Noise floor caveat included. |
| **B3–B5: Distillation Drivers & Kaggle Runbook** | **DONE** | Commit `e1e5e6e`, `experiments/distill/` | `train_teacher.py` (EfficientNetV2-S), `train_student_kd.py` (CropGuard KD ON vs OFF), `RUNBOOK.md` with exact Kaggle commands and 2-session run order. |
| **Track 2 (C1–C4): Paper Draft Reconciliation** | **DONE** | Commit `8ca80fe`, `paper/main.tex`, `paper/CHANGELOG.md` | Applied all approved fixes from `results/PAPER_FIXES.md`. Added "Strengths and Limitations" section. Compiled with `latexmk -pdf`: 28 pages, 0 errors. |
| **Step 0: Pre-Flight Verification Proofs** | **DONE** | Commit `e092f3c`, `experiments/distill/PRECHECK.md` | (a) Teacher split isolation verified (`train_teacher.py:54-107, 203-237`); (b) Augmentation view mismatch documented & online mode implemented; (c) Runtime budget (85-90 min/seed, 2-session concurrent schedule) documented. |
| **Step 1: Quota Audit & Execution Gate** | **STOPPED** | `experiments/distill/RESULT.md`, `kaggle quota` | `kaggle quota`: 27.44h/30.00h used, **2.56h remaining** (refresh 2026-10-31). 10-run experiment requires 14.83h (12.27h deficit). Pushing stopped per Rule 7. Sealed test sets untouched. |

---

## 2. Verified Headline Numbers in Updated Draft (`paper/main.tex`)

- **Laboratory Benchmark (140 class-valid images, released epoch 61):**
  - Top-1: **0.7714** (bilinear stretch), **0.7286** (letterbox); Macro-$F_1$: **0.7407**
  - Three-seed replication: 0.7000, 0.7643, 0.7857 (mean: **0.7500** $\pm$ 0.0446, 8.57-pt spread)
- **Field Benchmark (79 PlantDoc images):**
  - Deployed letterbox (primary): **0.6456** (51/79 correct, 95% CI [0.536, 0.741]; 3-seed mean: **0.6245** $\pm$ 0.0401)
  - Bilinear stretch (secondary): **0.6582** (52/79 correct, 95% CI [0.549, 0.753]; 3-seed mean: **0.6118**, range 0.5443--0.6835)
  - Clean field ($n=78$, excluding near-duplicate): **0.6410** letterbox, **0.6538** stretch
- **Selective Confidence Abstention Gate (shipped point):**
  - Thresholds: $T=0.92263$, $p_{\text{thresh}} = 0.5270$, $e_{\text{thresh}} = -4.1782$
  - Full field (79 images): Coverage = **46.84%** (37/79 kept); Answered accuracy = **81.08%** (30/37 correct, Wilson 95% CI [65.79%, 90.52%]); Macro-$F_1$ = **0.7469** (small-sample diagnostic result, $n=37$)
  - Clean field (78 images): Coverage = **47.44%** (37/78 kept); Answered accuracy = **81.08%** (suspect test image refused by gate)
- **Data Integrity & Label Repair:**
  - Mask repair: Test lesion IoU lifted from **0.0761** to **0.5114** ($6.7\times$ lift)
  - Channel containment: rose from **0.5119** to **0.9007** (v9) and **0.9142** (v11)
- **Negative & Control Findings:**
  - Box AP Oracle: Ground-truth masks converted to connected components yield mAP@0.50 of **0.023**, proving annotation label mismatch rather than coordinate bug (detector collapsed to 0.0225 in v10 and is removed)
  - Same-seed noise floor: Seed 1337 identical pipeline replicates exhibited a **4.64-percentage-point** validation top-1 spread (0.7086 vs 0.7550)
  - Stage 0a (ImageNet normalisation): REJECTED on validation (mean macro-$F_1$ $-0.0025$, mean top-1 $-0.0110$)
  - Multi-task comparison: Single-task FasterNet-T0 matches or exceeds CropGuard on classification (0.7643--0.8000 lab, 0.6582--0.7468 field)

---

## 3. Active Status & Next Steps

- **Active Session State:** Kaggle execution stopped per Rule 7 due to insufficient weekly GPU quota (2.56h remaining vs 14.83h required). Full audit in `experiments/distill/RESULT.md`.
- **Sealed Test Integrity:** Sealed test sets (140 lab, 79 field) remain completely UNTOUCHED per Rule 4.
- **Paper State:** Draft `paper/main.tex` is fully reconciled, compiled (28 pages, 0 errors), and ready.
- **Next Step:** Awaiting weekly GPU quota refresh (2026-10-31) or alternative GPU compute to execute the pre-registered 10-run distillation suite.
