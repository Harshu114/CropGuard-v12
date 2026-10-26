# HANDOFF.md: CropGuard Research Status

**Date:** 2026-10-26 21:58 IST  
**Repo:** `/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final`  
**Current Branch:** `paper-fixes`  
**Active Kaggle Account:** `harshalnandeshwar` (Verified GPU access, 17.26h quota remaining)  
**Status:** M1–M7 and M9 FULLY COMPLETED / M8 SKIPPED PER PRE-REGISTRATION RULE 3 (REJECT)

---

## 1. Executive Summary & Final Distillation Verdict

The pre-registered Track 1 Knowledge Distillation experiment has **completed all 10 scheduled runs** (5 baseline seeds + 5 KD seeds, 120 epochs each) on Kaggle Nvidia Tesla T4 GPUs ahead of schedule.

- **Formal Decision Verdict:** **`REJECT`** (Distillation: **Tested, Pre-Registered, NOT ACCEPTED**)
- **Empirical Statistics (Held-Out Field Validation, 151 images):**
  - Paired Mean Delta: $\bar{\Delta} = \mathbf{+0.0025}$ (+0.25%, fails $\ge +0.020$ threshold)
  - Seed Consistency: **3 / 5** positive seeds (fails $\ge 4/5$ threshold)
  - Bounded Downside: $\min_s \Delta_s = \mathbf{-0.0258}$ (-2.58%, fails $\ge -0.020$ threshold)
  - Sample Standard Deviation ($ddof=1$): $s = \mathbf{0.0211}$
  - 95% Paired Bootstrap Confidence Interval: `[-0.0146, +0.0179]` (spans zero)
- **Sealed Test Set Embargo Enforced (Rule 3):** Milestone M8 is strictly bypassed; the 140 lab test and 79 field test images remain untouched and unexamined. Zero cherry-picking is enforced.

---

## 2. Complete 5-Seed Paired Evidence Table

| Seed | Baseline Acc | Baseline Macro-$F_1$ | KD Acc | KD Macro-$F_1$ | $\Delta$ Macro-$F_1$ | Positive Gain? |
|---|---|---|---|---|---|---|
| **42** | 0.7285 | 0.6684 | 0.6887 | 0.6601 | **-0.0083** | No |
| **1337** | 0.6954 | 0.6507 | 0.6821 | 0.6249 | **-0.0258** | No |
| **2024** | 0.6887 | 0.6403 | 0.7285 | 0.6701 | **+0.0299** | **Yes** |
| **777** | 0.6556 | 0.6334 | 0.6887 | 0.6378 | **+0.0044** | **Yes** |
| **9999** | 0.6755 | 0.6356 | 0.7086 | 0.6482 | **+0.0126** | **Yes** |
| **Mean** | **0.6887** | **0.6457** | **0.6993** | **0.6482** | **+0.0025** | **3 / 5** |

*Key Scientific Insight:* Distilling from an EfficientNetV2-S teacher (lab-val F1: 0.7703, field-val F1: 0.5976) into a 2.53M-param FasterNet-T0 student exhibits high seed sensitivity ($s=0.0211$ vs effect $+0.0025$). It provides no reliable general domain-transfer benefit over standard supervised learning on field imagery.

---

## 3. Completed Deliverables Checklist

| Milestone | Deliverable | Status | Proof / Location |
|---|---|---|---|
| **M1** | Dependency & Account Plan | **DONE** | `experiments/distill/MOVE_PLAN.md` |
| **M2** | Local Dataset Staging & Hashes | **DONE** | `experiments/distill/STAGED_MANIFESTS.json` (all MD5 matched) |
| **M3** | Account Migration Note | **DONE** | `experiments/distill/ACCOUNT_NOTE_HARSHALNANDESHWAR_2026-10-26.md` |
| **M4** | Pre-Upload & Code Checks | **DONE** | `experiments/distill/PREUPLOAD_CHECK.md` (`dataset.py` SHA verified) |
| **M5** | Upload Private Datasets & 1-Epoch GPU Smoke | **DONE** | `harshalnandeshwar/cropguard-kd-smoke` (`Device: cuda`, `Tesla T4`) |
| **M6** | Teacher & Concurrent Student GPU Runs | **DONE** | `harshalnandeshwar/cropguard-kd-teacher` (30 ep, 19.5 min), `cropguard-kd-student-baseline` (5 seeds, 180.4 min), `cropguard-kd-student` (5 seeds, 209.3 min). |
| **M7** | Output Download & Paired Analysis | **DONE** | `experiments/distill/RESULT.md`, `m7_paired_analysis.py` |
| **M8** | Test Set Evaluation (Accept Only) | **SKIPPED** | Rule 3 enforced (Verdict = REJECT; sealed test set strictly untouched) |
| **M9** | Documentation & Paper Numbers | **DONE** | `results/RESULTS_FOR_PAPER.md`, `PROGRESS.md`, `RUNLOG.md`, `HANDOFF.md` |

---

## 4. Hardware & Quota Accounting

- **Kaggle Account:** `harshalnandeshwar`
- **Initial Quota:** 24.16h remaining
- **Post-Teacher Quota:** 23.64h remaining (0.52h consumed)
- **Final Quota:** **17.26h remaining** (12.74h used out of 30.00h; 6.38h consumed by concurrent student runs).
- **GPU Device:** Nvidia Tesla T4 GPU.

---

## 5. Next Steps

- **Paper Reframing:** Begin reframing the manuscript with audit and reproducibility focus, integrating the formal negative distillation finding into the methodology and discussion. Awaiting user's draft direction.

### D1. Workspace Organization & Layout Cleanup (Part A)
- **Proof:** Commit `bca1527` ("Part A: Tidy workspace layout into experiments/, paper/, results/, docs/, and add WORKSPACE_MAP").
- **Layout Established:**
  - `01_LIVE/CropGuard_Final/`: Core code, weights, model architecture, training loops (frozen structure).
  - `experiments/`: Experiment folders (`experiments/distill/`, `experiments/_archive/`).
  - `paper/`: Draft LaTeX manuscript (`main.tex`, `references.bib`, `supplement.tex`, `CHANGELOG.md`, figures).
  - `results/`: Single source of numbers (`results/RESULTS_FOR_PAPER.md`, `results/PAPER_FIXES.md`).
  - `docs/`: Pre-registrations only (`prereg_stage0a.md`, `prereg_stage0b.md`, etc.).
  - Top level: Only `HANDOFF.md` and `PROGRESS.md` in root.
- **Verification:** `git status` clean, canonical copies in `results/`, loose scratch files moved to `experiments/_archive/root_scratch/`.

### D2. Field Split Verification & Audit (B1)
- **Proof:** `artifacts/field_val_split_v1/audit.json` and verification script.
- **Numbers:** 742 images total (591 train / 151 val). Verified `image_0968.jpg` is completely excluded from training. Minimum 64-bit dHash Hamming distance to 79 sealed field test images is 9 (exceeding contamination threshold $\le 6$). Verdict: PASS.

### D3. Distillation Pre-Registration (B2)
- **Proof:** Commit `bdbc600`, file `experiments/distill/prereg.md`.
- **Pre-registered Specification:**
  - Hypothesis: Distilling classification logits from ImageNet-pretrained teacher into CropGuard improves field validation macro-$F_1$ under letterbox preprocessing.
  - ONE changed variable: KD loss ON vs OFF ($\tau=3.0, \alpha=0.5$).
  - Primary Metric: Macro-$F_1$ on Field-151 validation split (letterbox).
  - Secondary Safeguards: Lab validation top-1 and lesion IoU must not drop $>0.020$.
  - 5 Seeds: `[42, 1337, 2024, 777, 9999]`.
  - Accept Rule: Mean gain $\ge +0.020$ AND $\ge 4/5$ seeds improve AND no seed loses $>0.020$. Otherwise REJECT.
  - Noise Floor Caveat: Documented same-seed top-1 spread up to 4.64 percentage points.

### D4. Distillation Drivers & Kaggle Runbook (B3–B5)
- **Proof:** Commit `e1e5e6e`, files `experiments/distill/train_teacher.py`, `experiments/distill/train_student_kd.py`, `experiments/distill/RUNBOOK.md`.
- **Prepared Kaggle Commands:** Hand-off command sequence for teacher training (~40 min) and student 5-seed runs (~95 min).

### D5. Paper Draft Reconciliation (Track 2: C1–C4)
- **Proof:** Commit `8ca80fe`, file `paper/main.tex`, `paper/references.bib`, `paper/supplement.tex`, `paper/CHANGELOG.md`.
- **Key Updates in `paper/main.tex`:**
  - Headline released checkpoint: Lab top-1 0.7714; Field 0.6456 letterbox (primary), 0.6582 stretch (secondary); 3-seed means beside them.
  - Abstention Gate: Removed threshold sweep, 0.5063 baseline, and 0.6098/0.84 claims. Reported only shipped operating point ($p_{\text{thresh}}=0.5270, e_{\text{thresh}}=-4.1782$): coverage 46.84% (37/79), accuracy on answered 81.08% (30/37, Wilson 95% CI [65.79%, 90.52%]), macro-$F_1$ 0.7469. Labeled as small-sample diagnostic result.
  - Leakage Disclosure: Disclosed near-duplicate pair `image_0968.jpg` $\leftrightarrow$ `test_Tomato leaf bacterial spot_2.jpg` (Hamming 1). Dropping it changes field accuracy by $<1$ pt (to 0.6410 letterbox) and leaves answered gate accuracy identical at 81.08%.
  - Box AP Oracle Finding: Ground-truth masks through box pipeline yield oracle mAP@0.50 of 0.023, confirming an annotation label mismatch between bounding boxes and lesion components, rather than an algorithmic coordinate bug.
  - Stage 0a Rejection & Noise Floor: Documented Stage 0a ImageNet normalisation rejection (mean macro-$F_1$ delta $-0.0025$) and 4.64-point same-seed noise floor on Seed 1337.
  - Reconciliations: Channel containment (0.9007 v9 vs 0.9142 v11); claim ledger count (125 claims); "eight vs seven" sweep (7 baselines + CropGuard v11); phrasing "an 8.57-percentage-point spread (0.0857)"; deleted "The citation format is standard IEEE style."
  - Duplicate Citations Merged: `zhao2026dualseg` $\to$ `zhao2026assisteddiag`; `hossain2026domaininvariant` $\to$ `hossain2026domaininv`.
  - Added "Strengths and Limitations" Section: Full structured subsections citing source files.
  - Strict Constraints Preserved: Word "novel" avoided; abstract and title untouched.
  - Local Compilation: `latexmk -pdf` succeeded with exit code 0 (`main.pdf` 28 pages, `supplement.pdf` 9 pages).

---

## 2. Tasks IN PROGRESS (Exact Resume Points)

- **M1–M4 Migration & Pre-Upload Verification:** DONE.
  - M1: `MOVE_PLAN.md` committed (`bd0baf3`).
  - M2: Staged 5 datasets locally (~345 MB), MD5 manifest in `STAGED_MANIFESTS.json` (`211558e`).
  - M3: `ACCOUNT_NOTE_2026-10-26.md` committed, teacher/student kernel metadata & scripts updated (`b57c946`).
  - M4: `PREUPLOAD_CHECK.md` committed. `dataset.py` SHA-256 verified (`ff0102ed...96db`), split audit passed (0 MD5, 0 dHash<=6, min Ham 13), 1-batch CPU smoke tests passed for teacher and student.
- **Resume Point:** STOPPED locally at M4(c). Ready to execute M5 (Upload & Verify) immediately upon receiving user message **"ACCOUNT READY"**.

---

## 3. Account & Quota State

- **Account:** `harshuu114` (authenticated via API access token)
- **Available Quota:** **30.00h / 30.00h GPU remaining** (verified via `kaggle quota`)
- **Sealed Test Integrity:** Sealed test sets (140 lab, 79 field) remain strictly UNTOUCHED per Rule R4.

---

## 4. Kernels Ready to Launch (Post M5 Upload)

- `harshuu114/cropguard-kd-teacher` (Session 1: ~10 min teacher fine-tuning)
- `harshuu114/cropguard-kd-student` (Session 1: KD arm 5 seeds; Session 2: Baseline arm 5 seeds)

---

## 5. UNKNOWN Items

- Empirical effect of EfficientNetV2-S knowledge distillation on CropGuard field validation macro-$F_1$ (unmeasured due to GPU quota exhaustion).
- Physical on-device latency of INT8 quantized models on field imagery (only CPU benchmarked; mobile INT8 field accuracy unmeasured).
