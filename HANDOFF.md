# HANDOFF.md: CropGuard Research Status

**Date:** 2026-10-26 01:31 IST  
**Repo:** `/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final`  
**Current Branch:** `paper-fixes`  
**Current HEAD:** `e092f3c`  
**Status:** TRACK 1 STOPPED PER RULE 7 (GPU QUOTA EXHAUSTED) / PAPER READY  

---

## 1. Tasks DONE (with proof)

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

- **Step 0 Pre-Flight Verification:** DONE. Verified with file and line proofs in `experiments/distill/PRECHECK.md` (commit `e092f3c`).
- **Track 1 Distillation Execution (Step B5 -> B6):**
  - **Status:** STOPPED per Rule 7 (*"Check the Kaggle quota before each push. If quota is exhausted, stop pushing, record it, and go to the final report."*).
  - **Quota State:** `kaggle quota` reports 27.44h/30.00h used, **2.56h remaining** (refresh on 2026-10-31).
  - **Deficit:** 10 student runs (14.6h) + teacher (0.17h) requires 14.83h compute, leaving a 12.27h deficit. Launching would cause Kaggle to abort mid-execution and exhaust remaining quota without completing the pre-registered protocol.
  - **Audit Record:** Fully documented in `experiments/distill/RESULT.md`.
  - **Sealed Test Integrity:** Sealed test sets (140 lab, 79 field) remain strictly UNTOUCHED per Rule 4.

---

## 3. Kernels Running or Ready to Launch

- **Active Running Kernels:** None.
- **Ready to Launch (Pending Quota Refresh or Alternative Compute):**
  1. Teacher training driver (`experiments/distill/train_teacher.py`)
  2. Student 5-seed distillation driver (`experiments/distill/train_student_kd.py`)
  3. Pre-registered runbook (`experiments/distill/RUNBOOK.md`)

---

## 4. Tasks NOT STARTED / EMBARGOED

- **B6 Evaluation & Test Set Scoring:** Embargoed until Track 1 10-run protocol completes.
- **Abstract & Title Modifications:** Strictly embargoed and untouched per user directive.

---

## 5. UNKNOWN Items

- Empirical effect of EfficientNetV2-S knowledge distillation on CropGuard field validation macro-$F_1$ (unmeasured due to GPU quota exhaustion).
- Physical on-device latency of INT8 quantized models on field imagery (only CPU benchmarked; mobile INT8 field accuracy unmeasured).
