# Paper Changelog: Corrections and Manuscript Reconciliation

**Date:** 2026-10-26  
**Git Branch:** `paper-fixes`  
**Target Manuscript:** `paper/main.tex`, `paper/references.bib`, `paper/supplement.tex`  
**Build Status:** Clean compilation with `latexmk -pdf` (28 pages, zero errors)

This document tracks all modifications applied to `paper/main.tex`, `paper/references.bib`, and `paper/supplement.tex` in accordance with the verified correctness manifest (`results/PAPER_FIXES.md`) and pre-registered decisions.

---

## 1. Field Accuracy: Letterbox Primary & Stretch Secondary

- **Edits Applied:**
  - Section~\ref{sec:fieldadapt} & Table~\ref{tab:fieldadapt}: Deployed letterbox accuracy established as primary metric (**0.6456**, 51/79 correct, Wilson 95% CI [0.536, 0.741], Macro-$F_1$ 0.6174; 3-seed mean: **0.6245** $\pm$ 0.0401). Bilinear stretch maintained as secondary comparison (**0.6582**, 52/79 correct, Wilson 95% CI [0.549, 0.753], Macro-$F_1$ 0.6465; 3-seed mean: **0.6118**, range 0.5443--0.6835).
  - Clean field subset ($n=78$, excluding suspect image \texttt{test\_Tomato leaf bacterial spot\_2.jpg}): 0.6410 letterbox (50/78), 0.6538 stretch (51/78).
  - Section~\ref{sec:position} & Section~\ref{sec:conclusion}: Updated to state deployed letterbox as primary.
- **Source Artifacts:**
  - `results/r12evals3/results_C2_letterbox.json`
  - `results/RESULTS_FOR_PAPER.md` (Row CLM-013, CLM-014)

---

## 2. Selective Confidence Abstention Gate: Shipped Operating Point

- **Edits Applied:**
  - Removed arbitrary threshold sweep (0.3, 0.5, 0.6, 0.7) and eliminated stale 0.5063 baseline and 0.6098 / 0.84 claims.
  - Section~\ref{seccal} & Table~\ref{tab:abstention}: Tabulated exclusively the shipped operating point ($T=0.92263$, $p_{\text{thresh}} = 0.5270$, $e_{\text{thresh}} = -4.1782$):
    - Full Field ($n=79$): Coverage = **46.84%** (37/79 kept) [Wilson 95% CI: 36.24%, 57.73%]; Accuracy on answered = **81.08%** (30/37 correct) [Wilson 95% CI: 65.79%, 90.52%]; Macro-$F_1$ = **0.7469**.
    - Clean Field ($n=78$): Coverage = **47.44%** (37/78 kept) [Wilson 95% CI: 36.74%, 58.38%]; Accuracy on answered = **81.08%** (30/37 correct) [Wilson 95% CI: 65.79%, 90.52%].
    - Suspect image \texttt{test\_Tomato leaf bacterial spot\_2.jpg} produces $p=0.4435 < 0.5270$ and $E=-2.7767 > -4.1782$, so the calibrated gate automatically abstains on it.
  - Labeled explicitly as a small-sample diagnostic result ($n=37$ answered queries) rather than a continuous curve.
  - Table~\ref{tab:ablations} (deployment ablation row): Updated field gate gain from $0.5063 \to 0.8400$ to $0.6456 \to 0.8108$ (37/79 kept, 95% CI [65.8%, 90.5%]).
- **Source Artifacts:**
  - `results_C3_gate.json`
  - `app/api/model/weights/v11/v11_field_gate_artifact.json`

---

## 3. Live Cross-Split Leakage Audit & Near-Duplicate Pair Disclosure

- **Edits Applied:**
  - Section~\ref{sec:r6live} & Table~\ref{tab:leakage}: Removed absolute "uncontaminated" claims. Disclosed the single near-duplicate cross-split pair:
    $$\texttt{image\_0968.jpg} \text{ (field train)} \longleftrightarrow \texttt{test\_Tomato leaf bacterial spot\_2.jpg} \text{ (field test)}$$
    at 64-bit dHash Hamming distance 1 with discordant labels (`late_blight` vs `bacterial_spot`).
  - Documented that dropping this single test image changes field accuracy by under 1 percentage point (from 64.56% to 64.10% letterbox, and from 65.82% to 65.38% stretch), while selective gate accuracy on answered queries remains identical at 81.08%.
- **Source Artifacts:**
  - `artifacts/audit/leakage_audit.json`

---

## 4. Mask-Derived Box Evaluation & Ground-Truth Oracle Finding

- **Edits Applied:**
  - Section 1 (\cref{sec:why}), Section~\ref{sec:r5box}, Section~\ref{sec:interventions}, and Conclusion: Added ground-truth mask oracle evaluation.
  - Converting ground-truth lesion masks to connected-component bounding boxes yields an oracle mAP@0.50 of only **0.023** against the test YOLO bounding boxes.
  - Reported as an annotation label-mismatch finding between bounding-box envelopes and irregular semantic lesion connected components, rather than an algorithmic coordinate defect.
- **Source Artifacts:**
  - `artifacts/audit/oracle_ap.json`
  - `artifacts/audit/oracle_mask_to_box_ceiling.json`

---

## 5. Pre-registered Stage 0a Rejection & Same-Seed Noise Floor

- **Edits Applied:**
  - Section~\ref{sec:lineage} & Section~\ref{sec:strengths-limitations}: Added Stage 0a validation outcome: ImageNet input normalization versus raw $[0,1]$ inputs across 3 seeds showed mean macro-$F_1$ delta of $-0.0025$ and mean top-1 delta of $-0.0110$, leading to formal rejection under pre-registered criteria.
  - Section~\ref{sec:lineage} & Section~\ref{sec:strengths-limitations}: Documented same-seed non-determinism on Seed 1337 yielding up to a 4.64-percentage-point validation top-1 spread (0.7086 vs 0.7550) and a macro-$F_1$ spread of 0.0089 (0.6751 vs 0.6840).
- **Source Artifacts:**
  - `docs/prereg_stage0a.md`
  - `artifacts/audit/stage0b_noise_stats.json`
  - `artifacts/audit/noise_floor_report_v12.json`

---

## 6. Channel Containment Reconciliation

- **Edits Applied:**
  - Section~\ref{sec:results} (line 892) & Section~\ref{sec:conclusion} (line 1471): Clarified that lesion-in-leaf containment rose from 0.5119 to 0.9007 on v9 after polygon target repair on frozen architecture, and reached 0.9142 on v11 without an artificial containment loss.
- **Source Artifacts:**
  - `model/weights/v9/results.json`
  - `model/weights/v11/v11_test_metrics.json`

---

## 7. Claim Ledger & Terminology Reconciliations

- **Edits Applied:**
  - `paper/supplement.tex` (line 218): Reconciled ledger claim count to **125** entries (CLM-001 through CLM-125), matching `main.tex` Table 13.
  - Section~\ref{sec:r1seeds} (line 1005): Corrected phrasing from "0.0857 points" to "an 8.57-percentage-point spread (0.0857)".
  - Section~\ref{sec:baselines}: Clarified "eight vs seven" sweep as an eight-model comparison evaluating CropGuard v11 alongside seven standalone external classifiers.
  - Data & Code Availability (line 1499): Deleted `"The citation format is standard IEEE style."`
  - Deleted unrun scaffold / earlier draft colloquialisms.
  - Replaced instances of the word "novel".

---

## 8. Bibliography Deduplication

- **Edits Applied:**
  - `paper/references.bib`: Removed duplicate entry `@misc{zhao2026dualseg}` (merged into `@inproceedings{zhao2026assisteddiag}`, ACM BCB 2026, DOI `10.1145/3820664.3820681`).
  - `paper/references.bib`: Removed duplicate entry `@article{hossain2026domaininvariant}` (merged into `@article{hossain2026domaininv}`, IEEE Access 2026, DOI `10.1109/ACCESS.2026.3734726`).
  - `paper/main.tex`: Updated citations on lines 132, 252, 262, and 266.

---

## 9. Dedicated "Strengths and Limitations" Section

- **Edits Applied:**
  - Section~\ref{sec:strengths-limitations}: Added structured subsections explicitly enumerating:
    - **Strengths:** Target-integrity repair ($6.7\times$ IoU lift), deployed field accuracy (0.6456 letterbox primary, 0.6582 stretch secondary), edge efficiency (2.51M params, 2.09 GMACs, 33.19 ms INT8 CPU), honest noise floor and replication.
    - **Limitations:** No gain over same-backbone single-task classifier, auxiliary detector collapse, small-sample gate limitation, same-seed GPU noise up to 4.64 points, single near-duplicate pair, small test sample sizes (140, 79), machine-derived 2D severity, single phone tier, and INT8 field accuracy unmeasured on mobile.
    - Track 1 knowledge distillation: RESOLVED — Pre-registered 5-seed evaluation completed. Verdict: REJECT (mean Δ̄ = +0.0025, 3/5 positive, min Δ = -0.0258, 95% CI [-0.0146, +0.0179]). Sealed test sets not evaluated.
