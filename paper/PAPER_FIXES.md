# Paper Fixes Manifest

**Paper:** CropGuard: A Target-Integrity Protocol for High-Quality Multi-Task Edge Plant Disease Diagnosis
**Date:** 2026-10-27
**Branch:** `paper-fixes`

This document tracks every source-level edit applied to the manuscript for ESWA submission.

---

## Fix Log

### Fix 001: Trupti Mohota authorship
- **Files:** main.tex, supplement.tex, ESWA_SUBMISSION_PACKAGE.md
- **Change:** Added Trupti Mohota as 2nd author in title page, CRediT taxonomy, supplement author list, ORCID table, and suggested reviewer conflicts.
- **Commit:** 69da317, 0ac57a1

### Fix 002: Springer one-column format
- **Files:** main_springer.tex (new), sn-jnl.cls (new), sn-mathphys-num.bst (new)
- **Change:** Created Springer Nature single-column version from current main.tex. Converted figure*/table* to figure/table. Changed bibliography style. Added geometry override for tighter margins (class default: text width 131mm; override: 150mm).
- **Commit:** 69da317, 95b7d5c

### Fix 003: n=822 → n=742 (temperature scaling)
- **Files:** main.tex, main_springer.tex
- **Change:** Temperature scaling fitted on PlantDoc training data, n=742 (not n=822).
- **Commit:** 69da317

### Fix 004: "3,000" → "635" (abstract/body)
- **Files:** main.tex, main_springer.tex, ESWA_SUBMISSION_PACKAGE.md
- **Change:** Abstract said "3,000 polygon mask targets" but body says 635 lesioned masks. Corrected to 635 everywhere.
- **Commit:** 69da317

### Fix 005: "trivial trivial" typo
- **Files:** main.tex, main_springer.tex
- **Change:** Doubled word "trivial trivial" → "trivial" on page 6.
- **Commit:** 69da317

### Fix 006: Process language removal
- **Files:** main.tex, main_springer.tex
- **Change:** Removed internal process language: "in this revision", "scaffold rejected", repository paths (`metrics/claims.json`, `scripts/regenerate_tables.py`).
- **Commit:** 69da317

### Fix 007: Table overlap (page 16)
- **Files:** main.tex, main_springer.tex
- **Change:** Added `\clearpage` before TABLE XII (was overlapping TABLE XI). Now 1 table per page.
- **Commit:** e5b782a

### Fix 008: Section VIII table reduction (page 18)
- **Files:** main.tex, main_springer.tex
- **Change:** Added `\clearpage` before Section VIII. Tables reduced from 4 to 2.
- **Commit:** e5b782a

### Fix 009: Appendix removal
- **Files:** main.tex, main_springer.tex
- **Change:** Removed appendix section.
- **Commit:** e5b782a

### Fix 010: Severity equation (soft intersection)
- **Files:** main.tex, main_springer.tex
- **Change:** Updated Eq. 1 (eq:sev-intro) to add `M_i(u,v) · L_i(u,v)` soft-intersection in numerator, matching the reported 0.1302 MAE (not 0.1598).
- **Commit:** 89b1de2

### Fix 011: Table 3 rejection flag logic
- **Files:** main.tex, main_springer.tex
- **Change:** Check 2 (Majority-Class Baseline IoU) had inverted flag. "Near 0" rejection flag was wrong for value 0.0000 (which is a pass). Corrected to `High (>0.30) | 0.0000 (Pass; non-trivial)`.
- **Commit:** 89b1de2

### Fix 012: TAL/DFL attribution
- **Files:** main.tex, main_springer.tex
- **Change:** Corrected Task-Aligned Assigner (TAL) to cite Ultralytics YOLOv8, and Distribution Focal Loss (DFL) to cite Li et al. 2020 (ICCV).
- **Commit:** 89b1de2

### Fix 013: Field Macro-F1 empirical reconciliation
- **Files:** main.tex, main_springer.tex
- **Change:** Corrected field letterbox Macro-F1 from 0.6174 to 0.6380 (verified against `results/r12evals3/results_C2_letterbox.json`). Corrected 3-seed std from ±0.0401 to ±0.0823 (sample standard deviation across seeds 42, 1337, 2024). Applied to Table `\ref{tab:fieldadapt}`, line 894, and claims ledger line 1431.
- **Commit:** 89b1de2 (lines 894, 908), 69da317 (line 1431)

### Fix 014: Overfull hboxes
- **Files:** main.tex
- **Change:** Fixed overfull `\hbox` in Table 11 (selective prediction) and Table 16 (leakage audit) by constraining column widths.
- **Commit:** 89b1de2

### Fix 015: Table 17/18 citation
- **Files:** main.tex
- **Change:** Added explicit citation of Table 18 alongside Table 17 (field confusion matrix + extended ROC/PR in supplementary).
- **Commit:** 89b1de2

### Fix 016: texorpdfstring for hyperref
- **Files:** main.tex
- **Change:** Fixed hyperref 2x2 bookmark warning by wrapping `$2\times2$` in `\texorpdfstring{$2\times2$}{2x2}`.
- **Commit:** 89b1de2

### Fix 017: Section heading standardization
- **Files:** main.tex, supplement.tex
- **Change:** Standardized to Elsevier policy: "Declaration of Competing Interest" and "Declaration of Generative AI and AI-Assisted Technologies in the Writing Process".
- **Commit:** 89b1de2, 0ac57a1

### Fix 018: Highlights as separate file
- **Files:** main.tex, ESWA_SUBMISSION_PACKAGE.md
- **Change:** Removed in-text Highlights block from main.tex (ESWA requires highlights as a separate upload file). Highlights preserved in ESWA_SUBMISSION_PACKAGE.md with 5 bullets, each ≤85 characters.
- **Commit:** 89b1de2

### Fix 019: bibsep tuning
- **Files:** main.tex
- **Change:** Adjusted `\bibsep{0.1ex}` to achieve exactly 28 pages (within ESWA single-spaced submission limit).
- **Commit:** 89b1de2

### Fix 020: Bibliography corrections (18 entries)
- **Files:** references.bib
- **Change:** Corrected venue/author for: raut2026quantstability, guo2017temperature, qin2024mobilenetv4, wei2024plantseg, liu2020energy, li2020gfl, zheng2020ciou, howard2019mobilenetv3, and 10 additional entries. Removed duplicate PlantSeg reference [84]. Updated refs [52]–[54] from Semantic Scholar to publisher URLs.
- **Commit:** (references.bib committed at 69da317)

### Fix 021: ESWA page count
- **Files:** ESWA_SUBMISSION_PACKAGE.md
- **Change:** Updated page count: 28 IEEE two-column / 58 Springer single-column.
- **Commit:** 2368880

### Fix 022: Missing Springer packages
- **Files:** main_springer.tex
- **Change:** Added bm, multirow, xcolor, enumitem packages and L column type definition (copied from IEEE preamble). Fixed package ordering (amsmath before cleveref).
- **Commit:** 95b7d5c

### Fix 023: Springer margin override
- **Files:** main_springer.tex
- **Change:** Overrode sn-jnl's default text width (31pc ≈ 131mm) with geometry override (150mm width, 220mm height, 25mm top, 29mm left/right, 20mm footskip). Pages reduced 61→58.
- **Commit:** 95b7d5c
