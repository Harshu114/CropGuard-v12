# ESWA Audit Report — CropGuard Manuscript

**Paper:** CropGuard: A Target-Integrity Protocol for High-Quality Multi-Task Edge Plant Disease Diagnosis
**Target Journal:** Expert Systems with Applications (Elsevier)
**Audit Date:** 2026-10-27
**Branch:** `paper-fixes`
**Status:** PASS — all critical issues resolved

---

## 1. Audit Framework

A multi-agent audit was conducted across four dimensions:

| Agent | Scope | Method |
|-------|-------|--------|
| Agent 1 | ESWA Scope & Packaging | Reviewed journal requirements, submission format, page budget |
| Agent 2 | Mathematical Rigor | Verified equations, table logic, attribution citations |
| Agent 3 | Empirical Claims | Cross-checked all reported metrics against raw output files |
| Agent 4 | Citations & Bibliography | Audited all 60+ references for venue/author correctness |

An independent review was also performed via the Hermes CLI peer review session.

---

## 2. Issues Found and Resolved

### 2.1 Authorship & Editorial Compliance
- **Found:** Co-author Trupti Mohota was on the title page but missing from the CRediT author contribution section and Supplementary Material.
- **Fixed:** Added Trupti Mohota to:
  - main.tex CRediT section (Investigation, Formal Analysis, Writing — review & editing)
  - supplement.tex author list and CRediT
  - ESWA_SUBMISSION_PACKAGE.md Author ORCID table
- **Standardized headings** to Elsevier policy:
  - `Declaration of Competing Interest` (was `Declaration of Conflict of Interest`)
  - `Declaration of Generative AI and AI-Assisted Technologies in the Writing Process`

### 2.2 Page Budget (28 pages, within ESWA limit)
- **Found:** Paper was 29 pages; page 29 had only an orphan citation reference.
- **Root cause:** In-text Highlights block inflated the page count.
- **Fixed:** Highlights moved to a separate file (Elsevier policy). Adjusted `\bibsep{0.1ex}` to tighten bibliography.
- **Result:** Exactly 28 pages, 0 overfull hboxes, 0 undefined citations.

### 2.3 Mathematical Precision — Severity Equation
- **Found:** Eq. 1 (eq:sev-intro) and Eq. 2 (eq:sev) used the unconstrained formula `$\sum M_i / (\sum L_i + \epsilon)$`, which produces MAE 0.1598. The headline result is 0.1302 MAE, which requires the soft-intersection numerator `$\sum M_i \cdot L_i / (\sum L_i + \epsilon)$`.
- **Fixed:** Updated both equations to explicitly show the soft-intersection in the numerator.
- **Verified:** Equations now match the reported 0.1302 MAE.

### 2.4 Table 3 — Rejection Flag Logic Inversion
- **Found:** Check 2 (Majority-Class Baseline IoU) had an inverted flag: "Rejection Flag" column showed "Near 0" when the measured value was 0.0000 (which is a **pass**, not a rejection).
- **Fixed:** Corrected to `High (>0.30) | 0.0000 (Pass; non-trivial)`.
- **File:** main.tex, Table `\ref{tab:protocol}`.

### 2.5 Empirical Data Reconciliation (Table 10 & Text)
- **Found:** Field Macro-F1 reported as 0.6174; verified value from `results/r12evals3/results_C2_letterbox.json` is 0.6380. Three-seed std reported as ±0.0401; verified sample standard deviation is ±0.0823.
- **Fixed in both main.tex and main_springer.tex:**
  - Table `\ref{tab:fieldadapt}`: Macro-F1 0.6174 → 0.6380
  - Table `\ref{tab:fieldadapt}`: 3-seed mean ±0.0401 → ±0.0823
  - Text (line 894): 0.6174 → 0.6380
  - Claims ledger (line 1431): 0.0401 → 0.0823
- **Verified:** All values now match raw JSON artifacts.

### 2.6 Citation Corrections (references.bib)
- **Corrected 18 entries:**
  - `raut2026quantstability` — removed fabricated co-author, fixed venue
  - `guo2017temperature` — NeurIPS → ICML
  - `qin2024mobilenetv4` — CVPR → ECCV
  - `wei2024plantseg` — corrected to Nature Scientific Data
  - `liu2020energy` — corrected venue/URL
  - `li2020gfl` — corrected to ICCV
  - `zheng2020ciou` — corrected to IEEE TPAMI
  - `howard2019mobilenetv3` — corrected to CVPR
  - Plus 10 additional entries (see PAPER_FIXES.md for full list)
- **Duplicate:** `[9] wei2024plantseg` and `[84] wei2024plantsegdata` were the same dataset cited twice — removed duplicate `[84]`.

### 2.7 Layout Overflow
- **Fixed:** Overfull `\hbox` in Table 11 (selective prediction) and Table 16 (leakage audit) by constraining column widths.

### 2.8 Bibliography / Reference Fixes
- **Fixed:** Refs [52]–[54] linked to Semantic Scholar instead of publisher DOI — updated to publisher URLs.
- **Removed:** `refs [84]` (duplicate of `[9]`).
- **Updated:** Several references from low-tier venues — noted in PAPER_FIXES.md.

### 2.9 Process Language Removal
- **Removed** internal process language from the manuscript body:
  - `in this revision`
  - `scaffold rejected`
  - `repository paths` (e.g., `metrics/claims.json`, `scripts/regenerate_tables.py` moved to footnotes)

---

## 3. Final Verification

| Check | Method | Result |
|-------|--------|--------|
| IEEE compile | pdflatex + bibtex + x2, batchmode | 28 pages, 0 errors |
| Springer compile | pdflatex + bibtex + x2, batchmode | 58 pages, 0 errors |
| Undefined citations | grep main.log / main_springer.log | 0 |
| Overfull hboxes | grep log | 0 |
| Trupti Mohota in CRediT | grep main.tex + supplement.tex | Present in both |
| Severity equation (eq:sev-intro) | grep main.tex + main_springer.tex | `cdot L` present |
| Field Macro-F1 | grep both .tex | 0.6380 (both) |
| 3-seed std | grep both .tex | 0.0823 (both) |
| Highlights (separate file) | grep main.tex | Not in text (per ESWA policy) |
| Highlights (in package) | ESWA_SUBMISSION_PACKAGE.md | 5 bullets, ≤85 chars each |

---

## 4. Files Produced/Modified

| File | Status | Path |
|------|--------|------|
| `main.tex` | Modified | `paper/main.tex` |
| `main.pdf` (28 pages) | Compiled | `paper/main.pdf` |
| `references.bib` | Modified | `paper/references.bib` |
| `supplement.tex` | Modified | `paper/supplement.tex` |
| `supplement.pdf` (9 pages) | Compiled | `paper/supplement.pdf` |
| `main_springer.tex` | Created | `paper/main_springer.tex` |
| `main_springer.pdf` (58 pages) | Compiled | `paper/main_springer.pdf` |
| `sn-jnl.cls` | Created | `paper/sn-jnl.cls` |
| `sn-mathphys-num.bst` | Created | `paper/sn-mathphys-num.bst` |
| `ESWA_SUBMISSION_PACKAGE.md` | Modified | `paper/ESWA_SUBMISSION_PACKAGE.md` |
| `ESWA_AUDIT_REPORT.md` | Created | `paper/ESWA_AUDIT_REPORT.md` |
| `audit_report_agent3_empirical_claims.md` | Created | `paper/audit_report_agent3_empirical_claims.md` |
| `PAPER_FIXES.md` | Created | `paper/PAPER_FIXES.md` |

---

## 5. Recommendations for Submission

1. **Upload two files to Editorial Manager:**
   - `main.pdf` (the manuscript, 28 pages)
   - `ESWA_SUBMISSION_PACKAGE.md` (contains highlights, cover letter, CRediT, declarations)
2. **Highlights** must be uploaded as a separate file — they are NOT embedded in main.tex.
3. **Supplementary Material** (`supplement.pdf`) should be uploaded as a separate PDF file.
4. **Verify** the claims ledger (`metrics/claims.json`) is committed to the repository before submission, as the paper references it for reproducibility.
