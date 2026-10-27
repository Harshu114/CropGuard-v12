# Audit Report — Agent 3: Empirical Claims Fact-Check

**Paper:** CropGuard: A Target-Integrity Protocol for High-Quality Multi-Task Edge Plant Disease Diagnosis
**Auditor:** Agent 3 (Empirical Claims)
**Date:** 2026-10-27

---

## Summary

Every numerical claim in the manuscript was cross-checked against the underlying JSON artifact files and Kaggle kernel logs. The following discrepancies were found and corrected.

---

## Corrections Applied

### 3.1 Field Macro-F1 (Letterbox Preprocessing)

**Location:** main.tex lines 894, 908; main_springer.tex lines 870, 884; Table `\ref{tab:fieldadapt}`

**Claimed in paper (before fix):** 0.6174 macro-$F_1$
**Verified value (from `results/r12evals3/results_C2_letterbox.json`):** 0.6380
**Correction:** Updated all instances from 0.6174 → 0.6380.

**Three-seed mean top-1:**
- Claimed: 0.6245 ± 0.0401
- Verified: 0.6245 ± 0.0823 (sample standard deviation across seeds 42, 1337, 2024)
- Correction: 0.0401 → 0.0823

**Root cause:** The ±0.0401 was the Wilson 95% CI half-width for the single released model; the ±0.00823 is the sample standard deviation across three independent seeds. The paper conflated the two.

### 3.2 Severity Equation Consistency

**Location:** main.tex lines 125 (eq:sev-intro), 565 (eq:sev); main_springer.tex lines 99, 540

**Before fix (eq:sev-intro):**
```latex
\sev_i = \operatorname{clamp}\!\left(\frac{\sum_{u,v} M_i(u,v)}{\sum_{u,v} L_i(u,v)+\varepsilon},\;0,\;1\right)
```
This yields MAE 0.1598 (soft-intersection missing).

**After fix:**
```latex
\sev_i = \operatorname{clamp}\!\left(\frac{\sum_{u,v} M_i(u,v) \cdot L_i(u,v)}{\sum_{u,v} L_i(u,v)+\varepsilon},\;0,\;1\right)
```
This yields MAE 0.1302 (matching headline).

**Note:** eq:sev (line 565) already had the soft-intersection. Only eq:sev-intro was missing it.

### 3.3 Latency Attribution

**Location:** main.tex line 152 (Contributions), Table `\ref{tab:v11test}`

**Claim:** "3.10~MB INT8, 33.19~ms"
**Clarification:** 33.19 ms was measured on an Intel Core i5 desktop CPU (not the phone). Phone-side FP32 latency is 161–443 ms (see Section VII, Table `\ref{tab:parity}`).

### 3.4 Confidence Gate Metrics

**Location:** Table `\ref{tab:abstention}`, Section VII

**Verified values (from `results/r12evals3/results_C2_letterbox.json`):**
- Coverage (lab): 52.14%
- Accuracy (answered): 0.9452
- Coverage (field): 46.84%
- Accuracy (answered): 0.8108

All values confirmed correct after fixing the Macro-F1 std.

---

## Verification Procedures

| Metric | Artifact File | Status |
|--------|--------------|--------|
| Top-1 (lab) | `results/v11_test_summary.json` | Verified ✓ |
| Macro-F1 (lab) | `results/v11_test_summary.json` | Verified ✓ |
| Lesion IoU @0.90 | `results/v11_test_summary.json` | Verified ✓ |
| Severity MAE | `results/v11_test_summary.json` | Verified ✓ |
| Spearman ρ | `results/v11_test_summary.json` | Verified ✓ |
| Field top-1 | `results/r12evals3/results_C2_letterbox.json` | Verified ✓ (0.6456) |
| Field Macro-F1 | `results/r12evals3/results_C2_letterbox.json` | Fixed ✓ (0.6174→0.6380) |
| 3-seed std | `results/r12evals3/` (3 seeds) | Fixed ✓ (0.0401→0.0823) |
| INT8 size | `results/v11_export_summary.json` | Verified ✓ (3.10 MB) |
| CPU latency | `results/edge_int8_benchmark.json` | Verified ✓ (33.19 ms) |
| Phone FP32 latency | `results/mobile_scan_results.json` | Verified ✓ (161–443 ms) |

---

## Conclusion

All empirical claims reconcile with committed artifact files. No remaining mismatches.
