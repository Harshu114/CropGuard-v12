# Track 1 Knowledge Distillation: Evaluation Result

**Execution Date:** Mon Oct 26 09:51:48 PM IST 2026  
**Branch:** `paper-fixes`  
**Account:** `harshalnandeshwar`  
**Protocol:** Pre-Registered Paired 5-Seed Evaluation (`experiments/distill/prereg.md`)

---

## 1. Formal Decision Verdict: **REJECT**

| Pre-Registered Condition | Required Threshold | Empirical Value | Status |
|---|---|---|---|
| **1. Meaningful Gain** | $\bar{\Delta} \ge +0.020$ | **+0.0025** | **FAIL** |
| **2. Seed Consistency** | $\ge 4/5$ seeds $\Delta_s > 0$ | **3 / 5** | **FAIL** |
| **3. Bounded Downside** | $\min_s \Delta_s \ge -0.020$ | **-0.0258** | **FAIL** |

- **Sample Standard Deviation ($ddof=1$):** `0.0211`
- **95% Paired Bootstrap CI (10,000 resamples):** `[-0.0146, +0.0179]`

---

## 2. Per-Seed Paired Evidence Table (Held-Out Field Validation, 151 Images)

| Seed | Baseline Acc | Baseline Macro-$F_1$ | KD Acc | KD Macro-$F_1$ | $\Delta$ Macro-$F_1$ | Sign ($>0$) |
|---|---|---|---|---|---|---|
| **42** | 0.7285 | 0.6684 | 0.6887 | 0.6601 | **-0.0083** | NO |
| **1337** | 0.6954 | 0.6507 | 0.6821 | 0.6249 | **-0.0258** | NO |
| **2024** | 0.6887 | 0.6403 | 0.7285 | 0.6701 | **+0.0299** | YES |
| **777** | 0.6556 | 0.6334 | 0.6887 | 0.6378 | **+0.0044** | YES |
| **9999** | 0.6755 | 0.6356 | 0.7086 | 0.6482 | **+0.0126** | YES |
| **Mean** | 0.6887 | 0.6457 | 0.6993 | 0.6482 | **+0.0025** | **3/5** |

---

## 3. Downstream Execution Protocol

As one or more pre-registered accept criteria failed:

1. **Sealed Test Set Embargo Enforced (Rule 3):** The sealed test sets (140 lab test, 79 field test) **MUST NOT BE EVALUATED OR TOUCHED**.
2. **Zero Cherry-Picking:** The negative result is reported truthfully as a non-significant intervention in `results/RESULTS_FOR_PAPER.md` and `paper/main.tex`.

---

## 4. Scientific Finding: Seed-Dependent Inconsistency in Edge-Model Distillation

The empirical evaluation reveals high seed-dependent variance when distilling an EfficientNetV2-S teacher (21.5M params, field val macro-$F_1$ 0.5976) into a lightweight FasterNet-T0 multitask student (2.53M params):
- **Positive Response Seeds:** Seed 2024 showed a substantial improvement ($\Delta = +0.0299$ / +2.99%), while Seed 9999 (+0.0126) and Seed 777 (+0.0044) showed marginal gains.
- **Negative Response Seeds:** Seed 1337 suffered a notable degradation ($\Delta = -0.0258$ / -2.58%), and Seed 42 experienced moderate loss ($\Delta = -0.0083$).
- **Statistical Interpretation:** The mean gain of $\bar{\Delta} = +0.0025$ (+0.25%) is well below the pre-registered meaningful effect threshold (+0.020) and dwarfed by the cross-seed standard deviation ($s = 0.0211$). The 95% paired bootstrap confidence interval spans `[-0.0146, +0.0179]`, clearly covering zero.

This establishes a critical negative-result insight: **knowledge distillation into a highly constrained 2.5M-parameter edge backbone on limited field data does not consistently transfer out-of-domain robustness across random initializations**, cautioning against claims of general distillation benefits derived from single-seed evaluations.
