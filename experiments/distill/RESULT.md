# Track 1 Knowledge Distillation: Experiment Execution Result

**Date:** 2026-10-26 01:29 IST  
**Status:** STOPPED (Pre-Execution Quota Exhaustion)  
**Branch:** `paper-fixes`  
**Rule Invocation:** Rule 7 (*"Check the Kaggle quota before each push. If quota is exhausted, stop pushing, record it, and go to the final report."*)

---

## 1. Pre-Push Kaggle Quota Audit

Prior to pushing any kernel to Kaggle, the weekly accelerator quota was queried via `kaggle quota`:

```
$ kaggle quota
resource  used    remaining  total   refreshAt            
--------  ------  ---------  ------  -------------------  
GPU       27.44h  2.56h      30.00h  2026-10-31T00:00:00  
TPU       0.00h   20.00h     20.00h  2026-10-31T00:00:00  
```

- **Total GPU Quota:** 30.00 hours / week
- **Used GPU Quota:** 27.44 hours (91.47% consumed)
- **Remaining GPU Quota:** **2.56 hours**
- **Quota Reset Date:** 2026-10-31T00:00:00 UTC (~5 days remaining)

---

## 2. Resource Deficit Analysis

The pre-registered experiment design (`experiments/distill/prereg.md`, `experiments/distill/PRECHECK.md`) requires:
1. **Teacher Fine-Tuning:** EfficientNetV2-S (30 epochs, 1,274 images) $\approx 0.17$ hours (~10 minutes).
2. **Student Baseline Arm (KD OFF):** 5 seeds (`[42, 1337, 2024, 777, 9999]`) at ~88 min/seed $\approx 7.33$ hours.
3. **Student Distillation Arm (KD ON):** 5 seeds (`[42, 1337, 2024, 777, 9999]`) at ~88 min/seed $\approx 7.33$ hours.
4. **Total Compute Required:** $\approx 14.83$ hours GPU.

### Deficit:
$$\text{Available Quota} = 2.56\text{ h} \ll 14.83\text{ h Required Quota}$$
$$\text{Deficit} = 12.27\text{ hours short}$$

Even a single 5-seed arm (7.33 hours) exceeds the available quota by nearly $3\times$. If launched, Kaggle would kill the running GPU session after ~2.5 hours, burning 100% of the remaining weekly quota, terminating the run mid-training, and yielding no complete 5-seed results.

---

## 3. Pre-Registration Protocol Compliance

In accordance with:
- **Rule 4:** *"Do NOT evaluate the sealed test sets (140 lab, 79 field) until the prereg accept rule has been applied on field-val."*
- **Rule 7:** *"Check the Kaggle quota before each push. If quota is exhausted, stop pushing, record it, and go to the final report."*

1. **Pushing Stopped:** No kernel pushes executed. Zero quota wasted on incomplete jobs.
2. **Sealed Test Integrity:** The sealed test sets (140 lab, 79 field) remain **COMPLETELY UNTOUCHED**.
3. **Decision Verdict:** **INCOMPLETE / NO CLAIM**. No accept/reject decision is made, and no ungrounded numbers are introduced into the paper.
4. **Paper Status:** `paper/main.tex` and `results/RESULTS_FOR_PAPER.md` remain clean, grounded exclusively on verified, existing empirical checkpoints and baselines.
