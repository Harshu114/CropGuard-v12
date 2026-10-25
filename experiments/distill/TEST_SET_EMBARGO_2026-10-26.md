# Sealed Test Set Embargo Note

**Date:** 2026-10-26 02:28 IST  
**Policy Enforced:** Rule 3 & Preregistration Section 6 (Strict Sealed Test Embargo)  
**Status:** ENFORCED / DELETED FROM M5

## Actions Taken:
1. **Removed from M5 Upload Scope:** The dataset `harshuu114/cropguard-plantdoc-test` containing the 79 sealed field test images (+ `image_0968.jpg`) has been completely excluded from the M5 upload phase.
2. **Kaggle Account Cleaned:** Any pre-existing upload of `harshuu114/cropguard-plantdoc-test` on Kaggle account `harshuu114` has been permanently deleted via `kaggle datasets delete -y harshuu114/cropguard-plantdoc-test`.
3. **Embargo Integrity:** Neither the teacher kernel nor the student kernels (baseline or distillation) have access to or reference `cropguard-plantdoc-test`.
4. **Conditional Upload Rule (M8):** The sealed test set will ONLY be uploaded and evaluated in Milestone M8 IF and ONLY IF the pre-registered accept rule formally passes on field-val ($\bar{\Delta} \ge +0.020$, $\ge 4/5$ seeds improve, no seed degradation $> -0.020$). If the accept rule fails (REJECT) or if execution is incomplete, the sealed test set remains completely unuploaded and un-evaluated.
