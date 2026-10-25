# Pre-Registration: Track 1 Knowledge Distillation for Field Folio Pathology

**Date:** 2026-10-26  
**Status:** COMMITTED / PENDING EXECUTION  
**Experiment Directory:** `experiments/distill/`  
**Target:** CropGuard (FasterNet-T0 trunk, BiFPN-Lite neck, 320x320)  

---

## 1. Hypothesis and Core Variable

- **Hypothesis:** Distilling softened classification logits from an ImageNet-pretrained, high-capacity teacher network (EfficientNetV2-S or ConvNeXt-T) into the multi-task CropGuard student improves field classification macro-$F_1$ on held-out field validation imagery under deployed letterbox preprocessing.
- **Single Changed Variable:** Knowledge Distillation (KD) loss active on the classification stream (**ON** vs. **OFF**).
  $$\mathcal{L}_{\text{cls}} = (1 - \alpha) \mathcal{L}_{\text{CE}}(z_s, y) + \alpha \cdot \tau^2 \mathcal{L}_{\text{KL}}\left(\sigma\left(\frac{z_s}{\tau}\right), \, \sigma\left(\frac{z_t}{\tau}\right)\right)$$
  Fixed hyper-parameters: Temperature $\tau = 3.0$, distillation weight $\alpha = 0.5$.
  All other loss terms (segmentation focal + dice, boundary loss, leaf mask loss), optimizer (AdamW), learning rate schedule, data augmentations, and normalization protocols remain identical across both arms.

---

## 2. Evaluation Metrics and Split Protocol

- **Dataset Splits:**
  - Field Data: 742 PlantDoc tomato images partitioned via `artifacts/field_val_split_v1/split.csv` into:
    - Field Train: 591 images.
    - Field Validation: 151 images.
    - Contamination Audit: Verified that `image_0968.jpg` is excluded from training. The minimum 64-bit dHash Hamming distance to the 79 sealed test images is 9 (well above the $\le 6$ near-duplicate threshold).
  - Lab Data: Primary benchmark tomato corpus (1,716 train, 151 val, 140 sealed test).
- **Primary Metric (Decision-Gating):**
  - **Macro-$F_1$ on the field validation split (151 images)** evaluated under deployed letterbox preprocessing ($320\times320$).
- **Secondary Sanity Checks (Non-gating safeguards):**
  - Lab validation top-1 accuracy must not decrease by more than $0.020$ (2.0 percentage points) relative to the baseline arm.
  - Test lesion IoU must not degrade by more than $0.020$ relative to the baseline arm.

---

## 3. Experimental Arms and Replication

Five fixed random seeds will be evaluated for both arms:
$$\text{Seeds} = [42, \, 1337, \, 2024, \, 777, \, 9999]$$

1. **Baseline Arm (KD OFF):** CropGuard trained with supervised classification cross-entropy, identical data and split, 5 seeds.
2. **Distillation Arm (KD ON):** CropGuard trained with distillation loss enabled against frozen teacher logits, 5 seeds.

---

## 4. Pre-Registered Accept / Reject Decision Rule

Let $\Delta_s = \text{Macro-}F_{1,\text{KD}}(s) - \text{Macro-}F_{1,\text{Base}}(s)$ denote the paired difference on seed $s \in \text{Seeds}$, and let $\bar{\Delta} = \frac{1}{5} \sum_{s} \Delta_s$.

The intervention is formally **ACCEPTED** if and only if all three conditions hold:
1. **Meaningful Gain:** Mean paired gain $\bar{\Delta} \ge +0.020$ (+2.0 percentage points in macro-$F_1$).
2. **Seed Consistency:** At least 4 of the 5 seeds exhibit a positive gain ($\Delta_s > 0$).
3. **Bounded Downside:** No single seed experiences a degradation exceeding $0.020$ ($\min_s \Delta_s \ge -0.020$).

If any of these conditions fails, the intervention is formally **REJECTED**. The negative finding will be documented and reported in the paper without cherry-picking.

---

## 5. Noise-Floor Caveat

Our prior empirical noise-floor benchmark on v12 (two identical-configuration runs of Seed 1337) demonstrated an unexplained top-1 spread of 4.64 percentage points (0.7086 vs 0.7550) and a macro-$F_1$ spread of 0.0089 (0.6751 vs 0.6840). Consequently:
- Any isolated single-seed gain below 4.6 percentage points is within the stochastic noise floor.
- The 5-seed paired protocol with a strict 4-of-5 sign test and $+0.020$ mean threshold is specifically designed to guard against false-positive claims arising from training non-determinism.

---

## 6. Sealed Test Integrity Protocol

The sealed test sets (140 lab test images, 79 field test images) are **strictly embargoed**. They shall not be evaluated during model development, hyperparameter selection, or checkpoint ranking. The test sets will be evaluated exactly once at the completion of the study for reporting final paper numbers.
