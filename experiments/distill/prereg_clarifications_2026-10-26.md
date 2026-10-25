# Pre-Registration Clarifications: Track 1 Knowledge Distillation

**Date:** 2026-10-26  
**Status:** DATED ADDENDUM TO `prereg.md`  
**File:** `experiments/distill/prereg_clarifications_2026-10-26.md`  

This document provides formal clarifications and specifications to accompany `experiments/distill/prereg.md`. The original pre-registration remains unaltered.

---

## 1. Teacher Training Data & Checkpoint Selection Isolation

- **Teacher Training Data:**
  - 683 Lab tomato train images (pathology-labelled subset of Corpus B).
  - 591 Field tomato train images (PlantDoc subset filtered strictly where `split == 'train'` in `artifacts/field_val_split_v1/split.csv`).
  - Total teacher training pool: 1,274 images.
  - Verification: `image_0968.jpg` is verified absent.
- **Teacher Checkpoint Selection:**
  - Checkpoint selection evaluates **strictly on the 151 Lab validation images** from Corpus B (`split == 'val'`).
  - **Embargo:** Field validation (151 images) and Field test (79 images) are strictly **EXCLUDED** from both teacher training and teacher checkpoint selection. This ensures the teacher is never optimized against the field validation benchmark used to judge student distillation gains.

---

## 2. Augmentation View Protocol: Offline vs. Online Distillation

- **Offline Distillation (Un-augmented Target Mismatch):**
  - Offline extraction evaluates un-augmented images ($320\times320$ resize, ToTensor, ImageNet normalization) to generate static logit vectors.
  - When the student trains with stochastic data augmentations (random flips, jitter), the student evaluates an augmented view $x_{\text{aug}}$ while supervising against the canonical target $z_t(x_{\text{orig}})$.
  - This mismatch is formally noted: soft labels act as a regularizing anchor to the canonical view, but do not capture augmentation-specific feature shifts.
- **Online Distillation Alternative:**
  - The teacher model is loaded in `eval()` mode on GPU during student training, evaluating the exact same augmented batch $x_{\text{aug}}$ under `torch.no_grad()`.
  - Both pathways are implemented in `train_student_kd.py`; if offline mode is executed, the view mismatch is documented as a methodological limitation.

---

## 3. Teacher Model Specification, Resolution, and Runtime Budget

- **Teacher Architecture:** EfficientNetV2-S (`torchvision.models.efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.DEFAULT)`), 21.5M parameters.
- **Input Resolution:** $320\times320$ (matching the CropGuard multi-task input).
- **Runtime Measurements and Multi-Session Schedule:**
  - Empirically measured in `r12evals3/all_seeds.json`, one 120-epoch CropGuard student run takes **84.5 to 91.1 minutes** (~1.5 hours) on Kaggle GPU.
  - A single kernel running all 10 runs (5 seeds $\times$ 2 arms) would require $10 \times 88 \text{ min} \approx 14.6$ hours, exceeding Kaggle's 9-to-12-hour session limit.
  - Execution is therefore partitioned across Kaggle's two allowed concurrent GPU slots:
    - **Session 1 (Teacher + Distillation Arm):** Teacher fine-tuning (~5–10 min) + 5 Distillation student runs (`[42, 1337, 2024, 777, 9999]`, KD ON, $\sim 7.1$ hours) $\approx$ **7.3 hours total**.
    - **Session 2 (Baseline Arm):** 5 Baseline student runs (`[42, 1337, 2024, 777, 9999]`, KD OFF, $\sim 7.1$ hours) $\approx$ **7.1 hours total**.
  - Both sessions execute safely within standard session limits.

---

## 4. Bounding Box Oracle AP Finding

- The ground-truth mask oracle evaluation yielding mAP@0.50 of **0.023** is described throughout the paper as:
  *"consistent with an annotation label mismatch between rectangular bounding box envelopes and irregular semantic lesion connected components, rather than an algorithmic coordinate bug."*

---

## 5. Machine-Verified Claim Count

- The claims verifier file `01_LIVE/paper/metrics/claims.json` contains exactly **125 claims** (CLM-001 through CLM-125), matching Table 13 in `paper/main.tex` and Section S6 in `paper/supplement.tex`.
