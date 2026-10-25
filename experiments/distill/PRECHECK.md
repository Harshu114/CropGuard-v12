# Pre-Execution Check & Verification: Track 1 Knowledge Distillation

**Date:** 2026-10-26  
**File:** `experiments/distill/PRECHECK.md`  
**Branch:** `paper-fixes`  
**Status:** STEP 0 COMPLETED (Verified with file and line proofs)

---

## 1. Teacher Training Data & Checkpoint Selection Isolation Proof

### File & Line Proof:
- **File:** `experiments/distill/train_teacher.py`
- **Lines:** 54–107 and 203–237

### Verification:
1. **Teacher Training Split (`build_teacher_datasets`, lines 54–107):**
   - **Lab Data:** 683 pathology-labelled tomato training images loaded from `args.lab_manifest` into `train_items` (lines 60–66).
   - **Field Data:** Loaded strictly from `artifacts/field_val_split_v1/split.csv` (`args.field_split_csv`, lines 72–93). Only rows with `row["split"] == "train"` are appended to `train_items` (lines 86–90).
   - **Exclusion of Contaminated Image:** Line 88 explicitly enforces:
     ```python
     assert "0968" not in stem, f"Leakage detected: {stem} in field train!"
     ```
   - **Split Size Invariants:** Lines 95–98 assert:
     ```python
     assert field_train_count == 591, f"Expected 591 field train images, got {field_train_count}"
     assert field_val_count == 151, f"Expected 151 field val images, got {field_val_count}"
     ```
   - **Test Set Embargo:** Lines 100–102 assert that no test image appears anywhere in `train_items` or `val_items`:
     ```python
     for _, _, stem in train_items + val_items:
         assert not stem.startswith("test_"), f"Test image detected in teacher dataset: {stem}"
     ```

2. **Teacher Checkpoint Selection (`main`, lines 203–237):**
   - Validation loader (`val_loader`) is instantiated solely on `val_items` (Lab validation images, $n=151$, line 70, 208).
   - Epoch evaluation and best model checkpoint selection evaluate exclusively on `val_loader` (Lab Val Macro-$F_1$):
     ```python
     val_acc, val_f1 = evaluate(model, val_loader, device)
     ...
     if val_f1 > best_val_f1:
         best_val_f1 = val_f1
         torch.save(model.state_dict(), best_weights_path)
     ```
   - **Conclusion:** Field validation (151 images) and sealed Field test (79 images) are **strictly EXCLUDED** from both teacher training and teacher checkpoint selection.

---

## 2. Augmentation View Protocol: Offline vs. Online Distillation

### File & Line Proof:
- **File:** `experiments/distill/train_teacher.py`, lines 138–160
- **File:** `experiments/distill/train_student_kd.py`, lines 8–12, 55–67, 86–93
- **File:** `experiments/distill/prereg_clarifications_2026-10-26.md`, lines 24–34
- **File:** `paper/main.tex`, lines 1475–1485 (Section 10, "Strengths and Limitations")

### Verification:
1. **Offline Mode Mismatch:**
   - In `train_teacher.py:138–160` (`extract_unaugmented_logits`), static teacher logits are generated on deterministic canonical views (Resize $320\times320$, ToTensor, ImageNet normalization) without spatial or photometric augmentations.
   - When the student trains with stochastic augmentations (random flips, jitter), the student processes an augmented view $x_{\text{aug}}$ supervised against the canonical target $z_t(x_{\text{orig}})$.
   - This mismatch is formally acknowledged and documented as a limitation in `experiments/distill/prereg_clarifications_2026-10-26.md` (Section 2) and in `paper/main.tex` (Section 10).
2. **Online Mode Mitigation:**
   - In `train_student_kd.py:55–67` (`load_online_teacher`), the teacher model is loaded in `eval()` mode with frozen weights on the GPU. During forward pass, the teacher evaluates the exact same augmented batch tensor $x_{\text{aug}}$ under `torch.no_grad()`, eliminating the un-augmented view mismatch entirely if teacher weights are provided.

---

## 3. Teacher Specification, Input Resolution, and Realistic Runtime Schedule

### File & Line Proof:
- **Teacher Specification:** `experiments/distill/train_teacher.py`, lines 182–186:
  - Architecture: `torchvision.models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)` (21.5M parameters).
  - Head: Replaced classifier `nn.Linear(in_features, 8)`.
  - Input Resolution: $320 \times 320$ pixels (lines 169, 189–201), exactly matching CropGuard student resolution.
- **Student Architecture:** `experiments/distill/train_student_kd.py`, lines 1–26 (FasterNet-T0 + BiFPN-Lite multi-task architecture identical to v11/v12).
- **Empirical Runtime Measurements:**
  - In `r12evals3/all_seeds.json` and `r12control/all_seeds.json`, one 120-epoch CropGuard run requires **84.5 to 91.1 minutes** (~1.45–1.5 hours) on a Kaggle GPU (Tesla P100 / T4).
  - Ten sequential runs (5 seeds $\times$ 2 arms) would require $10 \times \approx 88 \text{ min} = 880 \text{ min} \approx 14.6$ hours.
  - Single-kernel feasibility: **NO**. Kaggle enforces a strict 9-to-12-hour execution limit per session. A 10-run single kernel would exceed this limit and fail with a timeout error.

### Multi-Session Schedule (2 Concurrent Sessions):
Kaggle permits 2 concurrent GPU sessions per account. The workload is partitioned as follows:
- **Session 1 (`cropguard-kd-teacher` + Distillation Arm):**
  - Step 1: EfficientNetV2-S teacher fine-tuning (30 epochs, 1,274 images) $\approx 5\text{--}10$ minutes.
  - Step 2: 5 Student Distillation runs (`seeds = [42, 1337, 2024, 777, 9999]`, KD ON, $\tau=3.0, \alpha=0.5$): $5 \times 85\text{ min} \approx 7.1$ hours.
  - Total Session 1 Runtime: $\approx 7.3$ hours (well within the 9-hour limit).
- **Session 2 (Baseline Arm):**
  - 5 Student Baseline runs (`seeds = [42, 1337, 2024, 777, 9999]`, KD OFF): $5 \times 85\text{ min} \approx 7.1$ hours.
  - Total Session 2 Runtime: $\approx 7.1$ hours (well within the 9-hour limit).
- **Wall-Clock Concurrency:** Running Session 1 and Session 2 in parallel completes all 10 runs in $\approx 7.3$ hours wall-clock time, comfortably within quota and the pre-registered 08:00 IST cutoff.
