# Account Migration Note: `harshalnandeshwar`

**Date:** 2026-10-26 17:20 IST  
**Active Account:** `harshalnandeshwar`  
**Reason:** Account `harshuu114` lacked active GPU provisioning (`hasEverRun: false`, falling back to CPU workers due to pending phone verification). Account `harshalnandeshwar` has verified GPU access (`hasEverRun: true`) and **24.16h of remaining GPU quota** (out of 30.00h weekly limit, resetting on 2026-10-31 00:00:00).  
**Pre-Registration Compliance:** Preregistration recipe (`experiments/distill/prereg.md`), seeds `[42, 1337, 2024, 777, 9999]`, model architecture (`CropGuardMultiTaskV7`), distillation hyperparameters ($\tau=3.0, \alpha=0.5$), and the pre-registered accept/reject rule remain completely identical and unaltered.

---

## 1. Dataset Staging & Verification

All datasets staged under `harshalnandeshwar` adhere strictly to licensing and integrity requirements:

1. **`harshalnandeshwar/cropguard-benchmark-corpus`**:
   - Status: Uploaded, **PRIVATE** (`"isPrivate": true`).
   - Contains: CC BY-NC-ND PlantSeg-derived lab corpus (683 train + 151 val pathology images with filled leaf and lesion masks).
   - Integrity: All 4,985 files verified against `STAGED_MANIFESTS.json` with 0 mismatches.
2. **`harshalnandeshwar/cropguard-plantdoc-tomato-train`**:
   - Status: Existing, **PRIVATE** (`"isPrivate": true`).
   - Contains: 742 field tomato images and `manifest.csv`.
   - Integrity: All 744 files verified against `STAGED_MANIFESTS.json` with 0 mismatches.
3. **`harshalnandeshwar/cropguard-field-split`**:
   - Status: Uploaded, **PRIVATE** (`"isPrivate": true`).
   - Contains: `split.csv` (591 field train, 151 held-out field val, 79 sealed field test) and `audit.json`.
   - Integrity: All files verified against `STAGED_MANIFESTS.json` with 0 mismatches.
4. **`harshalnandeshwar/cropguard-kd-code`**:
   - Status: Uploaded, **PRIVATE** (`"isPrivate": true`).
   - Bundles:
     - `architecture/backbone.py` (offline pretrained loader, 0 missing keys verified).
     - `training/dataset.py` (SHA-256: `ff0102ed509d595abe08b79b8e1902fd6756cb7404f5efd102d1a507b90696db`).
     - `weights/fasternet_t0.safetensors` (15 MB, ImageNet-1k pretrained weights).
     - `weights/efficientnet_v2_s-dd5fe13b.pth` (83 MB, PyTorch ImageNet-1k pretrained weights).
     - `train_teacher.py` and `train_student_kd.py` with `CROPGUARD_REQUIRE_GPU=1` CPU abort gates.

---

## 2. Sealed Test Set Embargo (Rule 3)

- **Sealed Test Set (`cropguard-plantdoc-test`):** Strictly **NOT UPLOADED** or mounted for any M5, M6, or M7 operations.
- The sealed test images (140 lab, 79 field) will remain completely excluded and embargoed unless Milestone M7 evaluates the pre-registered accept rule and returns `ACCEPT`.
