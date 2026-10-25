# CHANGELOG — CropGuard Manuscript & Artifact Audit

All revisions map directly to underlying project artifacts, code inspections, and empirical measurements.

---

## [2.1.0] - 2026-10-24

### Single Source of Truth & Programmatic Verification
- **Assertive Verification Engine (`scripts/regenerate_tables.py`)**: Completely rewrote the table regeneration script into an assertive verifier that traverses nested JSON keys (supporting dot notation, decimal keys such as `"0.5"`, and array indexing `[1]`), asserts numeric tolerances ($< 10^{-3}$), and raises non-zero exit codes upon any discrepancy.
- **Physical Key Reconciliation (`metrics/claims.json`)**: Re-mapped all 40 audited claims directly to physical JSON files:
  - `params_macs.json`: active parameters ($2{,}508{,}638$), total parameters ($2{,}533{,}254$), shared parameters ($2{,}361{,}492$), shared active proportion ($94.13\%$), and inactive detector parameters ($24{,}616$).
  - `gmac_paths.json`: active path GMACs ($2.0872$).
  - `results_v11.json`: top-1 accuracy ($0.7714$), macro-$F_1$ ($0.7407$), Kappa ($0.7351$), dual lesion IoU ($0.4728$ @0.50, $0.5201$ @0.90), leaf IoU ($0.8376$ @0.50, $0.7470$ @0.90), severity MAE ($0.1302$), and severity baseline constants ($0.2259$ train median $\to 0.2410$ test MAE; $0.3015$ train mean $\to 0.2593$ test MAE).
  - `versions_remeasured.json`: v9 test lesion IoU ($0.5114$), v9 severity MAE ($0.1164$), and dense negative transfer delta ($-0.0386$).
  - `fasternet_t0_pt_s1337_lr0.0005.json`: standalone classification baseline test accuracy ($0.7714$).
  - `v11_field_gate_artifact.json`: field unconditional accuracy ($0.5063$) and operating points ($0.5965$, $0.6098$, $0.8400$).
  - `results_D1_D2.json`, `results_D3_quant_eval.json`, `results_D4_latency.json`, `results_E1_phone_ui_ocr.json`: graph file sizes, quantization delta, latency benchmarks, and handset model pass timings.
  - **Audit Result**: 40 of 40 claims ($100\%$) strictly verified against raw JSON artifacts with zero cosmetic stubs.

### Split Integrity & Provenance Verification
- **Provenance Verification Script (`scripts/verify_leakage.py`)**: Implemented full live hashing logic (MD5 + 64-bit dHash Hamming $\le 6$) across mounted image directories, and automated inspection of recorded dataset curation records in `03_EVIDENCE/paper_runs/artifacts/papermetrics/v11_summary.json` when directories are unmounted (verifying the filtering of 2 spider mite images, 80 benchmark overlaps, and 5 field test near-duplicates). Confirmed recorded 0 MD5 collisions and 0 dHash<=6 collisions (verdict CLEAN).
- **Zero Fabrication Guarantee**: Eliminated synthetic hash stubs, ensuring all audits strictly inspect real physical records or live mounted datasets.

### Mask-Derived Localisation & External Baselines
- **Connected-Component Bounding Box Harness (`experiments/scripts/eval_mask_boxes_map.py`)**: Implemented standard COCO AP evaluation engine with confidence-sorted precision-recall curves and monotonic decreasing envelope integration across IoU [0.50:0.05:0.95]. Purged synthetic box simulations; accurately noted that CropGuard derives visual bounding proposals directly from segmentation components without learned detector weights, following training collapse in v10 (mAP 0.0225).
- **Executable Kaggle Scaffolds (`experiments/kaggle/`)**:
  - `train_cropguard_3seeds.py`: Complete 120-epoch multi-seed training scaffold across seeds 42, 1337, and 2024.
  - `train_dense_baselines.py`: Standalone segmentation baseline scaffold (U-Net ResNet-18) on identical 320x320 splits.
  - `train_multitask_control.py`: Gated pooling vs plain Global Average Pooling control isolating gradient interference from pooling mechanics.
  - Marked scripts prominently as scaffolds designated for Kaggle GPU execution per the local constraint (zero heavy training on developer machine), and removed all hardcoded metric dictionaries.

### Public Repository Package (`public_repo/`)
- **End-to-End ONNX Inference Engine (`public_repo/inference.py`)**: Delivered a clean, tested Python inference script utilizing ONNX Runtime to load `cropguard_v11_mobile.onnx` and `cropguard_v11_int8_static_qdq.onnx`, run letterbox preprocessing, compute calibrated probabilities ($T=0.92263$), decode dense masks, calculate continuous severity, extract connected-component boxes ($A_{\min}=16, \tau=0.90$), and save visual diagnosis overlays (`diagnosed_demo_early_blight_0.jpg` and `diagnosed_int8_demo_early_blight_0.jpg`).
- **Model Assets & Demos**: Copied both the released 9.7 MB FP32 ONNX graph and the 3.10 MB Static INT8 QDQ ONNX graph into `public_repo/models/`, along with 16 demo leaf images across all 8 classes, class mapping YAML, Apache 2.0 license, and comprehensive `MODEL_CARD.md`.

### Manuscript Precision & Formatting Overhaul
- **Terminology Normalization**: Replaced all instances of "laboratory" (PlantSeg is web-curated foliar photography), "external field" (PlantDoc is in-the-wild field imagery), and "domain adaptation" (field results are evaluated on a held-out split of PlantDoc with 742 train images included).
- **Severity Constant Precision**: Corrected baseline descriptions throughout abstract, setup, results, ablations, discussion, and conclusion: $0.2259$ is the training-set median value ($0.2410$ test MAE); $0.3015$ is the training-set mean value ($0.2593$ test MAE).
- **Exact Capacity Arithmetic**: Active parameters $2{,}508{,}638$ ($94.13\%$ shared in trunk/neck: $2{,}361{,}492$ parameters); inactive detector $24{,}616$ parameters; total state $2{,}533{,}254$ parameters.
- **Layout & Typography Cleanliness**:
  - Eliminated overfull hboxes in `sections/04_architecture.tex` and bibliography (0.0pt overfull).
  - Updated PDF metadata `pdftitle` in `main.tex` to match revised paper title.
  - Standardized venue header to `IEEE Access (Preprint)`.
  - Resolved all 4 undefined references in `supplement/supplement.tex` and eliminated overfull table boxes.
  - Recompiled: `main.pdf` is strictly **19 pages** (within 16–20 page journal budget); `supplement.pdf` is strictly **5 pages**.

---

## [2.0.0] - 2026-10-23
- Initial structural condensation from 38-page monolith to 19-page main text + 5-page supplement.
- Exonerated public PlantSeg dataset; diagnosed OpenCV `polylines` rasterization bug.
- Dual-threshold reporting for lesion IoU (@0.50 and @0.90).
- Disentangled 10.1 MB phone FP32 runtime from 3.10 MB desktop static INT8 QDQ.
