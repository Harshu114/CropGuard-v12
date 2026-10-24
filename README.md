# CropGuard_Final

The canonical model repository: architecture, weights, and training code for v7 through v11. If you want to understand or retrain the released model, this is the folder.

**Released checkpoint:** `model/weights/v11/best_v11_raw.pt` (epoch 61, uncapped run)
**Shipped deployment:** `../deployment/` — the FastAPI server, Next.js site, and Flutter app all serve v11 from there.

> The `app/` and `mobile/` folders inside this repo are **v5-era** and are kept for history. Do not confuse them with the v11 deployment one level up.

---

## Layout

```
CropGuard_Final/
├── model/
│   ├── architecture/     v7_model.py (CropGuardMultiTaskV7), v7_heads.py,
│   │                     backbone.py (FasterNet-T0), neck.py (BiFPN-Lite)
│   ├── training/         train.py, dataset.py, losses.py, export_v11_mobile.py
│   └── weights/
│       ├── v11/          best_v11_raw.pt, cropguard_v11_mobile.onnx,
│       │                 v11_field_gate_artifact.json, class_distribution.json
│       ├── v10/ v9/ v7/  earlier checkpoints + ONNX exports
│       ├── legacy_teachers/  unscored teacher/student runs (~780 MB)
│       └── WEIGHTS_MANIFEST.json
├── kaggle/               v7–v11 training and evaluation kernels
├── data_pipeline/        derive_dataset.py, repair_masks_v9.py, configs
├── runs/                 runs_v7, runs_v7_120, runs_v7_test (training logs)
├── artifacts/            diagnostic overlays, alignment dumps, audit outputs
├── scripts/              corpus audits, exclusion lists, overfit probes
├── docs/                 architecture notes, paper PDF, audit reports
├── tests/                architecture consistency test
├── app/                  v5-era FastAPI server
├── mobile/               v5-era Flutter app
├── legacy/               old API, web, notebooks
├── resources/            reference papers
└── _archive/             stale paper copy and duplicate files
```

## Checkpoints

| Version | File | Role |
|---|---|---|
| v11 shipped | `model/weights/v11/best_v11_raw.pt` | **The released model** (epoch 61) |
| v11 capped | `03_EVIDENCE/paper_runs/artifacts/checkpoints/epoch65_capped.pt` | 55-minute time-cap ablation |
| v10 | `model/weights/v10/best_v10_raw.pt` | Detection branch active; lesion IoU drops |
| v9 | `model/weights/v9/` | First run on repaired masks; IoU 0.076 → 0.511 |
| v7 | `model/weights/v7/` | Architectural prototype on outline masks |

## Run the model

Use `../deployment/api_v11/` for inference. For a quick Python check:

```bash
cd ../..
python3 -c "import onnxruntime as ort; print(ort.InferenceSession('01_LIVE/CropGuard_Final/model/weights/v11/cropguard_v11_mobile.onnx').get_inputs())"
```

## Retraining

The v11 recipe is the three-stage Kaggle kernel in `kaggle/v11/cropguard-v11-train.py` (audit → memorisation gate → full training). It expects the corpus mounted at `/kaggle/input/`; the local copies of that corpus are listed in `02_DATA/DATA_MAP.md`.

## Git state

This is the only folder in the archive with real git history. It had uncommitted deletions before the 2026-10-23 reorg; those were left untouched. Files moved during the reorg were untracked-only.
