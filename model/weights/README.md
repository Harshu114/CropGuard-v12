# Checkpoints

Every checkpoint this project has produced, gathered out of the dozen folders it
was scattered across (`CropGuard_Final/app/api`, `ClaudeCropGuard/code_work/v5_run/runs`,
`runs/teachers`, `CropGuardOrganized/...`) and renamed to `cropguard_<version>_<accuracy>.pt`.

Regenerate the whole folder at any time:

```bash
python3 model/weights/organize_weights.py --dry-run   # inventory only
python3 model/weights/organize_weights.py             # copy + manifest
```

The `.pt` blobs are gitignored (≈1 GB); `WEIGHTS_MANIFEST.json` is committed and
records each file's source path, md5, size and measured metrics, so the folder can
always be rebuilt.

## Which one is the model?

**`cropguard_v5_cls0.853_map0.511.pt`** — 11 classes, 2.63 M params, FasterNet-T0 +
BiFPN-lite. This is what `app/api/model_server.py` serves and what `MODEL_MANIFEST.json`
describes. A byte-identical copy ships as `app/api/cropguard_model_v5.pt`.

The `v5-s1..s5` / `v5-last` files are the intermediate staged-training checkpoints
(they also carry optimizer/scaler state, hence the larger size).

## Naming

`cropguard_<version>_cls<top1>_map<mAP@0.5>.pt`, or `_unscored` where no
metrics.json exists for that run — the teachers and the v1/hybrid/v3 generations
have no local evaluation, so they are marked rather than guessed.

## Accuracy at a glance

| file | cls_top1 | mAP@0.5 | seg_mIoU | sev_r2 | test imgs |
|---|---|---|---|---|---|
| `cropguard_v5_*` (served) | 0.853 | 0.511 | 0.880 | **-1.41** | 1286 |
| `cropguard_v2-16cls_*` | 0.951 | **0.020** | 0.429 | 0.632 | 4407 |

Two caveats that matter and are documented in `app/api/metrics.json`:

* v5's `seg_mIoU` is measured against a **leaf-region** mask, not lesion masks —
  the corpus masks are filled leaf boxes, so this is not lesion segmentation.
* v5's severity head is **worse than a constant predictor** (`sev_r2 = -1.41`). The
  API reports `severity.reliable = false` accordingly.
* The v2 model's high `cls_top1` comes with a detector that barely works
  (`mAP@0.5 = 0.020`), which is why v5 replaced it despite the lower top-1.
