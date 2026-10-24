# Checkpoints

Every checkpoint this project has produced, gathered out of the dozen folders it
was scattered across (`CropGuard_Final/app/api`, `ClaudeCropGuard/code_work/v5_run/runs`,
`runs/teachers`, `CropGuardOrganized/...`) and renamed to `cropguard_<version>_<accuracy>.pt`.

Regenerate the whole folder at any time:

```bash
python3 model/weights/organize_weights.py --dry-run   # inventory only
python3 model/weights/organize_weights.py             # copy + manifest
```

The `.pt` and `.onnx` blobs are gitignored (≈1 GB, at every depth under this
folder); `WEIGHTS_MANIFEST.json` is committed and records each file's source path,
md5, size and measured metrics, so the folder can always be rebuilt.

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

## v9 / v10 (2026-10-12) — trained, evaluated, NOT yet served

`v9/` and `v10/` hold the first runs on the repaired corpus (lesion masks filled,
leaf masks unioned with the lesion). Measured on PlantSeg test (140 images) and
val (151); full reports in `v9/results.md` / `v10/results.md`.

Every number is read out of `v*/results.json` (the eval protocol), not the
training-time val log, so the two versions are directly comparable.

| file | cls_top1 (val/test) | lesion IoU (val/test) | lesion Dice (val/test) | sev MAE vs constant (val/test) | verdict |
|---|---|---|---|---|---|
| `v9/best_v8_raw.pt` | 0.715 / 0.693 | **0.446 / 0.511** | 0.617 / 0.677 | **0.157 / 0.118 vs 0.210 / 0.234 → beats it on both splits** | **best available** |
| `v10/best_v10_raw.pt` | 0.728 / 0.736 | 0.386 / 0.421 | 0.557 / 0.592 | 0.254 / 0.213 vs 0.210 / 0.234 → **fails on val** | do not promote |

Three things changed the picture:

* **v9 is the first version whose severity beats a constant predictor** — the exact
  axis the served v5 fails (`sev_r2 = -1.41`). Test and val agree, so it is not a
  split artifact. This is the strongest single reason to promote a v7-family model.
* **v9 is the first version with real lesion segmentation.** v5's `seg_mIoU = 0.880`
  is a *leaf-region* mask, not lesions, so the two are not comparable.
* **v10 is a negative result.** Enabling the detection head cost segmentation
  (IoU 0.511 → 0.421) and severity (it stopped beating the constant baseline), and
  its own detection head reaches only mAP@0.5 = 0.022 against an untrained-head
  `nan` baseline. Its best epoch was 40 of 79 — the detection loss destabilises
  training. Do not report v10 as an improvement.

**Nothing here ships until `app/api/model_v7_serving.py` loads it.** That vendored
copy had drifted from `model/architecture/v7_heads.py` (stale `/4`-wide decoder, no
progressive `up1`/`up2`), so no v7-family checkpoint could load at all; it is now
re-synced, and `tests/test_architecture_consistency.py` loads these real archived
checkpoints with `strict=True` to keep it that way. Note `app/api/model_server.py`
still serves v5, and the v7-family checkpoints are `nc=8` (PlantSeg classes) against
v5's `nc=11`, so promoting one is a deliberate API change, not a drop-in swap.
