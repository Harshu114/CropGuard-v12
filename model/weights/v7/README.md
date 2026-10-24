# v7 run (measured — supersedes the v6 baseline)

Pulled 2026-10-11 from Kaggle kernel `ganrajlongadge/cropguard-v7-train`
(status **COMPLETE**, exit 0 after all 5 stages × 10 epochs).

| file | what it is |
|---|---|
| `cropguard_v7_cls0.830_map0.475_seg0.887.pt` | plain `model.state_dict()` of the stage-5 best val weights (~10 MB) |
| `best_stage5.pt` | full stage-5 bundle (`{model, opt, scaler, stage, epoch, best, args}`), ~30 MB |
| `cropguard_v7_fp32.onnx` | FP32 ONNX export, 10.0 MB |
| `metrics_v7.json` | `eval_tta.py` output on the 1286-image test split |
| `cropguard-v7-train.log` | full kernel stdout log |
| `best_stage5_calibrated.pt` | stage-5 bundle + **fitted temperature (1.4618)**, written by `calibrate_abstention.py` on the PlantSeg val split |
| `cropguard_v7_fp32_int8_static.onnx` / `_dynamic.onnx` | INT8 exports (3.0 / 2.8 MB) |
| `metrics_plantseg_test_v7.json` | **PlantSeg test** (130 images, real masks): cls 0.517, seg mIoU 0.010, sev MAE 0.864 |
| `metrics_plantdoc_v7.json` | **PlantDoc test** (79 tomato images, field): cls 0.430, macro-F1 0.426 |

> The PlantSeg/PlantDoc numbers above are deliberately lower than the 0.83/0.887
> in this table, because those were measured on `cropguard-corpus-claude`, whose
> masks are detection-box rectangles and whose severity is a constant. The full
> story, including the derive bug the overlay spot-check caught, is in
> `docs/V7_EVAL_2026-10-11.md`.

## The comparison that matters: same script, same split

v6 and v7 trained on the **same corpus** (`cropguard-corpus-claude`) with the
**same schedule** (`--stages 1,2,3,4,5 --stage-epochs 10`), so they are directly
comparable. Both were then scored here locally with the same
`model/training/eval_tta.py --split test` (1286 images, no TTA, conf 0.25):

| metric | v6 | v7 | Δ (v7−v6) |
|---|---|---|---|
| mAP@0.5 | 0.4519 | **0.4747** | +0.023 |
| mAP@0.5:0.95 | 0.3887 | **0.4090** | +0.020 |
| cls Top-1 | 0.8168 | **0.8301** | +0.013 |
| cls macro-F1 | 0.8106 | **0.8199** | +0.009 |
| seg mIoU | 0.8818 | **0.8874** | +0.006 |
| seg Dice | 0.9372 | **0.9403** | +0.003 |
| sev MAE | 0.0795 | **0.0428** | −0.037 |
| sev QWK | **0.6659** | 0.0000 | −0.666 |
| cls ECE | **0.0347** | 0.0555 | +0.021 |

v7 reproduces the Kaggle numbers exactly (`sev_rmse` 0.074923 both places),
so the Kaggle metrics are not a logging artefact.

**v7 wins on every task metric except severity-QWK and calibration (ECE).**

Per-class F1 moves: healthy 0.749→0.813, leaf_miner 0.671→0.745,
spider_mites 0.759→0.830; target_spot 0.870→0.762 (only 13 test images, so
noise).

## Do NOT compare the loss terms across v5/v7

The stage-5 VAL totals look like a v7 regression (7.563 vs v6's 6.743) but the
terms are not the same quantity:

- **seg**: `seg_loss_v7` sums `dice+bce` over **two** channels (lesion + leaf);
  v6's `seg_loss_fn` is one channel. v7's seg loss is ~2× by construction.
- **cls**: v7's head is lesion-gated (features are masked by the predicted
  lesion mask), so its cross-entropy is not on the same scale as v6's plain head.
- **sev**: v6 had a learned severity loss (0.065); v7's severity is *analytic*
  (`Σσ(lesion)/Σσ(leaf)`) and has no loss term — it is replaced by `cons`.

Only `det_cls` / `det_box` / `det_dfl` are directly comparable:
0.417/0.166/3.254 (v7) vs 0.429/0.164/3.113 (v6).

## Severity numbers on this corpus are VACUOUS

`sev_mae 0.0428` looks like it hits the paper target (0.042), but it does not
measure severity. See `docs/V7_DATA_AUDIT_2026-10-11.md`: the corpus's masks are
pixel-identical to the filled detection boxes, so the ground-truth severity ratio
`lesion/leaf` is **1.0 for 1283 of the 1286 test images** (grade "severe").
`sev_mae` is therefore just `|1 − prediction|`, `sev_r2` is negative, and
`sev_qwk` is **exactly 0 by construction** (when every ground-truth grade is the
same value, the quadratic-weighted kappa numerator always equals its denominator).
The v6 QWK of 0.666 came from its *learned* ordinal head on a different
prediction path, not from better severity labels.

## ONNX INT8 (measured on the real checkpoint)

`model/training/export_onnx.py --quant-mode both`, 1-thread ORT CPU, this host
(Ryzen-class):

| model | size | latency | vs FP32 |
|---|---|---|---|
| FP32 | 10.0 MB | 24.95 ms | — |
| INT8 static (qdq, 32-image calib) | 3.0 MB | **17.33 ms** | **1.44× faster, 3.3× smaller** |
| INT8 dynamic | 2.8 MB | 95.87 ms | 3.8× *slower* (size only) |

**The speedup is host-dependent.** On the Kaggle T4 host the same code gave
FP32 27.48 ms vs INT8 static 31.82 ms — INT8 static was *slower* there. Treat
"3.3× smaller" as the reliable win and measure latency on the actual target.

Fidelity vs FP32 over 24 real test images (batch 1):

| output | static rel-L2 | dynamic rel-L2 |
|---|---|---|
| cls_logits | 0.415 | 0.232 |
| det_cls | 0.408 | 0.244 |
| seg_logits | 0.190 | 0.100 |
| det_box | 0.098 | 0.062 |
| sev_cont | 0.025 | 0.007 |

Decision level: Top-1 class agreement **95.8% (static) / 100% (dynamic)**;
`sev_cont` absolute error mean 0.019 / max 0.057.

Known limitation: the exported graph has **no `dynamic_axes`**, so batch is
fixed at 1 — serving must feed one image per `run()`.
