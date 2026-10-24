# CropGuard v10 — OLD (v9, det head untrained) vs NEW (v10, detection trained), one eval code path

| metric | PlantSeg val OLD | PlantSeg test OLD | PlantDoc test OLD | PlantSeg val NEW | PlantSeg test NEW | PlantDoc test NEW |
|---|---|---|---|---|---|---|
| n images | 151.0 | 140.0 | 79.0 | 151.0 | 140.0 | 79.0 |
| top-1 acc | 0.7152 | 0.6929 | 0.4177 | 0.7285 | 0.7357 | 0.4177 |
| acc 95% CI | [0.642, 0.788] | [0.614, 0.757] | [0.316, 0.532] | [0.656, 0.795] | [0.657, 0.807] | [0.304, 0.532] |
| macro-F1 | 0.6601 | 0.6471 | 0.3890 | 0.6662 | 0.6977 | 0.3937 |
| macro-F1 95% CI | [0.580, 0.731] | [0.556, 0.715] | [0.275, 0.484] | [0.589, 0.740] | [0.610, 0.775] | [0.283, 0.483] |
| ECE (T=1) | 0.1359 | 0.1383 | 0.3485 | 0.0895 | 0.0833 | 0.2637 |
| ECE (temperature-scaled) | 0.0776 | 0.1218 | 0.2366 | 0.0584 | 0.0684 | 0.2091 |
| lesion IoU | 0.4456 | 0.5114 | not measured | 0.3855 | 0.4209 | not measured |
| lesion Dice | 0.6165 | 0.6767 | not measured | 0.5565 | 0.5925 | not measured |
| mAP@0.5 | nan | nan | not measured | 0.0209 | 0.0225 | not measured |
| mAP@0.5:0.95 | nan | nan | not measured | 0.0181 | 0.0199 | not measured |
| mAP@0.5 (flip-TTA) | nan | nan | not measured | 0.0209 | 0.0225 | not measured |
| mAP@0.5:0.95 (flip-TTA) | nan | nan | not measured | 0.0185 | 0.0196 | not measured |
| severity MAE (pred masks) | 0.1566 | 0.1176 | not measured | 0.2538 | 0.2134 | not measured |
| severity MAE (true leaf) | 0.1771 | 0.1392 | not measured | 0.2769 | 0.2393 | not measured |
| severity MAE (const baseline) | 0.2098 | 0.2343 | not measured | 0.2098 | 0.2343 | not measured |
| severity Spearman | 0.7796 | 0.8870 | not measured | 0.7489 | 0.8386 | not measured |
| over-prediction ratio | 1.40x | 1.37x | not measured | 2.01x | 1.87x | not measured |
| lesion-inside-leaf (GT) | 1.0000 | 1.0000 | not measured | 1.0000 | 1.0000 | not measured |
| abstain coverage @10% | 0.1060 | 0.1214 | 0.0000 | 0.1060 | 0.0857 | 0.0000 |
| acc on answered | 1.0000 | 1.0000 | not measured | 1.0000 | 1.0000 | not measured |

## Baselines
- `majority_class`: early_blight
- `majority_class_val_acc`: 0.2185
- `constant_severity_value`: 0.1552
- `constant_severity_mae_val`: 0.2098

## Calibration (fitted on VAL only)
- `constant_severity`: 0.1552
- `seg_threshold`: 0.5000
- `temperature`: {'old': {'T': 1.3006572723388672, 'abstain_threshold': 0.9340755343437195, 'ece_T1': 0.15681919598808658, 'ece_calibrated': 0.09452536406043248}, 'new': {'T': 1.163051962852478, 'abstain_threshold': 0.9866155385971069, 'ece_T1': 0.09114744246770176, 'ece_calibrated': 0.06812174790180647}}

## ONNX export (NEW)
- `fp32_path`: /kaggle/working/cropguard_v10_fp32.onnx
- `fp32_mb`: 10.23
- `max_abs_diff_vs_pytorch`: {'cls_logits': 8.121132850646973e-06, 'seg_logits': 3.814697265625e-05, 'det_cls': 3.24249267578125e-05, 'det_box': 6.4849853515625e-05, 'n_images': 20}
- `int8_path`: /kaggle/working/cropguard_v10_int8.onnx
- `int8_mb`: 3.13
- `cpu_latency_fp32`: {'median_ms': 67.701983500001, 'p95_ms': 71.75457569996979, 'n': 100, 'batch': 1, 'size': 320, 'threads': 1, 'cpu': 'Intel(R) Xeon(R) CPU @ 2.00GHz', 'note': 'CPU latency, NOT phone latency'}
- `cpu_latency_int8`: {'median_ms': 83.80625549995102, 'p95_ms': 89.30067654999334, 'n': 100, 'batch': 1, 'size': 320, 'threads': 1, 'cpu': 'Intel(R) Xeon(R) CPU @ 2.00GHz', 'note': 'CPU latency, NOT phone latency'}
- `int8_val`: {'acc': 0.6887417218543046, 'macro_f1': 0.612442785527463, 'n_images': 151}

## Healthy-shortcut check
```
{
  "features": [
    "width",
    "height",
    "aspect",
    "mean_r",
    "mean_g",
    "mean_b",
    "std_r",
    "std_g",
    "std_b",
    "green_frac"
  ],
  "val_holdout_acc": 0.9841269841269841,
  "fit_acc": 0.967741935483871,
  "flagged": true,
  "n": 156
}
```

## Not measured

## Verdict
- PlantSeg test top-1 0.6929 (OLD) -> 0.7357 (NEW), delta +0.0429; half-width of NEW CI is 0.0750, so within CI noise.
- Severity MAE (predicted masks) on test = 0.2134 vs constant baseline 0.2343; severity beats the baseline by only 8.9% (below the 10% relative bar) -> NOT reliably better.
- Same comparison on val (the split the checkpoint was selected on): 0.2538 vs 0.2098 -> val does NOT beat the baseline -- test/val disagree, so treat the severity win as unresolved.
- Detection on PlantSeg test: mAP@0.5 nan (OLD, untrained head) -> 0.0225 (NEW); mAP@0.5:0.95 nan -> 0.0199.
- Detection does NOT clearly beat the untrained-head baseline -> detection claim not supported yet.
- Over-prediction ratio 1.87x (1.0 = predicted lesion area matches the truth).
- Weak classes on test (F1 < 0.40): bacterial_spot
