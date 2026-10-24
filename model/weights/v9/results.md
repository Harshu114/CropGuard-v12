# CropGuard v9 — OLD (v8, outline-era) vs NEW (v9, repaired corpus), one eval code path

| metric | PlantSeg val OLD | PlantSeg test OLD | PlantDoc test OLD | PlantSeg val NEW | PlantSeg test NEW | PlantDoc test NEW |
|---|---|---|---|---|---|---|
| n images | 151.0 | 140.0 | 79.0 | 151.0 | 140.0 | 79.0 |
| top-1 acc | 0.6954 | 0.7000 | 0.5063 | 0.7152 | 0.6929 | 0.4177 |
| acc 95% CI | [0.623, 0.762] | [0.621, 0.771] | [0.392, 0.608] | [0.642, 0.788] | [0.614, 0.757] | [0.316, 0.532] |
| macro-F1 | 0.6786 | 0.6559 | 0.4417 | 0.6601 | 0.6471 | 0.3890 |
| macro-F1 95% CI | [0.596, 0.752] | [0.564, 0.731] | [0.338, 0.524] | [0.580, 0.731] | [0.556, 0.715] | [0.275, 0.484] |
| ECE (T=1) | 0.1611 | 0.1010 | 0.2708 | 0.1359 | 0.1383 | 0.3485 |
| ECE (temperature-scaled) | 0.0708 | 0.0791 | 0.1587 | 0.0776 | 0.1218 | 0.2366 |
| lesion IoU | 0.0822 | 0.0761 | not measured | 0.4456 | 0.5114 | not measured |
| lesion Dice | 0.1519 | 0.1414 | not measured | 0.6165 | 0.6767 | not measured |
| severity MAE (pred masks) | 0.1580 | 0.1599 | not measured | 0.1566 | 0.1176 | not measured |
| severity MAE (true leaf) | 0.1919 | 0.2036 | not measured | 0.1771 | 0.1392 | not measured |
| severity MAE (const baseline) | 0.2098 | 0.2343 | not measured | 0.2098 | 0.2343 | not measured |
| severity Spearman | 0.7235 | 0.7769 | not measured | 0.7796 | 0.8870 | not measured |
| over-prediction ratio | 0.30x | 0.26x | not measured | 1.40x | 1.37x | not measured |
| lesion-inside-leaf (GT) | 1.0000 | 1.0000 | not measured | 1.0000 | 1.0000 | not measured |
| abstain coverage @10% | 0.1060 | 0.0929 | 0.0000 | 0.1060 | 0.1214 | 0.0000 |
| acc on answered | 0.9375 | 1.0000 | not measured | 1.0000 | 1.0000 | not measured |

## Baselines
- `majority_class`: early_blight
- `majority_class_val_acc`: 0.2185
- `constant_severity_value`: 0.1552
- `constant_severity_mae_val`: 0.2098

## Calibration (fitted on VAL only)
- `constant_severity`: 0.1552
- `seg_threshold`: 0.5000
- `temperature`: {'old': {'T': 1.353137493133545, 'abstain_threshold': 0.9159563779830933, 'ece_T1': 0.1777267031944715, 'ece_calibrated': 0.06674009828995435}, 'new': {'T': 1.3006572723388672, 'abstain_threshold': 0.9340755343437195, 'ece_T1': 0.15681919598808658, 'ece_calibrated': 0.09452536406043248}}

## ONNX export (NEW)
- `fp32_path`: /kaggle/working/cropguard_v9_fp32.onnx
- `fp32_mb`: 10.12
- `max_abs_diff_vs_pytorch`: {'cls_logits': 7.62939453125e-06, 'seg_logits': 7.152557373046875e-05, 'n_images': 20}
- `int8_path`: /kaggle/working/cropguard_v9_int8.onnx
- `int8_mb`: 3.03
- `cpu_latency_fp32`: {'median_ms': 66.68582299994341, 'p95_ms': 71.8945250499587, 'n': 100, 'batch': 1, 'size': 320, 'threads': 1, 'cpu': 'Intel(R) Xeon(R) CPU @ 2.00GHz', 'note': 'CPU latency, NOT phone latency'}
- `cpu_latency_int8`: {'median_ms': 78.10546150000164, 'p95_ms': 81.98225974992397, 'n': 100, 'batch': 1, 'size': 320, 'threads': 1, 'cpu': 'Intel(R) Xeon(R) CPU @ 2.00GHz', 'note': 'CPU latency, NOT phone latency'}
- `int8_val`: {'acc': 0.7218543046357616, 'macro_f1': 0.6556633118363625, 'n_images': 151}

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
- PlantSeg test top-1 0.7000 (OLD) -> 0.6929 (NEW), delta -0.0071; half-width of NEW CI is 0.0715, so within CI noise.
- Severity MAE (predicted masks) on test = 0.1176 vs constant baseline 0.2343; severity beats the baseline by 49.8% (>=10% relative, a clear margin).
- Same comparison on val (the split the checkpoint was selected on): 0.1566 vs 0.2098 -> val also beats the baseline.
- Over-prediction ratio 1.37x (1.0 = predicted lesion area matches the truth).
- Weak classes on test (F1 < 0.40): bacterial_spot
