# Pre-registration — Stage 0b amendment (2026-10-25): measured same-seed rerun spread

Status: replaces the PROVISIONAL §4a in
`docs/prereg_stage0b.md` (commit df2656838435bd212ddef3e3702fdb8462ccc66a)
with the measured value. Committed **before** any Stage 0b GPU kernel was
pushed; no rule was changed.

Source kernels (both committed before the result):
- `kaggle/v12-noise/cropguard-v12-noise.py` (v12 raw01, seed 1337, 2 reps)
- `kaggle/v11-rerun1337/cropguard-v11-rerun1337.py` (v11 seed 1337, 1 rep)

Measured same-seed rerun spread (seed 1337, full retrain, val only):

| metric            | v12 raw01 rep1 | v12 raw01 rep2 | |Δ|     |
|-------------------|----------------|----------------|--------|
| macro-F1          | 0.675142 | 0.684024 | 0.008882 |
| top-1             | 0.708609 | 0.754967 | 0.046358 |
| lesion IoU@0.50   | 0.400368 | 0.406515 | 0.006147 |
| lesion IoU@0.70   | 0.421428 | 0.421268 | 0.000160 |
| lesion IoU@0.90   | 0.449882 | 0.433879 | 0.016003 |

Notes:
- stage_summary.lesion_iou (the driver's best-threshold value) per rep:
  rep1 0.421428, rep2 0.421268; it is not the same number as lesion IoU@0.50
  from the npz, so the table above reports @0.50/@0.70/@0.90 from the saved
  arrays exactly.
- n = 2 reps only, so this is the same-seed *rerun* SD, not a distribution.
  It is much smaller than the cross-seed SD in §4b (v12 macro-F1 SD 0.0408),
  which is why the MDE uses the cross-seed SD.
- v11 same-seed rerun (seed 1337) is recorded separately: the v11-rerun kernel
  stage_summary (0.688768 macro-F1 vs published 0.689716, Δ -0.00095,
  Δ top-1 -0.013245, Δ lesion IoU@0.50 -0.005332).

The accept rule (§5) does not change: MDE(n=5) = 0.0570 macro-F1 still
governs whether arm B is accepted.
