# PROGRESS — append only, one block per task

TASK git-repair: DONE
PROOF: `git status` inside 01_LIVE/CropGuard_Final → "On branch master"; the
earlier exit 128 was `fatal: not a git repository (or any parent up to mount
point /)` — git was being run from `CropGuard/` (the parent), whose only `.git`
is `01_LIVE/CropGuard_Final/.git`. No repo damage; nothing to repair.
NUMBERS: HEAD = df26568.

TASK prereg-stage0b-commit: DONE
PROOF: docs/prereg_stage0b.md in commit df26568 (210 lines, §4a marked
PROVISIONAL, amendment placeholder `<!-- RERUN_TABLE -->`).
NUMBERS: commit df2656838435bd212ddef3e3702fdb8462ccc66a;
sha256(docs/prereg_stage0b.md) = 772c2e124f89dde5f5fcffe8188acab31fc8a10f9b76f94184f81d55777d44d8

TASK oracle-mask-to-box: DONE
PROOF: artifacts/audit/oracle_mask_to_box_test.json (commit 394ff9c) and
artifacts/audit/oracle_mask_to_box_ceiling.json; script
model/training/oracle_mask_to_box.py.
NUMBERS: 140 test images, 895 GT boxes, 842 oracle boxes. mAP@0.50 =
0.002034 class-aware, 0.005111 class-agnostic; mAP@0.50:0.95 = 0.000817.
Best IoU per GT box: mean 0.0738, median 0.0414, p90 0.1717, max 0.9470;
frac(best IoU >= 0.5) = 0.0134; frac(>= 0.1) = 0.2134. Median components per
image 4.0 vs median 8 GT boxes per image.

TASK field-val-split: DONE
PROOF: artifacts/field_val_split_v1/split.csv + audit.json (742 rows);
artifacts/audit/field_val_split_reaudit.json (commit 394ff9c).
NUMBERS: 591 train / 151 val, 566 groups, largest hash component 36,
0 md5 + 0 dHash<=6 across the split boundary, min Hamming to the sealed 79
field-test images = 9, 0 collisions, 742/742 rows resolved. PASS.

TASK leakage-audit: DONE
PROOF: scripts/audits/leakage_audit_benchmark_splits.py +
artifacts/audit/leakage_audit.json (commit df26568).
NUMBERS: corpus train/val/test = 715/156/150 vs field test 79. train↔val,
train↔test, val↔test: 0 md5, 0 dHash<=6. val↔field-test, test↔field-test:
0/0. field train 742 ↔ field test 79: 0/0. lab train ↔ field test: 2 md5
and 5 dHash<=6, all 5 stems inside the pre-existing LEAK_STEMS, 0 new.

TASK v8-vs-v12-diff: DONE
PROOF: docs/v8_vs_v12_code_diff.md (commit df26568) + raw diffs
artifacts/audit/code_diff_v8_v12/{driver.diff (850 lines),
library_and_dataset.diff (242 lines)}.
NUMBERS: 3 training-path differences (mask targets v9; PlantDoc field CE
stream + 5 LEAK_STEMS v11; ImageNet input normalisation v12) plus the 55-min
stage-2 cap removed in v12 and the seed env var.

TASK imagenet-norm-tests: DONE
PROOF: `/tmp/cgvenv/bin/python -m pytest tests/test_imagenet_norm.py -q`
NUMBERS: 7 passed, 4 warnings, 6.28 s (torch 2.14.1+cpu).

TASK noise-floor-v11: DONE
PROOF: kernel ganrajlongadge/cropguard-v11-rerun-1337-noise-floor COMPLETE;
output /tmp/noise2/v11/runs/seed_1337/stage_summary.json vs the published
/home/logichub/.cache/cg_dl/r1out/runs/seed_1337/stage_summary.json.
NUMBERS: same seed 1337, full retrain. macro-F1 0.688768 vs 0.689716
(Δ -0.00095); top-1 0.735099 vs 0.748344 (Δ -0.01325); lesion IoU@0.5
0.445095 vs 0.450426 (Δ -0.00533); selected epoch 63 vs 66.
No per-image npz from this kernel (it does not dump one).

TASK noise-floor-v12: IN PROGRESS
PROOF: `kaggle kernels status ganrajlongadge/cropguard-v12-noise-floor` →
KernelWorkerStatus.RUNNING (lastRunTime 2026-10-25 11:51).
NUMBERS: none yet — the kernel writes val_predictions.npz per repetition and
only then can the spread be recomputed.

TASK noise-floor-v12: PENDING (kernel still RUNNING, no local output yet)
PROOF:
  `kaggle kernels status ganrajlongadge/cropguard-v12-noise-floor` ->
  KernelWorkerStatus.RUNNING (lastRunTime 2026-10-25 11:51; now approx 20:00).
  v12 noise kernel script: kaggle/v12-noise/cropguard-v12-noise.py (2 reps,
  seed 1337, raw01); it writes /kaggle/working/noise/rep{rep}/seed_1337/
  val_predictions.npz on the SELECTED (stage-3) checkpoint and a
  noise_all_reps.json summary.
  Until the kernel completes, Kaggle does not publish logs/output, so the
  same-seed spread cannot be recomputed from saved arrays.
NUMBERS: none for v12 yet.
NEXT: wait for kernel to end, download /kaggle/working/noise_all_reps.json
and the two val_predictions.npz, recompute with
scripts/audits/noise_floor_report.py --arm v12_raw01=/tmp/noise_final/finish/v12/noise/rep*/seed_1337,
commit the report, then amend
docs/prereg_stage0b.md (PROVISIONAL §4a) and push the dated amendment.
TASK noise-floor-v12: DONE (kernel COMPLETE, downloaded, spread recomputed)
PROOF:
  `kaggle kernels status ganrajlongadge/cropguard-v12-noise-floor` ->
  KernelWorkerStatus.COMPLETE; output downloaded to /tmp/noise_done/v12/
  (noise_all_reps.json + noise/rep{1,2}/seed_1337/val_predictions.npz).
  Committed artifact: artifacts/audit/noise_floor_report_v12.json (writes from
  scripts/audits/noise_floor_report.py --arm v12_raw01=...).
  Committed amendment: docs/prereg_stage0b_amendment_2026-10-25.md
  (PROVISIONAL -> measured; §4a no longer placeholder).
NUMBERS (recomputed from saved val_predictions.npz, macro_f1 from driver
formula; lesion IoU @0.50/@0.70/@0.90 from saved arrays):
  v12 raw01 seed 1337, 2 reps:
    macro-F1  0.675142 / 0.684024  |Δ| 0.008882
    top-1     0.708609 / 0.754967  |Δ| 0.046358
    lesion IoU@0.50  0.400368 / 0.406515  |Δ| 0.006147
    lesion IoU@0.70  0.421428 / 0.421268  |Δ| 0.000160
    lesion IoU@0.90  0.449882 / 0.433879  |Δ| 0.016003
  Cross-check: npz-recomputed macro_f1 == stage_summary.macro_f1 per rep
  (0.675142/0.684024) within 1e-6; stage_summary.lesion_iou (best-threshold)
  = 0.421428 / 0.421268, different from @0.50 by construction.

TASK item2-audit-cpu-bundle: DONE
PROOF: commit 8a10f0e + the artifacts it carries (artifacts/audit/leakage_audit.json, artifacts/audit/oracle_ap.json, artifacts/audit/oracle_ap_leaf.json) and the already-committed field split artifact artifacts/field_val_split_v1/audit.json + split.csv, plus pytest output.
NUMBERS:
- Field validation split (from committed artifact, NOT re-run here because the real field manifest/images are absent on this machine): 591 train / 151 val, hash-grouped (seed 20261024, max-hamming 6), 742/742 rows resolved, 0 md5 + 0 dHash<=6 across the split boundary, min Hamming to the sealed 79 field-test images = 9, 0 collisions, verdict PASS. Per-class val: bacterial_spot 18, early_blight 11, healthy 9, late_blight 18, leaf_mold 16, mosaic_virus 8, septoria_leaf_spot 27, yellow_leaf_curl_virus 44.
- Leakage audit (re-run this session, real on-disk roots): lab_root = /home/logichub/.cache/cg_dl/pdtrain_tomato (567 tomato images, but 0 label files — so lab train/val/test counts came back 0/0/0; the script's lab-side hashes were empty), field_train_dir = /home/logichub/.cache/cg_dl/pd_field_splits/field_train (472 images), field_test_dir = /home/logichub/.cache/cg_dl/pdtest (79 images). Pairs: lab_train↔lab_val, lab_train↔lab_test, lab_val↔lab_test, lab_train↔field_test, lab_val↔field_test, lab_test↔field_test = all CLEAN (0/0). field_train↔field_test = CONTAMINATED: 0 md5, 1 dHash<=6 pair (left image_0968.jpg Tomato_leaf_late_blight, right test_Tomato leaf bacterial spot_2.jpg, Hamming 1). LEAK_STEMS checked: 5 stems, 0 new. Verdict: CONTAMINATED (field-train side only).
- Oracle AP (oracle_mask_to_box.py, this session, masks_lesion/test -> artifacts/audit/oracle_ap.json): 140 class-valid test images (from /tmp/oracle/diag/data/labels/test, 8-class non-empty), 895 GT boxes, 1474 oracle pred boxes. mAP@0.50 class-aware = 0.022826195935486203; mAP@0.50 class-agnostic = 0.019412375376304473; mAP@0.50:0.95 class-aware = 0.016047416396233243; ap50 per class (0..7) = 0.0 / 0.036067892503536064 / 0.015711251437598557 / 0.027180174521180368 / 0.02633663366336634 / 0.015596824270342676 / 0.05220620147468744 / 0.009510589613178183; ap per IoU 0.5..0.95 = 0.022826195935486203 / 0.02111218416343086 / 0.01999800518480154 / 0.018139889932143154 / 0.01667633944592879 / 0.015619577617149358 / 0.014116045444598695 / 0.013151458093149663 / 0.011828714638025175 / 0.00700575350761897. Leaf-mask ceiling (masks_leaf/test -> artifacts/audit/oracle_ap_leaf.json): mAP@0.50 class-aware = 0.024184750335654225.
- v8-vs-v12 enumerated diff: already committed docs/v8_vs_v12_code_diff.md (178 lines, line-anchored, regenerated 2026-10-25 from ganrajlongadge/cropguard-v8-code and ganrajlongadge/cropguard-v12-code); raw diffs artifacts/audit/code_diff_v8_v12/{driver.diff 850 lines, library_and_dataset.diff 242 lines}. Three training-path differences: (1) mask targets outline->filled + leaf->whole-leaf (v9); (2) PlantDoc field CE stream + 5 LEAK_STEMS (v11); (3) ImageNet input normalisation (v12). Plus v12 removed the 55-min stage-2 cap, and added the V12_SEED env var (default 1337). v8-vs-v12 delta is NOT attributable to normalisation alone.
- Test suite: pytest tests/test_imagenet_norm.py -> 7 passed, 4 warnings, 5.86 s (torch 2.11.0+cu128 environment; pytest ran under /tmp/cgvenv py3.12.15, but the test env uses the project's torch).
NEXT: item 3 — when the v12 noise-floor kernel finishes, download val_predictions.npz for both reps, recompute same-seed spreads (macro-F1, top-1, lesion IoU@0.50/0.70/0.90) with scripts/audits/noise_floor_report.py, save predictions.npz, commit the report, amend docs/prereg_stage0b.md PROVISIONAL -> measured, then report one summary.
