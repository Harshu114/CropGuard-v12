# v8-code vs v12-code — enumerated difference list

Generated 2026-10-25 from the two Kaggle code datasets, not from memory.

* **v8**: `ganrajlongadge/cropguard-v8-code` (22 files; `architecture/`, `training/`).
  The v8 *training entry point* is not in that dataset — it is the kernel
  `kaggle/v8/cropguard-v8-train.py` (937 lines).
* **v12**: `ganrajlongadge/cropguard-v12-code` (39 files; adds `data_pipeline/`,
  `v12_driver.py`, `kernel_plantseg_driver.py`, `training/export_v11_mobile.py`,
  `training/layercam_v7.py`, `training/leaf_exclusion_list.txt`).
  Kaggle's `v12_driver.py` is **byte-identical** to the repo's
  `kaggle/v12/cropguard-v12-norm.py` (1456 lines) — verified with `diff -q`.

Raw diffs (regenerate with `diff -ru` / `diff -u`):

| file | lines |
|---|---|
| `artifacts/audit/code_diff_v8_v12/library_and_dataset.diff` | 242 |
| `artifacts/audit/code_diff_v8_v12/driver.diff` | 850 |

The repo copies of `model/architecture/*.py`, `model/training/dataset.py` and
`model/training/losses.py` are byte-identical to the v12 dataset copies, so the
line anchors below are valid for both.

## 0. Files that are identical (so "v12 changed the training loop" is false)

`training/train.py`, `train_full_v7.py`, `dataset.py`, `losses.py`,
`losses_patch.py`, `consistency.py`, `rank_ckpts.py`, `measure_tta.py`,
`export_onnx.py`, `test_dataset_aug.py`, `architecture/{heads,neck,v7_heads}.py`
— **0 diff lines** each. The data loader, the augmentation code, the losses and
the Optimizer/EMA helpers are the same bytes in v8 and v12.

## 1. `model/architecture/backbone.py` — fixed ImageNet input normalisation (NEW, 83 diff lines)

The only model-level behaviour change.

| anchor | what |
|---|---|
| `model/architecture/backbone.py:18-19` | `IMAGENET_MEAN/STD` constants |
| `:23-24` | `INPUT_NORM_RAW = "raw01"`, `INPUT_NORM_IMAGENET = "imagenet"` |
| `:27` | `class ImageNetNorm(nn.Module)` — fixed `(x-mean)/std`, non-persistent buffers |
| `:64` | `def model_input_norm(ckpt)` — checkpoint marker → contract, absent ⇒ `raw01` |
| `:109` | `Backbone.__init__(..., imagenet_norm: bool = False)` — **default OFF** |
| `:116` | `self.norm = ImageNetNorm() if imagenet_norm else nn.Identity()` |
| `:139` | v8: `return self.net(x)` → v12: `return self.net(self.norm(x))` |

Training-relevant: yes. It changes the tensor the pretrained stem sees (raw
[0,1] in v8 vs ImageNet-normalised in v12). Everything downstream is untouched.

## 2. `model/architecture/v7_model.py` — severity denominator (24 diff lines)

| anchor | what |
|---|---|
| `model/architecture/v7_model.py:45` | `imagenet_norm=False` passed to `Backbone` |
| `:54` | `self.input_norm = self.backbone.input_norm` (checkpoint contract) |
| `:84-86` | v8: `lesion.sum / (leaf.sum+eps)`, clamped to 1 → v12: soft intersection `(lesion*leaf).sum / (leaf.sum+eps)` |

Training-relevant: yes, but **not a v12 change** — this rode in with v9/v11. It
changes the analytic severity (and therefore `sev_mae` and whatever the
consistency loss multiplies), and hides nothing about the models being compared,
because v11 and v12 both carry it. Note it: a v8 number and a v12 number are not
severity-comparable.

## 3. `model/architecture/model.py` — same norm plumbing for the v5/v6 build (8 diff lines)

`model/architecture/model.py:47,52-53`: `imagenet_norm` parameter, `input_norm`
mirrored. Dead code for v8/v11/v12 runs (they all build `CropGuardMultiTaskV7`).

## 4. `training/eval_tta.py`, `eval_plantdoc.py`, `calibrate_abstention.py` — evaluators read the marker (27 diff lines)

* `training/eval_tta.py:178`: model built from `model_input_norm(ck)` instead
  of an unconditional raw construction; prints `input_norm = ...`.
* `training/eval_plantdoc.py:98`: same.
* `training/calibrate_abstention.py:94`: same.

Training-relevant: **no** (inference only) — but evaluation-relevant: without
this, scoring a v12 checkpoint through the old evaluator would silently feed raw
pixels into a mean/std-trained stem.

## 5. `v12_driver.py` (= `kaggle/v12/cropguard-v12-norm.py`) vs `kaggle/v8/cropguard-v8-train.py`

### 5a. Data provenance (this is the biggest real difference)

| anchor (`kaggle/v12/cropguard-v12-norm.py`) | v8 | v12 |
|---|---|---|
| `:166` `V9_CORPUS` | — | builds `WORK/corpus_v9` |
| `:346` `prepare_corpus()` | — | symlinks v7 images/labels + **repaired** masks from `cropguard-v9-filled-masks`, then asserts mask counts 715/156/150, zero missing masks, `fill ratio ≥ 5x`, `lesion-inside-leaf min ≥ 0.99` |

Training-relevant: **yes — targets change**. v8 trained on 1-px outline lesion
masks and healthy-tissue-only leaf masks; v11/v12 train on filled regions and
whole leaf. A v8 segmentation/severity number is not comparable to a v12 one.

### 5b. Loss / stream

| anchor | v8 | v12 |
|---|---|---|
| `:120-121` `PD_WEIGHT=1.0`, `PD_BATCH=8` | absent | PlantDoc field classification-only stream |
| `:1144` `pd_cycle` | absent | infinite field loader |
| `:1222-1238` | absent | `total += PD_WEIGHT * CE(cls_logits, pcls, weight=pd_cw_t, ls=0.05)`; `active_tasks={"cls","seg"}`, `gt_mask=None` so the gate uses the predicted mask; **never** passed to `seg_loss_v7` |

Training-relevant: yes (+1.0 weight on a second CE term, its own class weights).

### 5c. Exclusions

`LEAK_STEMS` at `:129-131` — 5 corpus-train stems dropped in `build_train_ds`
(`:932` definition, `:942` the drop). Absent in v8.

### 5d. Run-length controls (does not touch the math, but changes what "final" means)

| anchor | v8 | v12 |
|---|---|---|
| `:99` `CAP_MINUTES` | default `55` (hard stage-2 cap) | default `0` = **no cap** |
| `:146` `GLOBAL_DEADLINE_MIN` | — | `600` min watchdog (daemon thread, `:84`, `:198` `start_watchdog`) |
| `:717` `loader_for` | `workers=2` fixed, `persistent_workers=True` | `NUM_WORKERS=2` env, `timeout=300`, `persistent_workers=False` |

Consequence to state plainly: **every v8 number was produced under a 55-minute
cap**; v11/v12 numbers are not. Epoch counts therefore differ by construction.

### 5e. Seed

`:103` `SEED = 1337` → `SEED = int(os.environ.get("V12_SEED", "1337"))`.
Training-relevant: yes (enables the seed sweep; identical default).

### 5f. Input contract

`:108` `INPUT_NORM = "imagenet"`, `:609-618` `build_model(...)` passes
`imagenet_norm=(INPUT_NORM=="imagenet")` and asserts the model agrees;
`:622` `check_input_norm()` gate (timm `pretrained_cfg` match, `(x-mean)/std`
arithmetic, state_dict keys unchanged, 0 params). Absent in v8 (v8 had no norm).

### 5g. Checkpoint / metadata

`:1297,1303,1311` checkpoints gain `"input_norm"` and `"seed"`; names change
`best_v8_raw.pt → best_v12_raw.pt`, `last_v8.pt → last_v12.pt`,
`v8_train_log.csv → v12_train_log.csv` (+ a `pd_cls` column, header `:1175`);
`:1344` `constant_severity_baseline_mae` `0.0384 → 0.2293` (`V9_BASELINE_MAE`,
`:177`) because the mask targets changed; `:1373` writes `config.json` per run. Training-relevant: no (reporting), except the severity baseline, which
changes the `sev_beats_baseline` verdict.

### 5h. Photo-only augmentation

`:230` `_define_photo_only()` replaces the v8 closure that monkey-patched
`ds._augment`. Same semantics (flip=False, scale=1.0), picklable under Python
3.14 forkserver. No behaviour change to the geometry path.

## 6. New in v12, not in the v8 code dataset

`data_pipeline/scripts/{repair_masks_v9,prepare_plantseg,derive_dataset,
dedup_split,make_field_val_split,clean_corpus,validate_dataset,spotcheck_derive,
releaf_split,augment_pipeline,source_data}.py`, `training/export_v11_mobile.py`,
`training/layercam_v7.py`, `training/leaf_exclusion_list.txt` (22 stems),
`kernel_plantseg_driver.py`.

Only `repair_masks_v9.py` is training-relevant (it produced the masks that
`prepare_corpus()` asserts on). The rest are provenance/export tools.

## 7. What did NOT change (checked, because it is usually assumed to have)

* **Geometry**: both v8 and v12 resize straight to 320×320 (`CropGuardDataset`,
  `training/dataset.py`, byte-identical). **No letterbox anywhere in training.**
  This is the variable Stage 0b pre-registers.
* Augmentation, sampler, EMA decay 0.999, AdamW lr 5e-4, batch 8, 120 epochs,
  `gt_mask_prob` 0.8→0.2 schedule, class weights (inverse-sqrt capped at 3x),
  label smoothing 0.05, checkpoint selection (val macro-F1, tie-break lesion IoU).
* `nc = 8`, `SIZE = 320`.

## 8. Bottom line for the paper

Three things differ in the *training path* between a v8 run and a v12 run, and
only one of them is v12's nominal variable:

1. **mask targets** (outline → filled; leaf → whole leaf) — v9, changes seg/severity;
2. **field classification stream** + 5 leak exclusions — v11, changes cls;
3. **ImageNet input normalisation** — v12, the claimed single variable.

Plus a run-length change (55-min cap removed) that makes v8 epoch counts
incomparable to v11/v12. A v8-vs-v12 delta is therefore **not** attributable to
normalisation, and must not be reported as if it were.
