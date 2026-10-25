# Pre-registration — Stage 0b (train/deploy geometry match)

Status: **frozen before any Stage 0b GPU time**. Commit hash of this file is
the timestamp; no Stage 0b kernel may be pushed before it.

**PROVISIONAL — one field.** §4a (same-seed rerun spread) is marked PROVISIONAL:
the two rerun kernels (`cropguard-v12-noise-floor`, `cropguard-v11-rerun-1337`)
were still running when this file was committed. The measured values enter via a
dated amendment (`docs/prereg_stage0b_amendment_<date>.md`) **before** any
Stage 0b kernel is pushed. Everything else — the single variable, the five
seeds, the endpoints, the MDE formula and its inputs, and the accept rule — is
frozen now and is not a placeholder.

Supersedes nothing. Extends `docs/prereg_stage0a.md` (which was frozen, run and
**REJECTED**: ImageNet input normalisation, mean val macro-F1 0.7106 vs v11
0.7131 — a negative "gain").

---

## 1. The single variable

The deployed path (`scripts/pC2_letterbox.py`, the server, the phone) **letterboxes**:
it scales the long side to 320 and pads the short side. Training **stretches**:
`CropGuardDataset` resizes straight to 320x320, changing aspect ratio by up to
1.5x on the portrait-heavy PlantDoc/corpus photos. The model therefore sees a
geometry at train time that it never sees at deploy time, and every deployed
number carries that mismatch.

Stage 0b changes exactly one thing: **the training/validation geometry**.
Stretch (`PIL.BILINEAR` to 320x320) becomes letterbox (scale long side, pad with
0, matching `pC2_letterbox.py` exactly, same padding value, same rounding).

Frozen for both arms (no other change):
corpus v9 filled masks, splits, label smoothing 0.05, inverse-sqrt class weights
capped at 3x, AdamW lr 5e-4, cosine schedule, batch 8, 120 epochs, EMA 0.999,
`gt_mask_prob` 0.8→0.2, PlantDoc aux stream (weight 1.0, batch 8), the 5
`LEAK_STEMS` exclusions, checkpoint selection = val macro-F1 with lesion IoU as
tie-break, `input_norm = raw01` (Stage 0a rejected the ImageNet change).

| arm | geometry | code |
|---|---|---|
| **A (control)** | stretch 320x320 (v11/v12 recipe) | current repo, unchanged |
| **B (0b)** | letterbox 320x320, pad 0 | same code + `--geometry letterbox` |

Arms differ **only** in the resize/pad function.

## 2. Seeds — five, fixed now

`42, 1337, 2024, 7, 2027` per arm (10 trainings).

Seeds 42/1337/2024 already exist for arm A under `input_norm=imagenet`
(`cropguard-v12-seeds`) and for v11 (`cropguard-r1-three-seeds`), but arm A here
is the **raw01** recipe, so all five arm-A seeds are re-run rather than reused.
Re-using numbers produced under a different `input_norm` would silently compare
two variables.

## 3. Endpoints

Primary: **val macro-F1** on the PlantSeg-labelled validation split (151
images, stretch-evaluated and letterbox-evaluated, both reported).

Secondary, same split: top-1 accuracy, lesion IoU @0.5/@0.9, leaf IoU @0.5,
severity MAE (predicted-mask and true-leaf), over-prediction ratio.

Field side (PlantDoc 79-image test, letterbox and stretch): report only. Field
images are **not** used to select or accept, because 79 images with 8 classes
cannot carry a decision at the effect sizes in play here (§4).

Explicitly **not** an endpoint: box mAP. See §6.

## 4. Measured noise floor (this is why five seeds)

### 4a. Same-seed rerun spread (rerun of the identical configuration) — PROVISIONAL

Measured on the real corpus with the real driver: `cropguard-v12-noise-floor`
(seed 1337, `raw01`, two repetitions) and `cropguard-v11-rerun-1337` (seed 1337,
one repetition). Same code dataset, same data, same seed, same T4; only the
process is new.

STATUS AT COMMIT: **PENDING**. Both rerun kernels were still running, so no
same-seed spread number exists in this frozen version. The value is added by a
dated amendment before any 0b kernel is launched; §4c's MDE does not depend on
it (it uses the cross-seed SD in §4b), so the accept rule is already complete.

<!-- RERUN_TABLE: filled by docs/prereg_stage0b_amendment_<date>.md -->

### 4b. Cross-seed spread (three published seeds per arm, val)

| arm | macro-F1 (42 / 1337 / 2024) | mean | SD | range |
|---|---|---|---|---|
| v11 (raw01) | 0.7250 / 0.6897 / 0.7246 | 0.7131 | **0.0202** | 0.0353 |
| v12 (imagenet) | 0.7164 / 0.6673 / 0.7482 | 0.7106 | **0.0408** | 0.0809 |

top-1: v11 mean 0.7572 (SD 0.0101), v12 mean 0.7461 (SD 0.0202).
lesion IoU: v11 mean 0.4553 (SD 0.0044), v12 mean 0.4486 (SD 0.0112).

Source: `artifacts/audit/stage0b_noise_stats.json`
(v11 = `runs/seed_*/eval/metrics.json::checkpoint_meta.metrics`,
v12 = `seed_*/stage_summary.json`).

### 4c. Minimum detectable effect

`MDE = (z0.975 + z0.80) * SD_pooled * sqrt(2/n)`, two-sided alpha 0.05, power 0.80.

* SD_pooled(macro-F1) = 0.0322
* n = 3 → MDE = **0.0736**
* n = 5 → **MDE = 0.0570**

Consequence, stated up front: **Stage 0b can only resolve a macro-F1 change of
about 5.7 points or more.** Stage 0a's observed difference was −0.0025, i.e.
about 1/13th of the MDE — which is exactly why 0a was rejected rather than
re-run. A null result in 0b is therefore *not* evidence of no effect; it is
evidence that any effect is smaller than the noise the recipe itself carries.

Because the between-seed SD dominates the rerun SD, the analysis is also run as
a **paired bootstrap over images** (10 000 resamples, seed 1337) on per-image
correctness, comparing arm A and arm B predictions from the same split. That
test answers "is this difference consistent across images", which is a different
question from "is it consistent across seeds"; both are reported, and the
accept rule (§5) requires the seed-level criterion to pass on its own.

## 5. Accept / reject rule (frozen)

Arm B is accepted **iff all three** hold:

1. seed-mean macro-F1 gain ≥ **MDE(n=5) = 0.0570**, computed as
   mean(B) − mean(A) over the five seeds;
2. the gain is positive in at least 4 of 5 seed-wise pairs;
3. lesion IoU does not drop by more than MDE_IoU, computed the same way from the
   pooled IoU SD (`SD_pooled(IoU)`, quoted in §4b sources; a segmentation
   regression is a fail even if classification improves).

Otherwise: **REJECT**, and the stretch geometry stays the recipe; the deployed
letterbox remains a documented train/deploy mismatch until a change large enough
to clear the MDE is found.

No peeking: the sealed 150-image test split is not evaluated for 0b at all.
Nothing in 0b is a "final configuration", so the test is not touched (rule 5 of
the stage ladder).

## 6. What 0b must not claim

An oracle run on the **real 140 class-valid test images** was executed before
this pre-registration
(`model/training/oracle_mask_to_box.py`, outputs
`artifacts/audit/oracle_mask_to_box_test.json`,
`artifacts/audit/oracle_mask_to_box_ceiling.json`):

* GT filled lesion mask → 320 connected components → axis-aligned box →
  stretch back to original pixels → 101-point COCO AP against the original YOLO
  test boxes, exactly the protocol of
  `cropguard-v2-drivers/box_map_from_masks.py`;
* result: **mAP@0.50 = 0.0020 class-aware, 0.0051 class-agnostic**;
  best IoU achieved for a GT box by *any* mask-derived box: mean 0.074,
  median 0.041, and only **1.3 %** of the 895 GT boxes can reach IoU ≥ 0.5.

The reason is geometric, not a model failure: the corpus masks annotate the
disease **region** (median 4 components, median area 9.8 % of the image), while
`labels/test/*.txt` annotate **8 individual spots per image** (895 boxes / 140
images). A region-level mask cannot reproduce spot-level boxes; the ceiling is
near zero for a perfect segmenter.

Therefore: box mAP is **not** a metric this corpus can produce, no Stage (0b,
0c, 0d) may use it as an endpoint, and any existing box-AP table must be read as
"the label geometry does not support this number" rather than as model error.
Stage 0d is consequently re-scoped: either spot-level masks are annotated, or
the box path is dropped from the deployment claim.

## 7. Data hygiene that 0b inherits (verified, not assumed)

* Sealed lab test: 150 images, 140 with labels. Untouched by 0b.
* Field benchmark: PlantDoc tomato test, 79 images. Training never sees them:
  the **live** leakage audit (re-run 2026-10-25 over the actual files, corpus
  715/156/150 vs the 79 field-test images,
  `artifacts/audit/leakage_audit.json`) finds **2 md5-identical and 5 dHash≤6
  corpus-TRAIN images** duplicating field-test images; the 5 colliding stems are
  exactly `LEAK_STEMS` (`stems_all_in_LEAK_STEMS: true`), and corpus **val/test
  have zero collisions against the field test**, so the lab eval splits are not
  contaminated. Verdict PASS.
* Corpus cross-split is clean: train↔val, train↔test, val↔test all 0 md5 /
  0 dHash≤6 (same audit).
* Field **train↔test** is clean: 0 md5, 0 dHash≤6 over 742 × 79 pairs (same
  audit).
* Field validation split (`artifacts/field_val_split_v1/split.csv`, 742 rows =
  591 train / 151 val, **555** hash components (52 with >1 member, largest 36),
  0 md5 collisions and 0 dHash≤6 pairs across the split boundary,
  0 duplicate filenames; `artifacts/field_val_split_v1/audit.json`) was
  **re-audited** against the 79 sealed field-test images: 0 md5 collisions,
  0 dHash≤6 collisions (min Hamming 9), all 742 rows resolved on disk
  (`artifacts/audit/field_val_split_reaudit.json`). This split, not the 79
  images, is where any 0b field-side number is computed.

## 8. Cost and artifacts

10 trainings x ~85 min ≈ 14 h of T4 time (2 concurrent sessions per account,
so ~7 h wall clock). Per run: `config.json`, `stage0_summary.json`,
`stage1_memorize.json`, `stage2_training.json`, `stage_summary.json`,
`val_predictions.npz` (per-image logits, labels, lesion inter/union at
0.5/0.7/0.9), checkpoint.

## 9. Known limitations, written down before the result

1. MDE 0.057 macro-F1 at n=5 means only a large geometry effect is detectable.
2. The corpus is stretch-annotated (masks and boxes were drawn in original pixel
   space; resizing is done at load time), so letterbox training does not change
   the targets at all — only the network's input geometry. If there is no effect,
   the honest conclusion is "the mismatch costs less than 5.7 points", not
   "geometry does not matter".
3. Validation has 151 images; per-class supports range 8–44, so per-class claims
   are reported but never decided on.
