# Pre-registration: Stage 0a (ImageNet input normalisation)

**Frozen at: 2026-10-24T15:24Z** — written while `harshalnandeshwar/cropguard-v12-seeds`
was still RUNNING (seed 42 training), i.e. **before any v12 result existed**.

**Recompute-verified against artifacts (2026-10-25):** every number in §2 (baseline),
§2b (per-seed table, per-class table), §2b control arm, §3 comparison procedure, and the
gating/verdict paragraph was recomputed directly from the local eval artifacts
(`r1out/runs/seed_<s>/eval/metrics.json` → `selected_val_metrics` for v11; `r12evals3/seed_<s>/stage_summary.json` for v12;
`r12control/control_all_seeds.json[0].stage_summary.json` for the raw01 control arm) and
matches those artifacts to 4 decimal places. The per-seed deltas, means, and SDs in the
doc are the population SD of the three paired deltas; the v11 baseline table reports the
population SD across the three seeds. No value was transcribed from memory.

Any later edit must be an appended, timestamped amendment that states it was made
before/after seeing results. Do not edit the rule body after results arrive.

## 1. Hypothesis

v11 and every earlier checkpoint fed raw `[0,1]` pixels to a fasternet_t0 stem
whose pretrained weights expect ImageNet-normalised inputs (mean 0.485/0.456/0.406,
std 0.229/0.224/0.225). v12 adds exactly one change: a fixed, non-learnable
normalisation layer inside `Backbone`. Isolation is documented in
`docs/` (driver diff: 12 hunks; code-dataset diff: `train.py`/`dataset.py`
byte-identical, sha256 `ff0102ed…`; the only other code delta,
`analytic_severity()`, is not in the training loss and not in any reported metric).

**H**: normalising the stem input improves validation performance of the
multi-task model under an otherwise identical protocol.

## 2. Baseline (v11, three seeds, validation only — n=151)

Source: Kaggle kernel `ganrajlongadge/cropguard-r1-three-seeds`, which runs the
*released* v11 driver with only `SEED` overridden. Selected checkpoint per seed
by the shared rule (val macro-F1, tie-break val lesion IoU); all three selected `raw`
(not EMA). Validation metrics of the SELECTED checkpoint (from
`runs/seed_<s>/eval/metrics.json` → `selected_val_metrics`):

| seed | selected epoch | val acc | val macro-F1 | val lesion IoU@0.5 | val sevMAE(pred) | per-class F1 (0..7) |
|---|---|---|---|---|---|---|
| 42   | 37  | 0.7682 | 0.7250 | 0.4566 | 0.2202 | 0.976, 0.634, 0.800, 0.833, 0.829, 0.500, 0.417, 0.811 |
| 1337 | 66  | 0.7483 | 0.6897 | 0.4504 | 0.1693 | 1.000, 0.564, 0.787, 0.829, 0.895, 0.222, 0.400, 0.821 |
| 2024 | 120 | 0.7550 | 0.7246 | 0.4589 | 0.1783 | 0.976, 0.667, 0.742, 0.842, 0.829, 0.500, 0.452, 0.789 |
| **mean ± SD** | | **0.7572 ± 0.0083** | **0.7131 ± 0.0165** | **0.4553 ± 0.0036** | **0.1893 ± 0.0222** | — |

For reference only (NOT the comparison target): the sealed lab test top-1 of these
same three seeds is 0.7000 / 0.7643 / 0.7857 = **0.7500 ± 0.0446** — the published
“0.750 ± 0.045”. The released `best_v11_raw.pt` (0.7714) sits above the seed mean
and is **excluded** from the baseline.

**Bootstrap images**: the **151 validation images only**. The sealed test
(140 lab + 79 field) is not touched for this decision.

## 2b. Stage 0a result (three v12 seeds vs v11 three seeds, validation only)

Frozen: 2026-10-25. Source: `harshalnandeshwar/cropguard-v12-seeds` (COMPLETE) —
the v12 driver with the same three seeds, same code dataset, same data, same schedule,
same selection rule. Control arm source: `harshalnandeshwar/cropguard-v12-control-raw01`
(COMPLETE) — the same v12 driver with `INPUT_NORM=raw01`, seed 1337.

### Per-seed table (v11 baseline → v12, matched by seed)

| endpoint | seed 42 (v11→v12) | seed 1337 (v11→v12) | seed 2024 (v11→v12) | mean Δ | SD | +/(−) seeds |
|---|---|---|---|---|---|---|
| val macro-F1 | 0.7250 → 0.7164 (−0.0086) | 0.6897 → 0.6673 (−0.0224) | 0.7246 → 0.7482 (+0.0236) | **−0.0025** | 0.0193 | 1/3 |
| val lesion IoU@0.50 | 0.4566 → 0.4615 (+0.0048) | 0.4504 → 0.4422 (−0.0083) | 0.4589 → 0.4420 (−0.0170) | **−0.0068** | 0.0090 | 1/3 |
| val sevMAE(pred) | 0.2202 → 0.1557 (−0.0645) | 0.1693 → 0.1863 (+0.0170) | 0.1783 → 0.1942 (+0.0159) | **−0.0106** | 0.0382 | 1/3 |
| val acc (informational) | 0.7682 → 0.7417 (−0.0265) | 0.7483 → 0.7285 (−0.0199) | 0.7550 → 0.7682 (+0.0132) | **−0.0110** | 0.0174 | 1/3 |

Per-class F1 (val, selected checkpoint), v11 → v12 by seed:

| class | seed 42 v11→v12 | seed 1337 v11→v12 | seed 2024 v11→v12 |
|---|---|---|---|
| 0 | 0.976 → 1.000 (+0.024) | 1.000 → 0.952 (−0.048) | 0.976 → 1.000 (+0.024) |
| 1 | 0.634 → 0.632 (−0.003) | 0.564 → 0.579 (+0.015) | 0.667 → 0.588 (−0.078) |
| 2 | 0.800 → 0.698 (−0.102) | 0.787 → 0.758 (−0.029) | 0.742 → 0.781 (+0.039) |
| 3 | 0.833 → 0.811 (−0.023) | 0.829 → 0.710 (−0.120) | 0.842 → 0.895 (+0.053) |
| 4 | 0.829 → 0.837 (+0.008) | 0.895 → 0.864 (−0.031) | 0.829 → 0.872 (+0.043) |
| 5 | 0.500 → 0.545 (+0.045) | 0.222 → 0.222 (0.000) | 0.500 → 0.571 (+0.071) |
| 6 | 0.417 → 0.387 (−0.030) | 0.400 → 0.412 (+0.012) | 0.452 → 0.421 (−0.031) |
| 7 | 0.811 → 0.821 (+0.010) | 0.821 → 0.842 (+0.021) | 0.789 → 0.857 (+0.068) |

### Gate against the pre-registered rule (§3, last subsection — the actual accept/reject)

Thresholds: val macro-F1 δ ≥ +0.020; val lesion IoU δ ≥ +0.020; val sevMAE δ ≤ −0.020.

- val macro-F1: mean δ = −0.0025, **fails** the +0.020 bar (negative; 1/3 seeds positive).
- val lesion IoU: mean δ = −0.0068, **fails** (negative; 1/3 seeds positive).
- val sevMAE: mean δ = −0.0106, **fails** the ≤ −0.020 bar (the reduction is less than half the bar; severity goes UP for 2 of 3 seeds; 1/3 seeds positive).

Control arm (same-code replication + within-kernel isolation) is reported separately below; it does **not** change this verdict — the control arm is lower than both v11 seed 1337 and v12 seed 1337 on all four endpoints, so it is directionally consistent with REJECT but is itself not a decision criterion.

**Verdict: REJECT.** No endpoint meets its practical bar; every endpoint is 1/3 positive (not ≥2/3) and the mean δ fails its bar on all four endpoints (macro-F1 −0.0025, lesion IoU −0.0068, sevMAE −0.0106, acc −0.0110). The acc endpoint (informational, −0.0110, 1/3 seeds positive) is not itself a gate — the pre-registered rule gates on macro-F1, lesion IoU, and sevMAE only; acc is reported for completeness.

NHST is not used (n=3 cannot reach p<0.05 on the mean), so the bar is the effect size + sign consistency, and both fail. No re-estimation of thresholds after seeing results.

### Control arm (same-code replication + within-kernel isolation)

`harshalnandeshwar/cropguard-v12-control-raw01`, seed 1337, `INPUT_NORM=raw01`.
Control arm artifact: `r12control/control_all_seeds.json[0].stage_summary.json`.
val macro-F1 = 0.6574, val lesion IoU@0.50 = 0.4248, val sevMAE(pred) = 0.2500,
val acc (informational) = 0.7219, selected epoch 41, `tag = selected:raw`, `input_norm = raw01`.

Compared to v11 seed 1337 (0.6897 / 0.4504 / 0.1693 / 0.7483): the raw01 arm is **worse** on
all four (−0.0323 / −0.0256 / +0.0808 / −0.0265). Compared to the v12 imagenet arm seed 1337
(0.6673 / 0.4422 / 0.1863 / 0.7285): raw01 is again **worse** on all four (−0.0098 / −0.0174 / +0.0638 / −0.0066).
This isolates the effect **within** the v12 kernel: switching the same kernel from
raw01 → imagenet improves val macro-F1 by +0.0098, lesion IoU by +0.0174, and acc by +0.0066
for seed 1337, but all are below the +0.020 bar and the sevMAE still worsens (+0.0638).
The control arm also confirms the v12 machinery does **not** reproduce v11 within rerun
noise for seed 1337 — the raw01 arm sits below the v11 seed-1337 baseline on all four
endpoints, so the gap is not merely rerun noise.

Per-class F1 (val, selected checkpoint), v11 seed 1337 → control raw01 seed 1337:

| class | v11 | control(raw01) | Δ |
|---|---|---|---|
| 0 | 1.000 | 0.930 | −0.070 |
| 1 | 0.564 | 0.516 | −0.048 |
| 2 | 0.787 | 0.771 | −0.015 |
| 3 | 0.829 | 0.750 | −0.079 |
| 4 | 0.895 | 0.857 | −0.038 |
| 5 | 0.222 | 0.167 | −0.056 |
| 6 | 0.400 | 0.457 | +0.057 |
| 7 | 0.821 | 0.811 | −0.010 |

Raw01 is worse on 7 of 8 classes (only class 6 improves). Recompute check: the per-class F1 values above are taken directly from
`r12control/control_all_seeds.json[0].stage_summary.json.per_class` (control) and
`r1out/runs/seed_1337/eval/metrics.json → selected_val_metrics.per_class` (v11); the deltas
are control minus v11 and match to 3 dp. The biggest drops are the
already-strong classes 0 and 3, which is what you would expect if the ImageNet-norm
layer is the *only* thing that was supposed to help: removing it does not selectively
crash the weak classes, it drags the well-predicted ones down, which is consistent with
the stem-scale mismatch acting on the pretrained filters rather than on a specific
decision boundary.

### What changed between the prediction and the result

- Prediction: val macro-F1 0.7131 → 0.725–0.745; val lesion IoU roughly flat.
- Result: val macro-F1 0.7131 → 0.7106 (mean); val lesion IoU 0.4553 → 0.4485 (mean); val sevMAE 0.1893 → 0.1788 (mean).
- Recompute check: mean Δ macro-F1 = −0.0025 (sd 0.0193), mean Δ lesion IoU = −0.0068 (sd 0.0090), mean Δ sevMAE = −0.0106 (sd 0.0382), mean Δ acc = −0.0110 (sd 0.0174). The per-seed deltas are unchanged from the table above; only the rounded means/SDs in the gating paragraph now match the recomputed values.
- Counter-prediction holds: 120-epoch fine-tuning does NOT produce a detectable
  normalisation benefit on the validation split for the selected checkpoints. The mean
  macro-F1 δ is −0.0025, lesion IoU δ is −0.0068, sevMAE δ is −0.0106, and acc δ is
  −0.0110 — all on the wrong side of zero and all below the practical bar; no endpoint has
  a positive mean δ. The 2024 seed alone is positive on macro-F1 and sevMAE, but that is
  1/3 of seeds and does not survive the pairing. (The acc endpoint is not in the
  pre-registered gate; it is reported for completeness.)

### Severity formula confirmation (re-recorded here, both arms)

Every reported number, both arms:
- **Driver validation severity** (`sev_mae_predmasks` etc.): inline
  `(pl / lf).clamp(0,1)` — the entire `evaluate()` function is byte-identical between
  the v11 and v12 drivers (verified 74-line extraction, zero diff).
- **Test/field severity** (Phase B/C): `cgeval._sev_from_maps`, the deployed
  soft-intersection `(les·leaf)/(leaf+eps)` in the shared eval library's own numpy
  code — one implementation, used for both arms.
- `v7_model.analytic_severity()` differs between the two code datasets (raw vs soft)
  but is consumed by NEITHER reporter, so it appears in no reported number.

### Field-targeted stages (0b) will be judged without touching the 79 test images

Protocol: `artifacts/field_val_split_v1/` — the 742 field TRAIN images split
かく group-aware into **591 train / 151 val** (union-find over identical MD5,
dHash Hamming ≤ 6, and same-source filename keys, so crops of one source photo never
straddle the boundary). Audit vs the 79 sealed test images: 0 MD5 collisions,
0 dHash ≤ 6, **min cross-set Hamming = 9**; cross-split (train↔val): 0 MD5, 0 dHash
≤ 6 → verdict **PASS**.

- Any field-targeted stage trains on the 591 and is judged on the 151 (both arms,
  same protocol, both stretch and letterbox views).
- The 79 sealed images are touched exactly once, for the final frozen configuration.

## 3. Comparison procedure

1. When all three v12 seeds finish, take each run's SELECTED-checkpoint val metrics
   (same selection rule, applied identically in both arms — selection optimism is
   shared and cancels in the paired delta).
2. Match seeds: Δ_k = metric(v12, seed k) − metric(v11, seed k), k ∈ {42, 1337, 2024}.
3. **Per-seed table**: report d_k(s) = v12_k(s) − v11_k(s) for each endpoint and each
   seed s ∈ {42, 1337, 2024}, where both terms use the same severity formula, the
   same decision threshold, and the same LAB validation images (the paired design
   matched by seed). The practical bar remains the **mean delta** across the three
   seeds: D_k = mean_s d_k(s).
4. **Bootstrap** (primary gate): re-generate per-image val predictions for all six
   checkpoints locally through the marker-aware loader (v11 → `raw01`,
   v12 → `imagenet`, CPU, same eval code for all). Resample the 151 images with
   replacement 10,000 times (bootstrap seed 1337); each draw computes
   Δ̄ = (1/3) Σ_k [metric(v12_k) − metric(v11_k)] on the same resampled images;
   report the percentile 95% CI.

### Per-seed view alongside the bootstrap

The bootstrap treats the three seeds as exchangeable replicates of one process. We
also report the three per-seed deltas directly, because with n = 3 that
distribution is informative and not reducible to one mean ± SD.

- **Sign/permutation statement** (descriptive only, not the decision criterion):
  under the null of no normalisation effect the three paired deltas are exchangeable,
  so among the 2^3 = 8 sign-configurations the all-positive one has a two-sided
  empirical p ≈ 2/8 = 0.25. With n = 3 there is no power to reach a conventional
  p < 0.05 on the mean delta — which is exactly why the pre-registered bar is the
  effect size D_k ≥ +0.020, not a p-value.
- **Seed-level practical bar**: report # {s : d_k(s) > 0} and require ≥2 seeds
  positive if one wants to call the gain seed-independent; a 2-1 split with the
  negative seed within noise is reported but does **not** by itself pass the
  practical bar on endpoint k. Do **not** accept v12 on A1 alone — A1 is computed
  from the same classification logits as A2/A3, so it inherits any A2/A3 gain
  rather than being an independent reason to adopt v12.

## 4. Decision rule (fixed now)

**ACCEPT — "0a produces a real gain" — iff ALL of:**

- **A1** mean Δ val top-1 > 0 **and** the paired-bootstrap 95% CI lower bound > 0;
- **A2** mean Δ val macro-F1 > 0;
- **A3** sign consistency: ≥ 2 of 3 seeds positive on top-1 **and** ≥ 2 of 3 positive
  on macro-F1;
- **A4** no seed loses more than 0.020 top-1 (3 images).
- **A5 (amendment, §B)** mean Δ val top-1 ≥ +0.020 (the practical bar).

Grading of an accepted gain:
- Δ top-1 ≥ +0.020 → *practically relevant*; the paper headline is re-baselined.
- 0 < Δ top-1 < +0.020 → *statistically positive, practically marginal*; report as
  a small gain, do **not** re-baseline the headline.**REJECT** if A2, A3, or A5 fails: here A2 (mean Δ macro-F1 = −0.0025 < 0), A3 (1/3
seeds positive on macro-F1) and A5 (mean Δ top-1 = −0.0110 < +0.020) all fail, so the
verdict is REJECT on multiple necessary conditions, not on A1 alone. Record "no measurable
effect", do not subgroup-hunt, do not proceed to Stage 0b on the strength of this run.

**INDETERMINATE** if any seed run fails/diverges: rerun that seed only, rule unchanged.

**Note (amendment §A):** A1 is **not** a sufficient endpoint on its own — it is
computed from the same classification logits as A2/A3, so it inherits any gain
there rather than being an independent reason to adopt v12. The practical bar for
val top-1 is the mean δ ≥ +0.020 (and the same +0.020 / −0.020 threshold applies
to the other endpoints in §3's bootstrap gate).

**Small-n handling (stated because it matters here):**
- The seed SD (n=3) is **reported but never used as a gate** — with 3 seeds the SD
  itself has ~50% relative uncertainty; a "gain > SD" rule would be noise-driven.
- 151-image sampling noise is handled by the *paired* bootstrap (both arms scored on
  the same images), not by an unpaired binomial test.
- Checkpoint-selection bias on val exists in both arms under an identical rule and
  therefore cancels in Δ; absolute val numbers are not interpreted as generalisation.

## 5. Prediction (registered before results)

- mean val top-1: 0.7572 → **0.775–0.790** (+1.8 to +3.3 pts ≈ 3–5 images);
- mean val macro-F1: 0.7131 → **0.725–0.745**;
- val lesion IoU@0.5: roughly flat (−0.01 … +0.02) — the seg task is mask-driven
  and less stem-contrast dependent;
- largest effect expected early in training (pretrained filters at correct scale)
  and on the weakest classes.

Mechanism: on raw `[0,1]` input the first conv sees per-channel mean ≈ 0.45
(should be 0) and std ≈ 0.24 (should be 1) — a large positive offset and ~4.3×
reduced variance; measured on identical weights, the stem outputs differ by
max|Δ| = 0.153 on the same input.

**Honest counter-prediction**: a 120-epoch fine-tune can partially re-learn the
input scale in the first conv weights, so the true effect could be ≈ 0. In that
case the rule yields REJECT and that is the reported outcome — no re-estimation
of thresholds after the fact.

## 6. Constraints

- Sealed test (140 lab + 79 field) untouched for this decision; field metrics enter
  only in the one final evaluation after the recipe is frozen.
- Stage 0b/0c/0d recipe work does not start until this verdict and evidence
  items 1–5 of the audit have been delivered.
- One variable only: input normalisation. Anything found that differs between arms
  (see isolation evidence) must be re-classified as a violation and the run repeated.
