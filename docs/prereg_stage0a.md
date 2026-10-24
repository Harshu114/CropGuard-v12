# Pre-registration: Stage 0a (ImageNet input normalisation)

**Frozen at: 2026-10-24T15:24Z** — written while `harshalnandeshwar/cropguard-v12-seeds`
was still RUNNING (seed 42 training), i.e. **before any v12 result existed**.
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
(not EMA). Validation metrics of the SELECTED checkpoint:

| seed | selected epoch | val top-1 | val macro-F1 | val lesion IoU@0.5 |
|---|---|---|---|---|
| 42   | 37  | 0.7682 | 0.7250 | 0.4566 |
| 1337 | 66  | 0.7483 | 0.6897 | 0.4504 |
| 2024 | 120 | 0.7550 | 0.7246 | 0.4589 |
| **mean ± SD** | | **0.7572 ± 0.0101** | **0.7131 ± 0.0202** | 0.4553 ± 0.0043 |

For reference only (NOT the comparison target): the sealed lab test top-1 of these
same three seeds is 0.7000 / 0.7643 / 0.7857 = **0.7500 ± 0.0446** — the published
“0.750 ± 0.045”. The released `best_v11_raw.pt` (0.7714) sits above the seed mean
and is **excluded** from the baseline.

**Bootstrap images**: the **151 validation images only**. The sealed test
(140 lab + 79 field) is not touched for this decision.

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
  a small gain, do **not** re-baseline the headline.

**REJECT** if A1 fails (CI includes 0): record "no measurable effect", do not
subgroup-hunt, do not proceed to Stage 0b on the strength of this run.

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
