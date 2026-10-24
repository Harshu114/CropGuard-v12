# Amendment to docs/prereg_stage0a.md — 2026-10-24 (before v12 results exist)

The pre-registration itself (commit `74a1b7cb2b902e18c475956dd23934442fe5c205`)
is frozen and is NOT edited by this file. Written while
`harshalnandeshwar/cropguard-v12-seeds` was still RUNNING and no v12 metric
existed. Amendments after results arrive go in yet another dated file.

## A. Per-seed view alongside the bootstrap (requested amendment)

The bootstrap in §3 treats the three seeds as fixed (it resamples images, not
seeds). In addition — NOT replacing it — report a seed-level view for each
endpoint (val top-1, val macro-F1):

- the three matched per-seed deltas Δ_42, Δ_1337, Δ_2024 as a table;
- a sign/permutation statement: with n=3 matched pairs there are only 2^3 = 8
  sign assignments, so under the sign-flip null the smallest attainable p-value
  is 1/8 = 0.125 one-sided (2/8 = 0.25 two-sided). State the observed sign
  pattern (e.g. "3/3 positive, exact one-sided p = 0.125") and say explicitly
  that at n=3 permutation testing cannot reach conventional significance — it
  is a descriptive consistency check, never a gate.

## B. Decision criterion: the practical bar is the real criterion

- **A1–A4 remain necessary but are no longer sufficient on their own. A1 alone
  never decides anything.**
- **ACCEPT (re-baseline the headline) iff A1–A4 all hold AND mean Δ val top-1
  ≥ +0.020** (the practical bar; ≈3 of 151 images).
- Outcome states, fixed now:
  - **ACCEPT**: A1–A4 hold and mean Δ top-1 ≥ +0.020 → headline re-baselined.
  - **MARGINAL**: A1–A4 hold but 0 < Δ < +0.020 → report as a small positive
    effect, headline NOT re-baselined, no "0a fixes it" claim.
  - **REJECT**: A1 fails (CI includes 0) → "no measurable effect".
  - **INDETERMINATE**: a seed run fails/diverges → rerun that seed only.

## C. Control arm: v12 driver with INPUT_NORM=raw01 (requested amendment)

New kernel `harshalnandeshwar/cropguard-v12-control`: the SAME v12 driver,
code dataset, data, schedule, sampler, EMA and selection rule as the running
seeds kernel, with only `mod.INPUT_NORM` forced back to `"raw01"`
(monkey-patch pattern already used by `run_v11_seed.py`; no code-dataset
change, so no published kernel's behaviour changes).

- Seed 1337 at minimum; seeds 42 and 2024 added while GPU budget allows
  (28.7 GPU-h remaining; ≈1.5 h/seed).
- Purpose: (i) same-code replication — does the v12 machinery reproduce v11
  within rerun noise? (ii) within-kernel isolation — control vs imagenet arm
  differs by normalisation ONLY, in one identical kernel.
- Checkpoints record `input_norm=raw01`, so evaluators build the raw01 contract.
- Queued to start when a GPU slot is free; it must not preempt or interrupt
  the three-seed run.

## D. Severity formula confirmation (verified, recorded here)

Every reported number, both arms:

- **Driver validation severity** (`sev_mae_predmasks` etc.): inline
  `(pl / lf).clamp(0,1)` — the entire `evaluate()` function is
  byte-identical between the v11 and v12 drivers (74-line extraction, zero
  diff).
- **Test/field severity** (Phase B/C): `cgeval._sev_from_maps`, the deployed
  soft-intersection `(les·leaf)/(leaf+eps)` computed in the shared eval
  library's own numpy code — one implementation, used for both arms.
- `v7_model.analytic_severity()` differs between the two code datasets
  (raw vs soft) but is consumed by NEITHER reporter (the driver computes
  severity inline from seg channels; cgeval computes it from prob maps), so it
  appears in no reported number.

## E. Field-targeted stages (0b) will be judged without touching the 79 test images

Protocol: `artifacts/field_val_split_v1/` — the 742 field TRAIN images split
group-aware into **591 train / 151 val** (union-find over identical MD5,
dHash Hamming ≤ 6, and same-source filename keys, so crops of one source
photo never straddle the boundary). Audit vs the 79 sealed test images:
0 MD5 collisions, 0 dHash ≤ 6, **min cross-set Hamming = 9**; cross-split
(train↔val): 0 MD5, 0 dHash ≤ 6 → verdict **PASS**.

- Any field-targeted stage trains on the 591 and is judged on the 151
  (both arms, same protocol, both stretch and letterbox views).
- The 79 sealed images are touched exactly once, for the final frozen
  configuration.
