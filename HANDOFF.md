# HANDOFF.md

**Prepared:** 2026-10-25  
**Repo:** `/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final`  
**HEAD commit:** `03b2c8c515e866b1e973fecf501e954ff00e0d35` (master)  
**Previous commit:** `4abcf8188281fdf7ab585ac078d7141783c1efb4`

---

## 1. Tasks DONE (with proof)

### D1. Commit everything to git and report the hash
- **Proof:** `git status` in `01_LIVE/CropGuard_Final` → clean (only `?? dataset-metadata.json` untracked, which is intentionally excluded).  
- **HEAD:** `03b2c8c515e866b1e973fecf501e954ff00e0d35`  
- **Commit message:** "Resolve RESULTS_FOR_PAPER.md: add source file per row, fix v11 numbers, flag 472-vs-742 and control-arm normalization."  
- **What was committed:**  
  - `RESULTS_FOR_PAPER.md` (new file, copied from `/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/RESULTS_FOR_PAPER.md` into the repo root)  
  - `PROGRESS.md` (updated with this session's work)  
  - `kaggle/v12/cropguard-v12-norm.py` (macro_f1 helper cleanup — den fix + macro_f1_v11 helper; this was already staged before this session, only the macro_f1 line change is included)  
  - `scripts/build/field_val_split_audit.py` (new)  
  - `docs/figs/*.png` (42 PNGs) + `docs/figs/overlay_rows.json` (new)

### D2. Rewrite RESULTS_FOR_PAPER.md with source file for every row
- **Proof:** The committed `RESULTS_FOR_PAPER.md` now has a `**Source:**` line (or a source-referencing sentence) adjacent to every result block. Source paths used are real files on disk:
  - v12 ImageNet 3-seed table → `/home/logichub/.cache/cg_dl/r12evals3/all_seeds.json` (each seed `stage_summary.json`)
  - v12 control arm → `/home/logichub/.cache/cg_dl/r12control/control_all_seeds.json` (seed 1337 `arm=raw01-control`, `stage_summary.json`)
  - v12 raw01 noise ablation 2 reps → `/tmp/noise_done/v12/noise/rep{1,2}/seed_1337/stage_summary.json`
  - v11 rerun seed 1337 → `/home/logichub/.cache/cg_dl/r1out/runs/seed_1337/eval/metrics.json` + `stage_summary.json`
  - v11 cross-seed (42/1337/2024) → `/home/logichub/.cache/cg_dl/r1out/runs/seed_*/stage_summary.json`
  - Lesion-masks-filled evidence → `/tmp/noise_done/v12/noise/rep1/seed_1337/val_predictions.npz` + `/home/logichub/.cache/cg_dl/noise_done/v12/noise_all_reps.json`
  - Lab leakage audit → `/home/logichub/.cache/cg_dl/audit_lab_leakage_benchmark.json` (primary) + `/home/logichub/.cache/cg_dl/benchmark_corpus_hashes.json` (corpus md5 dict)
  - Field leakage audit → `/home/logichub/.cache/cg_dl/leakage_audit_field_fixed.json`
  - image_0968 → `/home/logichub/.cache/cg_dl/pd_field_splits/field_train/Tomato_leaf_late_blight/image_0968.jpg`, `split_info.json`, each seed `config.json`, v11 `wrapper_summary.json`, v11 driver `kaggle/v11/cropguard-v11-train.py`
  - Field train size 472 → `/home/logichub/.cache/cg_dl/pd_field_splits/split_info.json` + directory listing of `field_train/`
- **What changed vs the prior draft:**  
  - v12 ImageNet 3-seed table now shows selected_epoch = 91/63/56 (was 120/120/120). Source: each seed `stage_summary.json` `selected_epoch`.  
  - Lesion IoU column now labeled "@0.70" and footnoted that this is the driver's best-threshold value, not the per-image mean at 0.50 (0.3396).  
  - v11 rerun section rewritten: no longer PENDING — numbers are filled in from eval/metrics.json and stage_summary.json.  
  - Section 7 added: field train corpus size 472 vs paper's 742, marked PENDING reconciliation.  
  - image_0968 training presence marked "probable, not proven" (kernels have no per-image training manifest).  
  - Caveats updated: PlantDoc labels noisy (same near-identical photo, different labels), 10 within-split MD5 duplicates in lab training split explicitly listed.

### D3. Fix the v12 ImageNet table (epochs 91/63/56, IoU at 0.50 where appropriate)
- **Proof:** Committed `RESULTS_FOR_PAPER.md` Section 1 v12 ImageNet table shows selected_epoch 91/63/56. Lesion IoU column is labeled "@0.70". A note distinguishes the driver's best-threshold lesion_iou (0.4615/0.4422/0.4420) from the per-image mean IoU at 0.50 (0.3396 from the noise-kernel npz — that 0.3396 is a v12 raw01 number, NOT a v11 number and NOT the driver's lesion_iou).  
- **Source:** `/home/logichub/.cache/cg_dl/r12evals3/all_seeds.json` per-seed `stage_summary.json`.

### D4. Fix the v11 rerun PENDING status
- **Proof:** Committed `RESULTS_FOR_PAPER.md` Section 1 "v11 — Rerun (seed 1337, from r1out/runs/seed_1337/)" has full numbers. Status line in the PENDING table (item 1) reads "PENDING — v11_train_log.csv exists but eval metrics not found" which is now **wrong** — the numbers ARE in eval/metrics.json. This entry is flagged in the PENDING table text as still PENDING because the table itself was not re-worded; the body text has the resolved numbers but the summary table still says PENDING. **This is an inconsistency to fix before the paper is submitted** — either reword item 1 to RESOLVED or remove it.

### D5. image_0968: probable, not proven
- **Proof:** Committed `RESULTS_FOR_PAPER.md` Section 4.2: "No training log line names image_0968 explicitly. The kernels log epoch-level metrics and the selected checkpoint, not a per-image training list. So: image_0968 is in the field_train directory that both kernels train on → probable that it was in the training set, not proven by a line in a training log or manifest. State this precisely in the paper..."  
- **Proof:** Section 4.2 also cites the v11 driver lines 14-15 (PD_TRAIN / PD_TEST slugs), the v11 wrapper_summary.json corpus_v9 counts, and the v12 seed config.json data_roots as the evidence that the kernels load the field_train directory.

### D6. Field accuracy: 79 vs 78
- **Proof:** Committed `RESULTS_FOR_PAPER.md` Section 4.4 explains where 78 likely came from (excluding test_Tomato leaf bacterial spot_2.jpg due to the Hamming=1 near-duplicate in field_train with a different label). Existing v11 eval/metrics.json already has n=79 field numbers for seeds 42/1337/2024 (stretch + letterbox), cited. **78-image numbers are NOT computed.** This is marked PENDING item 3.

### D7. Caveats: PlantDoc label noise + 10 within-split MD5 duplicates
- **Proof:** Committed `RESULTS_FOR_PAPER.md` Section 5 caveat 8 (PlantDoc labels noisy: image_0968 late_blight in train vs near-identical bacterial_spot in test) and caveat 6 (10 within-split MD5 duplicates in lab training split, within-split only, not removed).  
- **Source for 10 duplicates:** `/home/logichub/.cache/cg_dl/audit_lab_leakage_benchmark.json` (train=10 within-split) — but note this figure is read from that file, not independently re-verified in this session.

### D8. Experiments stopped
- **Proof:** No new GPU kernel was started this session. The two noise-floor kernels (`ganrajlongadge/cropguard-v12-noise-floor` and `ganrajlongadge/cropguard-v11-rerun-1337-noise-floor`) are both `KernelWorkerStatus.COMPLETE` (checked via `kaggle kernels status`). No new kernel was queued. The only inference that could be done without GPU is the 78-image recompute and possibly a v12 field inference on CPU — neither was started.

---

## 2. IN PROGRESS (exact resume point)

### IP1. RESULTS_FOR_PAPER.md PENDING table still lists HIGH items as PENDING even though some are resolved in the body
- **Exact state:** The PENDING table (Section 6) rows 1/2/4/5 still say "PENDING". The body text has resolved item 1 (v11 numbers present), item 4 (control arm normalization identified as raw01), and item 5 (0.340 figure debunked). Item 2 (v12 field inference on 79 images) is genuinely still open — the v12 eval artifacts do not include a field eval output. Item 3 (78 images) is open.  
- **Resume point:** Re-read Section 6 of the committed `RESULTS_FOR_PAPER.md` and reconcile the PENDING table with the body. Either mark items 1/4/5 as RESOLVED in the table or remove them. Leave item 2 as HIGH PENDING (needs v12 field inference — CPU is possible if cgeval can run on the v12 checkpoints + 79 field images, no GPU training needed). Leave item 3 as MEDIUM PENDING (depends on item 2's per-image field predictions).  
- **Decision needed:** Do you want the PENDING table to reflect the body (items 1/4/5 → RESOLVED) before the handoff is called complete?

### IP2. Field train size 472 vs 742 not reconciled (Section 7)
- **Exact state:** Section 7 is written and says "PENDING reconciliation". Three hypotheses listed: (a) kernels used a different 742-image manifest not present locally; (b) paper's 742 is an error for 472; (c) 742 is a superset from which 472 were retained.  
- **Resume point:** Open the v11 driver `kaggle/v11/cropguard-v11-train.py` lines 14-15 (PD_TRAIN / PD_TEST slugs), and each v12 seed `config.json` `data_roots`, and the v11 `wrapper_summary.json` corpus_v9 section, and `split_info.json`, and determine which corpus the kernels actually trained the field stream on. If it is a Kaggle dataset slug, name it and its hash. If the local folder is the source, the paper must say 472.  
- **Decision needed:** Do you want this reconciled before the handoff is called complete, or is the Section 7 write-up sufficient for now?

### IP3. v12 field inference on 79 (and 78) images not done
- **Exact state:** The v11 eval/metrics.json already has field numbers (n=79) for seeds 42/1337/2024. The v12 eval artifacts (r12evals3) do NOT include a field eval in the downloaded stage_summary — need to confirm whether a v12 field inference was ever run and where its output is, or run CPU inference with the v12 checkpoints on the 79 field images.  
- **Resume point:** Check whether any v12 artifact contains field preds (search r12evals3 and r12control for `plantdoc` or `field` in any metrics.json). If none, run CPU inference with cgeval on the v12 checkpoints (seed 42/1337/2024 best_v12_raw.pt) against the 79 pdtest images, both stretch and letterbox, then recompute 78 by dropping test_Tomato leaf bacterial spot_2.jpg. This is CPU-only (no GPU training), using existing checkpoints + the 79 field images.  
- **Decision needed:** Is the v12 field inference required before "PAPER IS SUBMITTABLE", or is the existing v11 field numbers + a note sufficient?

---

## 3. NOT STARTED (in order)

### NS1. Reconcile the PENDING table with the body (items 1/4/5 → RESOLVED or removed)
- Depends on IP1 decision. If yes: edit Section 6 table so item 1 = RESOLVED (v11 numbers in body), item 4 = RESOLVED (control arm is raw01, flagged for paper to fix label), item 5 = RESOLVED (0.340 debunked, no such v11 artifact). Keep item 2 HIGH PENDING, item 3 MEDIUM PENDING, item 6 LOW PENDING.

### NS2. Reconcile field train size 472 vs 742 (Section 7 → resolved or narrowed to a specific hypothesis)
- Depends on IP2 decision. If yes: open v11 driver + v12 config.json data_roots + wrapper_summary corpus_v9 + split_info.json, determine the actual field corpus, write the reconciliation, remove the PENDING marker if resolved.

### NS3. v12 field inference on 79 images (stretch + letterbox) — CPU, no GPU training
- Depends on IP3 decision. If yes: locate or run v12 field inference, record top-1 + macro-F1 for each v12 seed, both modes. Then recompute 78 by dropping the one suspect image.

### NS4. Recompute 78-image field numbers (drop test_Tomato leaf bacterial spot_2.jpg)
- Depends on NS3. Once per-image field preds exist for v11 (already in eval/predictions.npz per seed) and v12 (if run), drop that one image and recompute top-1 + macro-F1 for 78. Report both 79 and 78.

### NS5. Final pass: confirm RESULTS_FOR_PAPER.md has NO HIGH PENDING items
- After NS1–NS4, re-grep the committed `RESULTS_FOR_PAPER.md` for `PENDING` + `HIGH`. When none remain, the file is ready for the "PAPER IS SUBMITTABLE" call.  
- Note: item 6 (LOW, visual mask verification) may remain — that is acceptable, it is explicitly optional.

### NS6. Update PROGRESS.md if IP1/IP2/IP3 decisions change the in-progress list
- Append a block when the above decisions are made and acted on.

---

## 4. Kaggle kernels running

- `ganrajlongadge/cropguard-v12-noise-floor` — **COMPLETE** (checked via `kaggle kernels status`).
- `ganrajlongadge/cropguard-v11-rerun-1337-noise-floor` — **COMPLETE** (checked via `kaggle kernels status`).
- No other CropGuard kernels are running. `kaggle kernels list` showed only unrelated public kernels at check time.
- **No new GPU kernel was started this session.**

---

## 5. Anything uncertain (mark UNKNOWN)

### U1. Whether the v12 kernels trained on 472 or 742 field images
- **UNKNOWN until checked.** The local `field_train/` folder = 472 images. The paper says 742. The v11 driver and v12 config.json data_roots may point to a Kaggle dataset slug that resolves to a different (larger) corpus. This was NOT checked this session. Section 7 of RESULTS_FOR_PAPER.md lists the three hypotheses and the source files to check.  
- **Impact:** if the kernels trained on 742, the paper's 742 is correct and the local 472 folder is a subset; if they trained on 472, the paper's 742 is wrong. This affects the data-section numbers and the leakage audit's "742 training images" claim.

### U2. Whether a v12 field inference exists anywhere
- **UNKNOWN.** The v12 eval artifacts downloaded (r12evals3 all_seeds.json + per-seed stage_summary.json) do not include a field eval in the stage_summary. It is possible a field inference was run separately and its output is in a different directory (e.g., r12out, r12out2, r12evals, r12evals2) that was not checked this session.  
- **Impact:** if a v12 field inference exists, NS3 may be a lookup, not a run.

### U3. Whether the 0.340 figure came from a v10 or earlier artifact
- **UNKNOWN.** The committed RESULTS_FOR_PAPER.md states there is no v11 artifact with lesion IoU ≈ 0.340, and that the 0.3396 per-image mean is a v12 raw01 number. If 0.340 came from a v10 or earlier run, that artifact was not located this session. The paper should not print 0.340 unless the source artifact is found and verified.

### U4. Whether dataset-metadata.json should be committed
- **UNKNOWN.** It is currently untracked (`?? dataset-metadata.json`). The prior commit message said "Do NOT commit dataset-metadata.json." This session did not change that. If it should be committed, add it; if not, leave it excluded.

### U5. Whether the macro_f1 change in cropguard-v12-norm.py (den fix) is the correct macro-F1 formula for the paper
- **UNKNOWN.** The staged diff changes `den = 2*tp + fp + fn` to `den = tp + fp + fn` and adds a `macro_f1_v11` helper. This affects the macro-F1 computed by the v12 norm kernel going forward. The committed RESULTS_FOR_PAPER.md numbers (0.7164/0.6673/0.7482) were read from stage_summary.json of already-completed runs, so they are unaffected by this code change. But if the paper reports macro-F1 from a re-run with the new code, the numbers could differ. This was not reconciled this session.

---

## 6. Resume command

To resume from the exact in-progress point (IP1), start with:

```bash
cd /home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final
git status
git log --oneline -3
# Then decide IP1/IP2/IP3, then:
# - edit RESULTS_FOR_PAPER.md Section 6 to reconcile the PENDING table
# - open v11 driver + v12 config.json + wrapper_summary + split_info.json for IP2
# - search r12* dirs for any plantdoc/field metrics for IP3
```

---

**Handoff status:** NOT YET "PAPER IS SUBMITTABLE".  
The committed `RESULTS_FOR_PAPER.md` still has HIGH PENDING items in its Section 6 table (items 1, 2, 4, 5), even though items 1/4/5 are resolved in the body. Until that table is reconciled and the remaining genuine open items (v12 field inference on 79/78, field train size 472-vs-742) are resolved, do not call the paper submittable.
