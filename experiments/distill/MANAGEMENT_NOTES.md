# Management Notes: Track 1 Distillation Experiment
## Supervised by Hermes — Active Monitoring Log
**Date:** 2026-10-26 **Time:** ~02:05 IST
**Purpose:** Intelligent supervision of the coding agent executing M5–M9. These notes flag
risks, enforce protocol compliance, and recommend actions the agent must address BEFORE
pushing kernels to Kaggle. Updated iteratively as execution progresses.

---

## 1. CRITICAL BLOCKER: Student Kernel Cannot Execute the KD-ON Arm

**Problem:**
`experiments/distill/train_student_kd.py` (line 316) uses `argparse` with
`--kd` as a `store_true` flag (default = False). Kaggle kernel-metadata.json
**cannot** pass CLI arguments or set environment variables at kernel push time.
This is confirmed by the repo's own convention: `kaggle/build_code_dataset.sh`
line 40 comment — *"the smoke / seeds wrapper kernels, which must set env vars
but cannot do so through Kaggle kernel metadata."*

**Consequence:** If the agent pushes `experiments/distill/student/` as-is with
`code_file: "train_student_kd.py"`, the kernel ALWAYS runs with `args.kd = False`.
Only the baseline arm (KD OFF) is ever executed. The distillation arm (KD ON)
is silently skipped. The pre-registered accept/reject rule can NEVER be applied
because there is no paired KD-ON data.

**Evidence:**
- `train_student_kd.py:316-330`: `--kd` is `store_true`, defaults to False
- `train_student_kd.py:383-384`: loop runs ALL seeds with the same `args.kd`
- `student/kernel-metadata.json`: `"code_file": "train_student_kd.py"`, no args field
- Kaggle API has no `args` parameter in `kernels push`

**Required Fix (follows v12-seeds.py pattern):**
Create a wrapper kernel `run_distillation.py` (or modify the student kernel) that
runs BOTH arms via subprocess, with KD mode controlled by an env var. The v12
pattern (kaggle/v12-seeds/cropguard-v12-seeds.py:73-89) sets env vars and calls
`subprocess.call([sys.executable, DRIVER], env=env)`.

**Recommended approach:**
1. Modify `train_student_kd.py` to read KD mode from `os.environ.get("CROPGUARD_KD_MODE")`
   as a fallback when `--kd` is not on sys.argv (1-line change, no science altered).
2. Create `experiments/distill/run_distillation.py` wrapper that:
   a. Checks for teacher output availability (for KD ON arm)
   b. Runs 5 baseline seeds (KD OFF) in one subprocess batch
   c. Runs 5 distillation seeds (KD ON) in a second subprocess batch
   d. Each batch writes to `distill_runs/baseline/` and `distill_runs/kd/` respectively
3. Update `student/kernel-metadata.json` to point `code_file` to the wrapper.

**ALTERNATIVE (simpler):** Create two separate student kernel directories:
- `experiments/distill/student_baseline/` — code_file reads KD_OFF, no kernel_sources
- `experiments/distill/student_kd/` — code_file reads KD_ON, kernel_sources=teacher

**Action Required Before M5:** Resolve this. The smoke test (M5) MUST verify
that BOTH arms execute. Flag as `FAILED` if only one arm runs.

---

## 2. CRITICAL DESIGN GAP: kernel_sources Breaks 2-Concurrent-Session Plan

**Problem:**
`student/kernel-metadata.json` line: `"kernel_sources": ["harshuu114/cropguard-kd-teacher"]`
forces the student kernel to WAIT for the teacher kernel to complete before starting.

The PRECHECK.md (lines 43-46) proposes:
- Session 1: Teacher + Distillation Arm (KD ON) — 7.3h
- Session 2: Baseline Arm (KD OFF) — 7.1h (concurrent with Session 1)

But if Session 2 uses the same student kernel (with `kernel_sources`), it ALSO
waits for the teacher. The baseline arm doesn't need teacher outputs, so this
dependency is unnecessary and breaks the concurrency plan.

**Recommended Fix:**
If using the two-kernel approach (see Section 1), the baseline kernel should
have `"kernel_sources": []` to allow it to start immediately, concurrently with
the teacher. Only the KD-ON kernel needs the teacher dependency.

**Action Required Before M6:** Verify the kernel orchestration plan accounts for
dependency ordering. The timeline should be:
```
t=0:00  Teacher kernel starts
t=0:10  Teacher done → KD-ON student starts (kernel_sources dependency satisfied)
t=0:00  Baseline student starts IMMEDIATELY (no dependency) ← concurrent
t=7:27  KD-ON student done
t=7:10  Baseline student done
wall-clock: ~7.3h (parallel)
```

---

## 3. TIMING RISK: 08:00 IST Cutoff vs. 7.3h Runtime

**Problem:**
Current time ≈ 02:05 IST. Protocol cutoff = 08:00 IST (5h 55m from now).
If M5 uploads + smoke test take ~30 min, M6 starts at ~02:35.
Teacher (~10 min) + 5 student KD runs (~7.3h) finishes at ~10:15 IST.
This is **2h 15m past the 08:00 cutoff**.

**Risk:** The agent stops monitoring at 08:00, but Kaggle kernels continue running
on Kaggle's servers. The agent cannot:
- Poll for completion status after 08:00
- Download results after 08:00
- Write the final RESULT.md verdict after 08:00

**Recommendation:**
- Start kernels as early as possible (minimize M5 overhead to <15 min)
- The Kaggle session limit is 9-12h; 7.3h fits, but leaves thin margin
- If runs don't complete by 08:00, write `INCOMPLETE` to RESULT.md with
  whatever partial results are available, and note which seeds completed
- Kaggle kernel outputs persist on Kaggle's servers after session ends;
  results can be downloaded in a follow-up session

**Action Required:** Plan M5 to finish by 02:30 at the latest. Start the
teacher kernel immediately after smoke test passes.

---

## 4. MODEL IMPORT RISK: timm Fallback vs. CropGuardMultiTaskV7

**Problem:**
`train_student_kd.py` lines 202-210:
```python
try:
    from model.architecture.v7_model import CropGuardMultiTaskV7
    student = CropGuardMultiTaskV7(num_classes=NC)
except Exception as e:
    print(f"Note: Using torchvision/timm FasterNet student: {e}")
    import timm
    student = timm.create_model("fasternet_t0", pretrained=True, num_classes=NC)
```

The code dataset is staged flat (architecture/ not model/architecture/ per
build_code_dataset.sh). The student script's sys.path (lines 43-47) looks for
`_REPO/model/architecture` where `_REPO` = parent of the script's directory.
In Kaggle, this path may not resolve, triggering the timm fallback.

If the timm fallback activates, the student architecture differs from v11/v12
(which used CropGuardMultiTaskV7). This invalidates the comparison and the
published baseline numbers.

**Action Required Before M5:** Verify in the 1-epoch smoke test that
`CropGuardMultiTaskV7` loads correctly. Check the smoke test output for the
"Note: Using torchvision/timm" fallback message. If it appears, fix the
sys.path resolution before proceeding to M6.

---

## 5. DATASET LICENSING RISK: CC BY-NC-ND on Kaggle

**Problem:**
`cropguard-benchmark-corpus` and `cropguard-plantdoc-tomato-train` contain
PlantDoc data (CC BY-NC-ND). Kaggle has been rejecting datasets with "ND"
(no derivatives) clauses, even for private datasets, since 2025.

**Risk:** Dataset upload (M5) may be rejected by Kaggle's content system.
If rejected, the entire experiment cannot proceed.

**Action Required Before M5:** Attempt the dataset upload first. If Kaggle
rejects the licensing, escalate immediately — options include:
- Re-licensing the staged data as CC0 (if legally permissible)
- Using only the non-PlantDoc portions for training
- Documenting the licensing constraint as a study limitation

---

## 6. MONITORING PLAN

**Check-in frequency:** Read `experiments/distill/RUNLOG.md` every 15 min during
active execution (M6+). If RUNLOG.md is not created by the agent, note it as
a protocol deviation.

**Key checkpoints to verify:**
- [ ] M5: `kaggle datasets create` succeeds for all 5 datasets (verify in RUNLOG)
- [ ] M5: 1-epoch smoke student kernel completes with `metrics.json` output
- [ ] M5: `dataset.py` SHA-256 gate passes (`ff0102ed...`)
- [ ] M6: Teacher kernel status → `complete`
- [ ] M6: Both student kernels launched (KD ON and KD OFF)
- [ ] M6: Quota check before each push (per Rule 7)
- [ ] M7: All 10 run results present in `experiments/distill/results/`
- [ ] M7: Accept rule applied ONLY if all 10 runs complete
- [ ] M8: Test sets evaluated ONLY if ACCEPT (verify in RESULT.md)
- [ ] M9: Results written to `RESULTS_FOR_PAPER.md`, PENDING items marked

**File to watch:** `experiments/distill/RUNLOG.md` (agent must create and update)

---

## 7. PROTOCOL COMPLIANCE REMINDERS

- **Rule 2:** No edits to `prereg.md` / `prereg_clarifications_2026-10-26.md`.
  Only commit after every step. Only branch `paper-fixes`.
- **Rule 3:** Sealed test sets (140 lab, 79 field) untouched until accept rule passes.
- **Rule 4:** No tuning/variants. If a run fails, rerun once unchanged. If fails twice,
  record `FAILED` and move on. Do NOT modify hyperparameters or code logic mid-run.
- **Rule 5:** Do not edit paper abstract or title.
- **Rule 7:** Check Kaggle quota before each push. Stop if exhausted.

**Violation detected (pending resolution):** Section 1 (CRITICAL BLOCKER)
describes a gap where the KD-ON arm cannot execute. This is NOT a prereg
violation — the prereg is correct. It is an orchestration/infrastructure gap
that must be resolved before M6. If the agent cannot resolve it within the
time budget, report INCOMPLETE and do NOT fabricate KD-ON numbers.

---

## 8. DEADLINE COUNTDOWN
| Time (IST) | Milestone |
|---|---|
| ~02:30 | M5 verification complete, kernels pushed |
| ~02:35 | Teacher kernel started |
| ~02:45 | Teacher done; KD-ON student started; baseline student started |
| ~09:45 | KD-ON student done (5 seeds) |
| ~09:45 | Baseline student done (5 seeds) |
| ~10:00 | Results downloaded, verdict computed |
| 08:00 | Protocol cutoff — agent reports current state |

**Note:** Runs finish AFTER 08:00. Agent must either (a) continue past 08:00
to complete M7-M8, or (b) write INCOMPLETE at 08:00 and resume later.**
