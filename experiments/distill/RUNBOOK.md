# Kaggle Runbook: Knowledge Distillation Experiment (Track 1)

This document provides the exact Kaggle CLI execution commands and run order.

## Run Order & Resource Budget

- **Session 1 (Teacher Run, ~40 min):** Train EfficientNetV2-S teacher on combined Lab + Field-591 train splits; evaluate on Lab-151 + Field-151 val sets; extract and save un-augmented teacher logits to `teacher_logits.pt`.
- **Session 2 (Student Distillation & Baseline Runs, ~95 min):** Run 5 seeds (`[42, 1337, 2024, 777, 9999]`) under Baseline (KD OFF) and Distillation (KD ON, $\tau=3.0, \alpha=0.5$). Save `predictions.npz`, `config.json`, and `metrics.json` per seed.

---

## Step 1: Teacher Training & Logit Extraction

```bash
# Push teacher kernel
kaggle kernels push -p experiments/distill/teacher

# Monitor status (poll until 'complete')
kaggle kernels status harshalnandeshwar/cropguard-kd-teacher

# Download teacher outputs
kaggle kernels output harshalnandeshwar/cropguard-kd-teacher -p /tmp/teacher_out/
```

---

## Step 2: Student Distillation & Baseline Runs

```bash
# Push student kernel (attaches teacher output and code dataset)
kaggle kernels push -p experiments/distill/student

# Monitor status (poll until 'complete')
kaggle kernels status harshalnandeshwar/cropguard-kd-student

# Download student evaluation outputs
kaggle kernels output harshalnandeshwar/cropguard-kd-student -p experiments/distill/results/
```

---

## Step 3: Analysis & Decision Verification (B6)

Once results arrive in `experiments/distill/results/`:
1. Run paired seed comparison ($\Delta_s = \text{Macro-}F_{1,\text{KD}}(s) - \text{Macro-}F_{1,\text{Base}}(s)$) on Field-151 validation split.
2. Check accept rule:
   - Mean gain $\bar{\Delta} \ge +0.020$
   - At least 4 of 5 seeds improve ($\Delta_s > 0$)
   - No seed loses more than $-0.020$
3. If ACCEPT, evaluate sealed test sets once and update paper draft.
4. If REJECT, report negative finding honestly as a limitation in Section 10.
