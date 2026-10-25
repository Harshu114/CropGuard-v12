# PAPER_FIXES.md: Verification and Correction Manifest for CropGuard Paper

**Generated:** 2026-10-25 (Updated: Complete Provenance, Shipped Operating Point with Wilson CIs, Deployed Letterbox as Primary Field Metric)  
**Repo:** `/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final`  
**Git HEAD:** `a9a3d5e`  
**Core Policy:** Every number is traced to audited files or verified command outputs on disk. No invented numbers; no sealed test data used for training/hyperparameter tuning; no GPU training initiated.

---

## 1. Headline Released Checkpoint vs. Multi-Seed Means

The manuscript adopts **Deployed Letterbox** as the **primary** field evaluation metric (matching real-world edge deployment where aspect ratios are preserved with zero-padding), with **Bilinear Stretch** retained as **secondary** for lineage comparability. The released **Epoch-61 Checkpoint** (`model/weights/v11/best_v11_raw.pt`) serves as the canonical headline, reporting the **3-Seed Evaluation** beside it to demonstrate distribution and variance.

| Evaluation Split & Convention | Status | Released Checkpoint (Headline, Epoch 61) | 3-Seed Mean (Beside Headline) | Seed Breakdown (Seed 42 / Seed 1337 / Seed 2024) | Primary Source File(s) |
|---|---|---|---|---|---|
| **Field Test Top-1 (Letterbox, n=79)** | **PRIMARY FIELD** | **0.6456** (51/79) | **0.6245** (49.3/79) | 0.5443 / 0.6203 / 0.7089 | Standalone re-eval & `r1out` `metrics.json` |
| **Field Test Macro-F1 (Letterbox, n=79)** | **PRIMARY FIELD** | **0.6380** | **0.5986** | 0.5172 / 0.5854 / 0.6931 | Standalone re-eval & `r1out` `metrics.json` |
| **Field Test Top-1 Clean (n=78, Letterbox)** | **PRIMARY FIELD** | **0.6410** (50/78) | **0.6282** (49.0/78) | 0.5513 / 0.6154 / 0.7179 | `predictions.npz` (excl. suspect #2) |
| **Field Test Top-1 (Stretch, n=79)** | Secondary | **0.6582** (52/79) | **0.6118** (48.3/79) | 0.5443 / 0.6076 / 0.6835 | `r1out/runs/seed_{42,1337,2024}/eval/metrics.json` |
| **Field Test Macro-F1 (Stretch, n=79)** | Secondary | **0.6465** | **0.5852** | 0.5368 / 0.5566 / 0.6621 | same |
| **Field Test Top-1 Clean (n=78, Stretch)** | Secondary | **0.6538** (51/78) | **0.6197** (48.3/78) | 0.5513 / 0.6154 / 0.6923 | `predictions.npz` (excl. suspect #2) |
| **Lab Test Top-1 (Stretch, n=140)** | Lab Headline | **0.7714** (108/140) | **0.7500** (105.0/140) | 0.7000 / 0.7643 / 0.7857 | `r1out/runs/seed_{42,1337,2024}/eval/metrics.json` |
| **Lab Test Macro-F1 (Stretch, n=140)** | Lab Headline | **0.7407** | **0.7156** | 0.6651 / 0.7236 / 0.7579 | same |
| **Lab Test Top-1 (Letterbox, n=140)** | Lab Letterbox | **0.7286** (102/140, -4.3% drop) | *Not re-run per seed* | — | `03_EVIDENCE/paper_runs/results_C2_letterbox.json` |

> [!NOTE]
> **Lab Letterbox Drop Note:** The lab benchmark is **PlantSeg (except healthy)** ($n=140$ class-valid images), NOT PlantVillage. The $-4.3\%$ drop under letterbox on lab imagery is an empirical observation; attributing it to specific leaf-centering or framing artifacts from earlier datasets is an untested hypothesis and must not be stated as fact.

---

## 2. Reconciliations and Audited Provenance

### A. Provenance of 0.5063 and Resolution of the "15-Point Gap"
- **Origin:** Traced directly to `model/weights/v9/cropguard-v9-eval.log` line 18:
  `[eval] old/plantdoc_test: n=79 acc=0.5063 f1=0.4417`
  where `old` was the **v8 baseline model** (`best_v8_raw.pt`, epoch 35). This was carried into `v11_field_gate_artifact.json` as a stale template field (`"unconditional_accuracy": 0.5063`).
- **Resolution:** Re-evaluation of the released v11 model under deployed letterbox yields **0.6456** (51/79), compared to **0.6582** (52/79) under stretch. The actual difference is **1 image** ($-1.26\%$). There is **no 15-point field degradation**.

### B. Table 4 v8 Field Accuracy: 0.4684 vs. Log 0.5063
- **Resolution:** Reconciled by preprocessing and resampling convention differences on PlantDoc test ($n=79$):
  - **PIL Bilinear Resizing:** Yields **0.4684** (37/79), recorded in `fieldsig.json` line 3 (`"v8": {"acc_all79": 0.468354...}`) and reported in Table 4.
  - **PIL Bicubic Resizing:** Yields **0.5063** (40/79), recorded in `cropguard-v9-eval.log` line 18 and `field_eval.log` line 1:
    `v8 {'bilinear': 0.4684, 'bicubic': 0.5063}`.
  - Both numbers are accurate for their respective resampling implementations.

### C. Preprint PDF vs. `main.tex` Gate Numbers
- **Preprint PDF (0.6098 at 51.9% and 0.84 at 31.6%):** Stale numbers from `v11_field_gate_artifact.json` lines 80–82 (`target_abstain: 0.5`, coverage $51.9\%$, acc $0.6098$) and lines 102–104 (`target_abstain: 0.7`, coverage $31.6\%$, acc $0.8400$), which evaluated the stale 40/79 baseline.
- **`main.tex` ("40.5% to 65.82%" and "81.08% at 46.8% coverage"):** **CURRENT and ACCURATE**. Matches re-evaluated inference using the shipped operating point ($p_{\text{thresh}} = 0.5270$, $e_{\text{thresh}} = -4.1782$, $T = 0.92263$) on the true released checkpoint.

### D. Explanation of Non-Monotonic Coverage in Legacy Abstention Sweep
- In `model/training/calibrate_abstention.py` lines 58–60:
  `k = max(1, int(len(conf) * target_abstain))`
  `p_thr = conf.sort().values[k - 1].item()`
  `e_thr = energy.sort().values[k - 1].item()`
- Because energy is defined as $E = -T \log \sum \exp(z/T)$, large logits yield large negative energies. Sorting `energy` ascending puts the most confident samples first. As `target_abstain` increased, `p_thr` increased (requiring higher confidence), but `e_thr` also increased (becoming less negative, which *loosens* the energy requirement `energy <= e_thr`).
- Furthermore, thresholds fitted on validation data behaved non-monotonically when conjunctively applied to field test data.
- **Decision:** The manuscript reports **only the shipped operating point**.

---

## 3. Shipped Abstention Gate Operating Point

Calibrated parameters in `v11_field_gate_artifact.json` (lines 34–36):
- Temperature: $T = 0.92263$
- Confidence Threshold: $p_{\text{thresh}} = 0.5270$
- Energy Threshold: $e_{\text{thresh}} = -4.1782$
- Rule: Refuse if $\text{confidence} < p_{\text{thresh}}$ OR $\text{energy} > e_{\text{thresh}}$ (Answer if $\text{confidence} \ge p_{\text{thresh}}$ AND $\text{energy} \le e_{\text{thresh}}$).

### Evaluated Performance (Released Checkpoint, Deployed Letterbox)

| Dataset Scope | Total Images | Kept / Answered Count | Coverage (%) [Wilson 95% CI] | Correct on Answered | Accuracy on Answered (%) [Wilson 95% CI] | Macro-F1 (Answered) |
|---|---|---|---|---|---|---|
| **Full Field Test Set ($n=79$)** | 79 | 37 / 79 | **46.84%** [36.24%, 57.73%] | 30 / 37 | **81.08%** [65.79%, 90.52%] | **0.7469** |
| **Clean Field Test Set ($n=78$, Excl. Suspect #2)** | 78 | 37 / 78 | **47.44%** [36.74%, 58.38%] | 30 / 37 | **81.08%** [65.79%, 90.52%] | **0.7469** |

> [!IMPORTANT]
> **Behavior on Suspect Image:** The near-duplicate image `test_Tomato leaf bacterial spot_2.jpg` produces confidence $0.4435 < 0.5270$ and energy $-2.7767 > -4.1782$. The gate automatically abstains on it, leaving the kept set identical ($37$ images, $30$ correct) across both the 79-image and 78-image evaluations.

---

## 4. Itemized Inventory of Paper Statements and Corrected Values

Every sentence, table, and abstract phrase in `resources/research_papers/UpdatedResearchPaper/main.tex` touching these issues is cataloged below:

| Paper Section & Line | Current Manuscript Text | Verified Fact / Issue | Action & Corrected Replacement Text |
|---|---|---|---|
| **Abstract (L55)** | `"lifts field diagnosis from $40.5\%$ to $65.82\%$ (and to $81.08\%$ under selective abstention at $46.8\%$ coverage)."` | Primary field metric is deployed letterbox ($64.56\%$; 3-seed mean $62.45\%$). Stretch headline is $65.82\%$. Gate achieves $81.08\%$ at $46.84\%$ coverage. | **Update with letterbox primary:** `"lifts field diagnosis to $64.56\%$ under deployed letterbox ($65.82\%$ under stretch; 3-seed letterbox mean $62.45\%$), reaching $81.08\%$ under selective abstention at $46.8\%$ coverage (Wilson 95\% CI: [65.8\%, 90.5\%])."` |
| **Table 1: Comparative Baselines (L247)** | `\textbf{CropGuard v11 (Ours)} & ... & 0.7714 & 0.7407 & 0.7351 & 0.6582` | Field accuracy is stretch headline without letterbox primary or seed variance. | **Set letterbox primary, add seed means:** Set Field Top-1 to `0.6456` (or `0.6456 / 0.6582` stretch); annotate `[3-seed mean: Lab 0.7500 ± 0.0446, Field letterbox 0.6245 ± 0.0823, Field stretch 0.6118 ± 0.0696]`. |
| **Table 2: Multi-Task vs Detectors (L286)** | `FasterNet-T0 + BiFPN & ... & 0.7407 & 0.4728 / 0.5201 & 0.1302 & 0.6582` | Field accuracy shows stretch headline. | **Present letterbox primary:** Report `0.6456` (`0.6582` stretch; seed mean $0.6245$). |
| **Section 4.3 Intro (L300)** | `"elevates field accuracy from $40.51\%$ to $65.82\%$ ($p = 0.0033$, McNemar paired test)."` | Tests stretch headline vs v9 baseline. | **Present letterbox primary:** Report $64.56\%$ letterbox ($65.82\%$ stretch; seed mean $62.45\%$). |
| **Table 3: Gate Table (L312–315)** | `v11 (Dual-stream Field) & 100.0\% & 0.6582 & 0.6465` <br> `v11 + Abstention Gate & 74.7\% & 0.7288 & 0.7140` <br> `v11 + Abstention Gate & 46.8\% & 0.8108 & 0.7985` | Row 1 is stretch ($0.6582$). Row 2 ($74.7\%$) was from an uncalibrated point. Row 3 ($46.8\% \rightarrow 81.08\%$) is verified. | **Update Table 3:** <br> Row 1: `v11 (Deployed Letterbox) & 100.0\% & 0.6456 & 0.6380` <br> Row 2: `v11 (Secondary Stretch) & 100.0\% & 0.6582 & 0.6465` <br> Row 3: `v11 + Abstention Gate (Shipped) & 46.8\% & 0.8108 & 0.7469` |
| **Section 4.3 Gate Discussion (L320)** | `"At $46.8\%$ coverage, field diagnostic accuracy reaches $\mathbf{81.08\%}$ ($+15.26\%$ gain)..."` | $+15.26\%$ was relative to stretch ($0.6582$). Relative to deployed letterbox ($0.6456$), gain is $+16.52\%$. | **Update gain reference:** `"At $46.8\%$ coverage, field diagnostic accuracy reaches $\mathbf{81.08\%}$ ($+16.52\%$ gain over the deployed letterbox baseline)..."` |
| **Table 4: Lineage Ablation (L355, L359)** | `v8 Baseline ... 0.4684` <br> `v11 Final ... 0.6582` | v8 is bilinear ($0.4684$ vs bicubic $0.5063$). v11 is stretch headline. | **Annotate conventions:** Note that v8 field is $0.4684$ under bilinear ($0.5063$ under bicubic); report v11 as $0.6456$ letterbox primary / $0.6582$ stretch secondary, with seed means ($0.6245$ letterbox / $0.6118$ stretch). |
| **Section 5 / Deployment Geometry** | Any draft discussion of a "15-point deployment geometry degradation" on field images | Traced to stale v8 baseline number ($0.5063$) in gate JSON. Deployed letterbox is actually $0.6456$ (only $-1.26\%$ vs stretch), and seed mean improves by $+1.27\%$. | **REMOVE** claim of a 15-point field degradation. Note that deployed letterbox preserves field accuracy ($0.6456$), while a minor $-4.3\%$ drop is observed on lab images. |
| **Audit Claim: Data Contamination (L136)** | `"All colliding stems were strictly purged to guarantee uncontaminated cross-domain evaluation."` | One near-duplicate pair remains: `image_0968.jpg` (train, late blight) $\leftrightarrow$ `test_Tomato leaf bacterial spot_2.jpg` (test, bacterial spot) at Hamming=1. | **Disclose contamination:** `"All cross-corpus duplicates were purged except for one residual near-duplicate pair at Hamming distance 1 (image_0968.jpg in train vs test_Tomato leaf bacterial spot_2.jpg in test). Excluding this image (n=78), field accuracy is 64.10% ungated and 81.08% at 47.4% coverage."` |
| **Section 1 / Table 1: Control Arm Normalization** | "Control Arm (ImageNet Norm, 1 Seed)" | Config file confirms `input_norm: raw01`. | **Correct label:** `"Control Arm (Raw01 Norm, Seed 1337)"`. |
