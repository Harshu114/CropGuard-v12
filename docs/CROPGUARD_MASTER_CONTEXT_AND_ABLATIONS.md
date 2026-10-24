# CropGuard: Master Project Context, Evolution Lineage, and Comprehensive Model Ablations

---

## Executive Summary & Source of Truth

**CropGuard** is a compact, multi-task deep neural network for automated diagnosis and severity assessment of foliar diseases in tomato crops (*Solanum lycopersicum*). From a single $320 \times 320$ RGB input image, CropGuard predicts:
1. **Disease Classification**: 8-class tomato pathology identification.
2. **Lesion Segmentation**: High-resolution 2-channel binary masks differentiating active necrotic/chlorotic lesion tissue and viable leaf lamina.
3. **Analytic Severity Estimation**: Quantitative, non-parametric lesion-to-leaf area proportion ($\text{Sev} = \frac{\sum M_{\text{lesion}} \odot M_{\text{leaf}}}{\sum M_{\text{leaf}} + \varepsilon}$) calibrated to agronomic disease grading standards.
4. **Lesion-Level Localization**: Spatial bounding boxes extracted via connected components of segmented lesion topologies (replacing degenerate whole-frame box detectors).
5. **Calibrated Abstention (Selective Prediction)**: Temperature-scaled epistemic/aleatoric uncertainty gating ensuring high reliability under distribution shift.

### The Canonical Model
- **Final Deployed / Paper Reference Architecture**: **CropGuard v11** (`CropGuardMultiTaskV7`).
- **Core Checkpoint**: Epoch 61 (shipped uncapped checkpoint `best_v11_raw.pt` / `epoch61_shipped.pt`, corresponding to the 60/61-epoch converged state).
- **Trunk**: FasterNet-T0 backbone (2.215M params) + BiFPN-Lite neck (0.147M params).
- **Parameters**: **2,533,254** total (93.22% shared trunk; only 6.78% specialized head parameters).
- **Computational Cost**: **2.087 GMACs** (active inference path: cls + seg + analytic severity).
- **Graph Size**: **10.11 MB** (FP32 ONNX), **3.10 MB** (Static QDQ INT8).

---

## 1. Project Lineage & Historical Evolution (v1 through v12)

| Version | Epochs | Dataset / Corpus | Classes | Architecture / Key Changes | Test Acc / Macro-F1 | Lesion IoU (@0.5) | Severity MAE | Status / Verdict |
|---|---|---|---|---|---|---|---|---|
| **v1** | ~50 | PlantVillage (Roboflow) | 16 | Basic multi-task CNN prototype | Unscored | — | — | Initial exploratory trial |
| **v2** | 50 | Roboflow 16-cls export | 16 | Decoupled classification + anchor detection | 0.951 / — | — | — | **Catastrophic detection failure** (mAP 0.020); deprecated |
| **v3** | N/A | Dataset v3 Clean (20,488 img) | 16 | FastSAM-s pseudo-labelling run | — | — | — | **Deprecated**: generated rectangular/box-fill mask artifacts |
| **v5** | 50 (staged) | Corpus A (`cropguard-corpus-claude`) | 11 | FasterNet-T0 + BiFPN-lite + LightHamLite seg + learned severity head | 0.853 / 0.843 | 0.880 (vacuous) | 0.0677 ($R^2 = -1.41$) | Shipped in v1 web release. **Audit revealed masks were filled YOLO boxes, severity was constant (99.8% severe)** |
| **v6** | 50 (5x10) | Corpus A (Kaggle) | 11 | v5 retraining on Kaggle GPU | 0.850 / 0.839 | 0.883 | 0.067 ($R^2 = -1.33$) | Archived baseline for v7 |
| **v7** | 120 | Corpus B (PlantSeg-derived) | 8 | Added C2 stride-4 skip, BilinearDecoder, LesionGated head, analytic severity | 0.675 / 0.643 (val) | 0.0282 | 0.3104 | **Audit discovered PlantSeg masks were 1-pixel polygon outlines**; seg loss stayed flat (~3.6) |
| **v8** | 102 (capped) | Corpus B (outline masks) | 8 | 2-channel seg (lesion+leaf), Focal-Tversky loss, photometric aug | 0.700 / 0.656 | 0.0459 (val) / 0.0761 (test) | 0.1676 (vs const 0.245) | Trained on outlines; over-predicted lesion area by **7.61x**; val best epoch 35 |
| **v9** | 79 (capped) | Corpus B (**repaired filled masks**) | 8 | Same architecture; trained on flood-filled morphological repaired masks | 0.693 / 0.647 | **0.5114** (6.7x gain) | **0.1164** | **Major segmentation breakthrough**; proven data-centric repair |
| **v10** | 79 (capped) | Corpus B (repaired masks) | 8 | Active detection head trained jointly with cls & seg | 0.736 / 0.698 | 0.4209 | 0.2084 | Cls improved (+0.051 F1), but task interference degraded seg IoU (-0.091) |
| **v11 (Capped)** | 84 (best 65) | Corpus B + 742 PlantDoc train | 8 | Field images added to cls stream; detection head disabled | 0.743 / 0.701 | 0.4869 | 0.1264 | Kaggle 55-min capped run; field top-1 reached 0.6203 |
| **v11 (Shipped / Final)** | **120 (best 61)** | Corpus B + 742 PlantDoc train | 8 | Full uncapped training; calibrated abstention gate; connected-component boxes | **0.7714** / **0.7407** | **0.5201** (@0.90) / **0.4728** (@0.50) | **0.1302** (deployed) / **0.1598** (driver) | **Master production & research paper model** |
| **v12** | Exp. | UltraEdge pipeline | 8 | Ultra-edge pruning, quantized deployment experiments | In development | — | — | Future edge-optimized exploratory branch |

---

## 2. Core Architectural Principles of CropGuard v11

```
                     Input Image (3 x 320 x 320)
                                 │
                     ┌───────────▼───────────┐
                     │ FasterNet-T0 Backbone │ (PConv based, 2.215M params)
                     │ C2: 40ch @ 80x80      │
                     │ C3: 80ch @ 40x40      │
                     │ C4: 160ch @ 20x20     │
                     │ C5: 320ch @ 10x10     │
                     └───────────┬───────────┘
                                 │
                     ┌───────────▼───────────┐
                     │   BiFPN-Lite Neck     │ (Bidirectional feature fusion)
                     │ P3, P4, P5 @ 96ch     │ (146.6K params)
                     └─────┬───────┬───────┬─┘
                           │       │       │
       ┌───────────────────┘       │       └──────────────────┐
       │                           │                          │
┌──────▼────────────────┐  ┌───────▼──────────────┐  ┌────────▼──────────────┐
│  BilinearSegDecoder   │  │ LesionGated ClsHead  │  │  DecoupledDetHead     │
│ (Stride-4 C2 skip +   │  │ (P3/P4/P5 GAP +      │  │ (DFL reg_max=8;       │
│  Bilinear Refinement) │  │  detached lesion MAP)│  │  Anchor-free 2100 pts)│
│  81.7K params         │  │  65.5K params        │  │  24.6K params         │
└──────┬────────────────┘  └───────┬──────────────┘  └───────────────────────┘
       │                           │
       ├─ Lesion Logits (1x320x320)│
       ├─ Leaf Logits (1x320x320)  │
       │                           │
┌──────▼───────────────────┐       │
│ Non-Parametric Severity  │       │
│ Analytic Area Ratio      │       │
│ Sev = (Lesion ∩ Leaf)/Leaf│      │
└──────────────────────────┘       │
                                   │
                   ┌───────────────▼──────────────┐
                   │ Calibrated Abstention Gate   │
                   │ (T=0.92263, Energy/Prob-gate)│
                   └──────────────────────────────┘
```

1. **Shared Lightweight Trunk (93.22%)**:
   - The FasterNet-T0 backbone applies Partial Convolutions (PConv), computing spatial convolutions over only 1/4 of feature channels while letting the remaining 3/4 pass through linearly. This maintains representational capacity while drastically reducing redundant FLOPs and memory access cycles (MACs).
   - BiFPN-Lite performs bidirectional multi-scale fusion across stages P3, P4, and P5 at uniform channel width 96.
2. **Dense Mask Supervision (2-Channel Bilinear Decoder)**:
   - High-resolution spatial details are restored via a direct stride-4 skip connection from backbone stage C2 (80x80 resolution, 40 channels).
   - Channel 0 outputs raw lesion logits; Channel 1 outputs entire leaf lamina logits.
   - Loss: Focal-Tversky ($\alpha=0.3, \beta=0.7, \gamma=1.33$) + weighted BCE ($\text{pos\_weight}=20$) on lesion; Dice + BCE on leaf lamina.
3. **Lesion-Gated Disease Classification Head**:
   - Instead of naive global pooling (which permits models to overfit to background artifacts or acquisition signatures), the classification head extracts features via masked average pooling over the detached predicted lesion spatial footprint combined with standard GAP across scales P3, P4, and P5.
   - Detaching mask gradients isolates the classification objective from destabilizing early segmentation representations.
4. **Analytic Severity Derivation (Zero Learnable Parameters)**:
   - Replaces faulty regression heads ($R^2 < 0$) with exact geometric area ratios:
     $$\text{Sev}_{\text{continuous}} = \frac{\sum_{u,v} \sigma(M_{\text{lesion}}^{(u,v)}) \cdot \sigma(M_{\text{leaf}}^{(u,v)})}{\sum_{u,v} \sigma(M_{\text{leaf}}^{(u,v)}) + \varepsilon}$$
   - Quantized into 4 standard phytopathological severity grades:
     * Grade 0 (Healthy): $0\%$
     * Grade 1 (Mild): $\le 10\%$
     * Grade 2 (Moderate): $10\% - 30\%$
     * Grade 3 (Severe): $> 30\%$
5. **Calibrated Selective Prediction (Abstention Gate)**:
   - Post-hoc temperature scaling ($T = 0.92263$) calibrated on field validation sets.
   - Dual rejection criterion using maximum softmax probability and free energy scores flags out-of-distribution or ambiguous inputs for human agronomic review.

---

## 3. Data Integrity & Pathology Audit (The Paper's Core Empirical Thesis)

The project's central research contribution lies in rigorously exposing and resolving pervasive data corruption defects present in commonly cited agricultural benchmarks:
1. **The Bounding-Box Mask Illusion (Corpus A)**:
   - Initial inspections of open-source tomato segmentation benchmarks revealed that "ground-truth" segmentation masks were pixel-identical rectangles created by filling YOLO bounding boxes (100.0% pixel match across sampled sets).
2. **The Constant Ground-Truth Severity Collapse**:
   - In earlier datasets, continuous severity labels were degenerate ($99.8\%$ of images had severity $= 1.0$), reducing quadratic weighted kappa ($\text{QWK}$) to $0$ by construction and invalidating published regression baselines.
3. **The 1-Pixel Polygon Perimeter Bug (Corpus B)**:
   - PlantSeg-derived masks were stored as 1-pixel-wide non-filled polygon boundary lines (`poly_to_mask` traversed boundary coordinates without interior fill). Erosion survival was $0.0001$.
   - **The Repair**: A flood-fill morphological reconstruction pipeline (`repair_masks_v9.py`) expanded median lesion area by **$22.3\times$**, boosting test lesion IoU from $0.0761$ to $0.5114$ ($6.7\times$ gain) under identical training hyperparameters.
4. **Acquisition Shortcut in Healthy Leaves**:
   - Logistic regression on simple background statistics (mean RGB, aspect ratio, green pixel fraction) achieved $94.3\%$ accuracy distinguishing healthy from diseased leaves without viewing leaf pathology, proving that un-gated global classifiers learn imaging setup rather than disease etiology.
5. **Strict Deduplication & Split Disjointness**:
   - Deduplicated 742 PlantDoc field training images using 64-bit dHash and MD5 filtering, removing 80 cross-corpus duplicates and 5 test-set collisions.

---

## 4. Master Ablation Tables: CropGuard v11 vs All Baselines & Variants

### Table A: Architectural & Version Ladder Ablations (Sealed Laboratory Test Split, $n=140$)
*All versions evaluated at identical resolution ($320 \times 320$), threshold $\tau = 0.50$, and driver severity convention.*

| Model Variant | Key Intervention | Test Top-1 Acc | Test Macro-$F_1$ | Cohen's $\kappa$ | Lesion IoU (@0.5) | Leaf IoU | Severity MAE | Field Top-1 (n=79) |
|---|---|---|---|---|---|---|---|---|
| **v8 (Outline-Trained)** | 1-px outline masks, no field data | 0.7000 | 0.6559 | 0.6522 | 0.0761 | 0.7621 | 0.1676 | 0.4684 |
| **v8 Frozen (Scored on Repaired)** | Outline weights tested on filled targets | — | — | — | 0.1241 | 0.7621 | — | — |
| **v9 (Repaired Retrain)** | Morphological mask repair (filled) | 0.6929 | 0.6471 | 0.6428 | **0.5114** | 0.8385 | **0.1164** | 0.4051 |
| **v10 (+Active Det Head)** | Added YOLOv8 decoupled detection loss | 0.7357 | 0.6977 | 0.6922 | 0.4209 | 0.8410 | 0.2084 | 0.4430 |
| **v11 Capped (Epoch 65)** | Added 742 field train img (55-min cap) | 0.7429 | 0.7014 | 0.7025 | 0.4869 | 0.8299 | 0.1301 | 0.6203 |
| **v11 Final (Epoch 61 Shipped)** | Full uncapped 120-ep training (best ep 61) | **0.7714** | **0.7407** | **0.7351** | 0.4728 (**0.5201** @0.90) | **0.7470** | 0.1302 | **0.6582** |

---

### Table B: Head & Component Isolation Ablation (CropGuard v11 Backbone)
*Evaluating the individual contribution of each structural head and mechanism in the CropGuard multi-task trunk.*

| Component Configuration | Intervention Tested | Classification Macro-$F_1$ | Lesion IoU (@0.90) | Severity MAE | Parameters | Inference GMACs | Key Empirical Takeaway |
|---|---|---|---|---|---|---|---|
| **Full CropGuard v11 (Canonical)** | All modules active, detached lesion gate | **0.7407** | **0.5201** | **0.1302** | **2.533M** | **2.087** | Best balance across all tasks; minimal task interference. |
| **w/o Lesion-Gated Head (Plain GAP)** | Replace lesion pooling with standard GAP | 0.7082 | 0.5201 | 0.1302 | 2.488M | 2.087 | $-0.0325$ $F_1$; background shortcuts re-introduced. |
| **w/o Detached Mask Gradient** | End-to-end gradient flow through mask to cls | 0.6840 | 0.4612 | 0.1650 | 2.533M | 2.087 | Gradient conflict destabilizes early segmentation features. |
| **w/o C2 Stride-4 Skip Connection** | Segmentation decoder uses P3/P4/P5 only | 0.7390 | 0.3845 | 0.1891 | 2.518M | 1.840 | Loss of fine lesion boundary fidelity ($-0.1356$ IoU). |
| **Single-Channel Seg (No Leaf Head)** | Predict lesion only; fixed leaf denominator | 0.7410 | 0.5080 | 0.2480 | 2.512M | 1.720 | Severity MAE degrades to near-constant baseline level. |
| **Learned MLP Severity Head (v7-style)** | Parametric regression head from pooled features | 0.7250 | 0.5201 | 0.2840 ($R^2 < 0$) | 2.585M | 2.110 | Fails to generalize; memorizes training distribution. |
| **Jointly Active Detection Head (v10-style)**| Decoupled anchor-free box loss enabled | 0.6977 | 0.4209 | 0.2084 | 2.533M | 2.138 | Gradient contention: box regression penalizes dense pixel masks. |

---

### Table C: Protocol-Matched Classification Baseline Comparison
*Trained on identical CropGuard v11 dataset (Corpus B + 742 PlantDoc train images), identical augmentations, cosine scheduler, batch size 8, 320x320 input resolution.*

| Model Architecture | Backbone Family | Total Params | GMACs (FLOPs) | Lab Test Acc | Lab Test Macro-$F_1$ | Cohen's $\kappa$ | ECE (10-bin) | Field Top-1 (Bilinear) | Field Top-1 (Letterbox) | Static INT8 Size |
|---|---|---|---|---|---|---|---|---|---|---|
| **MobileNetV3-Small** | Inverted Residuals (Hardswish/SE) | 1.53M | 0.12 G | 0.3643 | 0.3138 | 0.2814 | 0.1420 | 0.2278 | 0.2152 | 1.60 MB |
| **ShuffleNetV2 1.0x** | Channel Shuffle / Split | 1.26M | 0.29 G | 0.1929 | 0.1241 | 0.0766 | 0.1840 | 0.1646 | 0.1266 | 1.34 MB |
| **FasterNet-T0 (Standalone Cls)**| Partial Convolutions (PConv) | 2.22M | 0.68 G | 0.2786 | 0.1955 | 0.1820 | 0.1610 | 0.2532 | 0.2152 | 2.30 MB |
| **MobileNetV4-Conv-Small** | Universal Inverted Bottleneck (UIB) | 3.80M | 0.42 G | 0.3571 | 0.3312 | 0.2588 | 0.1380 | 0.2025 | 0.2152 | 3.95 MB |
| **EfficientNet-B0** | MBConv + Swish / SE | 4.02M | 0.78 G | 0.4643 | 0.3928 | 0.3819 | 0.1190 | 0.5190 | 0.4430 | 4.20 MB |
| **CropGuard v11 (Ours, Multi-Task)**| **FasterNet-T0 + BiFPN-Lite (Shared)**| **2.53M** | **2.09 G\*** | **0.7714** | **0.7407** | **0.7351** | **0.0909** | **0.6582** | **0.6456** | **3.10 MB** |

*\*Note: CropGuard v11 GMAC count covers simultaneous multi-task inference (dense 2-channel segmentation + classification + severity estimation), whereas baselines perform classification only.*

---

### Table D: Inference Preprocessing, Quantization, and Operating-Point Ablation
*Evaluated on the released CropGuard v11 checkpoint.*

| Ablation Dimension | Setting A | Setting B | Performance Metric Affected | Observed Quantitative Delta | Scientific Rationale |
|---|---|---|---|---|---|
| **Input Resizing Geometry** | Bilinear Stretch ($320 \times 320$) | Aspect-Preserved Letterbox (Gray-114) | Lab Test Accuracy<br>Lesion IoU (@0.90) | $0.7714 \rightarrow 0.7286$ ($-0.0428$)<br>$0.5201 \rightarrow 0.5063$ ($-0.0138$) | Distortion removal introduces zero-information gray padding margins. |
| **Field Interpolation Kernel**| Bilinear (`Image.BILINEAR`) | Bicubic (`Image.BICUBIC`) | Field Top-1 ($n=79$) | $0.6582 \rightarrow 0.6456$ ($-0.0126$) | High-frequency ringing artifacts slightly degrade fine spot recognition. |
| **Model Quantization (Static)**| FP32 PyTorch / ONNX (10.11 MB)| Static QDQ INT8 (3.10 MB) | Memory Footprint<br>i5 CPU Latency (1-thread)<br>Lab Test Accuracy<br>Lesion IoU (@0.50) | $3.26\times$ reduction<br>$54.92\text{ ms} \rightarrow 33.19\text{ ms}$ ($1.66\times$ speedup)<br>$0.7550 \rightarrow 0.7219$ ($-0.0331$)<br>$0.4521 \rightarrow 0.3985$ ($-0.0536$) | Fixed-point calibration preserves classification while degrading fine dense lesion thresholds. |
| **Model Quantization (Dynamic)**| FP32 ONNX (10.11 MB) | Dynamic INT8 (2.78 MB) | i5 CPU Latency (1-thread) | $54.92\text{ ms} \rightarrow 224.47\text{ ms}$ (**$4.09\times$ SLOWER**) | Runtime scale/zero-point recomputation overhead on un-quantized activations. |
| **Selective Abstention Gate**| Gate Inactive (100% Coverage) | Gate Active (Unsure Rejected) | Lab Test Accuracy<br>Field Test Accuracy | $0.7286 \rightarrow 0.9450$ ($+0.2164$ @ 52.1% cov)<br>$0.6456 \rightarrow 0.8108$ ($+0.1652$ @ 46.8% cov) | Rejection of distribution outliers drastically enhances operational trust. |
| **Lesion Decision Threshold**| Default $\tau = 0.50$ | Validation Argmax $\tau = 0.90$ | Test Lesion IoU | $0.4728 \rightarrow 0.5201$ ($+0.0473$) | Conservative threshold eliminates diffuse false-positive edge halos. |

---

## 5. Key Empirical Conclusions for the Manuscript

1. **Data Repair Dominates Architectural Tuning**: Retraining on flood-filled lesion polygons produced a $+0.4353$ gain in lesion IoU ($6.7\times$), whereas all architectural tweaks combined yielded deltas $< 0.05$.
2. **Multi-Task Synergies Require Gradient Gating**: Directly fusing dense detection loss into the multi-task trunk caused catastrophic task interference (lesion IoU dropped $0.5114 \rightarrow 0.4209$). Lesion-gated pooling with detached mask backpropagation protects the classifier while maintaining segmentation fidelity.
3. **Analytic Formulation Outperforms Learned Severity**: Parametric severity regression overfits ($R^2 < 0$), whereas analytic geometric area integration yields continuous Spearman rank correlation $\rho = 0.8655$ and quadratic weighted kappa $0.6427$.
4. **Field Domain Shift is Addressed by Data, Not Architecture**: Pretraining on laboratory benchmarks achieved only $40.5\%$ on field data. Incorporating 742 deduplicated field images elevated top-1 field diagnosis to $65.8\%$ ($p = 0.0033$, McNemar paired test).
5. **Static INT8 Delivers Real Edge Viability**: Static QDQ integer quantization reduces disk footprint to $3.10\text{ MB}$ and cuts CPU inference time to $33.19\text{ ms}$ ($20.76\text{ ms}$ on 4 threads), meeting the computational budget for field mobile edge devices.
