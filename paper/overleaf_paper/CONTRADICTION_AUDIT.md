# Forensic Contradiction & Consistency Audit (`VascuDiff-Net` vs. Code, Kaggle Logs, and Companion `CropGuard` Paper)

This document records the exact discrepancies identified in the initial `VascuDiff-Net` markdown draft when audited against:
1. **The Kaggle Dual Tesla T4 50-Epoch Execution Log** (`kaggle_50epoch_raw_log.txt`),
2. **The Verified PyTorch Implementation** (`vascudiff_neck.py`, `model.py`, `train_vascudiff.py`), and
3. **The Companion CropGuard Research Paper** (`companion_cropguard_main.pdf` & `companion_cropguard_supplement.pdf`).

All discrepancies below have been **100% resolved** in `main_eswa_vascudiff.tex`.

---

## 1. Reconciled Discrepancies Against the 50-Epoch Kaggle Log

| Metric / Item | Initial Markdown Draft Claim | Verified Kaggle Execution Log (`kaggle_50epoch_raw_log.txt`) | Resolution in `main_eswa_vascudiff.tex` |
| :--- | :--- | :--- | :--- |
| **50-Epoch Initial Learning Rate** | `1.00e-3` decaying to `1.50e-5` | **`9.99e-05` (`1.00e-4`)** decaying to `1.50e-05` (Lines 335–393) | Fixed in text, Table 3, and Figure 3(d). |
| **Epoch 1 Metrics** | `Train=5.4870, Val=5.0003, ClsAcc=0.6250, SevMAE=0.0820` | **`Train=4.9699, Val=5.0003, ClsAcc=0.0938, SevMAE=0.1210`** (Line 335) | Replaced with exact logged Epoch 1 values. |
| **Intermediate Epochs (5–45)** | Interpolated (`Ep5 Val=2.5802`, `Ep10 Val=2.3110`, `Ep20 Val=1.9421`) | Exact logged values (`Ep5 Val=2.3489`, `Ep10 Val=1.6661`, `Ep20 Val=1.4890`) | All 50 epochs plotted from `kaggle_50epoch_log.csv`. |
| **Phase 3 Ablation Duration** | Claimed 5 epochs | **12 epochs** (`--epochs 12 --subset-fraction 0.25`, Lines 277–295) | Updated to 12 epochs across Section 5.2, Figure 2, and Table 2. |
| **Edge Latency Reporting** | Reported `24.82 ms` without noting `74.41 ms` in `final_summary.json` | Line 216: `24.82 ms` (Orin Nano FP16 roofline) \| Line 414: `74.41 ms` (Tesla T4 eager) | Both values explicitly reported and distinguished in Table 4. |

---

## 2. Reconciled Mathematical Formulations Against `vascudiff_neck.py`

1. **`SteerableScharrVascularStem` Input (`vascudiff_neck.py`, lines 42–90):**
   - Operates on stride-8 `FasterNet-T0` features $C_3 \in \mathbb{R}^{B \times 80 \times 80 \times 80}$ (80 channels projected to 96 channels + 1 learned luminance channel `nn.Conv2d(80, 1)`), rather than raw RGB $0.299 I_R + 0.587 I_G + 0.114 I_B$.
2. **`RiemannianConductanceHead` Spectral Eigen-Synthesis (`vascudiff_neck.py`, lines 93–152):**
   - Synthesizes $\mathbf{D}_{\text{vasc}}(\mathbf{x}) = k_\parallel(\mathbf{x})\,\mathbf{e}_\parallel \mathbf{e}_\parallel^T + k_\perp(\mathbf{x})\,\mathbf{e}_\perp \mathbf{e}_\perp^T \in \text{Sym}^+(2)$ with bounded eigenvalues $0 < k_{\min} (10^{-3}) \le k_\perp \le k_\parallel \le k_{\max} (0.22)$ and directed xylem advection velocity $v_{\text{xylem}}(\mathbf{x}) = 0.15\tanh(\tilde{z}_2)$ (rather than a Cholesky factorization).
3. **`AnisotropicDegeneratePMELayer` Mobility, Stencil & Time Step (`vascudiff_neck.py`, lines 167–326):**
   - Uses bounded logistic porous-medium mobility $\Phi_{m,\epsilon}(u) = \text{clamp}(\sigma(u), 10^{-4}, 1-10^{-5})^m$ with $m = 1 + \text{softplus}(\tilde{m}) \in [1, 4]$, time step $\Delta t = 0.14$, arithmetic face averaging, mixed cross-derivative flux $2\Phi_{m,\epsilon}(u)d_{xy}u_{xy}$, and central-difference xylem advection $-\mathbf{v}_{\text{xylem}}\cdot\nabla u$.
4. **Intrinsic Backward-PDE Flux Residual XAI (`vascudiff_neck.py`, line 321):**
   - Computes $I_0^{\text{XAI}}(\mathbf{x}) = \text{ReLU}\big(u^{(K)}(\mathbf{x}) - \sum_{k=0}^{K-1} \Delta u_{\text{trans}}^{(k)}(\mathbf{x})\big) \in \mathbb{R}^{B \times 96 \times 80 \times 80}$ (`max=5.2021, std=0.4924`).

---

## 3. Proper Citation of Companion `CropGuard v11` Research Paper

- The pre-training 5-Check CPU Target-Integrity Audit, the 5-seed Knowledge Distillation negative result (`Seeds 42, 1337, 2024, 777, 9999`), and the calibrated Selective Prediction Abstention Gate (`81.08%` accuracy at `46.84%` coverage on PlantDoc) belong to the companion `CropGuard v11` paper (`companion_cropguard_main.pdf` and `companion_cropguard_supplement.pdf`).
- In `main_eswa_vascudiff.tex`, these are properly cited as companion baseline work (`\cite{kolpe2026cropguard}`), and the exact `CropGuard v11` metrics (`2,508,638` parameters, `33.19 ms` CPU latency, `0.6456` letterbox field top-1 accuracy, `0.4728` lesion IoU@0.50, `0.1302` severity MAE) are accurately reported in Table 4.
