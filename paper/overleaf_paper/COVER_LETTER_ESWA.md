# Cover Letter — *Expert Systems with Applications* (Elsevier)

**Date:** October 29, 2026  

**To:**  
The Editor-in-Chief  
*Expert Systems with Applications* (Elsevier)  

**Subject:** Submission of Original Research Manuscript: *"CropGuard & VascuDiff-Net: Target-Integrity Auditing and Anisotropic Degenerate Porous-Medium PDE Feature Diffusion for Multi-Task Tomato Disease Diagnosis on Resource-Constrained Edge Devices"*

Dear Editor-in-Chief,

We are pleased to submit our original research manuscript entitled **"CropGuard & VascuDiff-Net: Target-Integrity Auditing and Anisotropic Degenerate Porous-Medium PDE Feature Diffusion for Multi-Task Tomato Disease Diagnosis on Resource-Constrained Edge Devices"** by **Sakharam Kolpe, Trupti Mohota, Harshal Nandeshwar\*, Deepa Yadav, and Ganraj Longadge** (*Department of Artificial Intelligence, G. H. Raisoni College of Engineering and Management, Pune 412207, India*) for consideration for publication in *Expert Systems with Applications*.

### 1. Fit and Relevance to *Expert Systems with Applications*
Real-world agricultural expert systems deployed on smallholder smartphones and autonomous boom sprayers must simultaneously deliver (i) pathogen classification, (ii) multi-instance bounding-box detection, (iii) pixel-accurate leaf and lesion segmentation, (iv) continuous and ordinal Horsfall–Barratt/EPPO severity grading, and (v) physically trustworthy explainable AI (XAI) within a strict `< 3.0M` parameter and `< 30 ms` edge latency budget. Existing agricultural computer vision pipelines fail in practice due to two overlooked bottlenecks:
1. **Data-Centric Silent Supervision Corruption:** Publicly redistributed segmentation repositories frequently contain programmatic conversion artifacts (such as vacuous bounding-box fills or 1-pixel hollow polygon outlines) that silently corrupt downstream severity rules.
2. **Architectural Isotropic Feature Bleeding:** Standard lightweight multi-scale necks (`BiFPN-Lite`) apply spatially uniform convolutions that act like a linear isotropic heat equation ($\partial_t u = D\Delta u$), bleeding activations with infinite speed across necrotic lesion boundaries and causing severe negative transfer between box detection and pixel segmentation.

### 2. Core Novel Contributions and Empirical Findings
1. **5-Check CPU Target-Integrity Protocol & $6.72\times$ Lesion IoU Recovery:** We formalize five deterministic pre-training geometric checks (erosion survival, majority/box-union baseline IoU, connected-component topology, discrete target histograms, and lesion–leaf containment). Auditing two candidate corpora, we (i) reject a 32,897-image Roboflow compilation after proving its masks are 100% synthetic bounding-box fills ($\text{IoU}=1.000$), and (ii) diagnose and deterministically repair a 1-pixel polygon-outline rasterization defect in a PlantSeg-derived benchmark, lifting erosion survival from `0.000` to `0.916`, increasing frozen model validation IoU by **$2.77\times$** (`0.0448` $\to$ `0.1241`), and boosting retrained test lesion segmentation IoU by **$6.72\times$** (`0.0761` $\to$ `0.5114`) without changing a single network weight.
2. **Anisotropic Degenerate Porous-Medium PDE Neck (`VascuDiffNeck` / `ADPME-Op`):** We replace `BiFPN-Lite` with a physics-informed reaction–diffusion neck governed by Barenblatt's degenerate Porous Medium Equation ($\partial_t u = \nabla \cdot (|u|^{m-1}\mathbf{D}(\nabla_\theta I_{\text{stem}})\nabla u) + R(u)$, $m > 1$) steered along $K_\theta=4$ Scharr vascular orientations. Because $|u|^{m-1} \to 0$ at zero-activation margins, `VascuDiffNeck` enforces finite-speed propagation that preserves sharp lesion boundaries while diffusing context along leaf venation.
3. **Analytical $\mathcal{O}(\epsilon_{\text{reg}}^{m-1})$ Gradient Non-Stagnation Proof, FP32-Guarded AMP Protocol, and Zero-Overhead Flux Residual XAI ($I_0^{\text{XAI}}$):** We prove that regularizing mobility with $\epsilon_{\text{reg}}=10^{-4}$ guarantees strictly positive backward gradients across all PDE parameters, establish an FP32-isolated mixed-precision protocol that eliminates FP16 overflow across 50 epochs on Tesla T4 GPUs, and derive a zero-overhead explainability map $I_0^{\text{XAI}}$ directly from backward-PDE flux residuals, paired with a calibrated selective field abstention gate (`0.8108` field accuracy at `46.84%` coverage).
4. **39.6% Multi-Task Loss Reduction and +37.1% PlantDoc Detection $\text{mAP}@0.5$ Improvement:** Within a **`2,610,594`-parameter (`2.611M`)** and **`24.82 ms`** (Jetson Orin Nano FP16) / **`3.10 MB`** (INT8 QDQ) footprint, replacing `BiFPN-Lite` with `VascuDiffNeck` reduces 12-epoch multi-task validation loss by **`39.6%`** (`4.2712` $\to$ `2.5776`) and achieves **`0.384` PlantDoc $\text{mAP}@0.5$** (**`+37.1%`** over the `0.280` baseline), **`0.785` field classification accuracy**, **`0.482` lesion segmentation mIoU**, and **`0.048` severity MAE** over 50 epochs.

### 3. Declarations
This manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have approved the manuscript and declare no competing interests. All code, pre-training audit scripts, and 50-epoch Kaggle T4 logs are publicly available for full reproducibility.

Sincerely,

**Harshal Nandeshwar** *(Corresponding Author)*  
Department of Artificial Intelligence  
G. H. Raisoni College of Engineering and Management, Wagholi, Pune 412207, Maharashtra, India  
Email: `nandeshwarharshal21@gmail.com`  
*(On behalf of co-authors: Sakharam Kolpe, Trupti Mohota, Deepa Yadav, and Ganraj Longadge)*
