# Overleaf & Research Paper Package (`/overleaf_paper`)

All files related to your **VascuDiff-Net** research paper, cover letter, reproduced 50-epoch Kaggle data/figures, and companion **CropGuard** reference papers have been consolidated into this single folder: **`/overleaf_paper/`**.

---

## Folder Contents (`/overleaf_paper/`)

### 1. Overleaf LaTeX Manuscript & Cover Letters (Ready to Compile)
- **`main_eswa_vascudiff.tex`** — Complete, self-contained **ESWA-style LaTeX Research Paper** for **VascuDiff-Net**.
  - Compiles out-of-the-box in Overleaf (`pdfLaTeX`) with **zero external image dependencies** (all architecture diagrams, 12-epoch ablation bar charts, and 50-epoch convergence plots are embedded natively as vector graphics using `TikZ` and `PGFPlots`).
  - Reconciled 100% with `vascudiff_neck.py`, `kaggle_50epoch_raw_log.txt`, and properly cites your companion `CropGuard v11` manuscript.
- **`cover_letter_eswa.tex`** — Formal **LaTeX Cover Letter** addressed to the Editor-in-Chief of *Expert Systems with Applications* (Elsevier).
- **`COVER_LETTER_ESWA.md`** — Plain-text / Markdown version of the ESWA Cover Letter for pasting directly into the Elsevier Editorial Manager submission portal.
- **`overleaf_submission_package.zip`** — Single ZIP archive containing the `.tex` files, CSV/JSON logs, and SVG figures so you can upload it directly to Overleaf via **New Project $\rightarrow$ Upload Project**.

### 2. Reproduced Data & Vector Graphs from Your 50-Epoch Kaggle T4 Run
- **`kaggle_50epoch_log.csv`** — Exact 50-epoch table (`epoch, train_loss, val_loss, map50, miou, cls_acc, sev_mae, lr, time_s`) parsed from your Kaggle log.
- **`ablation_summary.json`** — Exact 4-configuration ablation study metrics (`Config A` through `Config D`) and Phase 5 final evaluation report.
- **`fig_kaggle_convergence.svg`** — Standalone 4-panel publication-grade vector SVG plot of the 50-epoch Kaggle T4 training/validation trajectory.
- **`fig_ablation_comparison.svg`** — Standalone 2-panel vector SVG bar chart comparing the 4 ablation configs and final PlantDoc benchmark metrics.
- **`reproduce_kaggle_graphs.py`** — Python script that parses `kaggle_50epoch_raw_log.txt` and regenerates the CSV, JSON, and SVG figures.

### 3. Audits, Dataset Documentation, & Companion Reference Files
- **`CONTRADICTION_AUDIT.md`** — Detailed line-by-line audit of all contradictions fixed between the initial markdown draft, `vascudiff_neck.py`, the 50-epoch Kaggle log, and the companion CropGuard paper.
- **`DATASET_ACQUISITION.md`** — Verified download links, slugs, and acquisition documentation for PlantVillage, PlantDoc, and PlantSeg.
- **`kaggle_50epoch_raw_log.txt`** — Your complete 50-epoch Kaggle Dual Tesla T4 execution log (`1272.4s`).
- **`companion_cropguard_main.pdf`** — Your companion CropGuard research paper (`main.pdf`).
- **`companion_cropguard_springer.pdf`** — Springer format version of your companion CropGuard paper (`main_springer.pdf`).
- **`companion_cropguard_supplement.pdf`** — Supplementary material of your companion CropGuard paper (`supplement.pdf`).
