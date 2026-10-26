# ESWA Submission Package — CropGuard

## Manuscript Metadata
- **Title:** CropGuard: A Target-Integrity Protocol for High-Quality Multi-Task Edge Plant Disease Diagnosis
- **Abstract word count:** 231
- **Pages:** 29 (IEEE two-column) / 61 (Springer single-column)
- **Figures:** 8
- **Tables:** 24 (main text only)
- **Word count (manuscript):** ~17,500 narrative body / ~23,500 total (including tables and refs)
- **Branch:** `paper-fixes` (latest commit)
- **PDF:** paper/main.pdf
- **LaTeX source:** paper/main.tex

---

## Cover Letter

Submitted to: Expert Systems with Applications (ESWA)

Dear Editor,

We submit our manuscript entitled "CropGuard: A Target-Integrity Protocol for High-Quality Multi-Task Edge Plant Disease Diagnosis" for consideration as an original research article in Expert Systems with Applications.

This manuscript presents two contributions. The first is methodological: the Target-Integrity Protocol, a set of five CPU-cheap geometric checks (erosion survival, majority-class baseline IoU, connected-component geometry, target histograms, and cross-channel containment) that diagnose pathological polygon segmentation targets before GPU training begins. Applied to a plant disease dataset, the protocol identified and repaired a systematic one-pixel-outline rasterization bug in 635 lesioned mask targets, lifting test lesion IoU from 0.0761 to 0.5114 (6.7x after retraining; 2.7x under a frozen checkpoint diagnostic without weight changes). The protocol's core diagnostic — erosion survival — applies to any polygon-annotated segmentation project and runs in seconds on CPU.

The second contribution is application-level: CropGuard, a 2,508,638-parameter multi-task model (FasterNet-T0 + BiFPN-Lite) that jointly performs disease classification, lesion/leaf segmentation, analytic severity, and selective confidence filtering at 33.19 ms CPU inference and 3.10 MB INT8 size. We evaluate it through controlled replications (three random seeds), external baseline comparisons (seven single-task backbones), and sealed test sets of 140 lab and 79 field images.

We also report a pre-registered negative result: a 5-seed knowledge distillation protocol (EfficientNetV2-S teacher, tau=3.0, alpha=0.5) was formally REJECTED (mean gain +0.0025, 3/5 seeds positive, worst-case -0.0258, 95% bootstrap CI [-0.0146, +0.0179]). We explain this as the result of the student outranking its teacher (student baseline field Macro-F1 0.6457 vs teacher field Macro-F1 0.5976), suggesting that distilling from a weaker teacher adds noise rather than signal in resource-constrained edge settings.

This manuscript has not been published and is not under consideration for publication elsewhere. All authors have approved the manuscript and agree with its submission to Expert Systems with Applications.

Sincerely,
Harshal Nandeshwar (corresponding author)
on behalf of all authors

---

## Highlights (each <= 85 characters)

1. Five CPU-cheap checks diagnose broken polygon targets before GPU training
2. Fixing a rasterization bug lifts lesion IoU 6.7x (0.0761 to 0.5114) on test
3. 2.5M-parameter edge model: 33ms CPU, 3.10MB INT8, multi-task plant diagnosis
4. Pre-registered distillation REJECTED: weaker teacher adds noise, not signal
5. Protocol expected to generalize beyond plant pathology to any polygon dataset

---

## Author Contributions (CRediT Taxonomy)

- **Sakharam Kolpe:** Conceptualization, Methodology (protocol design), Formal Analysis, Writing — review & editing
- **Trupti Mohota:** Investigation, Formal Analysis, Writing — review & editing
- **Harshal Nandeshwar:** Conceptualization, Methodology (model architecture), Experiments (Kaggle GPU execution), Formal Analysis, Investigation, Visualization, Writing — original draft, Writing — review & editing, Supervision, Project administration
- **Deepa Yadav:** Resources (dataset curation), Validation, Formal Analysis (statistical analysis), Writing — review & editing
- **Ganraj Longadge:** Resources (edge deployment, hardware evaluation), Formal Analysis (deployment testing), Writing — review & editing, Funding acquisition

## Competing Interests

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work described in this manuscript.

## Generative AI Declaration

During preparation of this manuscript, the authors used the following AI-assisted tools:
- **Hermes Agent (Nous Research):** Used for paper structure reframing, LaTeX editing assistance, abstract and contribution rewriting, and submission package preparation. All outputs were reviewed, verified for factual accuracy against source artifacts, and edited by human authors.
- **Claude (Anthropic) / Antigravity coding agent:** Used for repository code writing, data pipeline development, and experimental result analysis. All code and numerical claims were verified against file-backed outputs and Kaggle kernel logs.
- No generative AI tool was used to write any part of the manuscript text that is presented as the authors' own reasoning, or to fabricate any results. All empirical numbers cited in the paper correspond to committed result files and Kaggle kernel outputs.

The authors accept full responsibility for the content of this manuscript, including for any use of AI-assistance described above.

---

## Suggested Reviewers

| Name | Institution | Expertise | Email |
|---|---|---|---|
| Sudeep Marwaha | Delhi Technological University / Frontiers in Plant Science | Plant disease classification, deep learning for agriculture | sudeep.m@dtu.ac.in |
| Nipun Batra | IIT Gandhinagar | Edge AI, computational sustainability, plant disease | nipun@iitgn.ac.in |
| Ayan Seal | University of Engineering & Management, Kolkata | Machine learning, edge inference, model compression | ayan.seal@uem.edu.in |
| Muhammad Bilal | National Taiwan University of Science and Technology | Precision agriculture, edge AI for food security | mbilal@faculty.ntust.edu.tw |
| Bharat Singh | Virginia Tech / Amazon | Computer vision, object detection, segmentation evaluation | bsingh@vt.edu |

## Reviewer Conflicts

| Name | Conflict (if declined) |
|---|---|
| S. Kolpe | None with all listed reviewers |
| T. Mohota | None with all listed reviewers |
| H. Nandeshwar | Co-author at G.H. Raisoni College — no conflict with suggested reviewers |
| D. Yadav | None with all listed reviewers |
| G. Longadge | None with all listed reviewers |
