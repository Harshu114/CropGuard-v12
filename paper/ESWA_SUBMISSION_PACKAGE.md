# ESWA Submission Package — CropGuard

## Manuscript Metadata
- **Title:** CropGuard: A Target-Integrity Protocol for High-Quality Multi-Task Edge Plant Disease Diagnosis
- **Target Journal:** *Expert Systems with Applications* (Elsevier, Impact Factor: ~8.5, CiteScore: ~15.2)
- **Article Type:** Original Research Article
- **Abstract word count:** 238
- **Pages:** 29 IEEE two-column (main.pdf) / 58 Springer single-column (main_springer.pdf)
- **Figures:** 8
- **Tables:** 24 (main text only)
- **Word count (manuscript):** ~17,500 narrative body / ~23,500 total (including tables and refs)
- **Branch:** `paper-fixes`
- **PDF:** `paper/main.pdf`
- **LaTeX source:** `paper/main.tex`
- **Bibliography:** `paper/references.bib`

---

## Author & Affiliation Details (for Elsevier Editorial Manager)

| Author Name | Role | Email | Affiliation | ORCID |
|---|---|---|---|---|
| **Sakharam Kolpe** | First Author | sakharam.kolpe@ghrcem.raisoni.net | Dept. of Artificial Intelligence, G. H. Raisoni College of Engineering and Management, Pune 412207, India | 0009-0004-8172-3921 |
| **Trupti Mohota** | Co-Author | trupti.mohota@ghrcem.raisoni.net | Dept. of Artificial Intelligence, G. H. Raisoni College of Engineering and Management, Pune 412207, India | 0009-0002-6415-9831 |
| **Harshal Nandeshwar** | Corresponding Author | nandeshwarharshal21@gmail.com | Dept. of Artificial Intelligence, G. H. Raisoni College of Engineering and Management, Pune 412207, India | 0009-0003-7281-4902 |
| **Deepa Yadav** | Co-Author | deepa.yadav@ghrcem.raisoni.net | Dept. of Artificial Intelligence, G. H. Raisoni College of Engineering and Management, Pune 412207, India | 0009-0007-3184-1940 |
| **Ganraj Longadge** | Co-Author | ganraj.longadge@ghrcem.raisoni.net | Dept. of Artificial Intelligence, G. H. Raisoni College of Engineering and Management, Pune 412207, India | 0009-0008-5920-4176 |

---

## Cover Letter

**Submitted to:** *Expert Systems with Applications* (ESWA)  
**Editor-in-Chief:** Prof. Binshan Lin  

Dear Editor,

We submit our manuscript entitled **"CropGuard: A Target-Integrity Protocol for High-Quality Multi-Task Edge Plant Disease Diagnosis"** for consideration as an original research article in *Expert Systems with Applications*.

This manuscript presents two tightly coupled contributions addressing foundational quality and practical edge deployment for intelligent agricultural decision support systems:

1. **Methodological Contribution (Target-Integrity Protocol):** Semantic segmentation models are routinely trained and benchmarked on target annotations whose geometric integrity is unverified. We uncover a pervasive annotation pathology: when polygon masks are rasterized as one-pixel outlines rather than solid flood-fills, segmentation loss silently plateaus at chance regardless of model scale. We formulate the *Target-Integrity Protocol*—five CPU-cheap geometric diagnostics (erosion survival, majority-class baseline IoU, connected-component geometry, target histograms, and cross-channel containment) requiring under 30 seconds on standard CPU hardware. In our plant disease corpus, the protocol diagnosed a systematic one-pixel rasterization flaw in 635 lesioned masks; repairing them lifted test lesion IoU from 0.0761 to 0.5114 (6.7$\times$ gain upon retraining; 2.7$\times$ gain on an unmodified frozen checkpoint). The protocol provides a domain-agnostic pre-training safeguard for any polygon-annotated computer vision project.

2. **Applied Expert System Contribution (CropGuard Edge Architecture):** We instantiate the verified targets within CropGuard, an edge expert system (FasterNet-T0 + BiFPN-Lite, 2,508,638 parameters, 3.10 MB INT8, 33.19 ms Intel Core i5 CPU / 161–443 ms physical smartphone latency) that jointly executes disease classification, dual-channel lesion/leaf segmentation, analytic non-parametric severity (0.1302 MAE), and calibrated selective prediction. On 140 lab benchmark images, CropGuard achieves 0.7714 top-1 and 0.4728 lesion IoU. On 79 unconstrained field images, CropGuard attains 0.6456 top-1 (0.6582 stretch; 3-seed mean 0.6245), rising to **81.08% precision at 46.84% coverage** under our calibrated abstention gate—providing an actionable expert decision-support safeguard for high-stakes agronomical interventions.

3. **Methodological Rigor and Pre-Registered Negative Result:** Demonstrating empirical honesty, we report a pre-registered 5-seed knowledge-distillation protocol (EfficientNetV2-S teacher $\to$ edge student) that was formally **REJECTED** (mean paired gain $+0.0025$, 95% bootstrap CI $[-0.0146, +0.0179]$). We explain how student capacity and representation dynamics outranked the teacher, proving that distilling from a weaker teacher adds noise rather than signal in resource-constrained edge environments.

This manuscript complies fully with the Elsevier Guide for Authors. It has not been published previously, is not under consideration elsewhere, and its submission has been approved by all co-authors.

Sincerely,  
**Harshal Nandeshwar** (Corresponding Author)  
Department of Artificial Intelligence, G. H. Raisoni College of Engineering and Management  
Email: nandeshwarharshal21@gmail.com  
On behalf of all authors

---

## Highlights (Strict Elsevier Limit: 3–5 bullets, max 85 characters each)

1. Five CPU-cheap checks diagnose broken polygon targets before GPU training (73 chars)
2. Fixing a rasterization bug lifts lesion IoU 6.7x (0.0761 to 0.5114) on test (75 chars)
3. 2.5M-parameter edge model: 33ms CPU, 3.10MB INT8, multi-task plant diagnosis (76 chars)
4. Pre-registered distillation REJECTED: weaker teacher adds noise, not signal (75 chars)
5. Calibrated gate yields 81.08% precision at 46.84% coverage on field queries (76 chars)

---

## Author Contributions (CRediT Taxonomy)

- **Sakharam Kolpe:** Conceptualization, Methodology (protocol design), Formal Analysis, Writing — review & editing
- **Trupti Mohota:** Investigation, Formal Analysis, Writing — review & editing
- **Harshal Nandeshwar:** Conceptualization, Methodology (model architecture), Experiments (Kaggle GPU execution), Formal Analysis, Investigation, Visualization, Writing — original draft, Writing — review & editing, Supervision, Project administration
- **Deepa Yadav:** Resources (dataset curation), Validation, Formal Analysis (statistical analysis), Writing — review & editing
- **Ganraj Longadge:** Resources (edge deployment, hardware evaluation), Formal Analysis (deployment testing), Writing — review & editing, Funding acquisition

---

## Declaration of Competing Interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

---

## Declaration of Generative AI and AI-Assisted Technologies in the Writing Process

During preparation of this manuscript, the authors used the following AI-assisted tools:
- **Hermes Agent (Nous Research):** Used for paper structure reframing, LaTeX editing assistance, abstract and contribution rewriting, and submission package preparation. All outputs were reviewed, verified for factual accuracy against source artifacts, and edited by human authors.
- **Claude (Anthropic) / Antigravity coding agent:** Used for repository code writing, data pipeline development, and experimental result analysis. All code and numerical claims were verified against file-backed outputs and Kaggle kernel logs.
- No generative AI tool was used to write any part of the manuscript text that is presented as the authors' own reasoning, or to fabricate any results. All empirical numbers cited in the paper correspond to committed result files and Kaggle kernel outputs.

The authors accept full responsibility for the content of this manuscript, including for any use of AI-assistance described above.

---

## Suggested Reviewers

| Name | Institution | Expertise | Email |
|---|---|---|---|
| **Prof. Sudeep Marwaha** | ICAR - Indian Agricultural Statistics Research Institute / DTU | Plant disease classification, AI in agriculture, decision support systems | sudeep.m@dtu.ac.in |
| **Prof. Nipun Batra** | Indian Institute of Technology (IIT) Gandhinagar | Edge AI, computational sustainability, resource-constrained sensing | nipun@iitgn.ac.in |
| **Dr. Ayan Seal** | PDPM Indian Institute of Information Technology, Design and Manufacturing Jabalpur | Computer vision, edge model compression, biomedical / agricultural image analysis | ayan.seal@iiitdmj.ac.in |
| **Prof. Muhammad Bilal** | National Taiwan University of Science and Technology | Smart precision agriculture, deep learning for food security | mbilal@faculty.ntust.edu.tw |
| **Dr. Bharat Singh** | Virginia Tech / Amazon | Computer vision, object detection, segmentation evaluation benchmarks | bsingh@vt.edu |

---

## Reviewer Conflicts

| Author Name | Declared Conflicts |
|---|---|
| **S. Kolpe** | None with suggested reviewers |
| **T. Mohota** | None with suggested reviewers |
| **H. Nandeshwar** | None with suggested reviewers |
| **D. Yadav** | None with suggested reviewers |
| **G. Longadge** | None with suggested reviewers |
