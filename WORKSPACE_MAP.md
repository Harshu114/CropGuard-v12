# WORKSPACE MAP: CropGuard Research & Paper Repository

This document defines the top-level layout, directory responsibilities, and file placement rules for the CropGuard research workspace.

## Top-Level Layout

| Folder / Path | Purpose | Rule: New Files Go Here |
|---|---|---|
| `01_LIVE/CropGuard_Final/` | Core codebase, model architectures, training routines, mobile runtime, and model checkpoints. | Frozen structure — do not reorganize or move existing files. |
| `experiments/` | Active experimental investigations. | Every new experiment gets its own folder: `experiments/<name>/` containing `prereg.md`, `scripts/`, `results.json`, and `notes.md`. |
| `experiments/distill/` | Track 1 knowledge distillation experiment (teacher training, student distillation, validation). | All distillation scripts, configs, teacher/student logits, and evaluations. |
| `experiments/_archive/` | Completed, superseded, or abandoned experiments; legacy audit outputs; scratch runs. | Archive destination for old logs, temporary audit scripts, and intermediate runs. Never delete files. |
| `paper/` | Draft paper manuscript, bibliography, supplement, figures, and changelog. | Academic paper draft. **Strict rule: edit `paper/main.tex` only on git branch `paper-fixes`.** |
| `results/` | Verified numerical results and claim reconciliation manifests. | Canonical home of `RESULTS_FOR_PAPER.md` (single source of numbers) and `PAPER_FIXES.md`. |
| `docs/` | Pre-registration documents and dated amendments only. | Only committed, dated pre-registrations (`prereg_stage*.md`). |
| Root (`./`) | Workspace and repo root. | **Strict rule: Only `HANDOFF.md` and `PROGRESS.md` may live in the root.** |

## Rules for File Placement

1. **No Invented Numbers:** All claims must trace directly to a verified file in `results/RESULTS_FOR_PAPER.md` or a command execution artifact.
2. **Experiment Isolation:** New experiments must never pollute root or code directories; use isolated `experiments/<experiment_name>/`.
3. **Paper Edits Isolated to Branch:** All modifications to LaTeX manuscripts and tables occur strictly on git branch `paper-fixes`.
4. **No Deletions:** Finished or deprecated files must be archived into `experiments/_archive/`.
