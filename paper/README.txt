CROPGUARD - JOURNAL MANUSCRIPT, SINGLE-FILE OVERLEAF BUILD
==========================================================

WHAT TO DO IN OVERLEAF
  1. New project -> Upload project -> choose this ZIP.
  2. Menu -> Main document   ->  main.tex
  3. Menu -> Compiler        ->  pdfLaTeX
  4. Menu -> TeX Live version -> 2023 or 2024 (2021 also works)
  5. Recompile. Expect 28 pages, no errors.

The supplement is a SEPARATE Overleaf project (it has its own document class
run). Create a second project, upload the ZIP again, and set Main document to
supplement.tex. It is self-contained: no "../" paths, no \input of other files.
Expect 9 pages.

FILES
  main.tex          the whole paper, one file, no \input anywhere
  supplement.tex    the whole supplement, one file, no \input anywhere
  references.bib    bibliography (BibTeX runs automatically)
  figures/          13 vector/raster figures
  images/           training-curve figure

WHY THE EARLIER ZIP FAILED
  The multi-folder version relied on \input{sections/...} and, in the
  supplement, on parent-relative paths (../sections/tables/...). Overleaf's
  import can flatten or rename folders, which breaks those paths. The ledger
  table also used \path{...}, which is fragile inside a longtable cell. Both
  are gone here: everything is inlined, and \path{...} is routed through a
  robust macro built on \nolinkurl, which breaks long file paths at slashes.

VERIFIED LOCALLY
  pdflatex -> bibtex -> pdflatex -> pdflatex  (the exact sequence Overleaf uses)
  main.tex         28 pages, 0 errors, 0 undefined references, 0 overfull boxes
  supplement.tex      9 pages, 0 errors, 0 undefined references, 0 overfull boxes
  (verified by extracting this ZIP into an empty directory and running the
   sequence above, not by compiling in place)
  125/125 reported values verified against the project's JSON artifacts.

IF OVERLEAF STILL SHOWS AN ERROR
  Send me the first line beginning with "!" in the log, plus which file it
  points at. The usual remaining causes are a wrong main document selection or
  a TeX Live version that lacks a package; the preamble only uses standard TeX
  Live packages (IEEEtran, natbib, cleveref, booktabs, algorithmicx, tikz,
  caption, enumitem, longtable, microtype).
