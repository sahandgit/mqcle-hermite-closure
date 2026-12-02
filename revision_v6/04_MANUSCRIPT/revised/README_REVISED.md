# Revised manuscript workspace (created 2026-12-01)

- Started from the submitted sources (`../submitted_src`, sha256 in `SHA256_submitted.txt`); the files in
  `D:\Paper_SNN_MQCLE\manuscript\` are never edited.
- Only change at creation: figure paths `../results/figures/X.pdf` -> `figures/X.pdf` (copies of the submitted figure PDFs).
  At creation the revised copy compiled to text identical to the submitted build (15 pages main, 25 pages SI).
- Build: `./build.sh` (XeLaTeX + REVTeX 4-2; main first, the SI reads the main .aux through xr).
  `./build.sh diff` also writes `mqcle_hermite_closure_marked.pdf` (latexdiff against the submitted main text).
- Plan and rules: `../REVISION_BLUEPRINT_V2.md`, `../CLAIM_POLICY.md`; reviewer text: `../../05_REVIEWER_RESPONSE/REVIEWER_COMMENTS_VERBATIM.md`.
- New numbers go into `paper_values_rev.tex` through scripts in `scripts/`; no typed numbers.

## Stage 2 (2026-12-02): figure-based results, PF-PBME vs PF-CCT everywhere, rewritten prose
- Main text = `mqcle_hermite_closure.tex` (preamble, abstract, back matter) + `\input{sections_s2/sec*.tex}`.
  The `sections_s2/*.tex` files are generated from `sections_s2/*.src` by `python3 scripts/assemble_s2.py sections_s2/*.src`,
  which copies equations/figures/tables marked `<<EQ:..>>`, `<<FIG:..>>`, `<<TAB:..>>` verbatim from
  `mqcle_hermite_closure_stage1.tex` and routes `Sec.~S<n>` through xr (`\ref{S-sec:S<n>}`). `sec1_intro.tex` is edited directly.
- Main and SI reference each other through xr (`S-` and `M-` prefixes); `build.sh` builds each twice, then the letter.
- `./build.sh diff`: `scripts/flatten_main.py` inlines the section files, latexdiff runs against the submitted main,
  `scripts/fix_marked.py` repairs table rules, `scripts/old_labels.py` gives deleted references their submitted numbers.
- Values: `scripts/rev_values.py --evidence <evidence_root>` (hash-checked inputs) -> `paper_values_rev.{tex,json}`, `tables/`.
- Figures: `scripts/fig_method.py`, `scripts/fig_ci_model.py`, `scripts/fig_ci_horizon.py` (cloud);
  `scripts/fig_tully_stage2.py` (device, writes the `*_s2.pdf` figures); provenance JSON next to each figure.
- Alt text: `node scripts/alt_text_docx.js` -> `alt_text_figures_tables.docx` (Figs. 1-8, Tables I-II).
- Stage-1 copies of replaced sources: `sections_s2/si/*_stage1.*`, `mqcle_hermite_closure_stage1.tex`.

## 2026-12-02 — title, alt text, upload set

- Title restored to the submitted title, "Exact Gaussian–Hermite closure of the mapping quantum–classical
  Liouville equation" (main text, SI, response letter, alt-text file); the letter no longer says the title was changed.
- Alt text (ED-3): every main-text figure and table now has an alt text of 25–50 words (AIP guidance), followed by
  the earlier detailed text as a "long description"; `scripts/alt_text_docx.js` asserts the word range.
- SI: alt text added under the captions of Table SIII, Fig. S1, Fig. S5 and Table SIX, so all 18 SI floats carry
  one.  Figs. S1 and S9 were taller than the page (end of caption and alt text cut off; "Float too large" in the
  log); they are now set at 0.74 and 0.72 of the text width.  No float of main text or SI is too large.
- Letter, ED-3 reply updated accordingly.
- `python3 scripts/make_submission.py OUTDIR` assembles the upload set (PDFs, alt-text .docx, single-file LaTeX
  source with SI cross-references frozen from `supplementary_material.aux`, bibliography inlined, flat figure
  names, zip, SHA256SUMS).  It compiles the flattened source with XeLaTeX (text must equal the author PDF) and
  pdfLaTeX (same page count), and refuses while `\authors{}` flags remain in the letter (`--draft` overrides).
- Reference gu2026 checked: J. Chem. Phys. 164, 074108 (2026), doi:10.1063/5.0316086.
- Author decisions (2026-12-02, 11:03): both `\authors{}` notes deleted.  R2-m2 reply now states that the original
  Fig. 2(b) caption was drafted with an AI tool, has been checked against the panel and corrected (now Fig. 3(b));
  AI statement (Sec. IV G) kept as written.  R2-m8: both symbols kept (\phi for the Gaussian in x, \varphi for the
  unit Gaussian in z); no renaming.  Final upload set: `../submission_R1_FINAL_20261202/`.
