# Latest revised manuscript and dependencies

The published version is the final first-revision submission of 2 December
2026. The existing `revised` workspace matches every file in the latest
`revised_i_20261202.tgz` archive. The final submission PDFs and alt-text DOCX
also match the workspace byte for byte. Earlier `revised_prev_*` directories
and superseded archives remain local.

The manuscript's data-availability statement names this repository:
<https://github.com/sahandgit/mqcle-hermite-closure>.

## Documents

The [final upload bundle](../04_MANUSCRIPT/submission_R1_FINAL_20261202)
contains the clean manuscript, supplementary material, marked manuscript,
response letter, alt text, title/abstract, self-contained main-text LaTeX
sources and source ZIP. Its original `SHA256SUMS.txt` covers all 16 payload
files. The PDFs contain 21, 48, 24 and 8 pages, respectively.

The [complete authoring workspace](../04_MANUSCRIPT/revised) includes every
existing file: LaTeX sections and their `.src` templates, bibliography and
`.bbl` files, value macros, figures, tables, scripts, alt text, comparison
sources, PDFs and historical build records. Four original-source files in
`../04_MANUSCRIPT/submitted_src` restore the dependency used by the optional
`build.sh diff` workflow. Their bytes come from the workspace's saved
`diff/oldbuild` inputs.

`MANUSCRIPT_MANIFEST.json` records the selected version and each manuscript
file's SHA-256 digest. `MANUSCRIPT_VALIDATION.json` records the checks and
isolated build results. The complete publication integrity command is:

```bat
python revision_v6\publication\reproduce.py verify
```

## Dependencies and Windows CMD build

Install Python 3.11 or later and a TeX distribution with `latexmk`, XeLaTeX,
BibTeX, REVTeX 4-2 and its bibliography styles. TeX Live 2026 was used for the
publication check. The source uses the standard graphics, math, TikZ, `xr`,
`fontspec`, `geometry`, `parskip`, color and URL packages, including the
historical `array` compatibility version requested by the supplement.
TeX Gyre Termes must be available to XeLaTeX. TeX Live's full installation
provides these files and fonts. The journal's flattened main-text source
also supports pdfLaTeX. Poppler's `pdftotext` and `pdfinfo` are used by the
original submission-packaging script.

From the repository root in Windows CMD:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r revision_v6\publication\requirements-manuscript.lock
python revision_v6\publication\build_manuscripts.py
```

The last command rebuilds all four PDFs in a fresh, timestamped folder under
`revision_v6/publication/outputs/`. It follows the main/supplement/main/
supplement/letter/marked order needed by the external references, checks
page counts and LaTeX diagnostics, and writes `BUILD_VALIDATION.json`.
Historical PDFs, sources and saved results are preserved. Use `--out` to
choose another new directory. Existing output directories are refused.

The archived `build.sh` remains available for Bash users. Its `diff` option
regenerates the marked source using `latexdiff`, Python and the included
original-source dependency. Run it in a separate working copy if you want to
preserve the frozen authoring workspace exactly.

## Optional alt-text regeneration

The final Word file is included and needs no additional software to download.
To regenerate it, install Node.js 22 or later (with npm), then run these
commands inside a separate copy of `revision_v6/04_MANUSCRIPT/revised`:

```bat
npx --yes pnpm@11.25.0 install --frozen-lockfile --ignore-scripts
node scripts\alt_text_docx.js
```

`package.json` pins `docx` 9.6.1, and `pnpm-lock.yaml` records its transitive
dependencies. The numerical and figure dependencies remain pinned in
`requirements.lock`; `requirements-manuscript.lock` additionally declares
the PDF reader used by the original build script.
