# Revised numerical code and data

Publication snapshot prepared 2 December 2026 for the revised manuscript
"Exact Gaussian-Hermite closure of the mapping quantum-classical Liouville
equation". The numerical sources and saved scientific evidence retain their
original paths and bytes. The complete latest revised manuscript workspace
and final journal submission bundle are included under `04_MANUSCRIPT`.
See [manuscript versions, dependencies and build commands](MANUSCRIPT.md).
Installed environments, numerical ZIP duplicates and temporary validation
outputs remain outside the publication.

## Get the code and full datasets

Install Git and Git LFS, then clone with large-file checkout enabled:

```console
git lfs install
git clone https://github.com/sahandgit/mqcle-hermite-closure.git
cd mqcle-hermite-closure
git lfs pull
python -m venv .venv
```

Windows CMD:

```bat
.venv\Scripts\activate
python -m pip install -r revision_v6\publication\requirements.lock
python revision_v6\publication\reproduce.py verify
```

Linux/macOS use `source .venv/bin/activate` and the same Python commands with
forward slashes. Python 3.13 matches the recorded Windows environment;
Python 3.11 or later is required by the pinned numerical packages. Dependencies
are declared as package requirements; machine-specific installed environments
are not uploaded. Existing environments are not modified by these instructions.

The GitHub source ZIP can contain LFS pointers instead of data. `git lfs pull`
downloads the actual HDF5/NPZ files. Verification checks their full bytes,
not their pointer files. Several gigabytes of free disk space and download
bandwidth are required.

## Reproduce the revised numerical values and figures

From the repository root, run:

```console
python revision_v6/publication/reproduce.py all
```

This verifies the publication manifest, assembles the historical evidence
layout from the included files, reruns the unchanged numerical-value and
figure scripts, and compares every generated numerical macro with the saved
revised values. New results go to a uniquely named directory under
`revision_v6/publication/outputs/`; archived results and the local manuscript
workspace are not overwritten. It does not start new production simulations.

Individual actions are `verify`, `prepare`, `values`, and `figures`.
Use `--out /path/to/new-directory` to choose a fresh replay output directory.

## Contents and provenance

| Path | Purpose |
|---|---|
| `src/mqcle`, `scripts`, `configs` | Original Gaussian-Hermite, grid-QCLE, quantum and PBME kernels and reference pipeline |
| `results/raw` | Original archived reference records, including large field archives through Git LFS |
| `revision_v6/08_CODE/reviewer_pipeline` | PF-PBME, PF-CCT, phase orbits, conditional-line estimator, CI references and revision analyses |
| `revision_v6/08_CODE/rev4_ci_*` | Frozen dense-output and conditional-line kernels and analyses |
| `revision_v6/configs` | Model settings, frozen production protocols and code/reference manifests |
| `revision_v6/02_ALGORITHMS` | Registered protocols and mathematical documentation needed by the published pipeline |
| `revision_v6/13_PIPELINE_RESULTS` | Unpacked production units, result tables, metadata and retained scientific classifications |
| `revision_v6/27_TULLY_DAC_ALL_METHODS` | Extracted six-momentum series for every compared method, with checksums |
| `revision_v6/04_MANUSCRIPT/revised/scripts` | Numerical-value and figure-generation scripts from the revised workspace |
| `revision_v6/04_MANUSCRIPT/revised` | Complete latest authoring workspace, including all sources, PDFs, figures, tables, bibliography, response letter, alt text and historical build records |
| `revision_v6/04_MANUSCRIPT/submission_R1_FINAL_20261202` | Final journal upload PDFs, alt-text DOCX, title/abstract and self-contained LaTeX source ZIP with checksums |
| `revision_v6/04_MANUSCRIPT/submitted_src` | Four recovered original-source dependencies used to regenerate the marked revision |
| `revision_v6/publication/inputs/paper_values.tex` | Generated baseline numerical macros required by the revised value checks; no manuscript prose |
| `revision_v6/publication/MANIFEST.json` | SHA-256 index for this publication, including dependencies and data |

The original root `MANIFEST.sha256` is a historical full-project inventory
that also names unpublished local manuscript files. It is retained unchanged
in Git. Use this publication's manifest and verification command for a public
clone. Original per-study manifests and per-unit checksums are preserved.
Small VM/development duplicates and packaged ZIP copies are omitted; the
unpacked production evidence is included. No scientific failure is relabeled.

## Tests and new calculations

The publication checks are recorded in `VALIDATION.json`. The saved-evidence
replay reproduced all 365 revised numerical macros exactly and generated all
eight figure pairs (PDF and PNG). The independent Tully reproduction check
had a maximum discrepancy of 1.47e-14. These are software and reproducibility
checks; they do not change the archived scientific conclusions or establish
new evidence of CCT accuracy.

The original tests are available with `python -m pytest tests -q`.
Revision tests are in `revision_v6/08_CODE/reviewer_pipeline/tests`; set
`PYTHONPATH=revision_v6/08_CODE` to import that package. Recorded code
manifests remain authoritative for historical production runs.

For registered G12-G, G13-CI, A5/A6 and REV1-REV3 calculations, retain the
corresponding `revision_v6/README_*_WINDOWS.md`, configuration and launcher.
Those production workflows can take hours or days and may reuse saved units.
Do not equate a successful software check with scientific accuracy.

The two archived REV4 drivers contain their original cloud-only configuration
path. Their numerical source is preserved. A new portable launcher supplies
the included configuration in every worker without editing those kernels:

```console
python revision_v6/publication/run_rev4.py dense --plan-only
python revision_v6/publication/run_rev4.py conditional --plan-only
```

Remove `--plan-only` to perform the declared calculation in a fresh output
directory. Choose `--workers`, `--config`, and `--out` explicitly as needed;
`--resume` requires identical recorded sources and configuration. The dense
and conditional analysis scripts accept their input/evidence/output paths as
shown in their module documentation. The configuration paths are the only
portability adjustment; seeds, equations, integration rules and sample counts
are unchanged.
