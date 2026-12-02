# JCP Gaussian–Hermite closure revision — V6 / HG-CP-ABRT

**Current active plan: ONE algorithmic framework, not V5's independent T/F proposals.** The primary candidate is the **Hermite-Guided Closure-Preserving Adaptive Branch-and-Recombine Tree (HG-CP-ABRT)** with a **matrix-free local wave propagator** for noncommuting force channels and a **Hermite-spectral translation mode** where appropriate. V5 is retained solely as a historical archive (`12_ARCHIVE/V5_WORKING_CONTENT_SUPERSEDED.zip`); it is **not** the agent's plan.

## The two most important facts

1. **Established source result:** the mapping QCLE's physical Gaussian–Hermite sector is invariant and finite-dimensional. For two electronic states the 11 even Hermite coefficients are constrained to four independent real electronic-matrix components. This is already in the submitted manuscript; we do not rebrand it as a new computational acceleration.
2. **New research and evidence:** a noncommuting-force local, combined-Hermite matrix-free Chebyshev operator has been implemented and tested for an isolated two-dimensional force step. The *full adaptive mixed representation algorithm has not been implemented*. The dossier includes experimental limitations and reproducible numbers; no full-QCLE speedup or JCP acceptance is established.

## Read in this order

1. `05_MASTER_PROMPT.md` — binding instructions for the local coding/research agent.
2. `01_THEORY/NOTATION_AND_REPRESENTATION_POLICY.md` and `01_THEORY/EXACT_HERMITE_FORCE_STRUCTURE.md` — authoritative symbols and mathematical operator.
3. `02_ALGORITHMS/ARCHITECTURE_AND_DECISIONS.md`, `02_ALGORITHMS/LOCAL_WAVE_OPERATOR_AND_CERTIFICATES.md`, `02_ALGORITHMS/IMPLEMENTATION_SPECIFICATION.md` — new, single algorithm.
4. `02_ALGORITHMS/HG_CP_ABRT_Algorithm_Research_Dossier.pdf` — 16-page prior-formulation dossier and verified 2D isolated-force prototype; PDF is a research reference, **not** a claim that the full scheme is complete. The V6 markdown specification takes precedence where implementation details have been refined.
5. `01_THEORY/PROOF_STATUS_AND_OPEN_QUESTIONS.md`, `03_BENCHMARKS/VALIDATION_GATES.md`, and `04_MANUSCRIPT/REVISION_BLUEPRINT.md`.
6. `07_STATE/STATE.json`, `07_STATE/NEXT_ACTION.md` — exact next action and research-state truth.

## First run: tiny verified tests only

From the package directory in a local Python environment:

```powershell
python -m pip install -r 08_CODE/requirements.txt
python 08_CODE/verified_prototype/test_local_wave.py
python -m pytest 08_CODE/tests -q
python 06_LOCAL_EXECUTION/workflow.py continue
```

The existing workflow manager must be initialized **only on a verified physical local workstation** (`python 06_LOCAL_EXECUTION/workflow.py init --confirm-local`); a server or SSH machine is not a substitute. Run `--help` before actions. Do not run heavy 4D nuclear phase-space grids during startup.

## Research roadmap

**A** Reproduce original closure, physical 11→4 lifting/readout and the exact combined force symbol. **B** Verify matrix-free operator, graph-locality theorem, Chebyshev–Bessel bound and continuum spatial convergence. **C** Implement adaptive skew-adjoint DG/multiwavelet force coupling with conforming/coarse–fine interfaces and actual local error certificates. **D** Add Hermite-force-rank translation mode and conservative mode switching, with budgeted errors and no artificial mapping-sector leakage. **E** Test a 1D Tully regression, rank-2 frozen conical-intersection force, harmonic CI and only then the anharmonic multidimensional case. **F** Measure matched-error runtime/RAM/accuracy against the submitted Fourier–Strang matrix-QCLE reference. Write reviewer response and Results only from verified outcomes.

## Source and evidence boundaries

- `00_SOURCE/` contains immutable submitted work, original proposal package and reviewer decision. Do not modify these bytes. Deadline: **2026-12-06** (major revision decision); an extension may be requested if necessary but is not guaranteed.
- The exact combined Fourier force exponential is already used in the submitted supplement S6.4. Chebyshev matrix functions, adaptive PDE methods and branching have prior art. **Do not claim any of them alone as novel**. The proposed combination needs a differentiating, tested cost/accuracy advantage.
- A bare copied or a claimed derivation is not numerical evidence. All measured results must be tied to commands, parameters, hashes and convergence tables.
- No invented manuscript edits, simulation outcomes, scale-up, jobs or publications. Keep the submitted manuscript intact until experimental gates are passed.

## Package map

`01_THEORY` exact equations, limitations and proof gaps; `02_ALGORITHMS` algorithm and dossier; `03_BENCHMARKS` gates and measured-performance protocol; `04_MANUSCRIPT` conditional JCP revision; `05_MASTER_PROMPT.md` and `11_AGENT_CONTEXT` agent execution; `05_REVIEWER_RESPONSE` point-by-point matrix; `06_LOCAL_EXECUTION` host/resource safety; `07_STATE` audit-ready research ledger; `08_CODE` runnable kernels and tests; `09_NOVELTY` prior art; `10_DELIVERABLES` readiness; `12_ARCHIVE` frozen V5 working content.
