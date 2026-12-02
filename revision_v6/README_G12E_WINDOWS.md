# G12-E on native Windows — PF-CCT low-momentum study, integrator stability, decision analysis

Registration `02_ALGORITHMS/G12E_REGISTRATION.md` (amendment A1 included), derivation `02_ALGORITHMS/G12E_PF_DERIVATION.md`,
background `14_AUDIT/CCT_MECHANISM/REPORT.md` v2.  G12-D files, units and results are not modified.

## What the run computes
* **Stage E — PF-CCT production.** P0 = 10, 20, 30, 40, 70, 100 at the G12-D gate times, three PF shells
  n1* = 5/4, 3/2 (primary), 2 on common random numbers; N = 6,000 per shell at P10–P30, 3,000 at P40–P100; one h/h/2
  refinement unit per P0.
* **Stage S — integrator and long-time stability.** S1: forward PBME to 4T at P10/P20/P30 with grid steps 1, 1/2, 1/4 for
  the three PF shells and the exact (sign-optimal) density, 2,000 trajectories each: observed order, energy and Casimir drift,
  sensitivities, dwell times.  S2: CCT at T and 2T with h and h/2 (PF at P10/P20/P30, exact density at P20/P30).
* **Stage A — analysis.** Tail certificate; signed joint-region labels (I/W/E/U, X = not assessable) per cell; n1*-spread
  test; h consistency; stability verdicts; the registered interpretation D1/D2/D3; the same rules applied post hoc to the
  existing G12-D units (original labels shown unchanged); compilation of the archived QCLE cross-checks (problem 7).

## Steps
1. **Smoke test (about 5–10 min, non-inferential):**
   `run_g12e.cmd --config configs\g12e_smoke.yaml`
   Expect `stage 0 PASS`, `stage 1 PASS (8/8 tests)`, 6 units done, exit code 0, and a SUMMARY that starts with
   "SMOKE / TEST RUN".  The Python environment `.venv_reviewers` of G12-D is reused (created if missing).
2. **Production (estimated 82 CPU-h, about 20 h on 4 cores, calibrated on your G12-D run):**
   `run_g12e.cmd`
   Optional order: `run_g12e.cmd --stages 0,1,S,A` first (stability stage, about 3 h, with an interim analysis), then
   `run_g12e.cmd` for the rest.  Every run resumes; completed units are never recomputed.
   Stop with Ctrl+C (exit 130) or by creating `13_PIPELINE_RESULTS\g12e\STOP` (running units finish); rerun to resume.
   `run_g12e.cmd --dry-run` shows the plan and the estimated hours without running anything.
3. **Package:** `package_g12e.cmd` (production) or `package_g12e.cmd --config configs\g12e_smoke.yaml`; upload the zip
   whose path is printed.

## Outputs (`13_PIPELINE_RESULTS\g12e\`)
`SUMMARY_G12E.md` (decision tables), `results_g12e.json` (every number), `table_g12e.csv`, `fig_g12e_population_errors.png`,
`fig_g12e_stability.png`, `stage0_g12e.json`, `stage1_g12e_tests.json`, `logs\`, `units\`.

## Exit codes
0 analysis written, all units complete, infrastructure PASS (the scientific outcome is in SUMMARY_G12E.md and does not change
the code); 2 infrastructure or self-test FAILED; 3 incomplete (rerun to resume); 4 validation failure (hashes, registry,
configuration); 130 interrupted (rerun to resume); 1 error; 10/11 Python environment problem.

## Notes
The VM test run of this package is kept in `13_PIPELINE_RESULTS_G12E_VMTEST313` (Linux VM, Python 3.13 + numpy 2.4.0);
it is a test record, not evidence, and is never read by the Windows run.
