# G13-2D-CI v1 — Windows run instructions

Benchmark: two-dimensional anharmonic double-well conical intersection (registration `02_ALGORITHMS/G13CI_REGISTRATION.md`,
derivation `02_ALGORITHMS/G13CI_DERIVATION.md`).  It replaces the superseded one-dimensional G13-DW package: do not run `run_g13dw.cmd`.
Methods: 2-D quantum split operator, 4-D Strang QCLE, 4-D Gauss–Hermite (RK4), projected PBME, PF-PBME / PF-CCT.

## Steps (CMD, in the `revision_v6` folder)
1. Close memory-heavy applications.  Check: `run_g13ci.cmd --dry-run` prints the available RAM and the plan (hours, peak GB per kind).
2. Smoke test (minutes, non-inferential, separate folder): `run_g13ci.cmd --config configs\g13ci_v1_smoke.yaml`  → exit code 0.
3. Production: `run_g13ci.cmd` (writes `13_PIPELINE_RESULTS\G13_2DCI_v1`).
4. Afterwards: `package_g13ci.cmd` and upload the zip it names.

## What the runner does
- Stage 0: environment record, registration hash, submitted-code hash (`../src` unchanged), frozen code manifest.  Stage 1: the
  symbolic and numerical self-tests (cached).  Stage U: units one at a time (each in its own Python process; FFTs use 2 threads).
  Stage A: gates, decisions, `SUMMARY_G13CI.md`, `table_g13ci.csv`, `fig_g13ci.png`, `results_g13ci.json`.
- Memory gate: before every unit, available RAM (`psutil.virtual_memory().available`; if psutil is missing, the identical Windows
  `GlobalMemoryStatusEx` value) must be at least the unit's estimated peak + 2 GB, and no estimate may exceed 8 GB.  Otherwise the run
  waits up to 10 minutes and then stops with exit code 3: free memory and rerun.
- Resume: finished units (npz + json with its sha256) are never repeated.  Long grid units (QCLE, Gauss–Hermite) write a verified
  checkpoint (state file + sidecar with its sha256) about every 20 minutes and continue from it after an interruption; a checkpoint that
  fails verification is renamed `.bad…` (kept) and that unit restarts.  The superseded state file of a finished unit is removed; its
  sidecar is kept as `.done`.
- Stop: Ctrl+C, or create the file `13_PIPELINE_RESULTS\G13_2DCI_v1\STOP` (the running unit finishes first; delete STOP to resume).
- Exit codes: 0 analysis written; 2 infrastructure/self-test failure; 3 incomplete (rerun to resume); 1 error; 10/11 Python environment.

The wall-time figures printed by the plan are estimates from cloud benchmarks; nothing is extrapolated in the analysis — missing units
are listed as missing.
