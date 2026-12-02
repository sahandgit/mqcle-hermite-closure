# Reviewer pipeline — Windows quick start

1. Install Python 3.10 or newer (python.org installer with the `py` launcher). Internet access is needed once, for the
   pinned packages in `requirements.lock`.
2. In Command Prompt: `cd /d D:\Paper_SNN_MQCLE\revision_v6` then `run_reviewers.cmd`.
3. Outputs: `13_PIPELINE_RESULTS\REPORT.md`, `gate_summary.json`, `stage0_environment.json`, `stage1_selftests.json`,
   `tully_pilot\` (results.json, tully_figure.png, CSV, units\), logs in `13_PIPELINE_RESULTS\logs\pipeline.log`.
4. Exit codes: 0 all gates passed; 2 a registered gate failed (the pipeline stops advancing); 3 incomplete; 1 error.
5. Re-running resumes: completed units (npz + hash marker) are never recomputed or double-counted. Options:
   `run_reviewers.cmd --stages 0,1` (subset), `--max-seconds 3600` (time budget), `--worker 0/2` (split work).
Status (2026-11-16): stages 0–2 tested on the Linux VM only; stage 2 (Tully pilot) FAILS its registered gate, so stages
3–5 are not executed; stages 4–5 are not implemented. Native Windows execution has not been verified yet.

## G12-A diagnostic (S20261116-03, post-registered)
- **Smoke test: `run_g12a_smoke.cmd`.**
  - It recomputes a 4-trajectory CCT unit (P0 = 30, t = 1000) and a forward-jet/adjoint pair, then compares them with
    `configs\g12a_smoke_reference.json`, which was computed on the Linux VM.
  - Exit 0 = PASS. Result: `13_PIPELINE_RESULTS\g12a\smoke_win32.json`.
  - Native Windows validation stays **pending** until this has run in CMD.
- **Stage 2a: `run_reviewers.cmd --stages 0,1,2,2a`.**
  - It re-derives the G12-A analysis from `13_PIPELINE_RESULTS\g12a\units` (70 units, all present).
  - It reports the original G12 FAIL and the G12-A decision side by side, and exits with code 2 because the original
    gate FAIL is kept.
  - Stage 2a never starts stage 3.
- **Stage 3 (production).** Do not run it until the prerequisites in `02_ALGORITHMS\G12A_DIAGNOSIS_v1.md` §I are fixed
  and re-registered:
  - seed rule;
  - unit sizes (P10 units exceed 120 s at batch 120);
  - the R2 gate;
  - coherence-powered sample sizes.

## G12-D: Tully production and C6 diagnostic (S20261116-05)

Registered in `02_ALGORITHMS/G12D_PRODUCTION_REGISTRATION.md` (incl. amendment A1). All commands are run from
`D:\Paper_SNN_MQCLE\revision_v6` in a normal Command Prompt. No total runtime limit is imposed; one numerical thread
per worker process; workers = physical cores (capped by a RAM budget), at below-normal priority.

1. Smoke test (a few minutes; non-inferential; writes only `13_PIPELINE_RESULTS_SMOKE\`):

       run_reviewers.cmd --config configs\smoke_windows.yaml
       package_results.cmd --config configs\smoke_windows.yaml

   Expected: both exit with code 0; stage 0 reports `native_windows: true` and 0 code/reference mismatches; stage 3 reads
   `DIAGNOSTIC: smoke run (non-inferential): infrastructure checks PASS ...`.  At smoke size (16 trajectories per P0) the
   registered R2 population gate cannot resolve the crossing and final-time points and is reported, not used: a smoke
   run fails only on non-finite values, mixed code fingerprints, the step-size check (N1) or PBME consistency (|z| > 4).
2. Plan only (validation, worker plan, estimated CPU hours; runs nothing): `run_reviewers.cmd --dry-run`
3. Production (stages 0, 1, 3, 3c; N = 12,000 trajectories per P0 for P0 = 10, 20, 30, 40, 70, 100, plus the C6
   diagnostic; about 26 CPU-hours, roughly 7–9 hours on 4 cores): `run_reviewers.cmd`
   Optional: `--workers 3` keeps the PC responsive; `--max-ram-gb 6` caps memory; `--reserve-ram-gb 2` (default 1) leaves
   more free RAM untouched; `--normal-priority`.  Memory: a unit starts only if the estimated memory of all running units
   stays within the budget (min(50 % of RAM, available RAM - reserve)) and free RAM stays above the reserve; estimates start
   from a conservative model and are replaced by 1.3 x the measured peak once a unit of the same class has finished.  Every
   unit runs in a fresh worker process (Python >= 3.11), so memory cannot accumulate across units.  Close memory-heavy
   programs before a production run if fewer than about 2.5 GB are free.
4. Resume after Ctrl+C, a crash, a reboot or power loss: run the same command again (after Ctrl+C, a 'KeyboardInterrupt'
   traceback from a worker process that was just starting is harmless). Completed units are verified
   by SHA-256 and never recomputed; corrupt units are moved to `units\_quarantine` and recomputed. Graceful stop:
   create an empty file `13_PIPELINE_RESULTS\g12d_production\STOP` (or `...\g12d_c6\STOP`); delete it to resume.
5. Package for upload: `package_results.cmd` → `13_PIPELINE_RESULTS\packages\G12D_results_win32_<UTC>.zip` (+ a
   `_verification.json`); the analyses are re-run from the archive alone and must be identical.

Exit codes: 0 all executed gates PASS; 2 a gate FAILED (scientific outcome, not a crash); 3 incomplete (rerun to
resume); 4 validation failure (configuration, code or reference hashes, dependencies, concurrent run); 130
interrupted (rerun to resume); 1 unexpected error; 10/11 Python environment problem.

Outputs: `13_PIPELINE_RESULTS\g12d_production\` (`units\`, `progress.json`, `results.json`, `table.csv`,
`summary.md`, `production_figure.png`, `production_errors.png`, `seed_registry.json`, `logs\failures.jsonl`),
`13_PIPELINE_RESULTS\g12d_c6\` (`c6_results.json`, `c6_summary.md`, `c6_figure.png`), `REPORT.md`,
`gate_summary.json`, `logs\pipeline.log`, `logs\runs.jsonl`, `logs\history\` (earlier run records, never deleted).
The retained G12 pilot FAIL, the G12-A decision and the G12-C classifications are reported unchanged.
