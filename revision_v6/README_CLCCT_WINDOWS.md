# G13-2D-CI Amendment A6 (conditional-line PF-CCT) on Windows (S20261124-03)

Registration: `02_ALGORITHMS/G13CI_AMENDMENT_A6.md` (with A6.1 and A6.2).  Development study: `14_AUDIT/A6_LEAN/REPORT.md`.
Output: `13_PIPELINE_RESULTS\G13_2DCI_A6`; nothing else is modified.  It can run at the same time as `run_g13x.cmd` (A5).

1. `run_clcct.cmd`
   - stage 0 verifies the registration and code (about 1 min); stage 1 runs seven self-tests (about 1 min);
   - stage C runs the convergence units `CL_conv60` and `CL_conv120` in parallel (about 0.5-1 h) and fixes the quadrature (G2);
   - stage U runs `CL_b00`... (12 units of 4 draws x 4 phases if nv = 60, otherwise 8), two processes at a time (about 6-9 h);
   - stage A writes `SUMMARY_CLCCT.md`, `results_clcct.json` and `table_clcct.csv`.  If the A5 units already exist, the comparison with
     the extended QCLE reference is included; otherwise rerun `run_clcct.cmd` after A5 has finished (only stage A runs again).
2. `package_clcct.cmd` writes `results_clcct.zip` and prints its sha256.
Resumable at any point (finished lines and units are kept).  To stop between units: create `13_PIPELINE_RESULTS\G13_2DCI_A6\STOP`.
Exit codes: 0 done; 2 verification or self-test failed; 3 stopped or a unit failed (see `logs`); 1 error; 10/11 Python environment.
