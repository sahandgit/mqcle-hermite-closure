# REV2 on Windows (S20261130-01)

Registration: `02_ALGORITHMS/REV2_REGISTRATION.md` (sha256 f44bbb38...).  Everything runs from `D:\Paper_SNN_MQCLE\revision_v6` in CMD
with the existing environment `.venv_reviewers`.  Nothing under `G13_2DCI_v1`, `G13_2DCI_A5`, `G13_2DCI_A5_1`, `G13_2DCI_A6`, `REV1`,
`14_AUDIT`, `src`, `scripts` or `results\raw` is modified; all output goes to `13_PIPELINE_RESULTS\REV2`.

1. `run_rev2.cmd`
   - stage 0 verifies the registration, the REV2, G13, A5, A5.1, REV1 and G12-G code, the submitted code, the 68 G13 units, the A5 units
     `QX_256` and `QX_320`, and the development outputs in `14_AUDIT` that the H units reproduce (about 1 min);
   - stage 1 runs nine REV2 self-tests (the new code against the frozen solvers, resume from a checkpoint, the symbolic harmonic selection
     for the 2-D CI, the CI diagnostics against the development values, the analysis formulas) and the seven A5 solver self-tests
     (about 5-10 min);
   - stage U runs two slots at once: `PQX_256` (~6 h) then `PQX_320` (~14 h, peak ~5.3 GB), and alongside them the light units (closure
     bound, CI diagnostics, x-proxy, lean 1-D model, QM distributions; ~4 h in total).  A unit starts only when the free RAM exceeds its
     estimate by 2 GB and the estimates of the running units stay within 8 GB; otherwise it waits;
   - stage A writes `SUMMARY_REV2.md`, `results_rev2.json` and the tables `table_h_lean.csv`, `table_h_lfe.csv`, `table_h_llv.csv`,
     `table_l_closure_ci.csv`, `table_p_positivity.csv`.  Expected exit code 0, about 20 h after the start.
2. `package_rev2.cmd` writes `13_PIPELINE_RESULTS\REV2\results_rev2.zip` and prints its sha256.

Interruptions: Ctrl+C, a reboot or sleep stop the run; `run_rev2.cmd` again resumes (finished units are never repeated; a QCLE grid
restarts from its last verified checkpoint, written every 20 min).  To stop between units, create the file `13_PIPELINE_RESULTS\REV2\STOP`.
The `PQX_320` checkpoint is 5 GB (about 11 GB of free disk while it is replaced).  Please keep the PC awake (no sleep on AC power) and
close memory-heavy programs (browsers, IDEs) during the run.
Exit codes: 0 done; 2 verification or self-test failed (nothing ran); 3 stopped (STOP file, RAM, or a failed unit; see `logs`);
1 error; 10/11 Python environment.
