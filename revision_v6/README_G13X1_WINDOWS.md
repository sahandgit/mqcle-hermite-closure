# G13-2D-CI Amendment A5.1 on Windows (S20261128-01)

Registration: `02_ALGORITHMS/G13CI_AMENDMENT_A5_1.md` (sha256 531efec7...).  Everything runs from `D:\Paper_SNN_MQCLE\revision_v6` in CMD
with the existing environment `.venv_reviewers`.  Nothing under `G13_2DCI_v1`, `G13_2DCI_A5`, `G13_2DCI_A6`, `REV1`, `src`, `scripts` or
`results\raw` is modified; all output goes to `13_PIPELINE_RESULTS\G13_2DCI_A5_1`.

0. First (minutes, no computation): `package_g13x.cmd` and `package_clcct.cmd` archive the finished A5 and A6 results.
1. `run_g13x1.cmd`
   - stage 0 verifies the registration, the A5.1, A5, G13 and REV1 code, the submitted code, the 68 G13 units, the A5 units and
     `results_g13x.json`, and the A6 table (about 1 min);
   - stage 1 runs the seven A5 self-tests (the slab solver against `Strang4D` and against the native-Windows unit `QS_base`) and seven
     A5.1 self-tests; among the latter, the new code must reproduce the A5 as-run numbers exactly and the corrected saved-grid values
     (about 5 min);
   - stage U runs `QX_y24` (~45 min), checks gate Y (max |S_y24 - S_y32| <= 1e-3), then runs `QX_448` (~18-24 h, peak ~5.6 GB).  Before
     each unit the free RAM must exceed the unit's estimate by 2 GB (about 7.8 GB free for `QX_448`; otherwise it waits 10 min, then stops
     with exit code 3);
   - stage A writes `SUMMARY_G13X1.md`, `results_g13x1.json`, `table_qcle_vs_qm_saved_grid.csv`, `table_methods_vs_qcle_a51.csv` and
     `table_a3_pbme_vs_qm_saved_grid.csv`.  Expected exit code 0.
2. `package_g13x1.cmd` writes `13_PIPELINE_RESULTS\G13_2DCI_A5_1\results_g13x1.zip` and prints its sha256.

Interruptions: Ctrl+C, a reboot or sleep stop the run; `run_g13x1.cmd` again resumes (finished units are never repeated; `QX_448`
restarts from its last verified checkpoint, written every 20 min).  To stop between units, create the file
`13_PIPELINE_RESULTS\G13_2DCI_A5_1\STOP`.  The `QX_448` checkpoint is 5.6 GB (about 12 GB of free disk while it is replaced).
Please keep the PC awake (no sleep on AC power) and close memory-heavy programs (browsers, IDEs) while `QX_448` runs.
Exit codes: 0 done; 2 verification or self-test failed (nothing ran); 3 stopped (STOP file, RAM, or a failed unit; see `logs`);
4 gate Y stopped the run before `QX_448` (see `gate_Y.json`); 1 error; 10/11 Python environment.
