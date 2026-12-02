# G13-2D-CI Amendment A5 on Windows (S20261124-03)

Registration: `02_ALGORITHMS/G13CI_AMENDMENT_A5.md` (sha256 fb530a54...).  Everything runs from `D:\Paper_SNN_MQCLE\revision_v6` in CMD
with the existing environment `.venv_reviewers`.  Nothing under `G13_2DCI_v1`, `REV1`, `src`, `scripts` or `results\raw` is modified;
all output goes to `13_PIPELINE_RESULTS\G13_2DCI_A5`.

1. `run_g13x.cmd`
   - stage 0 verifies the registration, the A5, G13 and REV1 code, the submitted code and the 68 G13 units (about 1 min);
   - stage 1 runs seven self-tests (about 3 min): among them the slab solver against the registered `Strang4D` on small grids
     (acceptance i, <= 1e-12) and against the native-Windows unit `QS_base` at t = 11 and 22 (acceptance ii, <= 1e-10);
   - stage U runs the units one at a time, in the registered order: `QX_y32` (~1 h), `PFD_b00`..`PFD_b09` (~15 min in total; each
     checks itself against its PF unit at the 37 analysis times), `QX_256` (~8 h, 3.4 GB), `QX_320` (~13 h, 5.1 GB), `QX_256h` (~16 h,
     3.4 GB).  About 39 h in total.  Before each unit the free RAM must exceed the unit's estimate by 2 GB (otherwise it waits 10 min,
     then stops with exit code 3);
   - stage A writes `SUMMARY_G13X.md`, `results_g13x.json`, `table_qcle_vs_qm.csv`, `table_methods_vs_qcle_ext.csv` and
     `series_attribution.csv`.  Expected exit code 0.
2. `package_g13x.cmd` writes `13_PIPELINE_RESULTS\G13_2DCI_A5\results_g13x.zip` and prints its sha256.

Interruptions: Ctrl+C, a reboot or sleep stop the run; `run_g13x.cmd` again resumes (finished units are never repeated; the grid
units restart from their last verified checkpoint, written every 20 min).  To stop between units, create the file
`13_PIPELINE_RESULTS\G13_2DCI_A5\STOP`.  The checkpoint of the 320 grid is 5 GB (about 10 GB of free disk while it is replaced).
Please keep the PC awake (no sleep on AC power) and avoid other memory-heavy programs while `QX_320` runs.
Exit codes: 0 done; 2 verification or self-test failed (nothing ran); 3 stopped (STOP file, RAM, or a failed unit; see `logs`);
1 error; 10/11 Python environment.
