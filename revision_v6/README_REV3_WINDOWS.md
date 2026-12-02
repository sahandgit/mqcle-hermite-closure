# REV3 on Windows (S20261201-01)

Registration: `02_ALGORITHMS/REV3_REGISTRATION.md` with Amendment A1 (sha256 96d1819d...).  Everything runs from `D:\Paper_SNN_MQCLE\revision_v6` in CMD with
the existing environment `.venv_reviewers`.  Nothing under `src`, `scripts`, `results`, `27_TULLY_DAC_ALL_METHODS`, `G13_2DCI_v1`, `REV1`,
`REV2` or `14_AUDIT` is modified; all output goes to `13_PIPELINE_RESULTS\REV3`.

1. `run_rev3.cmd`
   - stage 0 verifies the registration, the REV3, G13 and REV1 code, the submitted code and scripts 11, 11c and 20, the archived records
     used (`results\raw`), the `27_TULLY_DAC_ALL_METHODS` files and the 68 G13 units (about 1 min);
   - stage 1 runs eight REV3 self-tests: the new P10 driver against the unchanged scripts 11 and 20 (identical outputs), the tangent map,
     the archived records, a script-11c smoke run, the A1 paired check against 11c at P0 = 30 (identical), the reproduction fields on
     the archived P10 records, and the analysis formulas (about 1-2 min);
   - stage U runs four units at once, longest first: the P0 = 10 projected PBME at dt = 0.5, 0.25, 0.125 (6 chunks of 200 000 each, the
     paper's seeds), the P0 = 10 focused PBME at the same steps (4 slices each), the script-11c time-step checks at P0 = 30, 40, 100 and the same paired check at P0 = 70 to T = 857.5 (Amendment A1),
     the reference records, and the six sensitivity units.  A unit starts only when the free RAM exceeds its estimate by 2 GB and the
     running estimates stay within 8 GB.  The longest units (dt = 0.125 chunks) take about 5 h each; the whole run about 15-20 h;
   - stage A writes `SUMMARY_REV3.md`, `results_rev3.json`, the tables, the series `pbme_projected_P010_d*.csv` and
     `pbme_focused_P010_d*.csv`, and `fig_sens_rev3.png`.  Expected exit code 0.
2. `package_rev3.cmd` writes `13_PIPELINE_RESULTS\REV3\results_rev3.zip` and prints its sha256.

The four slots keep all four cores busy; the PC will be slow for other work during the run.  Interruptions: Ctrl+C, a reboot or sleep
stop the run; `run_rev3.cmd` again resumes (finished units are never repeated; an interrupted unit restarts from its beginning).  To stop
between units, create `13_PIPELINE_RESULTS\REV3\STOP`.  Please keep the PC awake (no sleep on AC power).
Exit codes: 0 done; 2 verification or self-test failed (nothing ran); 3 stopped (STOP file, RAM, or a failed unit; see `logs`);
1 error; 10/11 Python environment.
