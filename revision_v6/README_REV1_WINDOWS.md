# REV1 on Windows (S20261124-02)

Registration: `02_ALGORITHMS/REV1_REGISTRATION.md`.  Everything runs from `D:\Paper_SNN_MQCLE\revision_v6` in CMD with the existing
environment `.venv_reviewers` (created by `run_g13ci.cmd`).

1. `run_rev1.cmd` -- stage 0 verifies the registration, the code, the 68 G13 units, the Tully data and the submitted scripts; stage 1 runs
   six self-tests; then six tasks, in this order:
   - A4 (G13-2D-CI PF-CCT analysis correction);
   - FOC (focused PBME vs QCLE);
   - COST (cost table);
   - DT_CI (paired dt check, 2-D CI, about 25 min);
   - DT_P10 and DT_P20 (paired dt checks through the submitted `scripts\11c_pbme_timestep_convergence.py`, about 1 h together).
   Expected exit code 0.  The run resumes after Ctrl+C or a STOP file; finished tasks are never repeated.
2. `package_rev1.cmd` -- writes `13_PIPELINE_RESULTS\REV1\results_rev1.zip` and prints its sha256.

Nothing under `G13_2DCI_v1`, `27_TULLY_DAC_ALL_METHODS`, `results\raw`, `src` or `scripts` is modified; all output goes to
`13_PIPELINE_RESULTS\REV1`.  Exit codes: 0 done; 2 verification or self-test failed (nothing ran); 3 stopped; 1 error (see `logs`).
