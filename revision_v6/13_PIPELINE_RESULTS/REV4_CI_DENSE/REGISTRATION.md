# REV4-CI-DENSE — denser output times for Fig. 7 (registered 2026-12-02 07:50 EST, before any result of this run was seen)

Purpose: the researcher asked for more PF-PBME and PF-CCT points in Fig. 7 after t ≈ 300 (conical-intersection model).
The registered G13 runs recorded PF-PBME and the PF-CCT orbits only every 11 a.u. up to t = 330 and then at 440, 550, ....

What is computed (nothing else):
- PF-PBME: the 10 registered G13 units PF_b00..09 (N = 10^5 each, master_seed 20261122, kind PF, batch b) re-run with output
  times 11, 22, ..., 495 and 440.
- PF-CCT orbits: the 40 registered units PQ_b00..39 (B = 25 quarter-turn orbits each, h = 1, kind PQ) re-run with output
  times 330, 341, ..., 495.
- Frozen code: g13ci.py, g13ci_model.py, g13ci_drivers.py, pf.py, cct.py, sensitivities.py, trajectories.py, mapping.py with the
  sha256 of configs/g13ci_v1_code_manifest.json (verified identical before the run); configuration configs/g13ci_v1.yaml
  (65b9c1ca...).  Driver: 08_CODE/rev4_ci_dense.py; analysis: 08_CODE/rev4_ci_dense_analysis.py (A4 estimator of rev1.py:
  PF-PBME mean + mean orbit correction, Kish size of the orbit corrections, certification n_eff >= 20).
- Run in the cloud container (Linux, 2 processes), not on the workstation; the trajectories do not depend on the output list
  (integer time grid, h = 1), so values at shared times must reproduce the registered workstation values.

Acceptance (all must hold, else the run is discarded):
1. PF-PBME at the 93 shared (time, observable) cells (t = 11..330 and 440): |Δ value| <= 1e-10 and relative |Δ se| <= 1e-8.
2. PF-CCT at t = 330 and 440 (6 cells): |Δ value| <= 1e-10, relative |Δ se| and |Δ n_eff| <= 1e-8.
Use: only certified PF-CCT orbit estimates (n_eff >= 20) are shown; uncertified ones are reported, not plotted.  The registered
summary statistics (Table II, categories over 121 < t <= 440 at the registered times) are not changed by this run; the new
certified estimates are assessed against R_448 with the same rule and reported separately.

## Part 2 (registered 2026-12-02 08:45 EST, after part 1 and before any result of part 2 was seen)
Part 1 showed that the orbit estimates stay certified only up to t = 374 (Re, Im) and 396 (rho22).  To show PF-CCT after that time,
the conditional-line estimator of Amendment A6 (clcct.py, sha256 262327df..., identical to configs/clcct_code_manifest.json) is
evaluated at t = 418, 440, 462, 484 on units CL_b00..CL_b05 of the registered A6 design (master_seed 20261122, kind_id 7, 4 draws x
4 quarter-turn phases, nv = 60, rho = 2.0, A6 outlier rule), i.e. half of the 12 registered units, with the PF-PBME mean from part 1.
Driver 08_CODE/rev4_ci_cond.py; analysis 08_CODE/rev4_ci_cond_analysis.py (the stage-A estimator of clcct_cli.py: cross-fitted
control variate, folds by unit parity).  Checks: (i) the draws equal those of the registered units; (ii) the per-line corrections at
t = 440 agree with the registered lines of the same draws to within 1e-3 (they differ only through the node placement, which depends
on the time list); (iii) the 6-unit estimate at t = 440 is consistent with the registered 12-unit estimate (|z| <= 1.96).
Use: the points at 418, 462 and 484 are added to Fig. 7; at 440 the registered 12-unit estimate is shown.  They are not added to any
registered table or count.
