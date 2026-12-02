# G13-2D-CI Amendment A5.1 — the registered time set, and a finer QCLE reference (S20261128-01)

Written on 2026-11-28 before any A5.1 code or unit, and after the A5 and A6 results (native Windows) were seen.  Researcher, 2026-11-28
11:17 Toronto: "Fix it and provide me the command to run it. I don't want to see any mistakes."  The registrations G13CI_REGISTRATION.md
(A1–A3), G13CI_AMENDMENT_A5.md and G13CI_AMENDMENT_A6.md, the frozen G13, REV1, A5 and A6 code, and every G13, REV1, A5 and A6 output stay
unchanged; nothing in them is relabelled.

## 0. Seen before this amendment (disclosed)
- A5 as run (13_PIPELINE_RESULTS/G13_2DCI_A5/SUMMARY_G13X.md; results_g13x.json sha256 5aff2b28...): t_c^ext = 1100; D1-ext 0.0459 →
  "QCLE fails: False"; QCLE-vs-QM categories A/B/U 119/28/1 (148 cells); methods vs R^ext in (121, 1100]: PBME 11/84/9/0, PF-PBME
  27/66/11/0, PF-CCT (A4) 40/0/17/21 (A/B/U/X).
- Defect.  The registered analysis times for QM, the QCLE, GH and PBME are the saved grid t = 11j, j = 1..100
  (G13CI_REGISTRATION.md, Amendment A3 item 5); A5 item 1 applies "the registered D1 rule".  The A5 analysis (g13x.analysis) evaluated
  D1-ext, the QCLE-vs-QM categories and PBME vs R^ext at the 37 analysis times of PF-PBME and PF-CCT instead.  The A3 analysis
  (g13ci_analysis) did the same in its category tables: D1-A3, the QCLE and GH tables coincide with the saved grid inside their ranges
  (t ≤ 121 and t ≤ 330), and only PBME vs QM differs.
- Post hoc on the saved grid (14_AUDIT/G13X_VERIFY, not registered): D1-ext 0.0553 at t = 638 (right-well population; |R^ext − QM|
  0.0571, u_Q^ext 1.7e-3), ≥ 0.05 also at t = 671 and 682; categories 214/170/16 (400 cells).
- Proxy convergence test (14_AUDIT/A5_PROXY_CONV, archive sha256 2c5844eb...; development, not evidence): the (x, P_x) Liouville part of
  this QCLE with the registered scheme, box, nodes and Δt, against an exact forward-characteristics reference.  The proxy reproduces the
  4-D boundary sentinels and grid differences within a factor of about 2.  True error of the right-well population on the 256×192 grid:
  ≤ 1.1e-3 to t = 550, 3.2e-3 at t = 638 (two-grid estimate 2.1e-3), 7.0e-3 at t = 1100 (two-grid 2.6e-3); on 448×336: 2.2e-4 at
  t = 638, ≤ 3.2e-3 at any time.  The uncertainty rule of item 3 was chosen on the proxy before any A5.1 unit existed.

## 1. Corrections (analysis only; no unit is rerun)
(a) D1-ext and (b) the QCLE-vs-QM categories of A5 item 1 on the saved grid t = 11j (j = 1..100) inside the window; PBME vs the QCLE
reference on the saved grid; PF-PBME and PF-CCT stay at their registered 37 analysis times.  (c) The A3 categories of PBME vs QM on the
saved grid.  Every as-run value stays on record and is reported beside the corrected one.

## 2. Units (box, initial state, T = 1100 and the saves every 11 a.u. as registered; the A5 solver g13x.StrangSlab unchanged)
QX_y24: 96×24×64×24, Δt 1 (y–P_y resolution check against QX_y32 of A5).  QX_448: 448×24×336×24, Δt 1.  Order: QX_y24, then QX_448.
Gate Y, before QX_448: g_y = max over the saved times and over p2, Re ρ12, Im ρ12, p_up and the right-well population of
|S_y24 − S_y32|.  If g_y > 1e-3 the run stops before QX_448 and g_y is reported; no other grid is run without a new decision.  Memory
gate and checkpoints as registered (H): before each unit the available RAM must exceed the estimated peak by 2 GB and the estimate must
not exceed 8 GB; checkpoints are sha256-verified; finished units are never repeated.

## 3. The reference R^448 and its uncertainty u_448
R^448 = S_448 (Δt 1).  At each saved time t_j:
- Δ_x = max(|S_448 − S_320|, |S_448 − S_256|)                       (x–P_x resolution; S_320, S_256: the A5 units at Δt 1);
- Δ_t = |R^ext − S_256(Δt 1)|, R^ext = (4 S_256(Δt 0.5) − S_256(Δt 1))/3   (the Δt = 1 error measured on the 256 grid; not subtracted);
- Δ_y = |S_y24 − S_y32| + |S_y32 − QS_base| + |QS_ry − QS_base|     (y–P_y 24→32→40→48, measured on the 96×64 x–P_x grid);
- u_448(t_j) = max over the saved times t_k with |k − j| ≤ 3 of (Δ_x + Δ_t + Δ_y)(t_k).
Window: t_c^448 = the largest saved t such that u_448(s) ≤ 5e-3 for p2, Re ρ12, Im ρ12 and p_up at every saved s ≤ t.  The boundary
sentinels of QX_448 are reported, not gated (as in A5).
Reasons, from the proxy (item 0): the plain difference |S_448 − S_320| left up to 1.9e-3 of the true error uncovered; the rule above left
none at t ≥ 300 and at most 3e-5 at any time.  The Δt error of the 256 grid exceeded that of the finest grid at 98–99 % of the saves,
by up to 4.7e-3, so it is used as a bound and never transferred as a correction.

## 4. Tests and reports (all reported whatever they show)
Primary for the revision: the A5.1 reference on [0, t_c^448].
(a) D1: max over saved t_j in (0, t_c^448] and over p2, Re ρ12, Im ρ12, p_up and right of (|R^448 − QM| − u_448 − u_QM) ≥ 0.05 with C3a
    (u_QM ≤ 1e-4 over the saved grid) ⇒ "QCLE fails".  The maximising time and observable and every save with a value ≥ 0.05 are listed.
(b) Categories of the QCLE vs QM on the saved grid in the window (EPS 0.005, z 1.96, u = u_448 + u_QM; A, B, U as registered).
(c) Methods vs R^448 at their registered times in (121, t_c^448]: PBME (saved grid), PF-PBME and PF-CCT with the A4 estimator (37 times;
    X where n_eff < 20), and PF-CCT of A6 (t = 242, 264, 286, 308, 330, 440, 550; values and s.e. from 13_PIPELINE_RESULTS/G13_2DCI_A6/
    table_clcct.csv, sha256 552b569b...); registered categories with u_448.
(d) Beside them: A5 as run; the A5 rule (R^ext, u_Q^ext, its window) on the saved grid, i.e. (a)–(c) with R^ext; the A3 PBME-vs-QM
    categories on the saved grid.
(e) Consistency: at every save inside both windows, |R^448 − R^ext| against u_448 + u_Q^ext (exceedances listed); on [0, 121],
    |R^448 − R^A3| against u_448 + u_Q^A3.  Reported, not gated.

## 5. Execution and acceptance before any unit
New code only: g13x1.py, g13x1_cli.py, tests/test_g13x1.py; configs/g13x1_v1.yaml (production) and configs/g13x1_v1_vmtest.yaml (VM
test: tiny grids, gate Y relaxed, marked as a test); run_g13x1.cmd, package_g13x1.cmd, README_G13X1_WINDOWS.md; output
13_PIPELINE_RESULTS/G13_2DCI_A5_1.  Native Windows for evidence; the cloud workspace and the Linux VM for tests only.
Stage 0 verifies this registration, the A5.1 code manifest, the A5, G13 and REV1 code manifests and their files, the submitted code, the
68 G13 units, the A5 units (win32, npz hashes, one code key), results_g13x.json and the A6 table.  Stage 1 runs the seven A5 self-tests
(the solver acceptance included) and the A5.1 self-tests; among the latter: the A5.1 code reproduces the A5 as-run D1-ext, categories and
method counts exactly from the A5 units, the post hoc saved-grid values of item 0, and the A3 PBME-vs-QM counts at the 37 times.
Estimates: QX_y24 about 45 min; QX_448 about 18–24 h, peak about 5.6 GB (about 7.8 GB of free RAM needed before it starts).
