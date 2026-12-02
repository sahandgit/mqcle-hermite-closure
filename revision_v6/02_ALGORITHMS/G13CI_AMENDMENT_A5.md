# G13-2D-CI Amendment A5 — extended QCLE reference and dense PF-PBME (S20261124-03)

Written before any A5 code, unit or pilot.  Researcher, 2026-11-24 10:10 Toronto: "yes" to extending the QCLE reference to long times
(option 2); 10:11: "QCLE will fail due to the truncation in Moyal term" in the two-dimensional anharmonic model; long-time PF-PBME and
PF-CCT data requested.  Disclosed beforehand (S20261124-01/-02, cloud analysis of the verified units): the descriptive QCLE − QM table on
the under-resolved base grid (gaps of 0.01–0.03 after t ≈ 550, grid spreads of the same size), and the split of the existing grid
uncertainty (x–P_x refinement up to 1.3·10^-2 after t ≈ 550; y–P_y refinement ≤ 2.1·10^-5 at every time; time step ≤ 1.9·10^-3).
The registration G13CI_REGISTRATION.md (A1–A3), the frozen G13 code and every G13 and REV1 output stay unchanged.

## 1. Hypothesis and its tests (fixed before any data)
Researcher's expectation: the QCLE departs from exact QM at long times because of the truncated Moyal term.  By Theorem T1-2D the exact
partial-Wigner generator is L_QCLE − ħ²βx ∂³_{P_x} for this model, so a resolved QCLE − QM gap is attributable to that term alone.
Neither outcome is assumed.  Tests on the extended window [0, t_c^ext] of item 4:
(a) the registered D1 rule: max_k (|R^ext − QM| − u_Q^ext − u_QM) ≥ 0.05 ⇒ "QCLE fails";
(b) categories of QCLE vs QM at the analysis times (EPS = 0.005, z = 1.96, u = u_Q^ext + u_QM): B = QCLE deviates from exact QM beyond
    0.005; A = equivalent within 0.005; U = undetermined.  Both (a) and (b) are reported whatever they show.

## 2. Solver
The registered 4-D Strang splitting (D.2; g13ci_qcle.Strang4D), computed slab by slab so that no full-grid temporaries or precomputed
full-grid exponentials are held: the same splitting and phases, the same closed-form 2×2 exponentials (evaluated per slab at every step),
the same Nyquist zeroing and merged half-advections; observables accumulated per slab with the same definitions (sentinels included).
Acceptance before any production unit: (i) on small grids the slab solver reproduces Strang4D to ≤ 1e-12 (field and observables) after
≥ 20 steps; (ii) on the base grid Gf it reproduces the native-Windows unit QS_base at t = 11 and 22 to ≤ 1e-10.

## 3. Units (box, initial state, T = 1100 and saves every 11 a.u. as registered)
QX_y32: 96×32×64×32, Δt 1 (y–P_y resolution check against QS_base, 96×40×64×40); QX_256: 256×32×192×32, Δt 1; QX_320: 320×32×240×32,
Δt 1; QX_256h: 256×32×192×32, Δt 0.5.  Order: QX_y32, PFD, QX_256, QX_320, QX_256h.  Memory gate and checkpoints as registered (H):
available RAM ≥ estimated peak + 2 GB and estimate ≤ 8 GB before each unit; verified checkpoints; finished units never repeated.

## 4. Extended reference and window
R^ext = (4 S_256(Δt 0.5) − S_256(Δt 1))/3.  u_Q^ext = |S_320 − S_256| + |R^ext − S_256(Δt 0.5)| + |S_y32 − S_base| (the last term is the
y–P_y resolution change measured on the 96×64 pair).  t_c^ext = the largest saved time t such that u_Q^ext(s) ≤ 5e-3 for p2, Re ρ12,
Im ρ12 and p_up at every saved s ≤ t.  The boundary sentinels of S_256 and S_320 are reported, not gated: the A3 sentinel bound proved
far stricter than the measured grid error (on Gf it ended the window at 121, while the grid spread stayed ≤ 5e-3 until 176).
Consistency on [0, 121]: |R^ext − R^A3| reported against u_Q^ext + u_Q^A3.

## 5. Dense PF-PBME (PFD)
The registered PF draws (the generators of the PF units, spawn key (4, 4, b), b = 0..9) propagated again with output at every saved time
t = 11 j, j = 1..100, by the registered forward integrator; per-batch moments stored.  Acceptance: at the 37 analysis times the batch means
equal those of the PF units to ≤ 1e-12.  PF-CCT is not extended: it is uncertified from t = 440 (A4).

## 6. Analysis
D1-ext and the categories of item 1 on [0, t_c^ext]; PBME, PF-PBME and PF-CCT (A4 estimator; X where n_eff < 20) vs R^ext at the analysis
times in (121, t_c^ext] with u_Q^ext (registered categories); at every saved time, the attribution e_QM = (method − QCLE) + (QCLE − QM)
for PBME and PF-PBME.  The A3 and A4 results stay on record unchanged.

## 7. Execution
New code only (g13x.py, g13x_cli.py, tests/test_g13x.py; configs/g13x_v1*.yaml; run_g13x.cmd, package_g13x.cmd); native Windows for
evidence, the cloud workspace and the VM for tests.  Estimates before the pilot measurements: about 70 B per grid point; peak about 3.5 GB
(256 grid) and 5.5 GB (320 grid); about 33–40 h in total.
