# G13-2D-CI registration — two-dimensional anharmonic double-well conical intersection (S20261122-04)

Written before any G13-2D-CI solver code, pilot or unit.  Researcher directive 2026-11-22 13:18 Toronto ("Mandatory model replacement
— G13"): replace the one-dimensional G13-DW model (superseded, preserved; 02_ALGORITHMS/G13DW_SUPERSEDED.md) by the model of section A;
update all five principal methods; new versioned configuration and output directory; verify genuinely two-dimensional dynamics; cheap
tests before any Windows run; benchmark scope = Tully dual avoided crossing + this model, no other benchmark Hamiltonian.  Researcher
answers (same day): displaced launch y0 = 2σ_y; RAM budget 8 GB (10 GB only after measured headroom); wall-clock target 96 h, ≤ 120 h
if justified by convergence; solvers sequential; verified checkpoints; restart resumes without duplicated work.

## A. Model (researcher-fixed; ħ = 1, atomic units)
H = [(P_x² + P_y²)/2M + β(x² − a²)² + ½Mω_y²y²] I₂ + κxσ_z + λyσ_x.
Diabatic V11,22 = V0 ± κx, V12 = λy (V0 = β(x² − a²)² + ½Mω_y²y²); adiabatic V0 ± (κ²x² + λ²y²)^{1/2}; conical intersection at (0, 0),
the barrier top of the double well.  ∂_x h = κσ_z, ∂_y h = λσ_x, [∂_x h, ∂_y h] = 2iκλσ_y ≠ 0.
Theorem T1-2D (G13CI_DERIVATION.md §1; sympy-exact, tests/test_g13ci_symbolic.py, 4/4): exact partial-Wigner generator
= L_QCLE − (ħ²/24)Σ V_{,jkl} ∂³_{P_jP_kP_l} = L_QCLE − ħ²βx ∂³_{P_x}; noncommuting linear forces add no non-QCLE term; harmonic x
(verification control only, stage-1 tests, never a benchmark): QCLE exact.
Symmetry Π = σ_z ⊗ (y → −y), [H, Π] = 0: a launch with y0 = P_y0 = 0 keeps ρ12 ≡ 0 and ⟨y⟩ ≡ 0; hence the displaced launch (C).

## B. Parameters (design rules; the pilot of section E chooses b_w and ε)
M = 2000; well frequency ω_x = (8βa²/M)^{1/2} = 0.02; barrier V‡ = βa⁴ = b_w ω_x, so a = (8V‡/(Mω_x²))^{1/2}, β = V‡/a⁴;
ω_y = ω_x/2; tilt κ = τω_x/a with τ = 0.5; σ_y = (2Mω_y)^{−1/2}; y0 = 2σ_y;
λ from the Landau–Zener design rule on the seam x = 0 at |y| = y0: exp(−πλ²y0²/(vκ)) = ½, v = (2εV‡/M)^{1/2}, i.e.
λ = [ln 2 · vκ/(πy0²)]^{1/2} (a design rule, not a prediction).  Pilot grid: b_w ∈ {1, 2}, ε ∈ {0.25, 0.5, 1.0} (6 sets, this order).

## C. Initial state and run length
Diabat 1, product Gaussian ψ(x)χ(y): x0 = donor minimum (x < 0) of V0(x) + κx, σ_x = (2Mω_0)^{−1/2}, ω_0 = (V''(x0)/M)^{1/2};
P_x0 > 0 from ⟨P_x²/2M + β(x² − a²)² + κx⟩ = (1 + ε)V‡ (Gauss–Hermite quadrature); χ: σ_y, centre y0 = 2σ_y, P_y0 = 0.
T = 2 T_cl, T_cl = period of the classical x-orbit on V0(x) + κx with energy E = (1 + ε)V‡ (4 passages of x = 0), rounded up to a
multiple of 100 a.u.  Saved times: n_out = 100 equal intervals; analysis times t_k = kT/10.

## D. Methods (all genuinely 2-D; ../src read-only and unchanged)
1. QM: 2-D split-operator Schrödinger (new revision code, standard Strang kinetic/potential splitting, exact 2×2 potential
   exponential).  2. QCLE: Strang splitting on the 4-D grid (x, y, P_x, P_y) mirroring the submitted 1-D StrangPropagator term by term
   (new code; the force step uses the exact exponential of the anticommutator with k_x∂_xH + k_y∂_yH, so the noncommuting forces are
   not split).  3. GH: Gaussian–Hermite coefficient propagation on the same 4-D grid, L_H = −Σ_j(P_j/M)D_{R_j} + R(x, y) +
   Σ_j G_j(x, y)D_{P_j}, with the submitted mode algebra (active_modes K = 2 even, rotation_matrix, force_matrix per force component,
   physical frame) and the submitted integrators (Krylov–Arnoldi or classical RK4) as the memory budget allows.  4. Projected PBME:
   submitted sampler (sign-optimal mapping weights) with the 2-D Wigner bath draw, submitted propagator with an nbath = 2 model.
   5. PF-PBME / PF-CCT: revision pf/cct code with the d = 2 trajectory model (ring n1* = 3/2, n2 = 1/4; quarter-turn orbits; first-order
   Duhamel correction only; certification Kish n_eff ≥ 20).
Observables: p2 = ρ22, Re/Im ρ12 = ∫ψ1ψ2*, p_up (upper adiabatic population), right = population at x > 0, ⟨y⟩, E_y = ⟨P_y²/2M + ½Mω_y²y²⟩
(⟨y⟩ and E_y for QM, QCLE, GH; mapping methods report the electronic observables).

## E. Pilot (cloud, development, disclosed, not evidence) — QM only, box x ∈ ±3a, y ∈ ±10σ_y, grid 256 × 128, dt 0.25
Per set: derived parameters, T; QM to T.  Criteria: P1 nonadiabatic: #{passage windows with |Δp_up| ≥ 0.1} ≥ 3 (windows as in G13-DWR
F1: classical x-orbit passages t_j of x = 0, [max(0, t_j − T_cl/4), t_j + T_cl/4] inside [0, T]);  P2 two-dimensional: state-resolved
transverse separation Δy12(t) = ⟨y⟩_2/p2 − ⟨y⟩_1/p1 reaches |Δy12| ≥ 0.5σ_y at a saved time with min(p1, p2) ≥ 0.05 (the branching
depends on y); max_t |E_y(t) − E_y(0)| reported;  P3 box: quantum mass outside the planned 4-D box ≤ 1e-4 at all saved times, box:
x ∈ [x_− − 5σ_x, x_+ + 5σ_x] (turning points of the classical x-orbit at E), |P_x| ≤ [2M(E − min_box min(V0 ± κx))]^{1/2} + 5σ_Px,
|y| ≤ y0 + 5σ_y, |P_y| ≤ Mω_y y0 + 5σ_Py (position and momentum marginals of ψ).
Admissible = P1 ∧ P2 ∧ P3.  Choice: most P1 windows; ties: larger max|E_y − E_y(0)|; then smaller T.  None: stop and report.

## F. Benchmarks, convergence probes and Amendment L (before production)
On the chosen set: small representative runs of all five methods (time per step, measured peak RSS) → production sizes under the
budget; grid probes for QCLE (two 4-D grids at short time) and the GH memory route; refinement variants; projected wall time and RAM,
reported to the researcher before the campaign.  Amendment L fixes sizes, boxes, dt, sample counts and the run order.

## G. Gates and decisions (production analysis)
C0 infrastructure: QM norm drift ≤ 1e-8, boundary mass ≤ 1e-6; QCLE/GH trace drift ≤ 1e-6, 4-D boundary sentinels ≤ 1e-4.
C1 (stage 1 only) harmonic control: 4-D QCLE and GH reproduce 2-D QM within their discretisation error; λ = 0 limit reproduces the
submitted 1-D solvers.  C2 GH vs Strang QCLE (Richardson in dt) on the same grid: max over t_k and observables ≤ 1e-3.  C3a u_QM ≤ 1e-4
(grid, dt, box refinements); C3b QCLE grid uncertainty u_Q reported (refinement).  V2D two-dimensional participation: P2 holds for QM,
QCLE and GH, and E_y(t) is reported for all three.  D1 QCLE vs exact: max_k(|gap| − u_Q − u_QM) reported, failure if ≥ 0.05 with C3a.  D2 PBME and PF-PBME vs QCLE, D3 PF-CCT vs
QCLE (certified cells only, else "X"): deviation beyond 95 % intervals and u_Q at t_k; no detected deviation is reported with its
interval, never as equality.

## H. Execution (researcher constraints)
Units run one at a time (FFT threads 2); before each unit the runner reads available RAM (psutil.virtual_memory().available, else the
identical GlobalMemoryStatusEx value) and starts it only if available ≥ estimated peak + 2 GB and the estimate ≤ 8 GB; measured peaks
refine the estimates.  Long units checkpoint their state with sha256 at fixed step counts and resume from the last verified checkpoint;
finished units are never repeated.  Output 13_PIPELINE_RESULTS/G13_2DCI_v1; configs configs/g13ci_v1*.yaml.  A projected overrun of
96 h is reported before the campaign; nothing missing is extrapolated.

## Amendment A1 (2026-11-22, before the pilot and before any PF code)
1. P3 x-box made symmetric: |x| ≤ max(|x_−|, x_+) + 5σ_x.  Reason: V22(x) = V11(−x), so the diabat-2 orbit is the mirror image of the
   diabat-1 orbit and the registered box [x_− − 5σ_x, x_+ + 5σ_x] would cut the diabat-2 turning region.
2. PF-CCT observables: p2, Re ρ12, Im ρ12 only.  Reason: the first-order correction uses derivatives of the observable's nuclear factor up
   to third order; for the upper adiabatic projector ½(I + b̂·σ) at the conical intersection ∂³b̂ ∝ r^{−3}, which is not integrable in two
   dimensions, so the corrected estimator of p_up is undefined.  PF-PBME reports p_up (values only); "right" (an indicator) is not used
   with PF-CCT either.
3. Pilot saves every 5 a.u. (window evaluation of P1).

## Amendment A2 (researcher 2026-11-22: re-pilot with a QCLE-convergence criterion; written before any new pilot run)
Reason: the QCLE grid probe on set 4 (14_AUDIT/G13CI_QCLE_PROBE/NOTE.md): grid-to-grid changes up to 0.07 after t ≈ 300 and x/P_x
boundary sentinels 3-8e-2 at 64-96 points (box enlargement does not help); the packet energy straddles the separatrix at the CI.
1. New scan (replaces the set list of E): b_w = 2; (ω_y/ω_x, ε) in the order (0.5, 1.5), (0.5, 2.5), (0.5, 4.0), (1.0, 1.5), (1.0, 2.5),
   (1.0, 4.0).  Design rules B, C (λ from the Landau-Zener rule at y0 = 2σ_y with v from ε; T = 2T_cl rounded up) and the A1 box rule unchanged.
2. P1-P3 unchanged (QM 256 × 128, dt 0.25, box ±3a × ±10σ_y, saves every 5 a.u.).
3. New criterion P4 (QCLE convergence), evaluated in the order of item 1 only for sets passing P1-P3, stopping at the first set that
   passes: 4-D Strang QCLE (dt 1) on the A1 box at Gc = 64×32×48×32 and Gf = 96×40×64×40 (the planned production base grid):
   (a) max over t_k = kT/10 and O ∈ {p2, Re ρ12, Im ρ12, p_up} of |O(Gf) − O(Gc)| ≤ 5e-3; (b) the four boundary sentinels at Gf ≤ 1e-4 at
   every saved time.  The selected set is the first set passing P1-P4 (the E_y tie-break is dropped).
4. No set passes: stop and report; no further relaxation without a researcher decision.  Set 4 and its probe stay on record.

## Amendment A3 (researcher 2026-11-22: converged-window design; written before any production unit)
1. The A2 re-pilot was stopped during set 0's fine-grid probe (researcher decision; deviation from A2 item 3).  Evidence
   (14_AUDIT/G13CI_QCLE_PROBE/NOTE_A2.md): set 0 coarse-grid sentinels x 5.6e-2, P_x 1.1e-1; the outer-quarter spectral fraction of
   Tr ρ grows only in x and P_x after the first barrier passage (t = 110: 2e-4, 4e-3; t = 220: 7e-2, 8e-2; y, P_y ≤ 1e-11) and is
   identical with λ = 0 and with κ = λ = 0 (bare double well): classical Liouville filamentation, independent of ε, so no A2 set passes P4
   within 8 GB.
2. Benchmark set (A2 set 0): b_w = 2, ω_y/ω_x = 0.5, ε = 1.5 (λ = 0.016438 from the LZ rule; P_x0 = 19.9599; P1: Δp_up = 0.53, 0.088,
   0.21, 0.209; P2 0.92σ_y; P3 8.7e-6); T = 1100 (T_cl = 516.7); A1 box x ±1.5874, P_x ±43.844, y ±1.1068, P_y ±22.136.
3. References.  QM at all times (C3a).  QCLE (4-D Strang) is a reference only on the converged window [0, t_c]: t_c = the largest saved
   time t such that, at every saved time s ≤ t, u_Q(s) ≤ 5e-3 for p2, Re ρ12, Im ρ12 and p_up and the base-grid boundary sentinels are
   ≤ 1e-4; u_Q = max over the grid variants Gc = 64×32×48×32, rx = 112×40×80×40, ry = 96×48×64×48 of |S − S_base| plus |R − S(dt/2)|,
   with base Gf = 96×40×64×40, dt = 1 and 0.5, R the Richardson value.  t_c is reported; nothing beyond it is used as a QCLE reference.
4. GH (RK4, step rule of 4.3) on Gf and on Gc up to T_GH = 330: C2 = max |GH(Gf) − R| over saved times ≤ 330 (≤ 1e-3); the GH grid
   change Gc vs Gf is reported on [0, t_c].
5. Analysis times: the saved grid t = 11j (n_out = 100) for QM, QCLE, GH and PBME; PF-PBME and PF-CCT at {11j, j = 1..30} ∪ {110k}.
   Every method is compared with QM at all these times (categories with u_QM) and with the QCLE only at t ≤ t_c (categories with u_Q);
   D1 (QCLE vs exact) is evaluated on [0, t_c].
6. Sizes: QM 256×128, dt 0.25 (variants 512×256; dt 0.125; box ×1.5 at equal spacing); PBME 6 × 2e5 trajectories, dt 0.5, 4 blocks;
   PF-PBME 10 × 1e5; PF-CCT 40 batches × 25 draws × 4 orbit nodes, h = 1, refinement 20 draws (h vs h/2); seeds as registered.
