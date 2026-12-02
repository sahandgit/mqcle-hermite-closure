# G13-2D-CI Amendment A6 — conditional-line PF-CCT (CL-CCT) at late times

Session S20261124-03, 2026-11-24.  Researcher decision (Toronto, 2026-11-24 afternoon): "Yes, to t = 550" for the proposal below.
Registered before any A6 production code, unit or Windows run.  The development study that motivates it (cloud and Linux VM,
not evidence) is kept in 14_AUDIT/A6_LEAN (REPORT.md, scripts, outputs, including the failed single-peak locator run).

## 1. Problem (measured on the verified G13 units)
The PF-CCT first-order correction c (per-trajectory, frozen kernel) has a power-law tail with Hill index 1.1-1.3 at t = 440 and
0.3-0.7 at t >= 660 (A4: first uncertified cell at 440).  Doubling the step leaves the dominant corrections unchanged (relative 3e-7
at 440), so the cause is the estimator, not the integrator.  Mechanism: dwelling at the barrier top (lambda_b = 0.01414) gives
k-th-order sensitivities ~ |delta|^-k, hence alpha = 1/k.  Any positive-weight sampler (importance sampling, MCMC on |c| rho0)
has Var >= (E|c|)^2 - (E c)^2; the G13 data give N >= 5e5 (t 440), 4e8 (550), 1e10 (660) for SE 0.0025.  Excluded.

## 2. Estimator (same quantity as A4; propagation, kernel, step h = 1 and observables unchanged)
Target: C_j(t) = E_rho0[c_j(t)], j in {p2, Re rho12, Im rho12}, c = dO / norm(n1*) from pf.run_batch_pf (frozen), and the PF-CCT
value PF(t) + C(t), PF = the PF-PBME mean of the 10 PF units (10^6 trajectories).
- Draws Y_perp = (x, y, P_y, theta) by g13ci_drivers.draw (its P_x is discarded) with SeedSequence(20261122, spawn_key=(4, 7, b)) for
  unit CL_bXX (4 draws per unit) and (4, 8, 0) for the convergence unit CL_conv; quarter-turn nodes theta + k pi/2 (k = 0..3).
- Line integral per (draw, node): F = int dP_x phi(P_x) c(Y_perp, P_x), phi = N(Px0, sig_Px), on [Px0 - 7 sig, Px0 + 7 sig].
  Also F0 = int phi(P_x) O_PF dP_x (PF-PBME value on the same nodes; control variate).
- Crossings P_c: forward-only PF (rhs_lean, RK4 h = 0.5) on 1024 equally spaced P_x, dwell D = time with |x| < 0.15 up to 770 a.u.;
  every local maximum with D > 100 a.u. is refined by 8 zoom levels (33 points); points closer than 1e-6 are merged.
  Completeness loop: the dwell of every quadrature node is computed; a node outside the graded neighbourhoods with D > 100 a.u. adds a
  crossing at its zoomed maximum and the nodes are rebuilt (at most 3 times; the number of additions is recorded).
- Nodes: around each P_c, nv Gauss-Legendre nodes per side in ln|P_x - P_c| from 1e-8 to min(2, half the gap); nf Gauss-Legendre
  nodes on every remaining gap.  nv is fixed by the convergence unit (section 4, G2); nf = 16 (24 when nv >= 120).
- Draw value G = mean over the 4 nodes of F (G0 likewise).  Correction estimate: plain mean of G over the L draws, and the
  cross-fitted control-variate estimate: draws split by unit parity, b fitted (least squares of G on G0) on one half and applied to
  the other, C_cv = mean(G - b (G0 - mu0)) with mu0 the PF unit mean; SE_cv^2 = var(residuals)/L + b^2 SE(mu0)^2.  The CV estimate is
  primary; the plain estimate is reported beside it.
- Output times T_A6 = {242, 264, 286, 308, 330, 440, 550} (all in the A4 analysis set).
- Outlier rule (registered, no discarding): a line with max |F| > 1 is recomputed with 2 nv and a 2048-point pre-scan; both values are
  kept and reported, the recomputed one is used.

## 3. Units and resources
CL_conv (4 lines, node 0 of 4 draws; nv = 60, 120 and, if needed, 240) first; then CL_b00 ... CL_b11 (L = 48 draws, 192 lines) if
nv = 60 is selected, or CL_b00 ... CL_b07 (L = 32) if nv >= 120.  Native Windows, up to 2 unit processes at a time (A5 may run
concurrently); per-line checkpoints (a finished line is never repeated); A3/G13 memory gate (estimate + 2 GB available).
Pilot estimate (cloud): about 0.4 s per trajectory for T_A6, 700-900 nodes per line; 12-24 h with 2 processes.

## 4. Gates (all reported; failures are not relabelled)
- G1 development (recorded in 14_AUDIT/A6_LEAN): lean 1-D model, 120 random lines with the all-peaks locator: -0.03725 +- 0.00162
  vs exact -0.03754 (t 330), -0.02725 +- 0.00114 vs -0.02736 (t 440).
- G2 node convergence (CL_conv): nv = 60 is used if |F(60) - F(120)| <= 2e-3 for every line, observable and time in T_A6; otherwise
  120 if |F(120) - F(240)| <= 2e-3; otherwise 240 and the failure is reported.
- G3 consistency with A4 where A4 is certified (t in {242, ..., 330}): |C_A6 - C_A4| <= 1.96 (SE_A6^2 + SE_A4^2)^(1/2) in at least
  95 % of the 15 cells; every exceedance listed.
- G4 certification: a cell is assessable if SE_A6 (correction) <= 0.0025; otherwise reported as SE-limited.
- G5 accuracy (when the A5 results exist): PF-CCT^A6 vs R^ext (A5) at T_A6 within (121, t_c^ext], and vs QM at all T_A6, with the
  registered categories (EPS 0.005, z 1.96, u = u_Q^ext or u_QM); vs PF-PBME with the A1 assessability rule.

## 5. Interpretation rules
A6 measures the first-order term more precisely; it does not change what it is.  The development model shows the first-order term
tracking exact QM to 4 % at 6.2 barrier e-folds (t 440), within 10-40 % at 7.8 (550, quadrature unconverged) and with the wrong sign at
9.3 (660).  Agreement or disagreement with R^ext is reported as found; no second-order correction is introduced.

## Amendment A6.1 (2026-11-24, before any A6 unit, self-test or Windows run; only the node builder had been exercised in the cloud;
original preserved as session record S20261124-03_A6_69c29586.md)
G3 as first written ("at least 95 % of the 15 cells") would fail by chance with probability 1 - 0.95^15 = 54 % under exact agreement.
Corrected: G3 passes if at most 3 of the 15 cells exceed 1.96 combined SE (binomial false-alarm probability P(X >= 4 | 15, 0.05) = 0.5 %);
every exceedance is listed.  For the PF-CCT total, SE^2 = var(G - b (G0 - mu0))/L + (1 + b)^2 SE(mu0)^2 (mu0 enters both terms).

## Amendment A6.2 (2026-11-24, before any A6 unit or Windows run; evidence 14_AUDIT/A6_LEAN/locator/NOTE.md)
Development tests of the production code (cloud) showed (i) the dwell locator at t_loc 770 misses the main crossing of pilot line d854
(dwell plateaus and ties; the set of maxima changes with t_loc), and (ii) 16 nodes per gap under-resolve long gaps at 440-550 (differences
up to 7e-3 between layouts, removed by denser gaps: 3e-5).  Replacements, everything else unchanged:
- Locator: S(P_x) = max over t in T_A6 of |x_t(P_x + eps) - x_t(P_x - eps)| / (2 eps), eps = 1e-6, forward-only PF (rhs_lean, RK4 h 0.5), on
  1024 equally spaced P_x; local maxima with S > 10 x median(S) are zoomed (10 levels of 21 points).  Completeness: S at every node; a local
  maximum of S along the sorted nodes above the same threshold and farther than 0.01 from all located crossings adds a crossing (at most 3).
- Gap nodes: max(16, ceil(rho * length)) Gauss-Legendre nodes per gap, rho = 2 per unit P_x.
- G2 compares (nv 60, rho 2) with (120, 4) and, if needed, (120, 4) with (240, 8), same tolerance 2e-3; the outlier rule doubles nv and rho and
  uses 2048 scan points.
