# REV2 — final revision computations (registration)

Written 2026-11-30 (session S20261130-01) before any REV2 code. Production on native Windows only; the VM configuration is a test, not evidence.

Researcher, 2026-11-29 19:59 Toronto: "Do we need any additional computations for the revision? If so, pack them so I run in my command
line. Be careful to include all so that we finish it with the last run." 20:02: the deadline was extended by two weeks.

## 0. Disclosure
1. **H** reruns development analyses whose numbers have been seen: the A6 sampling study (S20261124-03, `14_AUDIT/A6_LEAN`) and the CCT
   horizon diagnostic (S20261129-01, `14_AUDIT/CCT_HORIZON`). They are rerun with the development settings (same model, seeds and
   quadratures) to give native-Windows evidence for the numbers quoted in the paper. Added: two finer quadrature resolutions (LEX_d, LEX_e)
   and t = 550 in the line validation (LLV), because the development value of the first-order mean at t = 550 was unconverged
   (+0.016 to +0.024 across resolutions).
2. **L** uses the verified A4 orbit data (G13 units PQ_b00–39), whose other results are known. The closure bound of the 2-D CI has not
   been computed before.
3. **P** re-propagates the A5 grids QX_256 and QX_320 and the G13 QM grids base and grid2 with the frozen solvers. Their scalar
   observables are known and must be reproduced. The positivity and distribution diagnostics are new; no CI value has been seen.

## 1. Purpose
| Item | Reviewer point | Existing evidence | REV2 adds |
|---|---|---|---|
| H | R1: a practical algorithm (and its limits); the A4/A6 late-time results | development runs only | native-Windows evidence for the first-order horizon |
| L | R2: limit leakage from the physical subspace without an (R, P) grid | Tully DAC: G12-G rule D.2 | the same rule on the 2-D CI |
| P | R2: the QCLE as a starting point although it violates the positivity of the marginal (Fig. 5) | DAC: submitted Fig. 5; CI: QCLE vs QM observables (A5.1) | QCLE vs QM nuclear distributions and negativity on the 2-D CI |

## 2. Units
Model, initial state, boxes and saves: `configs/g13ci_v1.yaml` (sha 65b9c1ca…), ħ = 1. Saves every 11 a.u.

### H — first-order horizon (light units)
- **HSENS** (as `14_AUDIT/CCT_HORIZON/sensitivity.py`, 120109be). x-motion on diabat 1, V1(x) = β(x² − a²)² + κx, G13 parameters.
  - λ_b = (4βa²/M)^{1/2}; diabat-1 barrier top x_b (middle real root of V1′) and E_s = V1(x_b).
  - Packet-centre passages of x = 0: RK4, h = 0.25, from (x0, Px0) to t = 1100.
  - Ensemble: scrambled Sobol 2^16 points (seed 11) mapped to the initial Wigner Gaussian (x0, σx; Px0, σPx). Fractions with
    |E − E_s| < 0.1 V_b and with E < E_s.
  - Tangent map J = ∂(x_t, P_t)/∂(x_0, P_0) (RK4, h = 0.5, variational equations). At t = 110, 220, …, 770: median, 99 % and 99.9 %
    quantiles of ‖J‖₂; fraction ‖J‖₂ > 30; E‖J‖₂³ relative to t = 110; Hill index of ‖J‖₂³ over the top 1 % (1/mean ln(x/x_min)).
- **Lean 1-D model** (as `14_AUDIT/A6_LEAN/lean1d.py`, 9fa5fd62). H0 = P²/2M + β(x² − a²)² with the G13 x-parameters (no κ); initial
  Gaussian (x0, σx; Px0, σPx) of G13; O = tanh(x/0.2). D1 = x∂_P (k = 1); D3 = −βx∂³_P (k = 3; exact = classical + ħ²D3). First-order
  integrands f1, f3 by the reviewer-pipeline adjoint (`sensitivities.adj_rhs`) and composite Simpson (`cct.simpson`); forward RK4 with two
  half steps per grid interval.
  - **LADJ**: adjoint vs finite differences, 6 trajectories (seed 1), t = 240, h = 1. k = 1: central difference, step 1e-7. k = 3:
    third-difference stencil, η = 0.05. As `verify_adjoint.py`.
  - **LQM**: exact ⟨O⟩(t), split operator, N = 2048 on [−3, 3), dt = 0.05, t = 0, 110, …, 1100. As `qm1d.py`.
  - **LEX_a, LEX_b, LEX_bh, LEX_c, LEX_d, LEX_e**: deterministic quadrature of E[f1], E[f3], ⟨O⟩_cl and E|f3| at t = 110, 220, …, 660.
    x0: Gauss–Legendre on x0 ± 7σx. P0 on P0 ± 8σP: graded Gauss–Legendre in ln|P0 − P_s(x0)| on both sides (offsets 1e-9 to 2) plus
    Gauss–Legendre outside. (nx, nv, nf, h) = (48, 120, 48, 0.5), (64, 200, 64, 0.5), (64, 200, 64, 0.25), (96, 320, 96, 0.5),
    (96, 640, 96, 0.5), (128, 960, 128, 0.5). a–c as `exact_coef.py`; d and e are added.
  - **LFE**: k = 1 exact finite-ε response ⟨O⟩_ε − ⟨O⟩_0 (static δV = εx²/2), common random numbers, N = 2·10⁵ (seed 11),
    ε = 0.0025, 0.005, 0.01, 0.02; RK4 h = 0.5 as two half steps; t = 110, …, 660, 880, 1100. As `fin_eps.py`.
  - **LMC**: naive Monte Carlo, N = 2·10⁴ (seed 7, 4 batches), h = 1, t = 110, …, 660, 880, 1100: mean, SE, Kish n_eff, Hill α
    (k = 30, 100), top-1 share of Σf² and max|f| of f1 and f3; initial E/V_b of the 8 largest |f3| at t = 660. As `tails.py`.
  - **LLC**: line-integral node convergence at t = 330, 440, 550 for x0 = X0 and X0 − 1.3σx (single-peak dwell locator; node levels
    (nv, nf) = (25, 16), (50, 24), (100, 32), (200, 64), (400, 96)). As `line_conv.py`.
  - **LLV**: conditional-line (Rao–Blackwell) estimator against the exact first-order mean: 3 × 40 random lines (seed 2026), all-peaks
    dwell locator (threshold 100 a.u., t_max 660), nodes (nv, nf) = (150, 48), h = 0.5, t = 330, 440 and 550 (550 added). As `line_rep2.py`.
- **CIDG** (as `14_AUDIT/A6_LEAN/diag1.py`). Read-only on the verified G13 units:
  - PF-PBME per-trajectory s.d. and SE (10⁶ trajectories);
  - PF-CCT orbit-mean corrections (1000 draws × 4 nodes) at t = 22, 66, 121, 176, 242, 330, 440, 660, 880, 1100: Kish n_eff, Hill α
    (k = 30, 100), top-1 share, mean, SE, median and max |c|;
  - PQref |dO(h) − dO(h/2)|;
  - initial conditions and E_x/V_b of the 8 largest |c_Re| orbits at t = 440 and 1100, and corr(ln|c|, E_x).

### L — closure bound on the 2-D CI
- **CICB**: from the 40 PQ units (O and dO, node-major columns), X = O (PF-PBME on the four quarter-turn nodes) and Y = O + dO (PF-CCT).
  For each observable (p2, Re ρ12, Im ρ12) and each of the 37 analysis times: rule D.2 of G12-G unchanged (`g12g.closure`).
  - β = RMS b2, with b2 = (f0 − f1 + f2 − f3)/4.
  - Λ = β²_CCT/β²_PBME, with 2000 bootstrap resamples of the 1000 draws from `seeds.generator((9, 0, 13, 0, 0), 20261116)`.
  - Classes: negligible / uncertified / reduced / increased / inconclusive (τ = 1e-6, n_eff ≥ 20).
- **Stage-1 test (symbolic, sympy)**: harmonic selection on the PF ring for the exact 2-D CI generator (c = 1/8; V0 = β(x² − a²)² +
  Mω_y²y²/2, h11 = −h22 = κx, h12 = λy, symbolic parameters) and the projected p2, Re ρ12, Im ρ12, to Taylor order K = 3. For PF-PBME
  (c = 0), the m = 2 coefficient of p2 must vanish for k ≤ 2 and not at k = 3.

### P — positivity and nuclear distributions on the 2-D CI
- **PQX_256, PQX_320**: the A5 solver `g13x` unchanged (StrangSlab, initial_field, observables_slab). Grids (x, y, Px, Py) =
  (256, 32, 192, 32) and (320, 32, 240, 32), dt = 1, chunk 2^24 bytes, 2 FFT workers, saves to t = 880 (80 saves).
  - At each save, read-only from the state, for a = 1, 2 with D_a = Re ρ_aa:
    - the negative volume N(f) = ∫ max(−f, 0) and min f / max f of: D_a (4-D); W_a(x, Px) = ∫D_a dy dPy; W_a(y, Py);
      ρ_a(x, y); n_a(Px, Py); ρ_a(x); ρ_a(y); n_a(Px); n_a(Py);
    - max |Im ρ_aa|;
    - the 1-D marginals ρ_a(x) and n_a(Px).
  - Snapshots at t = 121, 242, 330, 440, 550, 638, 770, 880: W_a(x, Px), ρ_a(x, y), n_a(Px, Py) (a = 1, 2) and W_12(x, Px) (complex).
  - **Reproduction:** all 17 scalar observables at every save must equal those of the A5 unit (QX_256, QX_320) to ≤ 1e-10.
- **PQM_base, PQM_grid2**: the G13 QM solver unchanged (QM2D, gaussian2d). Grids (nx, ny) = (256, 128) and (512, 256), dt 0.25,
  box (±1.8974, ±1.5811), saves to t = 1100.
  - At each save, for a = 1, 2:
    - the reduced Wigner functions W_a(x, Px) of ρ_a(x, x′) = ∫ψ_a(x, y)ψ_a*(x′, y)dy and W_a(y, Py) (discrete Wigner transform,
      zero outside the box), with their negative volumes and min/max;
    - min/max of ρ_a(x, y) = |ψ_a|² and n_a(Px, Py) = |ψ̃_a|²/(2π)² (non-negative by construction; checked);
    - n_a(Px) at the Px nodes of both QCLE grids (direct transform in x, exact sum over y) and ρ_a(x) at the x nodes of both QCLE
      grids (trigonometric interpolation of ψ_a in x).
  - Snapshots (base) at the eight times above: W_a(x, Px), ρ_a(x, y), n_a(Px, Py).
  - **Reproduction:** all scalar observables at every save must equal those of the G13 units QM_base and QM_grid2 to ≤ 1e-10.

## 3. Analysis (stage A) and reporting rules
No rule in REV2 decides a verdict about the QCLE or about PF-CCT; every listed value is reported.
- **H.**
  - The quadrature value at each t is LEX_e, with u_quad = |e − d| + |bh − b|.
  - Truncation ratio r = E[f3]/(⟨O⟩_QM − ⟨O⟩_cl), with the interval from u_quad. Also the truncation error and the cancellation
    ratio |E f3|/E|f3|.
  - Growth rates ln(ratio)/Δt of E|f3| (LEX_e) and of E‖J‖³ (HSENS) on [330, 660] and per 110 a.u., against 2λ_b.
  - k = 1: ε E[f1] (LEX_e) against the finite-ε response (relative difference), and linearity across ε.
  - LLV: z = (line mean − exact)/SE per replicate and pooled, with exact = LEX_e (u_quad reported).
- **L.** The class for each (observable, t). Counts at the times where the PF-CCT orbit corrections are certified (Kish n_eff ≥ 20, A4)
  and at all 37 times; the first time each closure bound becomes uncertified.
- **P.**
  - Each negative volume is reported as the 320 value (QCLE) or the base value (QM), with u = |N320 − N256| or |N_grid2 − N_base|.
    It is labelled resolved when value > max(2u, 1e-4); otherwise "not resolved by the grids".
  - Distances D_a^{Px}(t) = ∫|n_a^QCLE − n_a^QM| dPx / p_a^QM on the 320 Px nodes (QM base), with
    u_D = |D(256 nodes) − D(320 nodes)| + |D(QM grid2) − D(QM base)|. The same for ρ_a(x).
  - A unit that fails its reproduction check is reported, marked "not reproduced", and not used until explained.

## 4. Excluded, and why
- A finer QCLE grid: A5.1 is reported with its numbers.
- Second-order CCT: standing constraint.
- New models or a dimension-scaling benchmark: the scope is Tully DAC and G13-2D-CI.
- New cost runs: the REV1 cost table is used.
- The P10 PBME time step: REV1 gives |Δρ22(T)| = 2.3e-4, reported as not meeting the registered criterion.
- CCT for distribution observables: a method extension (non-smooth observables).

## 5. Execution
- Native Windows only. Output `13_PIPELINE_RESULTS/REV2`.
- **Stage 0** verifies: this registration's hash; the REV2, G13, A5, A5.1, REV1 and G12-G code manifests and their files; the G13 and
  A5 units; the submitted code.
- **Stage 1**: the REV2 self-tests (the symbolic test included) and the A5 solver self-tests.
- **Stage U**: two slots.
  - Heavy chain: PQX_256, then PQX_320. At most one QCLE grid at a time; sha256-verified checkpoints every 20 min.
  - Light chain: CICB, CIDG, HSENS, LADJ, LQM, PQM_base, PQM_grid2, LFE, LMC, LEX_a, LEX_b, LEX_bh, LEX_c, LEX_d, LEX_e, LLC, LLV.
  - Memory: 8 GB budget with 2 GB headroom. A finished unit is never repeated. A STOP file stops the run.
- **Stage A**: the analysis of section 3. Then `package_rev2.cmd`.
- Exit codes: 0 done; 2 verification or self-test failed; 3 stopped (rerun to resume); 1 error.
