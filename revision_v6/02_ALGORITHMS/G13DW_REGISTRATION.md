# G13-DW registration — QCLE failure in a two-state quartic double well (1-D), all methods (session S20261122-03)

Written before any G13-DW code, pilot or unit exists.  Researcher decisions (2026-11-22 08:49–09:05 Toronto): "show a model where QCLE
itself fails and all the methods that I mentioned will be tested on this"; model: "a two-state anharmonic double-well model with
nonadiabatic coupling ... small enough for numerically exact quantum propagation"; dimension: 1-D.  Questions left unanswered, assumptions
disclosed: production wall time ≤ 24 h on 4 workers; Gauss–Hermite (GH) on the production grid if the pilot timing allows, otherwise on the
largest grid that fits (stated in Amendment L).  Reviewer item R1-03 (2-D CI) is not answered by this study.

## A. Scope and constraints
1. No propagation algorithm is changed or created.  Solvers: the submitted package `../src/mqcle` (read-only; imported with
   `python -B`): `StrangPropagator` (QCLE reference), `SplitOperatorPropagator` (Schrödinger), `sample_projected_ensemble` +
   `propagate_pbme_projected_ensemble` with the aggregation of `scripts/11_pbme_projected.py` (plain and t = 0 control variate),
   `HermiteGenerator` + `RealHermiteKernel` + `krylov_arnoldi_real` with the helpers of `scripts/07g_gh_coefficient_propagation.py` (GH);
   revision PF-PBME / PF-CCT (`pf.py`, `cct.py`, `sensitivities.py`; ring n1* = 3/2, n2 = 1/4; quarter-turn orbits; G12-E/G12-G).
2. New code: the model (src interface + trajectory interface, cross-checked) and drivers.  The Strang QCLE is the QCLE reference; CCT never
   replaces it.  No population clipping, no weight renormalisation.

## B. Model family (ħ = 1, M = 2000)
H = P²/2M + V(R) + κR σ_z + Δ σ_x  (V11 = V + κR donor, V22 = V − κR acceptor, V12 = Δ; V11(R) = V22(−R)).
- DW: V(R) = V‡ (R²/a² − 1)², a = (8V‡/(M ω_w²))^{1/2}.
- HO control: V(R) = ½ M ω_w² R² (same M, κ, Δ, ω_w).
- Initial state: diabatic state 1, ψ0 ∝ exp[−(R − R0)²/(4σ_R²)], P0 = 0; R0 = the minimum of V11 in R < 0, σ_R = (2Mω0)^{−1/2},
  ω0 = (V11''(R0)/M)^{1/2}.
- Parameters (ω_w, β = V‡/ω_w, τ = κa/ω_w, δ = Δ/ω_w), final time T, grids and sample sizes: Amendment L, after the pilot (D) and before
  any production unit exists.

## C. Theory (derivation `02_ALGORITHMS/G13DW_DERIVATION.md`; all checks are stage-1 self-tests)
- T1 (exact remainder).  For H = (P²/2M + V)𝟙 + h with deg V ≤ 4 and h linear in R, the exact partial-Wigner equation is
  ∂_t ρ_W = L_QCLE ρ_W − (ħ²/24) V'''(R) ∂_P³ ρ_W with no further term.  Corollary: in the HO control QCLE is exact.  Checks: sympy
  matrix-Moyal expansion (incl. the converse: a quadratic term in h adds an O(ħ) commutator term); t = 0 generator test in the submitted
  Fourier convention (Schrödinger and Strang central differences + analytic remainder on the initial Gaussian).
- T2 (trapping, scalar limit κ = Δ = 0; illustrative): under QCLE the Wigner mass of {R < 0, P²/2M + V < V‡} is invariant.
- T3 (PF/CCT): b = (Δ, 0, κR) so b2 ≡ 0 and h0 ≡ 0; the G12-E PF exactness and kernel identity apply.  Checks: src vs trajectory model
  (h, ∂h, V, ∂V) and finite-difference derivatives to fourth order.

## D. Pilot (development, disclosed, not evidence)
ω_w = 0.02; β ∈ {0.8, 1.0, 1.2}; τ ∈ {0.25, 0.5}; δ ∈ {0.1, 0.25, 0.5}.  Per set: Schrödinger to T_max = 40 periods (2π/ω_w); t* = time
of the first maximum of ρ22^QM; Strang QCLE (coarse grid) to t*.  Admissible: S1 max ρ22^QM ≥ 0.5; S2 ρ22^QM(t*) − ρ22^QCLE(t*) ≥ 0.3;
S3 estimated production wall time ≤ 24 h on 4 workers.  Choice: smallest t* (tie: larger gap); T = 1.25 t* rounded up to a whole period.
The pilot also fixes grids (refinement on the pilot) and sample sizes (timings).  No admissible set: stop and report, no production package.

## E. Production design (sizes in Amendment L)
Per model (DW, HO): QM base + dt/2 + 2× grid + 1.5× box; Strang base + 2× (n_R and n_P) + dt/2; GH (Krylov, submitted m and tol);
projected PBME (sign-optimal), seed groups as units; PF-PBME forward-only; PF-CCT quarter-turn orbits with h/2 refinement subset.
Registered times t_k = kT/10, k = 1…10; grid methods also every T/200.  Observables: ρ22, Re ρ12, Im ρ12, upper adiabatic population;
right-well population ∫_{R>0} Tr ρ_W for the grid methods and QM.  Seeds: master 20261122, spawn key (3, model, kind, batch, replicate).

## F. Gates and decisions (fixed now)
- C1 solver cross-validation (HO): max over saved times |Strang − QM| ≤ 1e-5 for ρ22, Re ρ12, Im ρ12.  Failure: no DW interpretation.
- C2 closure: max_k |GH − Strang| (same grid) ≤ 1e-6 in ρ22 for both models; physical-frame residual ≤ 1e-10.
- C3 numerical uncertainty at t_k: u_QM = max |base − refinements| ≤ 1e-4; u_Q likewise ≤ 1e-3.
- D1 QCLE failure (DW): established iff max_k (|ρ22^QCLE(t_k) − ρ22^QM(t_k)| − u_Q − u_QM) ≥ 0.05; otherwise "not established".
- D2 trajectory methods (PBME, PF-PBME, PF-CCT): errors against QCLE and against QM with SE; categories A/B/U (ε = 0.005) per reference.
- D3 wording: "the QCLE-based methods reproduce QCLE, not the quantum dynamics" only if D1 holds and, at the D1 cells,
  |e^QCLE| + 1.96 SE < |e^QM| − 1.96 SE for GH and PF-CCT.  Never "PF-CCT corrects QCLE"; never "corrects PBME" without the counts.

## G. Execution
`run_g13dw.cmd` (stage 0 environment, ../src and code hashes, registration hash; stage 1 self-tests; units; analysis) and
`package_g13dw.cmd`; smoke config first; production on native Windows only; VM runs are tests.

## Amendment A1 (2026-11-22, before the pilot and before any unit exists) — final time rounding
"T = 1.25 t* rounded up to a whole period" is replaced by "T = 1.25 t* rounded up to a multiple of 100 a.u.": the registered times
t_k = kT/10 and the save grid T/200 must be exact multiples of the time steps (dt = 0.5 for the grid methods; PF step from
util.choose_h), which an irrational multiple of 2π/ω_w cannot satisfy.  Nothing else changes.

## Amendment A2 (2026-11-22, before the pilot) — definition of t*
ρ22 oscillates within each well on the electronic time scale, so "first maximum" is made precise: m(t) = centred running mean of ρ22
over 10 saves of 30 a.u. (300 a.u. ≈ 0.95 period of 2π/ω_w); t* = the first local maximum of m^QM with m^QM(t*) ≥ 0.5 (S1 ⇔ t*
exists in [0, T_max], T_max = 12600 a.u. ≈ 40 periods); S2 uses m: m^QM(t*) − m^QCLE(t*) ≥ 0.3.  Pilot grids: QM box ±2.5a, 256
points, dt 0.5; QCLE R box ±2.5a, P box ±40, 256 × 256, dt 0.5.  S3 uses VM-measured unit costs (Windows-calibrated within 10 % in G12).

## Amendment L (2026-11-22, after the pilot, before any production unit exists) — parameter lock, sizes, gate details
Pilot (development, disclosed, not evidence; cloud workspace, 2 cores; `14_AUDIT/G13DW_PILOT/pilot_all.json` sha 5c837e68…):
18 sets run; admissible (S1 ∧ S2): sets 0, 3, 4, 6, 10 (t* = 3900, 10740, 4950, 9630, 11640; gaps 0.369, 0.470, 0.456, 0.410,
0.405).  Rule (smallest t*): **set 0, β = 0.8, τ = 0.25, δ = 0.1**, t* = 3900 → **T = 4900** (A1 rounding).
Locked model: M = 2000, ω_w = 0.02, V‡ = 0.016, a = 0.4, κ = 0.0125, Δ = 0.002; DW R0 = −0.414794, σ_R = 0.108851 (ω0 = 0.0211);
HO R0 = −0.015625, σ_R = 0.111803.
Convergence evidence used for the sizes (development): quantum 512/dt 0.5 vs 1024/dt 0.25: max |Δρ22| 8.2e-6; Strang QCLE
(P box ±40, dt 0.5) 256×1024 vs 512×1024: |Δρ22| at t_k from 2e-6 (t = 490) to 1.2e-2 (t = 4900), boundary sentinels ~1e-3
(filamentation over 16 periods); quantum–QCLE gap at t_k 0.016, 0.001, 0.14, 0.005, 0.19, 0.16, 0.21, 0.37, 0.44, 0.44.
PF-CCT variance probe (6 draws × 4 nodes): per-draw SD of the ρ22 correction 0.007 (t = 490), 0.095 (1960), 0.49 (3920), 0.79 (4410).
Sizes: QM base R ±2.5a, 512 points, dt 0.5; variants dt 0.25, 1024 points, box ±3.75a (768 points).  Strang DW: base 1024 × 2048
(R ±2.5a, P ±40, dt 0.5); refinements 2048 × 2048, 1024 × 4096, dt 0.25; Strang HO (harmonic, no filamentation): base 512 × 1024 with
the same three refinements.  GH: reduced grid 256 × 512 (Krylov m = 12, tol 1e-10, 40 saves): the production grid would take ~15–25 h
per model (Arnoldi applications grow with n_P), beyond the budget; the GH grid also carries a Strang run with dt 0.5 and dt 0.25.
Projected PBME 6 × 2·10⁵ per model (dt 0.5); PF-PBME forward 10 × 10⁵; PF-CCT 40 units × 30 draws × 4 nodes, refinement 20 draws.
S3 estimate ≈ 70 CPU-h, ≈ 18 h on 4 workers (≤ 24 h).
Gate details:
- C2 compares GH with the Richardson extrapolant (4S(dt/2) − S(dt))/3 of Strang on the GH grid (Strang is second order; tolerance
  unchanged, 1e-6 in ρ22; frame residual ≤ 1e-10).
- C3 is split: C3a (gate) u_QM ≤ 1e-4; C3b (reported) u_Q at each t_k = max over the three refinements of |refined − base|.  The
  pilot shows that 1e-3 is not reachable for QCLE at late times within budget; u_Q enters D1 by subtraction and the categories
  against QCLE, so a large u_Q can only weaken those conclusions.  D1 is established iff max_k (|Δρ22| − u_Q − u_QM) ≥ 0.05 and C3a passes.
- PF-CCT certification: a cell is "X" (uncertified) when the Kish effective sample size of the squared per-draw corrections is < 20
  (G12-G rule); D3 requires every D1 cell to be certified.
