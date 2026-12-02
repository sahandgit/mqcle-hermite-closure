# G12-G registration — closure harmonic selection for PF-CCT (S20261121-02)

Researcher instruction (2026-11-21 11:00 Toronto): "First check if we can further improve the algorithm based on our
gaussian-Hermit closure for the mapping quantum classical Liouville after thinking deeply and then package it for me to run on
my local machine through command prompt."  Standing aim (2026-11-20 22:03): the best approximation that corrects PBME, not an
exact QCLE solver.

Order of work, disclosed: development pilots (section C) and a development implementation in the cloud workspace preceded this
text; neither is evidence.  This registration is fixed before any G12-G code is placed in the project or frozen and before any
registered unit exists.  Amendments are appended, dated, before any unit they govern exists.

## A. Question and scope
Can the Gaussian–Hermite closure improve PF-CCT without changing the physics?  Answer derived in B: it cannot reduce the
first-order bias (that would need a second-order term or a new propagator, both excluded).  It gives two exact consequences that
are tested here:
1. a phase-orbit sampling design, unbiased for every propagator and phase-noise-free for the exact dynamics;
2. a certified, reference-free lower bound on the trajectory-level error of PF-PBME and PF-CCT, and a reliability flag built on it.
No physical equation, propagator, kernel, step size or representation changes: PF ring n1* = 3/2, n2 = 1/4, kernel κ_PF, RK4 +
adjoint RK4, composite Simpson, h = choose_h(times, 1), as G12-E/F.

## B. Derivation
**Setting.** On the PF ring Γ = {n1 = n1*, n2 = 1/4} with relative phase θ (z̄₁z₂ = (S₁ + iS₂)/2 = (√n1*/2) e^{iθ}), the PF
estimator of ⟨O(t)⟩ is E_{R,P,θ}[u_K], u_K(θ) := [K(t)φ_O](x(R,P,θ))/c, c = 16 e^{−2s0*}(n1* − 1/4), with
K(t) = e^{tL} (exact), e^{tA} (PF-PBME) or e^{tA} + D₁(t) (first-order PF-CCT, D₁ = ∫₀ᵗ e^{sA} C e^{(t−s)A} ds).

**Lemma (harmonic selection).** Since L commutes with the projector P onto the physical sector (grade 2, charge 0) and φ_O is
physical, e^{tL}φ_O = Σ_ab O_ab(t;R,P) φ_ab, φ_ab = 16 e^{−2s0}(z̄_a z_b − δ_ab/4), O_ab = ⟨a|O(t)|b⟩ (QCLE Heisenberg).  On Γ:
φ₁₁ = c, φ₂₂ = 0, φ₁₂/c = κ e^{iθ}, φ₂₁/c = κ e^{−iθ}, κ = (√n1*/2)/(n1* − 1/4).  Hence

  u_L(θ) = O₁₁(t;R,P) + κ [O₁₂(t;R,P) e^{iθ} + O₂₁(t;R,P) e^{−iθ}]:  Fourier support {−1, 0, 1}.

**Corollary 1 (orbit sampling).** Draw θ₀ ~ U[0, 2π) and use the M nodes θ_k = θ₀ + 2πk/M.  (i) Each node is marginally uniform,
so (1/M)Σ_k u_K(θ_k) is unbiased for every K.  (ii) For K = e^{tL} and any M ≥ 2 the orbit mean equals O₁₁(t;R,P): zero phase
variance.  (iii) In general the orbit retains only the harmonics m ≡ 0 (mod M), m ≠ 0, all of which are closure-violating.
M = 4 is used (the smallest orbit that also isolates a violating harmonic); M = 2 (antithetic pairs) is evaluated as a sub-design.

**Corollary 2 (certified lower bound).** For M = 4 let b₂ := (1/4)Σ_k (−1)^k u_K(θ_k) = Σ_{m ≡ 2 (4)} F_m[u_K] e^{imθ₀}.  Then
b₂[u_L] ≡ 0 and, for every propagator K, by Parseval,

  E_{R,P,θ}[(u_K − u_L)²] ≥ E Σ_{m ≡ 2 (4)} |F_m[u_K]|² = E_{R,P,θ₀}[b₂²] =: β_K².

β_K is reference-free and bounds from below the RMS trajectory-level error of the propagated projected observable (the
L²(ρ_Γ) error of K(t)φ_O).  It does not bound the expectation-value error (the m = 0 component); any use of β for expectation
values is empirical and is tested in E.5.

**Short-time orders.** φ_O does not depend on (R, P), so Cφ_O = 0 and CAφ_O = 0; (e^{tA} − e^{tL})φ_O = −(t³/6) CA²φ_O + O(t⁴),
which carries m = ±2 components; D₁ cancels this term and the first two-C term of the Dyson remainder is ∝ t⁵ CACA²φ_O.  Hence
β_PBME = O(t³) and β_CCT = O(t⁵) for t → 0.

**Independent verification (test_g12g_symbolic, sympy, generic V0(R), h(R), M).**  For p2, Re ρ12, Im ρ12 and k ≤ 4, the
coefficients of L^kφ_O/c on Γ satisfy: m = 0 → (Y_k)₁₁, m = +1 → κ(Y_k)₁₂, m = −1 → κ(Y_k)₂₁, |m| ≥ 2 → 0 (Y_k the k-th Heisenberg
derivative); for PF-PBME (c = 0) the m = 2 coefficient of p2 vanishes for k ≤ 2 and not at k = 3.  Development result: PASS
(K = 4, 27 s).

**What the closure cannot do here.**  Projecting u_K onto |m| ≤ 1 leaves E[u_K] unchanged (only m = 0 enters the mean); the
weak moments E[u_K e^{−2iθ}] vanish under the exact dynamics but were ≈ 0 within noise for PF-PBME where its bias is large
(pilot); a bias correction from the |m| = 2 content would be an unverified second-order model.  None is used.

## C. Pilot (development, not evidence; seeds SeedSequence(4242, ·), disjoint from 20261116)
Forward PF-PBME (VM, 3,000 draws × 4 nodes): the |m| = 2 power relative to |m| = 1 for p2 grows from ~10⁻⁵ (P20 t = 1200) to
1.2 (P20 t = 3000) and from 2·10⁻³ (P10 t = 2400) to 0.27 (P10 t = 6000).  M = 4 orbit gain for PF-PBME alone: p2 0.3–0.8
(nuclear variance dominates) except P20 3000 (4.3) and P10 6000 (96); coherences 0.5–6.7.
PF-CCT (cloud workspace; P10: 128 draws, P20: 160 draws; Λ = β²_CCT/β²_PBME, bootstrap 95 %; g4 = orbit gain of the correction):

| cell | Λ p2 | Λ Re ρ12 | Λ Im ρ12 | g4 Δ p2 |
|---|---|---|---|---|
| P10 2400 | 0.11 [0.07, 0.35]* | 0.29 [0.22, 0.70]* | 2.8 [0.65, 11.5]* | 1.8 |
| P10 3000 | 9.8 [5.4, 16]* | 46 [16, 88]* | 31 [12, 56]* | 1.3 |
| P10 3600 | 86 [65, 115] | 304 [233, 391] | 237 [180, 306] | 2.2 |
| P20 1200 | 0.01 [0.00, 0.04]* | 0.01 [0.00, 0.01]* | 0.02 [0.00, 0.02]* | 3.8 |
| P20 1500 | 0.35 [0.20, 0.59]* | 0.27 [0.17, 0.40] | 0.31 [0.22, 0.44] | 3.1 |
| P20 1800 | 0.58 [0.47, 0.71] | 1.09 [0.85, 1.40] | 2.3 [1.9, 2.9] | 9.9 |
| P20 3000 | 0.43 [0.34, 0.53] | 4.2 [3.5, 4.9] | 3.7 [3.1, 4.3] | 57 |

(* n_eff < 20 at pilot size.)  Reading: CCT lowers β² by factors 3–100 where it is accurate and raises it where the
registered CCT error exceeds 0.005 (P10 3000, P20 1800, 3000; at P20 only in the coherence channels) and at P10 3600 (CCT mean
accurate within its large SE, trajectory-level correction not small).  This motivated the rule in E.5; G12-G tests it on fresh
streams at 9–12× the pilot size.

## D. Design (fresh random streams)
* Kind Q (orbit PF-CCT), 4 nodes per draw, observables p1, p2, Re ρ12, Im ρ12, trace; base phase θ₀ saved:
  P10, t ∈ {1200, 2400, 3000, 3600, 6000}: 48 units × 25 draws (1,200 draws, 4,800 trajectories);
  P20, t ∈ {600, 1200, 1500, 1800, 3000}: 40 units × 40 draws (1,600 draws, 6,400 trajectories).
  One h/h2 refinement unit (kind Qref) per P0, 10 draws.
* Kind F (forward-only PF-PBME, independent phases; rhs_lean RK4, two half steps per unit interval): p2, Re ρ12, Im ρ12 at the
  same times, 10 units × 100,000 per P0.
* Seeds: PCG64DXSM SeedSequence(20261116, spawn_key): Q (1, i, 7, batch, 0), Qref (1, i, 7, 0, 100), F (1, i, 8, batch, 0);
  bootstrap (9, 0, 7, 0, 0).  Disjoint from G12-D (0, 1), G12-E (2, 3, 4), G12-F (5, 6) (checked by test_registry_g12g).
* Cost (G12-F calibration): 19.3 CPU-h, about 5 h on 4 workers; largest unit 0.24 GB.

## E. Statistics and rules (per P0, t, observable o ∈ {p2, Re ρ12, Im ρ12}; X = PF-PBME node values, Δ = correction, Y = X + Δ)
1. **Infrastructure:** all units complete and finite, one code fingerprint, Δ_trace = 0 exactly, truth files hash-verified.
2. **Closure classes:** β_X, β_Y = RMS b₂; Λ = β_Y²/β_X²; percentile 95 % CI from 2,000 draw resamples.  Certification:
   Kish n_eff = (Σb₂²)²/Σb₂⁴ ≥ 20 for X and Y.  Class: negligible if β_X, β_Y < 10⁻⁶; uncertified if n_eff < 20; increased if
   CI > 1 (or β_X = 0); reduced if CI < 1; inconclusive otherwise.
3. **Orbit efficiency:** g4 = Var_indep/(4 Var(orbit means)), g2 = Var_indep/(2 Var(antithetic pair means)), Var_indep = pooled
   variance of all node values (unbiased for the per-trajectory variance under independent phases); for Δ and Y; bootstrap CI.
4. **CCT and accuracy:** CCT = P̄_F + Δ̄ (Δ̄ = mean of orbit means), SE² = s_F² + s_Δ² (s_Δ from orbit means); e_P = P̄_F − Q,
   e_C = CCT − Q, u_Q by the G12-D rule.  Category (ε = 0.005): A if |e_C| + 1.96 SE + u_Q ≤ ε; B if |e_C| − 1.96 SE − u_Q > ε;
   U otherwise.  G12-F labels (I/W/E/N/U/X, r = 2.4477, tail certificate on Δ orbit means) are reported alongside.
5. **Reliability flag (reference-free):** a cell is flagged if any of its three observables is classed *increased*.
6. **h refinement:** paired h vs h/2 on the Qref draws: |β(h) − β(h/2)| ≤ max(10⁻⁶, 0.05 β(h/2)) for X and Y and
   |mean(Δ_h − Δ_{h/2})| ≤ max(10⁻⁴, 0.25 s_Δ).

**Registered cells:** P10 t ∈ {2400, 3000, 3600, 6000}, P20 t ∈ {1200, 1500, 1800, 3000} (the hybrid-rule PF cells).  Their
p2 accuracy truth is rule E.4 applied to the registered results (G12-F for its five cells, G12-E primary shell otherwise; files
hash-checked by the code): **A** P10 2400 (−0.00242 ± 0.00072), P20 1200 (+0.00016 ± 0.00017), P20 1500 (−0.00009 ± 0.00105);
**B** P10 3000 (−0.00885 ± 0.00142), P20 1800 (−0.01482 ± 0.00285), P20 3000 (−0.01415 ± 0.00187); **U** P10 3600
(+0.00323 ± 0.00271), P10 6000 (+0.00208 ± 0.00402).  P10 1200 and P20 600 are descriptive (onset of closure violation).

## F. Decisions (fixed before results)
* **D1 orbit design.** If the 95 % lower bound of g4 for the p2 correction is ≥ 1 at all eight registered cells, the manuscript
  may recommend quarter-turn orbits for PF-CCT corrections and state the measured gain range; otherwise gains are reported per cell.
* **D2 closure bound.** "CCT reduces the certified closure bound" may be stated only for reduced cells/observables; "the closure
  bound certifies trajectory-level breakdown of the first-order correction" only for increased ones; uncertified and
  inconclusive are reported as such.
* **D3 flag.** Report the flag × accuracy table.  The manuscript may call the flag "consistent with the reference on this
  benchmark" only if no A cell is flagged and every B cell is flagged (U cells are not scored); otherwise it reports the counts.
  No claim of predictive validity beyond this benchmark.
* Registered expectation from the pilot: flags at P10 3000, 3600 and P20 1800, 3000; none at P10 2400, P20 1200, 1500
  (P10 6000 not piloted); D1 pass.  A miss is reported as a miss.
* Nothing here changes the hybrid reporting rule, the registered G12-E/F labels, or any physical equation.

## G. Execution
`run_g12g.cmd` (stages 0, 1, F, Q, A); smoke `configs/g12g_smoke.yaml` first; `package_g12g.cmd`.  Native Windows only for the
production; the VM runs tests and the smoke.

## Amendment A1 (2026-11-21 12:25 Toronto; before any G12-G unit exists) — one algorithm for all momenta
Researcher (12:08): "I think we need to pick only one algorithm that works for all the ranges and corrects the behavior of
PBME."  The hybrid reporting rule (G12E_DECISION_HYBRID.md) switches between two different first-order truncations (exact-density
and PF representations agree only in the exact limit), with thresholds read off G12-D data; it is withdrawn as the method of the
revision.  Its registered results stay on record unchanged.

**Decision (on principle, before G12-G data): PF-CCT with the PF ring n1* = 3/2 is the single algorithm at all six momenta.**
Reasons: one approximation; the PF representation is exact for the QCLE (G12E_PF_DERIVATION.md); it is the only representation
whose first-order correction has a finite variance at every momentum (exact density: tail index α = γ/(3λ) < 2 at P10/P20,
labels X).  The exact-density CCT is reported only as a high-momentum cross-check of representation independence.

**Development screen (S20261121-03, cloud workspace, not evidence; disclosed).**  Forward-only PF-PBME, 5·10⁵ trajectories per
P0 at P30–P100, combined with the G12-E PF corrections: |PF-CCT − QCLE| for p2 mean 0.0011 over the 16 cells (exact-density CCT
0.0010; the paper's PBME 0.0104; PF-PBME 0.0023), ≤ 0.0010 at 14 cells, −0.0068 ± 0.0016 at P30 t = 1200 (PF-PBME −0.0032) and
−0.0081 ± 0.0015 at P30 t = 2000 (PF-PBME −0.0114).  Representation spread |PF − exact density| at P0 ≥ 30, p2: PBME 0.0082 →
CCT 0.0017 (coherences 0.0026 → 0.0011, 0.0027 → 0.0011).

**Design additions** (same seeds scheme, i = momentum index; output sets 7, 8):
* Q groups: P30 t ∈ {800, 1000, 1200, 2000}, 60 units × 40 draws; P40 t ∈ {600, 750, 900, 1500}, 40 × 40; P70
  t ∈ {343, 428.75, 514.5, 857.5}, 25 × 40; P100 t ∈ {240, 300, 360, 600}, 25 × 40; one Qref unit each.
* F units: 10 × 100,000 per added momentum.
* `_unit_f` integrates on the CCT grid of `forward()` (h = choose_h(times, 1), two half steps per interval): bitwise identical to
  the A0 version for integer times, and exact at the non-integer P70 gate times (test: forward vs run_batch_pf, max |Δ| = 0).
* Total 304 units, 31.9 CPU-h (about 8 h on 4 workers).

**Rules.**  D1, D2 and D3 unchanged (D1 and D3 on the eight registered low-momentum cells).  D2 classes, orbit gains and the flag are
reported descriptively at the added cells, with the G12-G accuracy categories (same units; the flag does not use the reference).
New **D4 (single algorithm, 24 cells, p2 primary, coherences reported):** per cell the PF-CCT error (registered G12-F/E value at the
eight low-momentum cells, G12-G at P0 ≥ 30, G12-G replication alongside), category A/B/U (E.4), label against PF-PBME
(G12-F geometry), comparison with the submitted paper's PBME (exact density, G12-D): significantly better if
|e_P,paper| − |e_C| > 1.96 (s_C² + s_paper²)^{1/2}, and the representation spreads |e_P,PF − e_P,EX|, |e_C,PF − e_C,EX| at P0 ≥ 30.
Permitted wording: "PF-CCT reduces the error of the submitted PBME" only for the cells where it is significantly better, with the
count; "PF-CCT corrects PBME at all momenta" only if every cell is A or significantly better than the paper's PBME and no cell has a
resolved regression (W) against PF-PBME; otherwise the counts and the failing cells are stated.  B cells are reported as the
first-order remainder.  Expected from the screen: B or U at P30 t = 1200 and 2000, A at the other P0 ≥ 30 cells.

## Amendment A2 (2026-11-21 12:55 Toronto; before any G12-G unit exists) — curves and adiabatic populations for the revised figures
Researcher (12:36): "pack me whatever is remained from PF-CCT to be run the computations through the package on my local machine
through CMD".  What remained for PF-CCT: the curves of the population and coherence figures and the adiabatic populations.
1. **Output times:** ten per momentum, t_k = kT/10 (k = 1–10).  They contain every gate cell of A0/A1 (0.4T, 0.5T, 0.6T, T and
   P10 t = 1200, P20 t = 600), so D1–D4 are evaluated on exactly the registered cells; the other times are descriptive.
2. **Upper adiabatic population** p_up = Tr[(1 + b̂(R)·σ) ρ]/2, b̂ = b/|b| (b2 = 0): raw observable trace/2 + (S1/2) b̂x(R) +
   (S3/2) b̂z(R) with sympy-exact R-derivatives to third order; lower = 1 − p_up.  The PF representation is exact for any
   physical-sector observable; the harmonic-selection test now includes the class (I + u1(R)σx + u3(R)σz)/2 with generic u1, u3
   (exact selection and coefficients to Taylor order 3).  Q units carry p2, Re ρ12, Im ρ12, ad_x, ad_z (p1 = 1 − p2, trace = 1
   identically); the trace correction (= 0 exactly) is checked on the Qref units, which also carry the trace.
3. **References for p_up** with the G12-D rules (u_Q, P70 rule A1): 07/13 Strang `coef_adiabatic_populations[:, 1]`, 07g, 11
   projected PBME (index 1 = upper; 1.8·10⁻¹³ at t = 0, P100).
4. p_up is reported descriptively (closure class, orbit gains, CCT error, category); the flag stays on p2, Re ρ12, Im ρ12.
5. Cost 60.1 CPU-h (about 15 h on 4 workers), 304 units, largest 0.24 GB; stage-1 tests 18.
