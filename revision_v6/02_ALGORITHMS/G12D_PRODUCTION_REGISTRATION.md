# G12-D — Tully production and C6 diagnostic: registration (v1)

Registered 2026-11-16, session S20261116-05, **before** any G12-D production or C6 code was written or executed.
Authority: researcher instruction G12-D (2026-11-16). CCT is the single selected algorithm; physical equations,
the backward-adjoint implementation and all reference datasets are unchanged. No manuscript edit; no anharmonic
CI benchmark. Expensive work runs only on the user's native Windows machine; the VM runs inexpensive tests only.

Retained classifications (not relabelled): G12 pilot gate **FAIL**; G12-A decision **SUPPORTS ADVANCEMENT
(fragile)**, R2 gate as recorded; G12-C C0–C5 **PASS**, C6 **UNRESOLVED**, C7 no implementation defect.
Production is authorised by G12-D *despite* the retained pilot FAIL (config flag `override_pilot_gate`, cited in
every report). This is an authorisation override, not a re-classification.

## A. Model, initial state, references
* Tully dual avoided crossing, `models.Tully()` defaults (A 0.10, B 0.28, C 0.015, D 0.06, E0 0.05, M 2000).
  Initial diabatic state 1; R0 = −15, σ_R = 10/P0, σ_P = P0/20; sampler `signopt` (manuscript; as G12/G12-A).
* P0 ∈ {10, 20, 30, 40, 70, 100}.
* QCLE primary Q: `07_coefficient_propagation_P{P0}.h5` (grid); P20: `13_P20_wide_momentum_box.h5` (07 format).
  QCLE independent: `07g_gh_coefficient_propagation_P{P0}.json` (Gauss–Hermite history, T/40 spacing).
  PBME reference r11 ± s11: `11_pbme_projected_P{P0}.json` (p2: `diabatic.cv`; coherences: `coherence.re/im`).
  Exact quantum p2 (`se_populations`) is reported descriptively only.
  All read-only; hashes in `configs/reference_manifest_g12d.json`, cross-checked against `../MANIFEST.sha256`.
* Conventions (G12-C): ρ12 = ⟨1|ρ|2⟩; Re ρ12 = S1/2 = u_x/2, Im ρ12 = −S2/2 = −u_y/2; p_j = n_j − ½; trace
  estimator s0 − 1. Quantum `se_coherence_*` arrays store ρ21; they are conjugated only when plotted (documented
  conversion). No other conversion except G (P70 interpolation of 07g for u_Q only).

## B. Observables and output times
Primary: p2 (ρ22). Mandatory secondary: Re ρ12, Im ρ12. Further secondary (no gate): trace, ⟨P⟩.
Times: t_c = 30000/P0; t_{1,2,3} = 10·round(f·t_c/10), f = 0.8, 1.0, 1.2; t_4 = T (last 07 frame).

| P0 | t1 | t2 | t3 | T | h |
|---|---|---|---|---|---|
| 10 | 2400 | 3000 | 3600 | 6000 | 1 |
| 20 | 1200 | 1500 | 1800 | 3000 | 1 |
| 30 | 800 | 1000 | 1200 | 2000 | 1 |
| 40 | 600 | 750 | 900 | 1500 | 1 |
| 70 | 340 | 430 | 510 | 857.5 | 5/6 |
| 100 | 240 | 300 | 360 | 600 | 1 |

h = `util.choose_h(times, 1.0)`. P70 differs from `tully.times_for` (343, 428.75, 514.5): those frames do not
exist in the 07 or 11 P70 files (the superseded `tully_production` block would have failed there).

## C. Estimators
Unit = 120 trajectories; O_k(t) and ΔO_k(t) (adjoint sweep, composite Simpson) at all four times on the same
trajectories (paired by construction). Δ̄ = N⁻¹Σ wΔO, m0 = N⁻¹Σ wO.
Primary CCT = r11 + Δ̄ (combined, as G12/G12-A). Secondary: direct m0 + Δ̄.
e_P = |r11 − Q|, e_C = |CCT − Q|, D = e_P − e_C, E_rem = Q − CCT (exact full remainder at reference level).

## D. Sampling counts and sequential rule
* N = 12,000 per P0 (100 batches × 120), identical at all four times. Fixed in advance.
  Basis: pilot per-trajectory SD of wΔO ≤ 0.16 (P30/P40, p2/Re/Im, all times) ⇒ se(Δ̄) ≤ 1.5e-3; s11 ≤ 1.2e-3.
  Cost estimate ≈ 21 CPU-h on the user's 4-core machine (±50 %), ≈ 6–8 h wall with 4 workers.
* Refinement: 40 trajectories per P0 (independent stream), each at h and h/2, all four times.
* Sequential rule: one analysis at completion. Interim progress summaries are descriptive, carry no class and
  cannot trigger stopping or extension. No optional stopping. Any extension requires a new registered
  amendment; the N = 12,000 analysis remains primary.

## E. Random streams
`rng = np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence(20261116, spawn_key=key)))`,
key = (model_id, momentum_index, output_index, batch_index, replicate_index):
model_id 1 Tully, 2 anharmonic CI (reserved), 9 analysis bootstraps; momentum_index = position of P0 in
(10, 20, 30, 40, 70, 100); output_index 0 production time set, 1 C6 time set; replicate_index 0 main,
1 h-refinement. Every unit stores its key. Before running, the registry is checked for duplicate keys and
duplicate stream fingerprints; a replay test recomputes a unit from its key bit-for-bit. G12/G12-A/G12-C units
are not pooled with G12-D units; no legacy stream is reused.

## F. Numerical tolerances and failure conditions
RK4 (two half-steps) forward, adjoint RK4 backward, composite Simpson (3/8 tail): unchanged.
δ_t = (16/15)(|mean w(ΔO_h − ΔO_{h/2})| + 2 sd/√40) per time and observable.
* N1: δ_t ≤ 0.1·U_stat, U_stat = (s11² + se(Δ̄)²)^{1/2}, at every population point (reported for coherences).
  δ_t also enters the bootstrap as a uniform bias ±δ_t.
* N2: all per-trajectory values finite. A non-finite unit is preserved (never dropped) and its P0 fails.
* N3 (stage 1, blocking): G12-A smoke criteria — regression ≤ 1e-9 vs the VM reference, forward jets vs
  adjoint ≤ 1e-6 — plus the existing self-tests and the G12-D self-tests.
* Unit failures are logged (`logs/failures.jsonl`), never hidden, and retried on the next run. A stage with a
  missing unit is INCOMPLETE. Aggregation runs over the registry, so no unit can be counted twice.

## G. QCLE reference uncertainty
u_Q = max(|Q07 − Q07g|, 1e-6), uniform bias ±u_Q (as G12-A). P70 t ∈ {340, 430, 510} (no 07g frame):
Q07g by cubic Lagrange interpolation on the four nearest 07g frames (I3); u_Q = |Q07 − I3| + |I3 − I2|
(I2 quadratic, three nearest), floor 1e-6. Data files are not modified.

## H. Inference (R2 of G12-A, unchanged)
Parametric bootstrap, 200,000 draws: r11 + s11·Z1, Q + u_Q·U(−1,1), Δ̄ + se(Δ̄)·Z2, ±δ_t·U(−1,1).
Class at ε ∈ {2.5e-3, **5e-3**, 1e-2}: I if LCB(D) > 0; E if e_P ≤ ε, e_C ≤ ε, LCB(e_C) ≤ ε (E* if UCB(e_C) ≤ ε);
W if UCB(D) < 0 and e_C > ε; U otherwise. Levels: per-point two-sided 95 % (primary, as G12-A); Bonferroni
family-wise (populations 1 − 0.05/24, coherences 1 − 0.05/48) reported as sensitivity.
Resolved regression: UCB(D) < 0 (listed for every point and observable, any ε). Consistency: |m0 − r11| /
(se0² + s11²)^{1/2} ≤ 4. U is never read as equality.

## I. Gates
Blocking: stage 0 PASS (Python ≥ 3.10, dependencies, both reference manifests, code manifest, config schema);
stage 1 PASS (incl. N3). **Population gate** (stage 3 status) PASS iff all units complete, N1/N2 hold and
consistency ≤ 4 at all 24 population points, every p2 point is I or E at ε = 5e-3 (95 %), I wherever
e_P > ε, and no W at any ε in the band; FAIL otherwise; INCOMPLETE if units are missing. The Bonferroni
version is reported. Coherences: classes, resolved regressions and E_rem reported; not part of the gate.
P30 t = 2000 is reported explicitly.

## J. C6 mechanism diagnostic (stage 3c, optional)
P30, t_k = 600 + 100k, k = 0..14; N = 4,800 (40 × 120, output_index 1) + 40-trajectory refinement.
E_rem,o(t_k) for p2, Re, Im; rotating-frame coherence error δ̃_k = e^{−iE0 t_k}(E_Re + iE_Im) (W1 frame).
Linear functionals L = Σ c_j X_j: Δ̄ part paired per trajectory (sd_Δ); r11 part sd_r = Σ|c_j|s_j (worst-case
time correlation); bounds B = Σ|c_j|(u_Q + δ_t). CI95 = L ± (1.96(sd_Δ² + sd_r²)^{1/2} + B); components reported.
Total change Δ = X_14 − X_0; window changes S = X_{k+m} − X_k, m ∈ {1, 2}; fraction f = Re(S Δ̄*)/|Δ|²; a
complex quantity is "resolved" if the CI of its component along the point-estimate direction of Δ excludes 0.
LOCALIZED in [t_k, t_{k+m}] iff Δ resolved, f ≥ 0.5 and S resolved (smallest m, then earliest k);
GRADUAL iff Δ resolved and no window with m ≤ 2 has f ≥ 0.5; UNDETERMINED otherwise.
W1 (legacy streams, N = 2,400, 1300–2000) and the production P30 points are independent replicates (z reported).
Not implemented (requires authorisation): any second-order (two-excess-coupling) Dyson term. A PBME-based
second-order term is not the remainder; E_rem above is the full remainder. Prepared design only: λ-scaling
of C in the independent grid QCLE solver, Δ2 ≈ [O(λ) + O(−λ) − 2 O(0)]/(2λ²).

## K. Outputs
`13_PIPELINE_RESULTS/g12d_production/` and `g12d_c6/` (units, results JSON, CSV, summary MD, figures, logs);
existing `tully_pilot/`, `g12a/`, `g12c/` untouched; overwritten run records are archived under `logs/history/`.

## Amendment A1 (pre-execution, 2026-11-16, S20261116-05; before any production or C6 unit exists)
Trigger: VM self-test T1 (run `S20261116-05_T1`, preserved) evaluated rule G at P70 t ∈ {340, 430, 510}: the 07g
history (spacing 21.4375 a.u., ≈ 5.9 frames per E0 period) interpolates poorly, giving u_Q = 5.9e-4–1.5e-3 (p2) and
up to 3.9e-3 (Re ρ12) / 7.9e-3 (Im ρ12): valid but needlessly loose. Only reference data were inspected; no CCT result
exists. Replacement for P70 only (all other P0 and C6 unchanged):
* P70 times = {343, 428.75, 514.5, 857.5} (exact 07g frames 16, 20, 24, 40 of 40; identical to `tully.times_for(70)`);
  h = choose_h = 85.75/86.
* At t1–t3: Q = 07g (exact frame; the Gauss–Hermite reference used for the manuscript populations);
  r11 = cubic Lagrange interpolation of the 11 PBME series (5 a.u. spacing, four nearest frames), s11 = max of the
  sems of those frames; u_Q = |Q07g − I3[07]| + |I3[07] − I2[07]| + |I3[r11] − I2[r11]| (07 at 10 a.u. spacing),
  floor 1e-6. The r11 interpolation bound is added to u_Q (e_P and e_C depend on r11 − Q only, so this is exact in
  form and conservative in size). Expected: u_Q(p2) 1.6e-4–3.7e-4, u_Q(Re) ≤ 5.0e-4, u_Q(Im) ≤ 1.5e-3.
* At T = 857.5 all three references have frames; rule G applies unchanged.
