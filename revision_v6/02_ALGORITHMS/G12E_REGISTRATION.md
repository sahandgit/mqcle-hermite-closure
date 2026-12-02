# G12-E registration — PF-CCT low-momentum study, integrator stability, domain certification, reference compilation

Session S20261119-03.  Written before any G12-E code exists.  Researcher instruction (2026-11-19 15:00 Toronto): "Can you
patch it so that I run it on my local machine. Also, make it run for a long time so we test also the stability of the
integrator. Anything which we need to make correct decisions should be in that package."  Basis:
`14_AUDIT/CCT_MECHANISM/REPORT.md` v2 (`aaa80895…`); derivation `02_ALGORITHMS/G12E_PF_DERIVATION.md`.

## A. Scope and constraints
1. New *representation* PF(n1*) of the initial state and of the observables.  PBME propagation, the first-order Dyson term,
   the adjoint sensitivity machinery and the quadrature are those of G12-D.  No second-order term, no new propagation
   algorithm, no change to the QCLE references (never replaced by CCT), no clipping, no data-dependent renormalisation (the
   only normalisation is the exact t = 0 constant of the projected estimator, fixed by n1*).
2. G12-D code, configuration, units and classifications are not modified; G12-E adds new files only.
3. Production stages (E, S) run on native Windows only; the Cowork VM runs unit tests, smoke tests and a cost/variance pilot.
4. No manuscript edit, no anharmonic stage.

## B. PF-CCT definition (Tully model, traceless convention of `models.Tully`: h0 = 0)
1. Initial density: ring n1 = n1*, n2 = 1/4, uniform relative phase θ:
   x0 = (s0*, √n1* cos θ, √n1* sin θ, n1* − 1/4, R, P), s0* = n1* + 1/4, weight 1;
   R ~ N(−15, (10/P0)²), P ~ N(P0, (P0/20)²), θ ~ U(0, 2π).
2. Observables (projected, normalised by the t = 0 projected identity): O = e^{−2(s0−s0*)} ℓ, ℓ = (c0 + c·(s0,S1,S2,S3))/(s0* − 1/2),
   p1 (−1/4; 1/2, 0, 0, 1/2), p2 (−1/4; 1/2, 0, 0, −1/2), Re ρ12 (0; 0, 1/2, 0, 0), Im ρ12 (0; 0, 0, −1/2, 0), trace (−1/2; 1, 0, 0, 0)
   (ρ12 = ⟨1|ρ|2⟩, Im ρ12 = −S2/2 convention of G12-C).
3. PBME value ℓ(Φ_t x0) (s0 is conserved exactly, so the Gaussian factor is 1 on the shell).
4. Correction ΔO = ∫_0^t κ_PF(s) ds with κ_PF = κ_lin + q ∂_P U − ½ Σ_a (V y_a) ∂_a∂_P U at x(s), U = ℓ∘Φ_{t−s}, κ_lin the G12-D kernel,
   q = h0′(s0 − 1) + b′·S, V s0 = 2(h0′ s0 + b′·S), V S_i = 2(h0′ S_i + b_i′ s0); sum over nuclear degrees of freedom.  Verified
   symbolically for real-symmetric h (b2 ≡ 0); the code refuses a model with b2′ ≠ 0.
5. Numerics as G12-D: grid step h = choose_h(times, hmax = 1); RK4 with two half steps per interval; adjoint RK4; composite Simpson.
6. Shells n1* ∈ {5/4, 3/2, 2}.  **Primary n1* = 3/2** (E[n1] of the exact density), fixed before any PF-CCT result exists;
   5/4 and 2 form the sensitivity pair.

## C. Stage E — PF-CCT production
1. P0 ∈ {10, 20, 30, 40, 70, 100}; output times = G12-D times (P70 amendment A1 included).
2. A unit is one batch of B = 120 draws (R, P, θ) evaluated for all three shells (common random numbers).  Batches: 50 at
   P10, P20, P30 and 25 at P40, P70, P100, so N = 6,000 / 3,000 per shell.
3. Refinement: one unit per P0, B = 40 draws × 3 shells, at h and h/2.
4. Seeds: PCG64DXSM SeedSequence(20261116, spawn_key = (1, P0 index, 2, batch, 0)); refinement (1, i, 2, 0, 1).  Registry checked
   for duplicate keys, stream fingerprints and uids.
5. Cost (G12-D-calibrated): about 75 worker-h.

## D. Stage S — integrator and long-time stability
1. S1, forward PBME only (`g12a.rhs_lean`, equal to `trajectories.rhs` for Tully — unit-tested): P0 ∈ {10, 20, 30}; ensembles
   PF(5/4), PF(3/2), PF(2) (shared draws) and EX (sign-optimal exact density, own draws), N = 2,000 each; grid steps
   h ∈ {1, 1/2, 1/4}, one unit per (P0, h); final time 4T (T = G12-D final time); checkpoints {T/2, T, 2T, 3T, 4T}.
   Records: observables per h; per-trajectory state differences between h levels and the observed order; energy
   E = P²/2M + V_b + b·S and Casimir |S|² − s0² drift; dwell time in |R| < 6; sensitivity by a finite-difference partner
   (δP0 = 1e−7) at h = 1/2.  Seeds (1, i, 3, 0, 0) PF, (1, i, 3, 0, 2) EX (identical across h).
2. S2, CCT at long time: P0 ∈ {10, 20, 30}; PF(5/4) and PF(2) on shared draws, 4 units of B = 60 draws (N = 240 per shell);
   EX at P20 and P30, 2 units of B = 120 (N = 240); output times {T, 2T}; each unit at h and h/2.  Seeds (1, i, 4, b, 0) PF,
   (1, i, 4, b, 2) EX.
3. Cost about 10 worker-h.

## E. Analysis rules (prospective for stages E and S; post hoc for the G12-D re-analysis)
1. Infrastructure: every unit complete and finite; one code fingerprint; for every PF trajectory ΔO_trace = 0 exactly and
   |PBME trace − 1| ≤ 1e−12.
2. Tail certificate per cell (P0, shell, t, observable), X_i = per-trajectory ΔO: L1 = max X_i² / Σ X_i² ≤ 0.10 and
   n99 ≥ 0.05 N, n99 = number of largest |X_i| carrying 99 % of Σ X_i².  Hill index at k = N/100 reported, not gated.
   A cell that fails is labelled X (not assessable) and receives no accuracy label.
3. Accuracy per cell with a QCLE frame: θ = (e_P, e_C) = (PBME − Q, CCT − Q), CCT = PBME + ΔO per trajectory; Σ = sample
   covariance of the per-trajectory pairs / N; u_Q = G12-D rule G (A1 at P70).  With r = √χ²₂(1 − α):
   the region meets e_C = e_P iff |θ̂_C − θ̂_P| ≤ r √(Σ_PP + Σ_CC − 2Σ_PC);
   it meets e_C = −e_P iff |θ̂_C + θ̂_P| ≤ r √(Σ_PP + Σ_CC + 2Σ_PC) + 2u_Q.
   If it meets neither: **I** (resolved improvement) if |θ̂_C| < |θ̂_P|, else **W** (resolved regression).  Otherwise **E** if
   |θ̂_C| + r √Σ_CC + u_Q ≤ ε (ε = 0.005), else **U**.  Per point α = 0.05 (r = 2.4477) and Bonferroni over the 24 primary
   population cells (α = 0.05/24, r = 3.5131).  Labels for every shell; decisions use the primary.
4. Systematicity per cell: (d_P, d_C) = (PBME(5/4) − PBME(2), CCT(5/4) − CCT(2)), per-trajectory pairing, the same geometry
   with u_Q = 0: **R** (resolved reduction |d_C| < |d_P|), **G** (resolved growth), **U**.
5. h consistency (refinement units): per cell, pass if |mean(ΔO_h − ΔO_{h/2})| and |mean(O_h − O_{h/2})| ≤ max(1e−4, 0.25 SE_cell).
6. Stability: S1 passes for an ensemble if |⟨p2⟩_h − ⟨p2⟩_{h/2}| ≤ 1e−4 for (1, 1/2) and (1/2, 1/4) at every checkpoint;
   observed order, drifts and sensitivities reported.  Required to pass for the PF ensembles; EX reported (expected to fail at
   low momentum through dynamical sensitivity, which the order and sensitivity records distinguish from integrator error).
   S2 passes for PF if |mean(ΔO_h − ΔO_{h/2})| ≤ max(1e−3, 0.25 SE of the stage-E cell at T) at T and 2T; tail certificate
   at 2T reported.
7. G12-D re-analysis (post hoc; the tail thresholds were chosen after seeing these data): rules E.2 and E.3 with the G12-D
   definitions (CCT = r11 + Δ̄; Σ from the r11 SEM and the Δ̄ SE), side by side with the original R2 labels, which stay unchanged.
8. Reference compilation per gate cell: Q07 (13_P20 wide box at P20), Q07g, |Q07 − Q07g|, the 10b independent grid where
   archived, the 07c acceptance flag, QCLE − exact quantum where archived.

## F. Interpretation, fixed before any result
* **D1, PF-CCT supported at low momentum:** E.1 passes; E.2 passes for the primary at P10 and P20 at every gate time; E.3
  primary population labels are I or E at P10 and P20, none W; E.4 shows no G; E.5 and E.6 pass.
* **D2, estimator cured but first-order term insufficient:** E.2 passes for the primary at P10 and P20, but some primary
  population label there is W, or E.4 shows G.
* **D3, PF does not cure the estimator:** E.2 fails for the primary at P10 or P20.
* At P30–P100 the PF labels are compared with the G12-D labels; a W for PF where G12-D has I or E is reported as a
  regression of the representation.  Coherences are reported; they are not decision-critical at these sample sizes.
* No outcome adopts PF-CCT automatically; the researcher decides.  No manuscript change before that decision.

## G. Execution
`run_g12e.cmd` (native Windows): stages 0 (environment, reference and code hashes, including the G12-D code manifest),
1 (G12-E self-tests, including the finite-difference test of κ_PF and the symbolic tests), S, E, A (analysis incl. G12-D
re-analysis and reference compilation).  Resumable atomic units, STOP file, Ctrl+C exit 130, memory-aware admission, one
fresh worker per unit (G12-D runner).  Exit codes as G12-D (0 analysis complete, 2 an infrastructure gate failed, 3 incomplete,
4 validation failure, 130 interrupted).  Scientific outcomes D1–D3 do not change the exit code.  Smoke configuration:
non-inferential.  Amendments are appended below, dated, before any unit they govern exists.

## Amendment A1 (2026-11-19, before any G12-E unit exists, smoke units included)
1. S1 is one unit per P0 that integrates the three grid steps h = 1, 1/2, 1/4 in sequence from identical draws (one spawn key
   per unit; section D.1 said one unit per (P0, h)).  Scientific content and cost unchanged.
2. Hill index reported at k = max(10, N/100) (identical to N/100 for every production cell).
3. Section F is evaluated on the population cells (p2); coherence labels are reported, as F already states.
4. The S2 threshold of E.6 uses the stage-E standard error of the same shell at the final gate time T.
5. Stage 1 self-test failure gives exit code 2.  `--allow-unfrozen` exists for development runs on the VM only; a native
   production run requires the frozen G12-E code manifest (`configs/g12e_code_manifest.json`).
