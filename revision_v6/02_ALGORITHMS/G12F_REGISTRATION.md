# G12-F registration — confirmatory resolution run for the unresolved PF-CCT cells (S20261120-03)

Written before any G12-F code.  Researcher instruction (2026-11-20 20:20 Toronto): "Fix whatever is needed. then we need to run
those unresolved one through the package in my local machine to be sure that they are resolved."  Basis: G12-E
(`13_PIPELINE_RESULTS/g12e/`, registered interpretation undetermined) and the hybrid reporting decision
(`G12E_DECISION_HYBRID.md`: PF-CCT, n1* = 3/2, at P10 and P20).

## A. Targets
The five primary population cells labelled U in G12-E: p2 at P10 t = 2400, 3000, 3600 and P20 t = 1200, 1500.  Coherences are
not targeted (per-trajectory correction SD 2–5; resolution would need N ~ 10^6 per cell).

## B. Diagnosis of the G12-E U labels (pilot = G12-E data)
G12-E estimated CCT with the paired per-trajectory value O + ΔO.  Its per-trajectory SD (0.20–0.60) is dominated by the PF-PBME
read-out, not by the correction (ΔO SD 0.007 at P20 t = 1200, 0.076 at P10 t = 2400, 0.078 at P20 t = 1500; 0.30–0.60 at
P10 t = 3000/3600).  Fix: estimate the two expectations separately, as G12-D already does with CCT = r11 + Δ̄:
  CCT = P̄ + Δ̄,  P̄ = PF-PBME mean from an independent forward-only sample (cheap, N_P = 2,000,000 per P0),
  Δ̄ = mean PF correction from PF-CCT trajectories.  Var(CCT) = s_P² + s_Δ²; e_P = P̄ − Q, e_C = e_P + Δ̄,
  Σ = [[s_P², s_P²], [s_P², s_P² + s_Δ²]] (the samples are independent).
Pilot power (80 %, point estimates of G12-E taken as true): P20 t = 1200 and 1500 resolve with N_Δ = 6,000; P10 t = 2400 needs
N_Δ ≈ 9,000 for E (I/W would need ≈ 80,000); P10 t = 3600 needs N_Δ ≈ 40,000 for I; P10 t = 3000 cannot be resolved as I, W or E
(correction ≈ 0, |e_C| ≈ 0.006 > ε) — see label N below — and needs N_Δ ≈ 41,000 for N.

## C. Design (fresh random streams; G12-E data are not pooled into the confirmatory analysis)
* PF ring n1* = 3/2 (registration G12-E B.1–B.5 unchanged: same kernel, integrator, h = choose_h(times, 1)).
* Correction units (kind D), primary shell only, one output-time set per group:
  group A: P10, t ∈ {3000, 3600}, 200 units × B = 240 (N_Δ = 48,000);
  group B: P10, t = 2400, 100 units × B = 120 (N_Δ = 12,000);
  group C: P20, t ∈ {1200, 1500}, 50 units × B = 120 (N_Δ = 6,000).
  One h/h2 refinement unit per group (B = 40).
* PBME reference units (kind R), forward only (`rhs_lean`, RK4 two half steps, h = 1): P10 and P20, 20 units × 100,000
  trajectories each (N_P = 2,000,000 per P0), p2 recorded at the target times.
* Seeds: PCG64DXSM SeedSequence(20261116, spawn_key): D (1, P0 index, 6, batch, group), refinement (1, i, 6, 0, 100 + group),
  R (1, i, 5, batch, 0); group = 0, 1, 2 for A, B, C.  Disjoint from G12-D (0, 1) and G12-E (2, 3, 4).
* Memory model from measured G12-E peaks (E P10: 388 MB for 360 columns × 6,001 steps): 0.1 GB + 1.3 × 0.388 GB × (columns ×
  steps)/(360 × 6,001); reserve 0.75 GB.  Estimated ≈ 45 CPU-h (≈ 11–12 h on 4 workers).

## D. Rules
1. Infrastructure: all units complete, finite, one code fingerprint; ΔO_trace = 0 exactly.
2. Tail certificate (G12-E E.2) on each Δ sample; failure → X.
3. Labels per cell, r = 2.4477 (per point) and r = 3.0349 (Bonferroni over the five cells): the G12-E E.3 geometry (I, W, E) with
   the Σ above and u_Q = G12-D rule G; then, if neither I, W nor E: **N** (correction resolved negligible) if
   |Δ̄| + r s_Δ ≤ ε (ε = 0.005); otherwise U.
4. Consistency: z = (paired PBME mean of the D units − P̄)/√(se_paired² + s_P²); |z| ≤ 3 required per cell.
5. h consistency (refinement units): |mean(ΔO_h − ΔO_{h/2})| ≤ max(1e−4, 0.25 s_Δ).
6. A cell is **resolved** if its per-point label is I, W, E or N.  W is a resolved regression and is reported as such.
7. Reported, not gated: Bonferroni labels; G12-E label and values side by side; per-trajectory SDs.

## E. Interpretation (fixed before results)
I: CCT improves on PF-PBME; E: CCT within 0.005 of QCLE; N: the first-order correction is resolved to be below 0.005 (CCT ≈ PBME);
W: resolved regression (limitation); U: still unresolved at this budget.  No outcome changes the hybrid reporting rule; results
enter the manuscript as reported, including W.

## F. Execution
`run_g12f.cmd` (stages 0, 1, R, D, A); smoke `configs/g12f_smoke.yaml` first; `package_g12f.cmd`.  Native Windows only for the
production; the VM runs tests and the smoke.  Amendments are appended, dated, before any unit they govern exists.
