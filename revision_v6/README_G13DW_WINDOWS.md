# G13-DW on native Windows — QCLE failure in a two-state quartic double well, all methods

Registration `02_ALGORITHMS/G13DW_REGISTRATION.md` (amendments A1, A2, L); derivation `02_ALGORITHMS/G13DW_DERIVATION.md`;
development pilot `14_AUDIT/G13DW_PILOT/` (not evidence).

## Model and claim being tested
H = P²/2M + V(R) + κR σz + Δ σx, M = 2000 (a.u.).  DW: V = V‡(R²/a² − 1)², V‡ = 0.016, a = 0.4, κ = 0.0125, Δ = 0.002 (donor state 1
in the left well, acceptor state 2 in the right well, degenerate by symmetry).  HO control: V = ½Mω²R², ω = 0.02, same κ and Δ.
Initial state: donor-well Gaussian on state 1, P0 = 0; T = 4900 a.u. (about 16 well periods).
Exact statement (Theorem T1, verified symbolically and numerically in stage 1): the exact partial-Wigner equation is the QCLE plus the
single term −(ħ²/24)V'''(R)∂_P³ρ_W; in the HO control that term vanishes and QCLE is exact.  In the DW the transfer needs proton
tunnelling, which QCLE cannot produce.
Methods: quantum (split operator), QCLE (Strang), Gauss–Hermite coefficients (closure; reduced grid 256 × 512), projected PBME,
PF-PBME, PF-CCT.  The submitted solvers in `..\src` and `..\scripts\07g...` are imported unchanged; stage 0 checks their hash.
Gates: C1 (HO: Strang = quantum ≤ 1e-5), C2 (GH = Strang on the same grid ≤ 1e-6), C3a (quantum converged ≤ 1e-4; QCLE uncertainty
reported).  Decisions: D1 (QCLE failure, resolved gap ≥ 0.05), D2 (method errors vs QCLE and vs quantum), D3 (wording).

## Steps (from `D:\Paper_SNN_MQCLE\revision_v6`)
1. Smoke test (a few minutes, non-inferential): `run_g13dw.cmd --config configs\g13dw_smoke.yaml` — expect `stage 0 PASS`,
   `stage 1 PASS (9/9 tests)`, 36 units, exit code 0.
2. Plan only: `run_g13dw.cmd --dry-run` — about 70 CPU-h, about 18 h on 4 workers; largest unit about 2 GB.
3. Production: `run_g13dw.cmd` (136 units).  Resumable: Ctrl+C or create `13_PIPELINE_RESULTS\g13dw\STOP`, then rerun the same command.
   The longest units (Gauss–Hermite, fine QCLE grids) take several hours each; the log shows progress per unit.
4. Package: `package_g13dw.cmd`; upload the zip it prints.

## Output
`13_PIPELINE_RESULTS\g13dw\SUMMARY_G13DW.md` (gates, decisions, ρ22 tables for DW and HO with errors against QCLE and quantum and their
categories), `results_g13dw.json`, `table_g13dw.csv` (every model, registered time, observable and method), `fig_g13dw.png`.
Exit codes: 0 complete and infrastructure PASS (the scientific outcome does not change it); 2 self-test or infrastructure FAIL;
3 incomplete, rerun; 4 validation failure (e.g. a changed file); 130 interrupted, rerun.
The VM test run is kept in `13_PIPELINE_RESULTS_G13DW_VMTEST313` (not evidence).
