# G12-G on native Windows — closure harmonic selection for PF-CCT

Registration `02_ALGORITHMS/G12G_REGISTRATION.md` with amendments A1 and A2.  PF-CCT (ring n1* = 3/2) is the single algorithm at
all six momenta (A1).  Ten output times kT/10 per momentum (curves for the revised figures; they contain all 24 registered gate
cells) and, besides p2 and the coherence, the upper adiabatic population (A2).

## What it tests
The Gaussian–Hermite closure implies that, on the PF ring, the exactly propagated projected observable depends on the relative
mapping phase only through the harmonics 0 and ±1.  G12-G runs every nuclear draw on four phases θ0 + kπ/2 and measures
1. the orbit efficiency of the first-order correction (unbiased sampling; no physics change);
2. the closure bound β = RMS of the forbidden harmonic, a certified, reference-free lower bound on the trajectory-level error,
   for PF-PBME and PF-CCT, and a reliability flag (a cell is flagged when CCT certifiably increases β);
3. CCT = forward-only PF-PBME mean + orbit-mean correction against the QCLE reference, at every momentum (decision D4: PF-CCT as
   the single algorithm, compared with PF-PBME, with the submitted paper's PBME and, at P0 ≥ 30, with the exact-density CCT).
No equation, kernel, integrator, step or representation changes.  Fresh random streams (output sets 7, 8).

## Steps (from `D:\Paper_SNN_MQCLE\revision_v6`)
1. Smoke test (about 5 min, non-inferential): `run_g12g.cmd --config configs\g12g_smoke.yaml` — expect
   `stage 1 PASS (18/18 tests)`, 11 units, exit code 0.
2. Production (304 units, estimated 60.1 CPU-h, about 15 h on 4 workers; largest unit 0.24 GB): `run_g12g.cmd`.
   Resumable: Ctrl+C or create `13_PIPELINE_RESULTS\g12g\STOP`, then rerun the same command.
3. Package: `package_g12g.cmd`; upload the zip it prints.

## Output
`13_PIPELINE_RESULTS\g12g\SUMMARY_G12G.md`: per cell and observable β for PF-PBME and PF-CCT, Λ = β²_CCT/β²_PBME with 95 % CI and
its class (reduced, increased, inconclusive, uncertified, negligible), the flag, the orbit gains g4/g2 of the correction, and the
CCT error against the QCLE reference with its accuracy category (A within 0.005, B outside, U undetermined) and G12-F label;
decisions D1 (orbit design), D3 (flag vs registered accuracy), D4 (single algorithm: per-cell table and summary); h refinement.  Also `results_g12g.json`, `table_g12g.csv` (every momentum, time and observable: PF-PBME, PF-CCT ± SE, QCLE, u_Q, the paper's
PBME — the data for the revised figures),
`fig_g12g_closure.png`.  Exit codes as G12-F (0 complete and infrastructure PASS; 2 self-test/infrastructure FAIL; 3 incomplete,
rerun; 4 validation failure; 130 interrupted, rerun).
The VM test run is kept in `13_PIPELINE_RESULTS_G12G_VMTEST313` (not evidence).
