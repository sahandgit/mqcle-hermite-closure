# G12-F on native Windows — confirmatory resolution of the unresolved PF-CCT cells

Registration `02_ALGORITHMS/G12F_REGISTRATION.md`.  Targets: p2 at P10 t = 2400, 3000, 3600 and P20 t = 1200, 1500 (primary
shell n1* = 3/2), the five cells G12-E left unresolved.

## What changed and why
The G12-E labels were limited by the noise of the PF-PBME read-out, not by the correction.  G12-F estimates the two parts
separately, as G12-D already does: CCT = (PF-PBME mean from 2,000,000 forward-only trajectories per momentum) + (mean correction
from 6,000–48,000 PF-CCT trajectories).  Fresh random streams; G12-E data are not pooled.  Memory estimates now come from the
measured G12-E peaks, so all 4 workers can run.  New label N: the first-order correction is resolved to be below 0.005.

## Steps (from `D:\Paper_SNN_MQCLE\revision_v6`)
1. Smoke test (about 5 min, non-inferential): `run_g12f.cmd --config configs\g12f_smoke.yaml` — expect `stage 1 PASS (11/11 tests)`,
   7 units, exit code 0.
2. Production (estimated 51 CPU-h, about 13 h on 4 workers): close memory-heavy programs first (about 3 GB free lets all 4
   workers run), then `run_g12f.cmd`.  Resumable: Ctrl+C or `13_PIPELINE_RESULTS\g12f\STOP`, then rerun.
3. Package: `package_g12f.cmd`; upload the zip it prints.

## Output
`13_PIPELINE_RESULTS\g12f\SUMMARY_G12F.md`: per cell the reference PBME, the mean correction, CCT − QCLE, the label
(I improves, E within 0.005, N correction negligible, W regression, U unresolved, X tail check failed), the PBME consistency z
between the two independent PBME estimates, and h refinement.  Exit codes as G12-E.
The VM test run is kept in `13_PIPELINE_RESULTS_G12F_VMTEST313` (not evidence).
