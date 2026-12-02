# G13-DW and G13-DWR — superseded by G13-2D-CI (2026-11-22)

Researcher directive (2026-11-22, 13:18 Toronto, "Mandatory model replacement — G13"): the one-dimensional anharmonic double well is not
the Reviewer-1 benchmark.  It is replaced by the two-dimensional anharmonic double-well conical intersection G13-2D-CI,
H = [(Px²+Py²)/2M + β(x²−a²)² + ½Mω_y²y²] I₂ + κxσ_z + λyσ_x,  [∂_x h, ∂_y h] = 2iκλσ_y ≠ 0.
Benchmark scope (researcher): the Tully dual avoided crossing and G13-2D-CI only; no other benchmark Hamiltonian.

- G13-DW (G13DW_REGISTRATION.md fb32d5b7…, G13DW_DERIVATION.md 49fa529a…, configs/g13dw_code_manifest.json 30e91ea0…, pilot
  14_AUDIT/G13DW_PILOT, Windows smoke 13_PIPELINE_RESULTS_G13DW_SMOKE, VM tests 13_PIPELINE_RESULTS_G13DW_VMTEST313 and _dev1):
  preserved unchanged.  No production unit was run.  Its parameter optimisation and production campaign are stopped; do not run
  run_g13dw.cmd.  Its one-dimensional results are not evidence for G13-2D-CI.
- G13-DWR (same-day redesign of the 1-D double well): registration draft a981342f… and pre-code clarification e0c5ec64… only; no code,
  pilot or unit.  Both kept in 06_LOCAL_EXECUTION/session_records/superseded/ (S20261122-04_G13DWR_*).
- G13-2D-CI may reuse G13-DW infrastructure (runner, seeds, resources, PF/CCT trajectory code, analysis patterns) only after its own tests.
