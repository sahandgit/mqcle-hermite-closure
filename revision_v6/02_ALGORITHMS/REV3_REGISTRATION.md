# REV3 — P0 = 10 PBME time step at production size; PBME time-step checks at P30–P100; QCLE-reference error bounds per momentum; tangent-map sensitivity analysis on G13-2D-CI (S20261201-01)

Registered 2026-12-01 (UTC) before any REV3 code. Production on native Windows only. The VM is used for tests only; cloud runs are development.

## 0. Disclosure
1. **P0 = 10 PBME time step.**
   - REV1 item 4.1 (native Windows, 2026-11-24) gave |Δρ(T)| = 2.34e-4 with SEM 3.20e-4 for Δt 0.5 vs 0.25 at 2·10^4 samples. The ratio to the production SE was 2.53 against the criterion 0.1: FAIL.
   - REV2 excluded the item. The researcher reversed that on 2026-11-30 (20:06 Toronto): "If it's the case, we need to compute and store that."
   - The REV1 result and the REV2 exclusion stay on record unchanged.
2. **Researcher decision, 2026-11-30 (Toronto), on the P10 QCLE cross-checks.**
   - RK4 (10b) and Strang (07) are not rerun.
   - The limits at those momenta are reported with their error bounds (boundary mass).
   - GH solutions exist for every momentum. Section 3.E implements this.
3. **SENS was developed first.** A development version of the SENS units ran in the cloud on 2026-11-30 (`14_AUDIT/SENS_DEV`, manifest.sha256, not evidence; sens_dev.py 2be40aa6). Its numbers informed this registration:
   - the window |x| < 0.1;
   - the cases;
   - the top-1 % statistics;
   - the Hill index (k = 30 orbits, k = 100 and 200 trajectories).
   - The registered SENS units use new seed streams and N = 10^5 per case, and recompute everything natively. The development outputs are not inputs to any registered decision.
4. **Timing.** A VM benchmark on the researcher's machine (Intel N95, 4 cores) measured about 0.9·10^6 sample-steps per second per process for the submitted projected and focused PBME propagators. The estimates below use 0.5·10^6 per process with four processes running.

## 1. Purpose
- **A. P10 PBME, production size.** The paper's projected-density PBME and focused PBME at P0 = 10, on the paper's own ensembles, at Δt = 0.5, 0.25 and 0.125.
  - Ensembles: scripts/11_pbme_projected.py seeds, chunk and block layout, sampler, propagator and read-out; the focused ensemble of script 11 with the observables of script 20.
  - Stored: block-level paired data, the step-error estimates, and time series in the 27_TULLY_DAC_ALL_METHODS format.
- **B. P30, P40, P70, P100.** REV1 item 4.1, unchanged (script 11c, 2·10^4 samples, 20 blocks, Δt 0.5 vs 0.25, criterion of REV1 item 4.3). This completes the six momenta; P10 and P20 are in REV1.
- **C. Error bounds of the QCLE and quantum references at every momentum,** from the archived records only. No new QCLE or quantum run.
- **D. SENS.** The tangent map of the PF-PBME characteristics on G13-2D-CI: where and why sensitivities grow, and the consequence for PF-CCT, PBME and PF-PBME.

## 2. Units (41; registered order)
- **PJ10_d050_c0 … c5, PJ10_d025_c0 … c5, PJ10_d0125_c0 … c5 (18).** One chunk ci of the projected PBME at P0 = 10 each.
  - The archived production command fixes everything else: config configs/tully_default.yaml; n-samples 1 200 000; chunk 200 000; n-seeds 6; blocks-per-chunk 40; n_save 10 steps; scheme sign_optimal.
  - Seed: base_seed + 1000·g + ci with g = ci // chunks_per_seed = ci (6 chunks, 6 seed groups), as in script 11; base_seed = config seed 20260819.
  - Sampler `sample_projected_ensemble`; propagator `propagate_pbme_projected_ensemble(..., n_blocks = 40)`.
  - Stored per unit: block_rho (n_t, 40, 2, 2), block_adiabatic (n_t, 40, 2), times, and the per-chunk diagnostics of script 11 (trace, trace drift, energy drift, radius drift, negative-weight fraction, per-sample SD of ρ00 at t = 0).
- **FO10_d050_s0 … s3, FO10_d025_s0 … s3, FO10_d0125_s0 … s3 (12).** The focused branch of script 11 at P0 = 10.
  - Ensemble: rng = default_rng(base_seed), `sample_matched_ensemble(rng, 200 000, …)`.
  - Unit s propagates trajectories [50 000 s, 50 000 (s+1)) with `propagate_pbme_ensemble` (Δt, n_save 10), in 5 consecutive blocks of 10 000 trajectories.
  - Stored per block: populations, adiabatic populations, coherence re/im (the script-20 observables), trace.
  - The 20 equal blocks reproduce the full-ensemble means.
- **DTC_P30, DTC_P40, DTC_P70, DTC_P100 (4).** scripts/11c_pbme_timestep_convergence.py, unchanged, as REV1 item 4.1: --P0 p --dt 0.5 0.25 --n-samples 20000 --n-blocks 20.
- **QREF (1).** Analysis-only unit over the archived records, section 3.E.
- **SENS_A (1).** The 1000 production PF-CCT orbits of G13-2D-CI (4000 quarter-turn nodes).
  - Draws: regenerated from the G13 seeds (g13ci._seed, draw, ring2); th0 must equal the units' th0.
  - PF-PBME characteristics plus the scaled tangent map J~ = D^-1 (dΦ_t/dx_0) D, with D = diag(1, 1, 1, σ_x, σ_y, σ_Px, σ_Py) on (S1, S2, S3, x, y, P_x, P_y).
  - Production stepping: grid h = 1, two RK4 half steps.
  - Stored: snapshots J~(s, 0) every 11 a.u.; per-output-time log ||J~(t,0)||_2; M(t) = max_s log ||J~(t,s)||_2 and I3(t) = log ∫_0^t ||J~(t,s)||_2^3 ds on the 11-a.u. grid; barrier-window dwell and log-stretching.
  - Forward states must reproduce the units' O to 1e-10.
- **SENS_B_DW, SENS_B_DW_PBME, SENS_B_DWshift, SENS_B_DW0, SENS_B_HOX (5).** N = 100 000 trajectories each, seeds SeedSequence(20261201, spawn_key = (91, i)), i = 1..5 in this order, outputs every 110 a.u. to T = 1100.
  - DW: the G13 model, PF ring draws.
  - DW_PBME: the same model, mapping variables from the submitted sign-optimal sampler (`pb_ensemble`), converted to (s0, S1, S2, S3).
  - DWshift: b_z = κ(x − x_s) with x_s = −0.35; everything else as DW.
  - DW0: tau = 0, so κ = λ = 0.
  - HOX: CIParams kind HOX.
  - Window |x| < 0.1 (barrier top; for DWshift also |x − x_s| < 0.1). For DW, the series x(t) and log ||J~||_F every 2 a.u.

## 3. Analysis (stage A)
### A. P10 PBME
1. **Assembly.** Exactly as script 11: B = concatenate(blocks)/n_chunks, the cv read-out, block statistics; seed replicates by seed group.
2. **Reproduction.** The Δt = 0.5 assembly must reproduce the archived results/raw/11_pbme_projected_P10.json:
   - diabatic plain/cv, adiabatic plain/cv and coherence mean and sem time series; final; seed replicates;
   - the focused populations of the same file;
   - the focused adiabatic populations and coherences of results/raw/20_focused_pbme_observables_P10.json.
   - Reproduced if max |difference| ≤ 1e-6 for every quantity; otherwise reported as "not reproduced" and not used until explained.
3. **Paired step differences.** Pairs (0.5, 0.25), (0.25, 0.125) and (0.5, 0.125); common times every 5 a.u.
   - Per block, d_b(t) = O_b(Δt_a) − O_b(Δt_b). Projected: 240 blocks, ρ11 and ρ22 (cv), lower and upper adiabatic (cv), Re ρ12, Im ρ12. Focused: 20 blocks, ρ22, upper adiabatic, Re ρ12, Im ρ12.
   - Projected: the per-block estimators of `block_statistics` (n_blocks × block partial sum, cv-corrected where the observable is cv) are differenced block by block; d = their mean and se = their SD/√240, the convention of script 11.
   - Focused: block means over 10 000 trajectories are differenced; d = their mean and se = their SD/√20.
4. **Order.**
   - Per chunk, the energy-drift ratios E(0.5)/E(0.25) and E(0.25)/E(0.125). Second order gives 4.
   - p̂(t) = log2(|d(0.5,0.25)| / |d(0.25,0.125)|) at the common times where both |d| > 3 se. Report the median and the count.
   - Use p = 2 if the median energy-drift ratios lie in [3.5, 4.5] and the median p̂ ≥ 1.5 (or no time is resolved). Otherwise p = 1. The reason is reported.
5. **Criteria.** Each is reported pass/fail; nothing is relabelled.
   - **C1 (REV1 criterion at production size, for the archived Δt = 0.5 production).** |d(0.5,0.25)(T)| + 1.96 se ≤ 0.1 SE_prod(0.5, T) for ρ11 and ρ22 (cv). Also reported at every common time. The REV1 FAIL stays on record whatever C1 gives.
   - **C2 (new production Δt = 0.125).** B(t) = (|d(0.25,0.125)(t)| + 1.96 se(t)) / (2^p − 1) ≤ 0.1 SE_prod(0.125, t) at every common time, for ρ22 (cv) and the upper adiabatic population (cv).
     - Also reported at the five P10 gate times 1200, 2400, 3000, 3600 and 6000.
     - SE_prod(0.125, t) is the cv block SEM of the Δt = 0.125 production.
   - **C3 (focused).** The same B(t) for the focused branch, with SE_prod the focused 20-block SEM. Reported.
6. **Use (descriptive).** At the five gate times, report:
   - PBME(Δt) − QCLE (qcle_strang P010) ± SE for Δt = 0.5 (archived and reproduced) and 0.125;
   - the paired shift d(0.5, 0.125) ± se;
   - whether |shift| exceeds 1.96 se and 10 % of |PBME(0.5) − QCLE|.
7. **Stored.** pbme_projected_P010_dt{050,025,0125}.csv and pbme_focused_P010_dt{050,025,0125}.csv in the column convention of 27_TULLY_DAC_ALL_METHODS:
   - projected populations and adiabatic populations from the cv read-out;
   - coherence as the plain mean;
   - SEMs from the blocks.
   - Plus table_p10_paired.csv (per common time) and table_p10_gate_cells.csv.

### B. DTC
REV1 item 4.3, unchanged: |Δ| + 1.96 se_Δ ≤ 0.1 SE_prod at T, with SE_prod the ρ11/ρ22 sem of pbme_projected.csv at T for that momentum.

### C–E. QREF
For every momentum (10, 20, 30, 40, 70, 100):
1. **Archived gate values.**
   - Strang grid (07, or 13 for P20): boundary mass R and P, trace and hermiticity, two-grid changes (07c at P10).
   - GH (07g): every check value.
   - RK4 (10b): energy conservation, boundary mass R and P, spatial refinement, measured order, cross-code agreement.
2. **Inter-solver differences over common times** from the 27_TULLY_DAC_ALL_METHODS CSVs: max |Strang − GH|, max |RK4 − Strang| and max |quantum_finest − quantum_strang_grid|, for ρ22, adiab_upper, Re ρ12 and Im ρ12.
3. **Reference bound** u_ref(p) = max_t |Strang − GH| (ρ22 and adiab_upper) + the Strang run's boundary mass R + P. Reported per momentum. A failing archived gate is listed with its value, never relabelled.

### D. SENS
- **SENS_A**, at the 37 G13 PF times:
  - per-node Spearman ρ(log |dO|, M), ρ(log |dO|, I3), ρ(log |dO|, dwell);
  - P(M in the top 5 % | |dO| in the top 1 %);
  - for the orbit means c (four nodes): Hill indices (k = 30) of c and of max-node exp(M), and k_eff = α_J/α_c, as medians over 330–880 and 990–1100.
- **SENS_B**, per case at t = 220 … 1100:
  - quantiles of log10 ||J~(t,0)||_2;
  - Hill indices (k = 100, 200);
  - log10 E||J~||^3 and the growth rate of E||J~||^3 on [220, 660];
  - the top-1 % share of Σ||J~||^3;
  - for the top 1 %, the fraction of log-stretching and of time in the barrier window (and the shifted seam);
  - the Spearman ρ(log ||J~||, dwell);
  - the PF/PBME observable SD and max |p2|.
- **DW long dwells.** The rate d ln||J~||/dt over each trajectory's longest |x| < 0.1 dwell, for the top 5 and ranks 30 and 200, against λ_b = (4βa²/M)^(1/2).
- **Figure** fig_sens_rev3.png, three panels as the development figure.
- **Hypotheses (H, reported).**
  - H1: HOX shows no heavy tail (Hill > 4 at every t ≥ 660).
  - H2: DW, DW_PBME, DWshift and DW0 have Hill ≤ 2 at t = 660.
  - H3: in DWshift the top-1 % log-stretching fraction in |x| < 0.1 exceeds that in |x − x_s| < 0.1.
  - H4: the median k_eff on 330–880 lies in [2, 3.5].

## 4. Excluded
- Reruns of RK4 or Strang at P10 or P100 (researcher decision). Their limits are reported with the bounds of 3.C–E.
- Δt = 0.0625 at P10 (cost); the C2 bound is the registered test.
- Production-size PBME reruns at P20–P100 (the 11c checks are the registered tests).
- New QCLE, QM or CCT computations.
- Changes to the submitted code or to any archived result.

## 5. Execution
- Native Windows only. Output 13_PIPELINE_RESULTS/REV3.
- **Stage 0** verifies:
  - this registration's hash;
  - the REV3 code manifest;
  - the G13 and REV1 code manifests and their files;
  - the submitted src hash;
  - the sha256 of scripts 11, 11c and 20, configs/base.yaml, configs/tully_default.yaml and every archived input file listed in the configuration;
  - the 27_TULLY_DAC_ALL_METHODS manifest;
  - the 68 G13 units (win32, npz hashes, one code key).
- **Stage 1:** the REV3 self-tests:
  - constants and registry;
  - driver vs the unchanged script 11 and script 20 on a reduced configuration (identical outputs);
  - focused block slicing;
  - tangent-map dynamics vs finite differences and rhs_lean;
  - QREF on the archived records;
  - the analysis on synthetic blocks.
- **Stage U:** four slots (one child process per unit; longest estimated first); memory gate (estimated peak + 2 GB headroom available, ≤ 8 GB in flight). A finished unit is never repeated. STOP file.
- **Stage A:** section 3; results_rev3.json, tables, SUMMARY_REV3.md, fig_sens_rev3.png. Then package_rev3.cmd.
- Exit codes: 0 done; 2 verification or self-test failed; 3 stopped (rerun to resume); 1 error.

## Amendment A1 (2026-12-01, before any Windows execution of REV3; written after the cloud test of the REV3 code with the VM-test configuration, which is not evidence)
1. **Finding.** scripts/11c_pbme_timestep_convergence.py, unchanged, refuses P0 = 70 at any save interval: "save times do not line up".
   - Its own T = 2M|R0|/P0 = 857.142857… gives final times 857.0 at Δt = 0.5 and 857.25 at Δt = 0.25.
   - P30, P40 and P100 (T = 2000, 1500, 600) are unaffected.
   - The archived P70 production used T = 857.5 (scripts/11 --T 857.5).
2. **DTC_P70 (amended).** The same paired check, run by the REV3 driver with the submitted functions:
   - 11c's ensemble: rng = default_rng(base_seed + 70), sample_projected_ensemble(rng, 20 000, …, seed = base_seed + 70);
   - propagate_pbme_projected_ensemble at Δt = 0.5 and 0.25 to the production T = 857.5, saving every 5 a.u., with 20 blocks;
   - the pair statistics of 11c (per-block paired differences of the diabatic populations; block_statistics);
   - reversibility from 11c's own `_reversibility`.
   - Written in 11c's record layout, so the REV1 item-4.3 evaluation applies unchanged at T = 857.5 (SE_prod from pbme_projected.csv at 857.5).
3. **New stage-1 test.** At P0 = 30, where 11c runs, the REV3 paired driver must reproduce 11c's pair statistics: final population differences and their SEM identical to 1e-15.
4. Nothing else changes. The registration as first committed (sha256 c367e951…) is preserved as 06_LOCAL_EXECUTION/session_records/S20261201-01_REV3_REGISTRATION_c367e951.md.
