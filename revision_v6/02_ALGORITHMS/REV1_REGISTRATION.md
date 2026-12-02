# REV1 — revision inputs: G13-2D-CI Amendment A4 (PF-CCT analysis), focused PBME vs QCLE, cost table, PBME time-step checks (S20261124-02)

Written before any REV1 code.  Researcher, 2026-11-24 09:20 Toronto: "Okay. Whatever is remained, please provide me the code to run in
CMD", approving the recommendation of S20261124-01 (correct the orbit grouping; use the G12-F/G estimator; keep the as-run numbers).
Disclosure: the corrected G13 numbers were computed in the cloud workspace during the verification session S20261124-01
(14_AUDIT/G13CI_VERIFY/VERIFY_G13CI_v1.md) before this amendment.  Item 1 corrects an implementation defect and aligns the estimator
with the paper's algorithm as registered in G12-F/G; it is not chosen by outcome.  The frozen G13 code, its as-run outputs, the
submitted code and results/raw are not modified; REV1 writes only under 13_PIPELINE_RESULTS/REV1.

## 1. G13-2D-CI Amendment A4 — PF-CCT analysis (analysis only; no unit is rerun)
Inputs: the 68 verified units of 13_PIPELINE_RESULTS/G13_2DCI_v1 (zip sha256 25bf5245…7975c62).
1. Orbit means per draw: in each PQ batch the columns are node-major (k·25 + j; k = 0..3 quarter-turn nodes, j = 0..24 draws); the orbit
   mean of draw j is the mean over k inside its own batch (1000 orbit means in all).
2. Estimator (G12-F/G): PF-CCT(t) = mean of PF-PBME over the 10^6 forward trajectories (PF units) + mean over the 1000 orbit means of the
   first-order correction (PQ units, independent draws); SE = (SE_PF² + SE_c²)^{1/2}.
3. Certification as registered (D.5): Kish n_eff of the 1000 orbit-mean corrections ≥ 20, otherwise X.
4. Categories as registered: EPS = 0.005, z = 1.96; vs QM with u_QM at the 37 analysis times; vs the QCLE with u_Q on [0, t_c]
   (t_c recomputed by the A3 rule; expected 121).
5. Consistency of the two zeroth-order estimates (orbit means of O vs the PF forward mean): z at the 37 times, max |z| reported;
   max |z| > 3.5 flags the combination (reported, not discarded).
6. Step refinement (PQref): max |mean(h) − mean(h/2)| reported over certified times and over all times.
7. Descriptive comparisons on certified cells (not gates), vs QM and vs the QCLE (window):
   vs PBME (independent samples): better if |e_PBME| − |e_CCT| > 1.96 (se_PBME² + se_CCT²)^{1/2}, worse if the reverse, else unresolved;
   vs PF-PBME (the difference is the correction itself): better if |e_PF| − |e_CCT| > 1.96 se_c, worse if the reverse, else unresolved
   (exact when the correction does not change the sign of the error).
8. Reported beside: the as-run counts (pipeline grouping, orbit-only estimator) and the orbit-only estimator with the corrected grouping.

## 2. Focused PBME vs the QCLE at the 24 registered Tully cells (SI comparator; descriptive)
Values: 27_TULLY_DAC_ALL_METHODS pbme_focused.csv (from the submitted 20_focused_pbme_observables, 2·10^5 samples per P0) and the QCLE
value and u_Q of pf_cct.csv at the cells of pf_cct_registered_gate_cells.csv; observables ρ22, upper adiabatic population, Re/Im ρ12.
Standard error: the submitted run records none.  With the mapping action Σ_k(r_k² + p_k²) = 4 conserved, the symbol matrix ½zz† − ½I has
eigenvalues −½ and 3/2, so every population symbol lies in an interval of length 2 and every coherence symbol in [−1, 1]; Popoviciu gives a
per-sample standard deviation ≤ 1 and SE ≤ n^{−1/2} (2.24·10^-3 for n = 2·10^5).  This bound is used in the A/B/U rule (EPS = 0.005,
z = 1.96, u_Q) and is conservative.  The paper's PBME and PF-CCT errors at the same cells are listed beside.

## 3. Cost table (descriptive; nothing re-measured)
From the run records: every results/raw/*.json (script, P0, platform, wall_time_s), the G12-G units (kind, P0, wall time) and the G13
units (kind, wall time, peak RSS).

## 4. PBME time-step checks (same initial ensemble at both steps)
1. Tully: the submitted script 11c_pbme_timestep_convergence.py, unchanged, at P0 = 10 and 20 with Δt = 0.5 and 0.25, 2·10^4 samples,
   20 blocks, other options at their defaults, output under 13_PIPELINE_RESULTS/REV1/dt.  Reported: |Δρ_kk(T)| and its SEM, the
   time-series L2 of the difference, energy drift, reversibility.
2. 2-D CI: the G13 projected-PBME ensemble (submitted sign-optimal sampler, 2-D Wigner bath draw, nbath = 2, submitted propagator), one
   ensemble of 2·10^4 trajectories (20 blocks, seed 20261124) propagated with Δt = 0.5 and 0.25; paired block differences of p2, Re/Im ρ12
   and p_up at the 37 analysis times.
3. Criterion: |Δ| + 1.96 se_Δ ≤ 0.1 SE_prod at every reported time, SE_prod the production standard error at that time (Tully:
   pbme_projected.csv at T; CI: the PB production units).  A failure is reported as a step error not negligible against the statistical
   error; nothing is relabelled.

## 5. Execution
New code only: 08_CODE/reviewer_pipeline/rev1.py, rev1_cli.py, tests/test_rev1.py; configs/rev1.yaml, configs/rev1_code_manifest.json;
run_rev1.cmd, package_rev1.cmd.  Stage 0 verifies this registration, the REV1 code manifest, the 68 G13 units, the 27_TULLY_DAC_ALL_METHODS
manifest, results_g12g.json and the submitted src and 11c script before any task.  Tasks are resumable and never repeated once their
outputs are verified.  Native Windows for evidence; the VM for tests only.

## Amendment A1 (2026-11-24, before any Windows execution of REV1; written after the cloud development run of the REV1 code)
Item 1.7 is amended.  The development run (cloud workspace, the verified G13 copies; not evidence) labelled 20 certified cells "worse than
PF-PBME" where both errors are below the reference uncertainty (for example p2 at t = 11, |e| ≈ 1e-5): the sign of e_PF is then
undetermined, so the effect of the correction cannot be judged.  Amended rule, for both comparisons (vs PBME and vs PF-PBME): a cell is
assessable only if the comparator's error is resolved, |e_cmp| > 1.96 se_cmp + u_ref (u_ref = u_QM or u_Q); on assessable cells the
better/worse/unresolved rule of item 1.7 applies unchanged; the other cells are counted as "not assessable".  The counts of the original
item-1.7 rule are reported beside the amended counts.  The original registration is preserved as
06_LOCAL_EXECUTION/session_records/S20261124-02_REV1_REGISTRATION_33e451fd.md.

## Amendment A2 (2026-11-24, before any Windows execution of REV1; written after the VM test of the REV1 code, which is not evidence)
1. Item 4.2: N = 10^5 trajectories (20 blocks) instead of 2·10^4.  In the VM test (N = 400) the paired difference at t ≥ 880 is not
   resolved above its own noise (|d| ≈ se_d ≈ 3·10^-4: the paired trajectories of the chaotic two-dimensional dynamics separate), while
   for t ≤ 330 |d| ≤ 7·10^-6.  Scaled to N = 2·10^4, the bound |d| + 1.96 se_d would stay near 0.13 SE_prod even with no step error,
   above the 0.1 criterion; N = 10^5 projects to about 0.06.  The criterion is unchanged.  Item 4.1 is unchanged (the Tully VM test
   gave ratios 6·10^-4 and 2·10^-3 with 200 samples).
2. Item 2: the P0 = 70 cells (t = 343, 428.75, 514.5) lie off the 5 a.u. save grid of pbme_focused.csv and pbme_projected.csv; values and
   standard errors are linearly interpolated to the cell time (nearest-sample errors reported beside), and the interpolated paper-PBME
   ρ22 error is checked against the column paper_pbme_rho22_minus_qcle of pf_cct_registered_gate_cells.csv.
The version with Amendment A1 only is preserved as 06_LOCAL_EXECUTION/session_records/S20261124-02_REV1_REGISTRATION_fa24b34b.md.
