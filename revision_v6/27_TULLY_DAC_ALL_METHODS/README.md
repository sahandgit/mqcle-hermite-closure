# Tully's dual avoided crossing: every method, six momenta (data for the revised paper)

**Model** (`configs/tully_default.yaml`, Tully 1990 model II; `../src/mqcle/models.py`): V11 = 0, V22 = E0 − A exp(−B R²),
V12 = C exp(−D R²); A = 0.10, B = 0.28, C = 0.015, D = 0.06, E0 = 0.05, M = 2000, ħ = 1 (atomic units).
**Initial state** (run metadata of every submitted run; revision code `pf.py`, `models.py` identical): diabatic state 1, Gaussian Wigner
function at (R0, P0) = (−15, P0), σR = 10/P0, σP = P0/20.
**Momenta and end times:** P0 = 10, 20, 30, 40, 70, 100; T = 6000, 3000, 2000, 1500, 857.5, 600.

All data are extracted unchanged from read-only sources: `../results/raw` (the submitted paper's archive) and
`13_PIPELINE_RESULTS/g12g/results_g12g.json` (PF-CCT, G12-G amendment A2, native Windows, 304/304 units).  No new simulation was run.
`build_tully_dac_data.py` (v2) regenerates the folder from `revision_v6` (`python -B 27_TULLY_DAC_ALL_METHODS/build_tully_dac_data.py`);
logged runs: `runs/S20261122-02_BUILD_DAC_DATA` (v1) and `runs/S20261122-02_BUILD_DAC_DATA_V2` (Cowork Linux VM, extraction only).
v2 changed only `coverage.json` (corrected PBME sample counts, added checks and notes); all 49 CSV files are byte-identical to v1
(v1 kept in `06_LOCAL_EXECUTION/session_records/superseded/S20261122-02_DAC_v1`).  `MANIFEST.sha256` covers every file here.

## Layout: `P010/ … P100/`, eight CSV files each

| file | method | source in `results/raw` | instants |
|---|---|---|---|
| `qcle_strang.csv` | QCLE on the (R, P) grid, Strang splitting (QCLE reference) | `07_coefficient_propagation_P*.h5` `coef_*` (P20: `13_P20_wide_momentum_box.h5`) | every 10 a.u. |
| `qcle_gh_coefficients.csv` | QCLE by Gauss–Hermite coefficient propagation (the closure) | `07g_gh_coefficient_propagation_P*.json`, `results.history` | 41, step T/40 |
| `quantum_strang_grid.csv` | full quantum (wave packet) | same files as Strang, `se_*` | every 10 a.u. |
| `quantum_finest.csv` | full quantum, converged run | `10_schrodinger_convergence_P*.json`, `runs.finest` | 41, step T/40 |
| `pbme_projected.csv` | PBME, projected density (the submitted paper's PBME) | `11_pbme_projected_P*.json` | every 5 a.u. |
| `pf_cct.csv` | PF-PBME and PF-CCT (ring n1* = 3/2), the revision's single algorithm | G12-G A2 | t = kT/10, k = 1…10 |
| `qcle_rk4_crosscheck.csv` | extra: QCLE on the grid, four-field RK4 | `10b_qcle_grid_crosscheck_P*.h5` `grid_*` | every 10 a.u. |
| `pbme_focused.csv` | extra: PBME, focused sampling | `20_focused_pbme_observables_P*.json` | every 5 a.u. |

At P0 = 70 the 10 a.u. and 5 a.u. grids end with the extra instant T = 857.5.  Columns: `t`, `rho11`, `rho22` (diabatic
populations ∫ρ_W^aa), `adiab_lower`, `adiab_upper` (adiabatic populations), `re_rho12`, `im_rho12` (∫ρ_W^12); `pbme_projected.csv`
adds a `_sem` column per observable; `qcle_gh_coefficients.csv` adds `physical_frame_residual`; `quantum_finest.csv` has populations only.

**PBME (projected):** n_samples = 1.2·10⁶ in 6 seeds (P0 = 20: 1.0·10⁶ in 5 seeds); populations are the control-variate readout
(`results.*.cv`), the coherence is the plain mean, as read by the submitted figure script.

**PF-CCT (`pf_cct.csv`):** for o ∈ {rho22, adiab_upper, re_rho12, im_rho12}: `pf_pbme_o` ± `_se` (forward PF-PBME), `pf_cct_o` ± `_se`
(PF-PBME plus the first-order closure correction, quarter-turn orbit design), `qcle_o` and `u_Q_o` (QCLE reference and its uncertainty,
G12-G rule G: the Strang value with u_Q = max(|Strang − GH|, 10⁻⁶); at P0 = 70, k ≤ 9 the instants lie off the 10 a.u. Strang grid, the
reference is the GH value and u_Q = |GH − cubic Strang interpolant| + interpolation bounds, amendment A1).  The PF trace is exact
(G12-G), so ρ11 = 1 − ρ22 and lower = 1 − upper.

**`pf_cct_registered_gate_cells.csv`:** the 24 registered ρ22 gate cells (four per momentum) behind the accuracy statements.  At
P0 = 10, 20 the registered G12-F/E values are the primary estimates (the A2 values at those instants in `pf_cct.csv` are secondary);
G12-G elsewhere.  Columns: error and SE, category (A/B/U with ε = 0.005), label against PF-PBME (I/E/W/U/X), error of the submitted
paper's PBME.  Mean |error| 0.0026 (submitted PBME 0.0206), max 0.0148; A17 B4 U3; against PF-PBME I13 E8 U1 W1 X1.

## How the submitted figure script uses these sources (`scripts/16_paper_figures.py`)
* `fig3_populations`: quantum curves from `se_*` (= `quantum_strang_grid`); the GH deviation is taken against `runs.finest`
  (= `quantum_finest`), the RK4, Strang, PBME and focused-PBME deviations against `se_*`; trace conservation is asserted for every method.
* `fig_coherence`: quantum Im ρ12 = −`se_coherence_im` (the wave-function code accumulates ⟨ψ1|ψ2⟩ = conj ρ12); stored here with that
  sign.  Check, P0 = 10, t = 3000: Im ρ12 = −0.0331 (Strang QCLE), −0.0325 (quantum).
* `fig2_numerics`: P0 = 10 RK4 is excluded from the solver comparison (different grid; per the script comment, listed in Table SIII).

## Checks (`coverage.json`)
* Every series is finite and covers [0, T] (PF-CCT [T/10, T]).
* The two quantum sources agree at their common instants to ≤ 9.5·10⁻⁷ (populations, both bases, all momenta; P0 = 10: 2.3·10⁻⁸).

## Provenance flags (status from `results/PROVENANCE.md`, kept unchanged; notes added in `coverage.json`)
* **P0 = 10 Strang** (`qcle_strang`): edge-mass sentinels of the fine run failed (raw archive).  The two-grid acceptance `07c`
  (2048×1024 → 4096×2048) passes for the populations: max change over the history 1.44·10⁻⁵ ≤ budget 2.86·10⁻⁵; sentinels fall 54× (R)
  and 30× (P).  `07c` does not cover the adiabatic populations or the coherence; diagnostic only (not an acceptance test): max change
  3.8·10⁻⁶ (adiabatic), 6.9·10⁻⁶ / 1.8·10⁻⁶ (Re / Im ρ12).
* **P0 = 10 quantum, Strang grid** (`quantum_strang_grid`): inherits the file-level flag, but the sentinels belong to the coefficient-QCLE
  phase-space grid; the `se_*` fields are identical in the coarse and fine runs (max change 0) and agree with `runs.finest` to 2.3·10⁻⁸.
* **P0 = 10 RK4** (extra): run on a grid coarser by 2 (`--grid-scale 2 --refinements coarse-only --accept-archive-exceptions`); failed
  energy conservation, edge mass and spatial refinement.  `fig3_populations` and `fig_coherence` nevertheless draw it.
* **P0 = 100 RK4** (extra): failed the measured-order check.
* Every other source: pass.
