# G09-N — Force-rank hybrid (FRH) and closure-corrected trajectories (CCT): toy validation

Session S20261115-02. Instruction `06_LOCAL_EXECUTION/session_records/S20261115-02_G09N_SPEC.md` (verbatim). Runbook
`S20261115-02_RUNBOOK.md` (gates registered before code; Amendments 1–7 written before the runs they govern; container
development runs disclosed there; no container number used). All numbers below come from VM runs `runs/S20261115-02_G09N_*`
on host `claude` (2 threads, `timeout 120`, ≤ 1.2 GB). Tables/figures: `02_ALGORITHMS/G09N_figures/` (byte-identical to run
`S20261115-02_G09N_tables`). Manuscript, SI and submitted code unchanged; `../src` mtime unchanged.

**Scope statement.** On physical data the closure equals the four-field QCLE (G09-G/L/M), so both algorithms are QCLE
algorithms. What is claimed is only what the closure's structure adds: the grade argument behind CCT and the restricted
force symbol behind FRH.

## 1. N2 — closure-corrected trajectories (CCT)

**Algorithm.** Mapping QCLE generator $L=L_{\rm PB}+L_{\rm ex}$, $L_{\rm ex}=-\tfrac14\sum_j\partial_j\mathbb H_{ik}\,\partial_{z_i}\partial_{z_k}\partial_{P_j}$
(excess coupling term). PBME keeps $L_{\rm PB}$ (independent trajectories $x_t=\Phi_t(x_0)$). CCT adds the first-order
Duhamel term, moved to the observable side:
$$\langle O\rangle_{\rm CCT}(t)=\mathbb E_{x_0}\big[O(x_t)\big]+\int_0^t ds\;\mathbb E_{x_0}\Big[\big(L_{\rm ex}^{\dagger}(O\circ\Phi_{t-s})\big)(x_s)\Big],\qquad
L_{\rm ex}^\dagger=+\tfrac14\sum_j\partial_j\mathbb H_{ik}\partial_{z_i}\partial_{z_k}\partial_{P_j}.$$
Each trajectory carries derivatives of its own flow; no density estimation, branching or trajectory coupling.

**Proposition (closure grade argument; proof sketch, independent review pending).** In the Hermite basis of the closure,
$\varphi^{-1}\partial_{z_i}\partial_{z_k}(\varphi He_n)=He_{n+e_i+e_k}$, so $L_{\rm ex}$ raises the grade by exactly 2. Physical
data $p_0\in V_2$ contain the grade-0 (trace) component; one-body readouts are grade ≤ 2. Expanding
$e^{tL}-e^{tL_{\rm PB}}-D_1(t)=\tfrac{t^2}{2}L_{\rm ex}^2+O(t^3)$ ($D_1$ = first-order Duhamel term):
(i) the PBME error is $t\langle O,L_{\rm ex}\rho_0\rangle+O(t^2)$, non-zero for $P$-dependent readouts through the
grade-0 → 2 raising (zero for $P$-independent readouts, consistent with Nassimi–Bonella–Kapral 2010);
(ii) $\langle O,L_{\rm ex}^2\rho_0\rangle=0$ (grades ≥ 4), so the CCT error is $O(t^3)$. The argument uses only the grade
structure, hence holds with nuclear streaming and for $N$ states.

**Toy A** (frozen $R$, $h=R_x\sigma_z+0.5R_y\sigma_x$, Fourier readouts $\psi_a(z)e^{-ik\cdot P}$, exact four-field reference).

| t | PBME err (b=0) | CCT err (b=0) | CCT/PBME | CCT/PBME (rotating b) |
|---|---|---|---|---|
| 0.1 | 0.03799 | 4.33e-4 | 0.011 | 0.011 |
| 0.5 | 0.2260 | 0.05148 | 0.228 | 0.225 |
| 1 | 0.4516 | 0.2292 | 0.508 | 0.496 |
| 2 | 0.7079 | 0.5556 | 0.785 | 0.758 |
| 3 | 0.8228 | 0.7255 | 0.882 | 0.847 |

Orders over $t\in\{0.025,0.05,0.1\}$: PBME 1.013/1.013, **CCT 3.021/3.021** (prediction: 1 and 3). Consistency: $t=0$
readout ≤ 5.4e-16; $\bar D$ exact vs quadrature ≤ 6.4e-16; $s$-quadrature change ≤ 1.2e-16.
Monte Carlo (signed weights, $b=0$; per-$N$ runs): all |MC − analytic| z-scores ≤ 1.44 (PBME and CCT; unbiased);
error ∝ $N^{-0.506}$ ($t=0.5$), $N^{-0.523}$ ($t=1$); standard-error ratio CCT/PBME 1.17 ($t=0.5$), 1.87 ($t=1$), 7.18
($t=2$), 19.9 ($t=3$).

**Gates.** C0 PASS; C1: CCT order PASS, PBME order FAIL (registered expectation $O(t^2)$ was wrong; disclosed in
Amendment 1 before any VM run); C2 PASS; C3 PASS. **Label: TOY ACCURACY PASS (short time), ESTIMATOR STABILITY PASS for
$t\le1$, formal track label PARTIAL (C1-PBME).** Limitations: perturbative — the gain fades (0.79 at $t=2$) and the
estimator variance grows secularly ($t^3$ terms): CCT is a short-time correction, not a long-time propagator. With
streaming, $O\circ\Phi_{t-s}$ needs second/third-order variational (tangent) equations of the PBME flow — not yet tested.

## 2. N1 — force-rank hybrid (FRH)

**Algorithm.** Force symbol of the restricted closure (= four-field QCLE): $i\,A(F(R)k)$, $F=[f_1\,f_2]$, eigenvalues
$\pm|Fk|,0,0$. Per column $R$: $\nu=\sigma_2/\sigma_1=|f_1\times f_2|/\sigma_1^2$ (normalised commutator
$[\partial_1h,\partial_2h]$). $\nu\le\varepsilon$: rank-one symbol (exact rigid translation of force channels, 1-D transform);
otherwise the exact unsplit 2-D symbol $e^{i\,dt\,A(Fk)}$ (no Trotter split across momentum components). Strang with exact
streaming and rotation; all substeps are $L^2$ isometries, giving the certified a-posteriori bound
$\|u_{\rm FRH}-u_{\rm wave}\|\le\sum_n\sum_{\nu\le\varepsilon}dt\,\sigma_2\,\|\partial_{\perp}v_n\|$.

**Toy B** (3-D phase space $(R,P_x,P_y)$, $M=20$, $T=10$; $f_x=\kappa\,{\rm sech}^2(R/\ell)\sigma_z$, $f_y=\lambda e^{-R^2/2s^2}\sigma_x$;
grid 128×80×64).

| ε | e(ε) at T | certified bound | e/bound | translation columns | translation mass |
|---|---|---|---|---|---|
| 1e-1 | 5.52e-3 | 3.30e-2 | 0.167 | 0.789 | 0.331 |
| 1e-2 | 3.06e-4 | 1.70e-3 | 0.180 | 0.727 | 0.191 |
| 1e-3 | 2.23e-5 | 1.15e-4 | 0.195 | 0.680 | 0.110 |
| 1e-4 | 1.05e-6 | 4.46e-6 | 0.234 | 0.633 | 0.046 |
| translation only | 0.570 | 4.31 | 0.132 | 1 | 1 |

F0 PASS: generator = `u_form` exactly (0.0); frozen-$R$ Strang vs exact exponential ratios 4.000 (errors 1.4e-5 → 8.5e-7);
streaming toy $dt$-ratio 4.000; Richardson error of the reference 3.9e-6; edge fractions $P$ 1.6e-13, $R$ 8.6e-21.
F2 PASS (monotone; $e(10^{-3})=2.2$e-5; bound valid in 5/5, 4–8× conservative). F3 PASS formally (column fraction 0.68),
but mass-weighted translation fraction 0.11 and force-step time FRH(1e-3)/wave = 1.38 (slower: extra bound transform).
F4 PASS: populations identical to 1.6e-15 — **uninformative by symmetry**: with frozen transverse coordinate the
$P_y$-integrated field obeys a closed equation without $f_y$; the informative measure is the $P_y$-marginal $L^1$
deviation 2.2e-5. Translation-only population at $T$: 0.4499 vs reference 0.4230.

**F1 FAIL (formal).** Even grid: FRH(1e-2) norm drift 9.3e-11 at $T$ (wave 1.8e-14): the hard switch makes the propagator
discontinuous in $R$ ($R$-Nyquist energy 3.5e-12 vs 1.1e-20) and the real part of an inverse transform contracts the
Nyquist mode. At $4T$ both schemes drift 1.16e-3 (imaginary residue 2.3e-3): the late-time solution is under-resolved in
$P_x$ (Nyquist energy 1.5e-4, top band 9.0e-3). Trace drift ≤ 4.3e-14 throughout. **Odd-grid diagnostic** (no Nyquist
modes): wave and FRH(1e-2) norm drift ≤ 9.5e-14 and residue ≤ 3.9e-16 over $4T$ — the scheme is exactly unitary; the
failure is a transform/resolution artefact, not an instability. **Label: TOY ACCURACY PASS, STABILITY FAIL (formal;
artefact identified), STRUCTURE USE weak; track PARTIAL.**

## 3. Novelty audit (literature searched 2026-11-15; verify bibliographic details before manuscript use)

* **Known.** Excess coupling term and PBME: Kim, Nassimi & Kapral, JCP 129, 084102 (2008); Nassimi, Bonella & Kapral,
JCP 133, 134115 (2010) — writes the formal Duhamel solution (their Eq. 38) but calls its evaluation difficult because of
the convolution and does not compute it; Kelly, van Zon, Schofield & Kapral, JCP 136, 084101 (2012) — exact MQCLE needs
entangled trajectories. PBME repairs by modification (Kim & Rhee, JCP 140, 184106 (2014); Kim, Lee & Rhee 2014, variable
scaling). FBTS (Hsieh & Kapral, JCP 137, 22A507 (2012)). Force-basis translations for commuting forces and Trotter
splitting with thread branching for non-commuting components: Wan & Schofield, JCP 112, 4447 (2000); 113, 7047 (2000);
116, 494 (2002) — no formal error bound, no switching criterion. Adaptive QCLE propagation: Horenko et al., JCP 120, 8913
(2004).
* **New in CCT (claim).** A computable trajectory estimator of the first-order excess-coupling Duhamel correction
(observable side, independent trajectories), and the closure grade theorem predicting PBME $O(t)$ → CCT $O(t^3)$ for
one-body $P$-resolved readouts; verified (1.013 → 3.021). No prior evaluation found.
* **New in FRH (claim, narrow).** Commutator-certified switching with an a-posteriori $L^2$ bound between exact force-basis
translation and the exact unsplit non-commuting step. Translation and pseudo-spectral propagation themselves are known; no
cost advantage shown on a grid.

## 4. Recommendation

* **N2 CCT: GO to the next toy stage** (nuclear streaming with tangent dynamics; same gates plus long-time variance).
It is the stronger answer to R2-01 (systematic, closure-derived correction of independent-trajectory PBME), but it is
short-time and frozen-$R$ only so far; not manuscript-ready.
* **N1 FRH: REVISE.** Accurate with a valid certified bound, but no speed-up (1.38×) and an $R$-discontinuity artefact.
It meets R1-02 only if a particle realisation of the translation regime with smooth switching beats wave-only at matched
error on a mobile two-coordinate toy. Do not present it as a practical new method yet.
* Neither result supports manuscript text now; no G10, 2-D CI benchmark or manuscript edit without authorisation.

## 5. Provenance
Failed attempts preserved: `S20261115-02_G09N_{FRH_check,CCT_an_b0,CCT_an_brot}` (launch failures, wrong `--input`
syntax, nothing executed) and `S20261115-02_G09N_FRH_wave_005_s2` (background driver killed with its sandbox). The
pre-Amendment-5 `g09n_CCT.py` used by three runs is archived byte-exactly as `12_ARCHIVE/S20261115-02_g09n_CCT_base.py`.
