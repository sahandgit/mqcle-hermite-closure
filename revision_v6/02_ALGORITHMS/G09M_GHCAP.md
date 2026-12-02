# G09-M — Graded Hermite-Closure Adaptive Propagation (GHCAP): gate report

Session S20261115-01 · specification `06_LOCAL_EXECUTION/session_records/S20261115-01_G09M_GHCAP_SPEC.md` (stages
G09-A..F registered as M-A..M-F) · runbook `S20261115-01_RUNBOOK.md` (gates fixed before code; Amendment 1 before the
M-D/M-E runs, with disclosure) · all numbers from the Cowork Linux VM `claude` (runs `S20261115-01_G09M_*`), never from a
native Windows run. Tables and figures: `02_ALGORITHMS/G09M_figures/` (byte-identical to run `S20261115-01_G09M_tables`).
Manuscript, SI and submitted code unchanged; G09-F..G09-L outcomes preserved; G10 not started.

## Recommendation: **NO-GO**

| label (spec §9) | result | decisive evidence |
|---|---|---|
| PROVED MATHEMATICS | **PASS** (with one correction to spec Eq. 2.1) | symbolic identities exact; submitted generator regrades block-diagonally (off-grade ≤ 1.7e-16) |
| TOY NUMERICAL | **PASS** | all four spec checkpoints reproduced to ≤ 3.6e-9 (one-birth-per-step rule) |
| DYNAMIC ADAPTIVITY | **PARTIAL** | passes with all-above-tolerance births; fails with the spec's one-birth-per-step rule (K = 4 saturates); fixed-tolerance indicator is not dt-consistent |
| PHYSICAL UTILITY | **FAIL** | physical data live in grade 2, charge 0, exactly decoupled; grade-2 GHCAP = four-field adaptive Hermite Galerkin to 1.1e-16 with identical births |
| ALGORITHMIC NOVELTY | **FAIL** | falsifiers (i)–(iii) triggered: every operation is a change of basis, a standard second-quantisation identity, or published adaptive Hermite enrichment |

By the registered rule (utility and novelty both FAIL by proof) the decision is NO-GO, independent of numerical quality.
The exact structural results below are correct and are preserved as analysis; they do not constitute a new algorithm.

## 1. Exact structure (M-A, M-B)

**Operator identities (sympy, exact, all 126 monomials of degree ≤ 5, symbolic $H=H^{\sf T}$, $B=-B^{\sf T}$; run MA).**
With $\tilde\rho=\varphi p$, $y=\sqrt2 z$, $b_i=\partial_{y_i}$, $b_i^\dagger=y_i-\partial_{y_i}$, $\Gamma(C)=\sum_{il}C_{il}b_i^\dagger b_l$:
$$\tfrac14(z^{\sf T}Hz-\mathrm{tr}H)\,p-\tfrac14\varphi^{-1}\!\sum_{ik}H_{ik}\partial_i\partial_k(\varphi p)
=\tfrac14\big(2z^{\sf T}H\nabla p-\nabla^{\sf T}H\nabla p\big)=\tfrac12\Gamma(H)\,p,\qquad -(Bz)\!\cdot\!\nabla p=\Gamma(B)\,p,$$
and the spec's $F_{\rm ex}$ equals the manuscript's excess term. All six differences are identically zero.

**Correction to spec Eq. 2.1 (trace convention).** The spec writes $F_{PB}=z^{\sf T}H_jz/4$; the source (PBME Hamiltonian with
zero-point term, submitted `force_matrix`) uses $(z^{\sf T}H_jz-\mathrm{tr}H_j)/4$. Regrading the submitted generator on
`active_modes(2,4,None)` (70 modes) at a traceful, rotating, complex bath point P2 ($\partial_jh=t_jI+f_j\cdot\sigma$,
$t=(0.2,-0.35)$): source form $a_j+\tfrac12\Gamma_K(\mathbb H_j)$ matches to 8.5e-17 (relative); the spec form
$a_j+\tfrac14\mathrm{tr}\mathbb H_j+\tfrac12\Gamma_K(\mathbb H_j)$ misses by 0.278; the grade-0 force is $a=(0.15,-0.10)$, not
$a+t$. On the physical sector the spec form would give $a_j+2t_j$ instead of the exact $a_j+t_j$. The toy is traceless, so
no toy number depends on this. Correct statement: $F^{(K)}_j=\tfrac12\Gamma_K(\mathbb H_j)$.

**Exact grading (run MA, P1 and P2).** In the Hilbert–Schmidt-orthonormal basis $\chi_n(\sqrt2 z)$ the submitted force and
rotation are
$$\mathsf G^{(K)}_j=a_jI+\tfrac12\Gamma_K(\mathbb H_j),\qquad \mathsf R^{(K)}=\Gamma_K(\mathbb J\mathbb H),\qquad
\mathbb J=\begin{pmatrix}0&I\\-I&0\end{pmatrix},$$
off-grade blocks ≤ 1.7e-16 relative, $\mathsf R_K-\Gamma_K(B)$ ≤ 9.9e-16 ($\|\mathsf R\|=8.8$), $B-\mathbb J\mathbb H$ = 9.8e-18. The
basis change $T$ (two routes agree to 1.8e-15; $G_{\rm Sector}=T^{\sf T}T$ to 8.9e-16) is grade-triangular and mixes lower
grades of equal parity; cond $T$ = 1, 1.41, 3.23, 5.10, 15.9, 41.9, 151 for $K_{\max}=0..6$.
**Finer than the spec:** mapping-class matrices commute with $\mathbb J$, so $[\Gamma_K(\mathbb J),\cdot]=0$ (≤ 4.0e-16) and
each grade splits into charge sectors $q\in\{-K,\dots,K\}$: dimensions $K=2$: (3, 4, 3); $K=4$: (5, 8, 9, 8, 5). The
physical sector is exactly $\ker\Gamma_2(\mathbb J)=\mathrm{Ran}\,B_2$ (dimension 4, residual 1.1e-16).

**PBME in the regraded basis (A1 vi, exact).** $\tfrac14(z^{\sf T}Hz-\mathrm{tr}H)=\tfrac18\sum H_{il}(b_i^\dagger b_l^\dagger+b_ib_l)
+\tfrac14\Gamma(H)-\tfrac18\mathrm{tr}H$. The excess term cancels PBME's grade-raising *and* grade-lowering parts (raising-only
cancellation holds in the non-orthogonal $He_n(z)$ basis, G09-L) and doubles the in-grade part: PBME's in-grade force is
half the exact one — a one-line proof of the G09-H Theorem 3 value $\kappa=\tfrac12$ (not new).

**Physical embedding (run MB).** $B_2$ from the spec polynomials equals $T\cdot$Sector.$B_u$ exactly (the spec's $E_y$ sign
is the source's; flipping it misses by 1.0); $B_2^{\sf T}B_2=I/2$ to 2.2e-16; $F^{(2)}_jB_2=B_2G^u_j$ ≤ 1.1e-16 and
$\mathsf R_2B_2=B_2\Omega$ 4.5e-17 (`u_form`, P1, P2).

**Symmetric-power propagator.** $\mathrm{Sym}^K(e^{tC})$ (permanent formula) $=e^{t\Gamma_K(C)}$, $C=B+\tfrac i2\sum k_jH_j$,
for $K=0..4$, 20 generic cases per $K$ + P1/P2: ≤ 2.3e-15; unitarity ≤ 1.6e-14; $[\Gamma(A),\Gamma(B)]=\Gamma([A,B])$ ≤ 7e-17.
**Liouville factorisation (B4).** With $\alpha=(b_r+ib_p)/\sqrt2$, $\beta=(b_r-ib_p)/\sqrt2$ ($V$ unitary),
$$\mathrm{Sym}^K(V)\,\Gamma_K(C)\,\mathrm{Sym}^K(V)^\dagger=\bigoplus_{m=0}^{K}\big[\Gamma_m(c^+)\otimes I+I\otimes\Gamma_{K-m}(c^-)\big],
\qquad VCV^\dagger=c^+\oplus c^-,$$
to 4.8e-16 / 1.6e-17; the $K=2$, $m=1$ block is the four-field u-space exponential (2.9e-16), i.e. the two-sided
$2\times2$ form $e^{-it\beta_-\cdot\sigma}\rho\,e^{it\beta_+\cdot\sigma}$ of G09-J. Hence the grade-$K$, charge-$(2m-K)$ sector is the
ordinary Liouville-space QCLE of operators $\mathrm{Sym}^{K-m}\mathbb C^2\to\mathrm{Sym}^m\mathbb C^2$ driven by $d\Gamma(h)$ and
$d\Gamma(\partial_jh)$; the charge-0 part of $K=4$ is a three-level QCLE with Hamiltonian $d\Gamma_2(h)$.

## 2. Reproduction against an independent Fourier reference (M-C, run MC)
Reference: scipy `expm` per $k$ on $[-10,10]^2$, $\Delta k=0.2$; batched `eigh` agrees to ≤ 2.2e-15; $K=2$ vs four-field symbol
4.6e-16; refined grid changes every error by ≤ 1.4e-17; $\|\hat q\|_{L^2}=1$ to 4e-15. $v_{\rm opt}=(-1.15,0.10)$; the only
missing mode with non-zero residual is (0,1), physical $u_x$ derivative −0.47140452079.

| case (dt 0.05, T 0.2, tol 0.0125) | spec | VM | Δ | births |
|---|---|---|---|---|
| $K=2$ unadapted | .066494673 | .0664946732 | +1.9e-10 | 0 |
| $K=2$ adaptive | .0076614405 | .0076614405 | −1.7e-11 | 1 at t=0: (0,1) |
| $K=4$ unadapted | .38169195 | .3816919536 | +3.6e-09 | 0 |
| $K=4$ adaptive, rule a (one birth per step) | .04607286 | .0460728603 | +2.5e-10 | 3: (1,0)@0, (0,1)@0.05, (2,0)@0.1 |
| $K=4$ adaptive, rule b (all above tol) | — | .0348281855 | — | 3 |

Norm drift ≤ 2.2e-16. Spec §7 (static total-degree shells): trace drift M=1 −0.00441496 (spec −0.00441; agrees to the 3
printed digits, but fails the registered 1e-4 relative test — recorded, not decision-relevant); errors before/after $QLQ$:
M=1 .00765162 / .19903215, M=3 .000107828 / .139847 (≤ 2.7e-6 relative). $QLQ$ conserves the trace and the norm and is
26–1300× less accurate: not a usable trace fix. **C-EQ:** the four-field u-space adaptive Hermite Galerkin with the
Hilbert–Schmidt residual norm $\|u\|/\sqrt2$ makes the identical birth decisions and agrees with the grade-2 solution to
1.1e-16 (both rules).

## 3. Dynamic adaptivity (M-D, runs MD_D1, D2, D345, D6; Fig. 1, Fig. 2)
- **Tolerance refinement (tol $=0.0125\cdot2^{-m}$, $m=0..5$, $T=1$).** Rule b: $K=2$ 3 → 24 modes, error 0.148 → 6.58e-3;
  $K=4$ 16 → 58 modes, 0.249 → 1.09e-2; with rotation $h(R_0)=0.4\sigma_x$: 6.36e-3 / 1.10e-2. Error ratios finest/coarsest
  ≤ 0.084 in all 8 registered cases. Rule a (spec): $K=4$ cannot exceed $1+T/dt=21$ modes and stalls at 0.149 (ratio
  0.56) — criterion (a) fails.
- **Against static shells** (largest total-degree shell with no more modes): adaptive wins 36/36 (rule a), 34/36 (b). For
  $K=2$ the gain is modest (24 modes 6.6e-3 vs 28-mode shell 7.9e-3).
- **Time step (D2).** With fixed tol the indicator $dt\|r\|$ shrinks with $dt$: $K=2$ at $dt=0.025$ never births (error
  0.314 vs 0.066 at $dt=0.2$). The rate form tol $=0.25\,dt$ removes this (0.144–0.172, 2–3 modes for all $dt$). The
  first-order indicator picks the same candidate as the actual two-level exponential difference in 74/75 ($K=2$) and
  63/75 ($K=4$) decisions; rule c (choose by the actual difference) changes errors by ≤ 9 %. The two-level bound of spec
  §5 holds in 616/616 checks ($dt\|L\|$ up to 1.25).
- **Conservation.** Norm drift ≤ 1.3e-15 over all runs; births are isometric. Trace is not conserved: $K=2$ relative
  drift at $T=1$ −0.11 (coarsest) → −2.1e-3 (finest). Removal never triggers at tol/10 or tol; forced at 10·tol it removes
  20 modes, the norm ledger is exact (2.2e-16) and the error rises to 0.31 ($K=2$) / 0.48 ($K=4$).
- **Controls.** Near-commuting $\lambda=0.05$: 4 modes, 3.0e-3; isotropic $\lambda=1$: 47 modes, 7.8e-3 ($K=4$: 99 modes,
  1.4e-2). Narrow source $w=0.25$: 157 modes and still 0.138 — a single-centre Hermite basis is poor for separating
  packets. Strong force $\kappa=3$: 62 modes, 2.7e-2. Every M-D error re-evaluated on a refined grid changed by ≤ 5.6e-16.

## 4. Physical utility (M-E, run ME)
(ii) **Decoupling.** Exactly by §1. Numerically, with the submitted original-basis generator (P2, 200 $k$, $T=1$) adding
non-physical content of equal norm changes the physical readout by 1.55e-15 relative — above the registered 1e-15, at
round-off level ($\varepsilon\,\mathrm{cond}\,T=3.5\times10^{-15}$). Recorded as a formal failure of that sub-gate; the
exact decoupling is proved, not inferred from it. (i) **Equivalence** (C-EQ above). Physical initial data never
populate grades ≠ 2 or charges ≠ 0, so higher grades carry no physical observable for the two-state problem; where they
can be given meaning (charge 0, $K=2m$) they are ordinary QCLEs of $(m+1)$-level systems with $d\Gamma_m(h)$. A possible
"mapping-perturbation diagnostic" — the grade-±2 leakage generated by PBME (§1) — is a property of PBME, not of GHCAP,
and restates the known PBME error structure (G09-H, G09-K).

## 5. Novelty audit (falsifier iii)
| operation | status |
|---|---|
| regrading $He_n(z)\to\chi_n(\sqrt2z)$ | orthonormal basis of the Hilbert–Schmidt metric found in G09-G (generator $G$-skew); change of basis |
| block diagonality by grade (and charge) | number and charge conservation of the passive quadratic generator $\Gamma(C)$; MMST is Schwinger's bosonisation with a single shared excitation [Runeson & Richardson 2020; Thoss & Stock 1999]; physical-sector invariance is the projector result of Kelly et al. 2012 |
| $\mathrm{Sym}^K(e^{tC})$ | standard permanent formula for Fock states under linear networks [Scheel 2004]; on physical data = G09-J two-sided exponential |
| moving nuclear Hermite basis + residual-driven mode birth | adaptive Hermite spectral methods with moving/scaling/$p$-adaptivity [Chou, Shao & Xia 2023; Xia, Shao & Chou 2021]; adaptive Hermite expansions for kinetic equations [Pagliantini, Delzanno & Markidis 2023]; adaptive Gaussian/Dirac QCLE particles under a global tolerance [Horenko et al. 2004] |
| grade-conditioned active sets | for physical data a single active set (grade 2) = four-field method (C-EQ); for $K\ge4$ residual enrichment of one block |

No operation of the complete algorithm is both new and useful for the physical problem. Falsifiers (i), (ii), (iii)
are triggered; (iv) partly tested: births stay isometric and convergent with rotation at frozen $R$; streaming is not
authorised and not tested.

## 6. Preserved results and next step
Preserved as exact analysis (candidate validation statements for the revision, not a method): (a) the source-form
graded generator $a_j+\tfrac12\Gamma_K(\mathbb H_j)$, $\Gamma_K(\mathbb J\mathbb H)$ with grade and charge invariance;
(b) PBME = in-grade half force + grade-±2 terms (κ = ½ in one line); (c) the Liouville factorisation of every grade;
(d) the trace-convention correction to spec Eq. 2.1; (e) negative findings: one-birth-per-step saturation, dt-inconsistent
fixed threshold, $QLQ$ trace projection unusable, single-centre Hermite basis poor for narrow sources.
No G10, streaming, 1-D/2-D benchmark or manuscript change is started. Researcher decision requested.

## 7. Disclosures
Container development runs (read-only snapshot of the submitted package) preceded the VM runs; Amendment 1 discloses
what they showed before M-D/M-E ran (rule-a saturation, dt-suppression, no removals, E1 at 1.2e-15) and one code defect
found by the refined-grid check (uninitialised one-time reference buffer; M-C unaffected). Registered thresholds were
not changed; two registered sub-checks fail formally at printed-precision/round-off level (S7 trace digit, E1).

## Reproducibility
| run | wall s | RSS MB | | run | wall s | RSS MB |
|---|---|---|---|---|---|---|
| G09M_MA | 44.5 | 106 | | G09M_MD_D2 | 19.9 | 402 |
| G09M_MB | 2.4 | 69 | | G09M_MD_D345 | 56.7 | 525 |
| G09M_MC | 12.5 | 246 | | G09M_MD_D6 | 18.0 | 433 |
| G09M_MD_D1 | 18.2 | 426 | | G09M_ME / tables | 2.6 / 3.4 | 66 / 79 |

Code: `08_CODE/hgcp/g09m_ghcap.py`, `08_CODE/scripts/g09m_{MAB,MC,MD,ME,tables}.py`; manifests
`S20261115-01_code_manifest.sha256` (MA–MC) and `_amend1` (MD, ME, tables). Limits: 2 cores, 2 GB, 120 s; all met.

## References
Horenko, Weiser, Schmidt, Schütte, J. Chem. Phys. 120, 8913 (2004). Chou, Shao, Xia, Appl. Numer. Math. (2023),
arXiv:2203.15630. Xia, Shao, Chou, SIAM J. Sci. Comput. 43, A3244 (2021). Pagliantini, Delzanno, Markidis, J. Comput. Phys.
(2023), doi:10.1016/j.jcp.2023.112252. Kelly, van Zon, Schofield, Kapral, J. Chem. Phys. 136, 084101 (2012). Scheel,
arXiv:quant-ph/0406127 (2004). Thoss & Stock, Phys. Rev. A 59, 64 (1999). Runeson & Richardson, J. Chem. Phys. 152, 084110
(2020). Internal: G09-G (G-skewness), G09-H Theorem 3, G09-J Task 2, G09-L Theorem E.
