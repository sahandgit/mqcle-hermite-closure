# G09-J — Feasibility of Hermite-Structured Adaptive Low-Rank QCLE Propagation (HSALR): novelty audit, exact coupled propagator, compressibility, decision

**Session:** S20261114-03 (agent, Claude). **Gate:** G09-J, opened by the researcher's decision recorded in
`S20261114-03_G09J_SPEC.md` (SHA-256 6b96569d…): G09-I is NO-GO and its exact wave-kernel results and negative
performance findings are preserved; repeated wave-kernel quadrature is not optimised further. **Preserved:** G06, G07,
G08–G09, G09-F (NO-GO), G09-G (Decision C), G09-H (NO-GO), G09-I (NO-GO). **G10 not started.** The manuscript, the
submitted code and the verified G06–G09 implementations were not modified. Only new files were added:
`08_CODE/hgcp/g09j_{prop,rank}.py` and `08_CODE/scripts/g09j_{T2,T3,T3_comoving,tables}.py`.

Every number in this report comes from a logged run in the Cowork Linux VM `claude` on the workstation (not native
Windows), 2 threads, `timeout 120` per experiment. There were 15 G09-J experiment runs plus one table run. The longest
took 50.6 s and the peak RSS was ≤ 761 MB (Sec. 9). The submitted package was imported read-only
(`sys.dont_write_bytecode = True`); the newest mtime under `../src` was 1794514519.98 before and after. The Task 3
criteria and decision rules were registered in `S20261114-03_RUNBOOK.md` before any Task 3 code existed (version
SHA-256 9c9ac4bf…, verified on the VM before the first run). They are applied here as written.

## Classification: **NO-GO** (pre-registered rule N2)

1. **No new operation (Task 1).** Every operation of the proposed construction is standard or an adaptation of a
   standard one: common-basis Tucker/TT formats with an uncompressed component index, the exact two-sided (Sylvester)
   flow of the local operator, fast diagonalisation of commuting projected operators, and rank control.
   The exact lifting $B_u$ preserves the four-dimensional physical sector exactly. That is necessary, but it is not an
   algorithmic result. The proposal is therefore **mathematically motivated but algorithmically unproven**.
2. **No useful compressibility (Task 3, gate G-T3 failed).** The exact noncommuting frozen-$R$ states need, at
   relative error $10^{-3}$, common-basis ranks that are 0.59–0.73 of the band-limited dense dimension. The compression
   ratio is CR = 1.59–2.09 against the pre-registered threshold of 10, for all four data families at $\varepsilon=1/16$,
   $t=T$. Ranks grow as $\varepsilon^{-0.75\ldots-0.84}$ and $t^{0.75\ldots0.86}$, close to the dense dimension's
   $\varepsilon^{-0.90\ldots-0.95}$ and $t^{0.89\ldots0.94}$.
3. Tasks 4–5 were therefore not run. The Task 2 structural invariants all hold (≤ 1.4e-14), so rule N3 does not apply.
   Rule N1 is narrowly not met (Sec. 6).

**What is positive and preserved.** The coupled frozen-$R$ propagator has an exact, unsplit, closed form:
$e^{t\mathsf M}\hat\rho=e^{itc\cdot k}\,e^{-it\beta_-\cdot\sigma}\,\hat\rho\,e^{it\beta_+\cdot\sigma}$. It is validated against
the submitted Hermite generator. It is 4.3× faster than the G09-H eigendecomposition route on $2^{20}$ $k$-points and has
no degenerate-frequency singularity.

The Cartesian incompressibility is **geometric, not electronic**. Oblique rank-one and commuting force geometries are
as incompressible as the noncommuting CI: CR 1.45–3.30. In a co-moving frame adapted to the characteristic cone, the
noncommuting state has rank 17 at $10^{-3}$, independent of $\varepsilon$ from $1/4$ to $1/32$ (post-hoc diagnostic).
Nothing in the Gaussian–Hermite structure supplies that frame, and it is defined only at frozen $R$.

**Answer to the central question (Sec. 7):** The exact Hermite structure can be carried *through* a compressed
representation (the sector is preserved exactly), but it does not make the noncommuting state compressible. The
resulting construction offers nothing beyond standard low-rank kinetic solvers. **No.**

---

## 0. Summary of findings

| item | result | evidence |
|---|---|---|
| $\mathsf M(R,k)=\Omega+i\sum_jk_jG_j$ from the submitted coefficient equations | verified, both conventions: $\Vert M_HB_u-B_u\mathsf M\Vert\le7.1\times10^{-15}$ | Table A1 |
| exact unsplit exponential | two-sided SU(2)×SU(2) form; error/$[\epsilon(1+\vert t\vert\rho)]$ ≤ 1.20 over 6000 cases, $\vert t\vert\le60$ | Table A2 |
| matrix-polynomial exponential | biquadratic $\Rightarrow$ quadratic minimal polynomial in $H_0^2$; stable Newton form, ≤ 2.92; dominated by the two-sided form | Tables A2, A5 |
| degenerate frequencies | $w=\pm2b$, $b\cdot w=0$, $b=0$, $k=0$ and gaps down to $10^{-13}$: ≤ 4.0e-14 | Table A2 |
| sector invariance, unitarity, trace, Hermiticity | ≤ 1.4e-14 | Table A3 |
| cost of splitting rotation from force | Strang, order 2.000; 6000 steps for 1.9e-8 at $\vert k\vert=1$ | Table A4, Fig. 1 |
| NC compressibility at $(\varepsilon,t,\tau)=(1/16,T,10^{-3})$ | CR 1.59–2.09, rank fraction 0.59–0.73 | Tables B1, B5 |
| oblique rank-one / commuting | CR 1.45–3.30, fraction 0.41–0.75 (same range as NC) | Table B2, Fig. 4 |
| axis-aligned rank-one | ranks 4/1 (gauss), CR up to 8.80 | Table B2 |
| scaling exponents (NC) | $\alpha_\varepsilon(r)=0.75$–0.84 vs $\alpha_\varepsilon(n)=0.90$–0.95; $\alpha_t(r)=0.75$–0.86 | Table B4, Fig. 3 |
| coherences (NC) | $u_x$ ranks 48–111, $u_y$ ranks 38–51; coherence norms 0.29–0.44 of $\Vert u\Vert$ | Table B3 |
| adapted coordinates (post hoc) | co-moving scaled-polar rank 17 at $\varepsilon=1/4\ldots1/32$; Cartesian 22 → 67 | Table B7, Fig. 5 |
| gate G-T3 | **FAIL** (a); (b) holds | Table B1 |
| decision | **NO-GO** (N2) | Sec. 6 |

---

## 1. Task 1 — novelty feasibility

### 1.1 What the proposal would consist of
A Hermite-structured adaptive low-rank QCLE propagator represents the closed four-dimensional physical sector
$\rho_W=\tfrac12(u_0I+u\cdot\sigma)$ (equivalently its exact lift $B_uu$ into the eleven even Hermite coefficients) with
nuclear factors in a tensor format. It propagates with a dynamical low-rank or truncated tensor-train integrator.
The local electronic generator is applied without splitting, and rank adapts to a tolerance. Table N classifies each
operation.

### 1.2 Table N — operation-by-operation classification

| # | operation | role | classification | nearest established counterpart |
|---|---|---|---|---|
| N1 | exact lift $B_u:\mathbb R^4\to V_2$ (11 even modes), $M_HB_u=B_u\mathsf M$, $B_u^{\sf T}GB_u=I/2$ | keeps the Gaussian–Hermite closure | **necessary, not algorithmic** (property of the submitted representation; the sector is invariant and $V_2$ adds no information) | submitted manuscript |
| N2 | Tucker-2 / TT with an uncompressed electronic index ($u_c\approx XS_cY^{\sf T}$) | representation | **standard** (vector- and matrix-valued low-rank formats) | DLRA for kinetic equations [1–4, 7–8]; low-rank Lindblad [11]; TT kinetic and quantum solvers [5, 9, 10, 20] |
| N3 | exact unsplit local step $e^{-ith_-}\hat\rho\,e^{ith_+}$ | time stepping | **standard in form, adapted in coefficients**: the exact Sylvester/Lyapunov flow $e^{tA}Xe^{tB}$ of splitting low-rank integrators [14]; the Wigner/density-matrix potential step $e^{-itV(x)}\rho e^{itV(x')}$ of spectral split-operator Wigner solvers [13], linearised by the QCLE; the separable difference-potential step of DLRA for the Wigner equation [18] | [13, 14, 18] |
| N4 | biquadratic matrix-polynomial exponential | alternative to N3 | **standard** (Newton form with divided differences); slower and less accurate than N3 | — |
| N5 | unsplit projected step in a Tucker basis: diagonalise the commuting projected $\partial_{P_1},\partial_{P_2}$ matrices, then apply N3 per eigenpair | S/K-steps | **adapted**: fast diagonalisation [15] + N3. Exact only when $h$ is $R$-independent within the step (frozen $R$, or $R$ uncompressed). Projected $b(R)$ matrices do not commute in a compressed $R$ basis | [15] |
| N6 | rank adaptation, conservation fixes | integrator | **standard** | BUG and rank-adaptive BUG [7]; conservative DLRA [2–4] |
| N7 | co-moving characteristic-adapted frame (post hoc, Sec. 4.6) | representation | **adapted**: transformed/shifted bases for transport [17]; frozen-$R$ only; not supplied by the Hermite structure | [17] |

No operation in Table N is both new and enabled by the Gaussian–Hermite structure. Preserving the four-dimensional
sector through the exact linear lifting is necessary and is delivered exactly (Table A1). It is not a new algorithmic
result: any matrix-valued (2×2) low-rank QCLE solver keeps the same four components. **Classification: mathematically
motivated but algorithmically unproven.** Tasks 2–3 did not reveal a mechanism that would change this. N5 and N7 are
the only QCLE-specific candidates. Both are adaptations of standard techniques, and both are exact or useful only at
frozen $R$.

### 1.3 Position in the literature (searches of 2026-11-14)
No QCLE-specific low-rank or tensor-network solver was found. The closest recent work is dynamical low-rank
approximation for the scalar Wigner equation using a separable decomposition of the difference potential [18], and
conservative adaptive-rank methods for Wigner–Poisson [19]. The matrix-valued, first-order (QCLE) analogue of [18] is
exactly N2 + N3 + N6.

Low-rank kinetic and wave solvers are known to need large ranks for point sources and circular fronts [21]. More
generally, linear approximation of transport and wave solutions is limited by slow Kolmogorov $N$-width decay: for the
second-order wave equation $d_N\ge\tfrac14N^{-1/2}$ [16]. The standard remedy is a transported or transformed basis
[17]. The frozen-$R$ force sector is exactly two-dimensional linear acoustics (G09-I, audit S1), so Task 3 measures
this obstruction directly.

### 1.4 An established fact relevant to "without dense four-dimensional storage" (not tested here)
When the scalar potential is at most quadratic and the Pauli part of $h(R)$ is linear in $R$ (LVC-type), the QCLE
reproduces exact quantum dynamics [22]. A pure initial state then stays pure. Its Wigner function is the Weyl transform
of $\psi\psi^\dagger$, so it has rank one in the coordinate-pair representation $\rho(x,x')$, $x=R+s/2$, $x'=R-s/2$.

For that class, the optimally compressed representation of noncommuting QCLE dynamics is a two-component nuclear
wavefunction ($2N^2$ complex numbers against $4N^4$ dense). That is standard split-operator or MCTDH propagation
[9, 12], not a Hermite-structured phase-space format. For non-quadratic $h(R)$, the QCLE local step in $(x,x')$
depends jointly on both arguments through $R=(x+x')/2$ and $k=x'-x$, and the $(x|x')$ rank grows.

---

## 2. Task 2 — the coupled electronic propagator

### 2.1 Generator
At a frozen nuclear point let $h=b\cdot\sigma$ (+ trace, which drops out), $\partial_jh=c_jI+f_j\cdot\sigma$
($c_j=a_j+t_j$: bath and trace forces), $F=[f_1\,f_2]\in\mathbb R^{3\times2}$, $w=Fk$, and
$\hat\rho(k)=\int e^{-ik\cdot P}\rho_W\,dP$. The frozen-$R$ QCLE
$\partial_t\rho_W=-i[h,\rho_W]+\tfrac12\sum_j\{\partial_jh,\partial_{P_j}\rho_W\}$ becomes

$$
\partial_t\hat\rho=\mathsf M\hat\rho,\qquad
\mathsf M\hat\rho=-i[h,\hat\rho]+\tfrac i2\{k\cdot\nabla h,\hat\rho\}
=i(c\cdot k)\hat\rho-i\,\beta_-\!\cdot\sigma\,\hat\rho+i\,\hat\rho\,\beta_+\!\cdot\sigma,\qquad
\beta_\mp=b\mp\tfrac12w .
$$

In the Pauli coordinates $u=(u_0,u_x,u_y,u_z)$ this is $\mathsf M=\Omega+i\sum_jk_jG_j$, with
$\Omega=\mathrm{diag}(0,2[b]_\times)$, $G_j=c_jI+A(f_j)$ and $A(q)=\begin{pmatrix}0&q^{\sf T}\\q&0\end{pmatrix}$.

**Verification against the submitted coefficient equations (Table A1).** With $R_H,G_{H,j}$ from the submitted
`rotation_matrix`/`force_matrix` and $M_H(k)=R_H+i\sum_jk_jG_{H,j}$ on $V_2$, the following hold for 200 random
configurations × 16 $k$, both conventions:
- intertwining: $\Vert M_HB_u-B_u\mathsf M\Vert_{\max}\le7.1\times10^{-15}$;
- restriction: $\Vert D_WM_HB_u-\mathsf M\Vert_{\max}\le7.1\times10^{-15}$;
- G-skewness of $M_H$ on all of $V_2$ ≤ 2.1e-14.

### 2.2 Exact exponential (unsplit)
Left and right multiplications commute. Hence, for every $h$ (no LVC assumption is needed at frozen $R$):

$$
e^{t\mathsf M}\hat\rho=e^{itc\cdot k}\;e^{-it\beta_-\cdot\sigma}\;\hat\rho\;e^{+it\beta_+\cdot\sigma},\qquad
e^{-it\beta\cdot\sigma}=\cos(t|\beta|)\,I-i\,t\,\mathrm{sinc}(t|\beta|)\,\beta\cdot\sigma .
$$

Each factor is entire in $\beta$, so there is no branch at $\beta=0$. Rotation and force are never split. The form is
the QCLE (first-order Moyal) linearisation of the density-matrix potential step: $h_\mp=h\mp\tfrac12k\cdot\nabla h$
replaces $V(R\mp\tfrac12k)$.

### 2.3 Spectrum, characteristic polynomial and the polynomial alternative
The eigenvalues of $-i\mathsf M$ are $c\cdot k\pm|\beta_+|\pm|\beta_-|$ (verified to 7.8e-14). With
$H_0=-i\mathsf M-c\cdot k$ (Hermitian),

$$
\det(\lambda-H_0)=\lambda^4-P\lambda^2+Q,\quad P=|w|^2+4|b|^2,\quad Q=4(b\cdot w)^2,
$$
$$
\mu_{2,1}=(|\beta_+|\pm|\beta_-|)^2,\quad \mu_2=\tfrac12(P+D),\quad \mu_1=Q/\mu_2,\quad
D=\sqrt{(|w|^2-4|b|^2)^2+16|w\times b|^2}.
$$

Because $(H_0^2-\mu_1)(H_0^2-\mu_2)=0$,

$$
e^{itH_0}=c(H_0^2)+iH_0\,s(H_0^2),\qquad c(\mu)=\cos t\sqrt\mu,\quad s(\mu)=\frac{\sin t\sqrt\mu}{\sqrt\mu},\qquad
f(H_0^2)=f(\mu_1)I+f[\mu_1,\mu_2](H_0^2-\mu_1I).
$$

The divided differences are evaluated stably. For $c$: $c[\mu_1,\mu_2]=-\tfrac{t^2}2\,\mathrm{sinc}(tm)\,\mathrm{sinc}(td)$,
with $m,d$ the half-sum and half-difference of $\sqrt{\mu_{1,2}}$. For $s$, three branches:
- a series when $|t|\sqrt{\mu_2}<\tfrac12$;
- the direct quotient when $\sqrt{\mu_1}\le\tfrac12\sqrt{\mu_2}$ (absolute error $O(\epsilon|t|)$);
- the product formula $t[\cos(tm)\mathrm{sinc}(td)-\mathrm{sinc}(tm)\cos(td)]/(2\sqrt{\mu_1\mu_2})$ otherwise.

Degeneracies:
- $\mu_1=\mu_2\iff w=\pm2b\iff\beta_-=0$ or $\beta_+=0$ (one shifted Hamiltonian is degenerate);
- $\mu_1=0\iff b\cdot w=0\iff|\beta_+|=|\beta_-|$;
- at the CI itself ($b=0$), $\mu_1=0$ for every $k$.

All are covered (Table A2). The answer to the spec's question is: **yes**, the characteristic polynomial permits an
inexpensive and stable matrix-polynomial exponential, including degenerate frequencies. Its maximum error is 2.92×
the intrinsic bound $\epsilon(1+|t|\rho)$, and it is 3.0× faster than eigh. It is dominated by the two-sided form,
which needs no branches (1.20× the bound, 4.3× faster than eigh). Two development defects in the first polynomial
version were found and fixed before the VM run (Sec. 8).

### 2.4 Structural properties (Table A3)
- **Sector invariance.** $M_HB_u=B_u\mathsf M$ implies $e^{tM_H}B_u=B_ue^{t\mathsf M}$, which holds numerically to
  9.1e-15 (full) and 1.4e-14 (traceless). $\mathrm{Ran}\,B_u$ is invariant under the exact exponential of the
  submitted generator, and $e^{t\mathsf M}$ is its restriction.
- **Unitarity.** $H_0$ is Hermitian, so $e^{t\mathsf M}$ is unitary on $\mathbb C^4$ (3.7e-15). Equivalently, the
  Hilbert–Schmidt norm $\tfrac12(|\hat u_0|^2+|\hat u|^2)$ is conserved pointwise in $k$. By Parseval,
  $\int\mathrm{Tr}\,\rho_W^2\,dP$ is conserved at frozen $R$. With $B_u^{\sf T}GB_u=I/2$ (6.7e-16) this is the
  $G$-metric unitarity of the submitted generator; the $G$-norm drift on all of $V_2$ is 2.9e-15.
- **Trace.** $\mathsf M(0)=\Omega$ leaves $u_0$ invariant, so the total population $\hat u_0(0)=\int u_0\,dP$ is
  conserved (8.9e-16). The local trace $u_0(P,t)$ is not conserved and need not be positive: the exact NC states carry
  negative mass up to 9.8 × trace (Table B3).
- **Hermiticity.** $\mathsf M(-k)=\overline{\mathsf M(k)}$ implies $U(-k)=\overline{U(k)}$ (exactly 0), so $u(P,t)$ is
  real and $\rho_W$ stays Hermitian.
- **Further checks.** $\det U=e^{4itc\cdot k}$ (7.0e-15); semigroup 6.9e-15; reversibility 3.7e-15.

### 2.5 What splitting would cost (Table A4, Fig. 1)
Strang splitting of rotation and force has global order 2.000 at $|k|=1,4,16$. Reaching $1.9\times10^{-8}$,
$6.9\times10^{-8}$ and $2.8\times10^{-7}$ respectively at $T=6$ takes 6000 steps. The unsplit two-sided step is exact in
one step (≤ 3.2e-13 over the random set). On $2^{20}$ $k$-points it costs 1.23 s, against 5.30 s for the G09-H eigh
route; agreement is 2.7e-14 relative (Table A5).

---

## 3. Task 3 — design (pre-registered)
- **States.** Exact frozen-$R$ Fourier solutions (the G09-H construction) $u_c(P,t)$ on the FFT grid, propagated with
  the Task 2 operator, which agrees with the G09-H eigh route to 2.7e-14 relative on $2^{20}$ $k$-points (Table A5).
  Their matrix ranks are invariant under the mode-wise DFT, so $P$- and $k$-space ranks coincide.
- **Point and regimes.** Frozen point $R=(0.3,-0.2)$, $\kappa=0.6$, $\lambda=0.4$ (G09-H model). Regimes:
  - R1a: rank-one, axis-aligned;
  - R1r: the same rotated by 36°;
  - C2: rank-two commuting (non-parallel diabatic forces);
  - NC: noncommuting CI.
- **Families.**
  - gauss: centred, $\sigma=\varepsilon$;
  - bump: $C^\infty$ compact, $\sigma=\varepsilon$, support $\varepsilon/0.35$, with coherence;
  - narrow: off-centre pure state with coherence, $\sigma=\varepsilon/2$;
  - osc: signed, $\cos(k_0\cdot P+0.3)$, $k_0=(1.5,-1)/\varepsilon$.
- **Scan.** $\varepsilon\in\{1,\tfrac12,\tfrac14,\tfrac18,\tfrac1{16}\}$, $t\in\{0,1.5,3,4.5,6\}$: 400 states.
- **Metrics** at $\tau\in\{10^{-2},10^{-3},10^{-4}\}$:
  - component ranks (own norm, including coherences);
  - common-electronic-basis Tucker-2 ranks: lower bound from single unfoldings, achievable HOSVD ($\tau/\sqrt2$ per
    mode);
  - band-limited dense dimension $n_a=\lceil X_aK_a/\pi\rceil$ (Landau–Pollak–Slepian count);
  - $\mathrm{CR}=4n_1n_2/(4r_1r_2+n_1r_1+n_2r_2)$;
  - rank fraction $\max_ar_a/n_a$.
- **Gate G-T3.** Useful compressibility iff NC, $\tau=10^{-3}$, $t=T$: (a) CR ≥ 10 for every family at
  $\varepsilon=1/16$; (b) gauss CR($1/16$) ≥ CR($1/4$).

## 4. Task 3 — results

### 4.1 Gate (Table B1, Fig. 4)
| family | $r$ HOSVD (m1, m2) | dense $n$ | CR | fraction |
|---|---|---|---|---|
| gauss | 63, 67 | 140 × 97 | 1.687 | 0.691 |
| bump | 99, 100 | 250 × 170 | 2.090 | 0.588 |
| narrow | 122, 122 | 275 × 186 | 1.767 | 0.656 |
| osc | 88, 88 | 192 × 121 | 1.588 | 0.727 |

Condition (a) fails for every family; (b) holds (1.687 ≥ 1.472). **G-T3 fails.**

### 4.2 The obstruction is geometric (Table B2, Figs. 2, 4, 6)
At $(\varepsilon,t,\tau)=(1/16,T,10^{-3})$:
- **R1a** has HOSVD ranks 4/1 (gauss, narrow), 10/4 (bump) and 7/2 (osc); CR 4.07–8.80. Its CR is capped by the tiny
  dense dimension along $P_2$ ($n_2=9$–11).
- **R1r**, the same physics rotated by 36°, has ranks 50–103 and CR 1.45–3.16.
- **C2** has ranks 57–119 and CR 1.52–3.30. This is the same range as **NC** (67–122, CR 1.59–2.09). Ranks are
  $\max_ar_a$ throughout.

Fig. 6 shows why. In R1r and C2 one translated packet carries $\sigma_1/\Vert u\Vert_F=0.986$ (R1r) or 0.989 (C2) and is
rank one. The remaining 2.3–2.7 % of $\Vert u\Vert^2$ ($1-\sigma_1^2/\Vert u\Vert_F^2$) sits in a thin oblique
transfer line of length $\approx2\kappa t$ and width $\varepsilon$, and resolving that line at $10^{-3}$ costs 50–57
Cartesian modes. In NC the state is an elliptical
signed ring of semi-axes $\kappa t\times\lambda t$ with an interior wake. In every case rank tracks (feature
length)/(width), as expected from the $N$-width of transported and wave-type solutions [16].

### 4.3 Scaling (Table B4, Fig. 3)
NC exponents of the common rank against $1/\varepsilon$ (ε = 1/4…1/16, $t=T$) are 0.80 (gauss), 0.76 (bump), 0.84
(narrow) and 0.75 (osc). The dense dimension's exponents are 0.90–0.95. Against $t$ (1.5…6, $\varepsilon=1/16$) the
rank exponents are 0.75–0.86 and the dense dimension's 0.89–0.94. In R1r/C2 the rank grows *faster* than $n$ in time
($\alpha_t(r)$ up to 1.09) because the transfer line lengthens at fixed width. R1a ranks are constant.

The NC rank fraction for gauss moves from 0.710 to 0.691 between $\varepsilon=1/4$ and $1/16$; CR moves from 1.47 to
1.69 (Table B5). Compressibility improves only marginally with resolution.

### 4.4 Coherences and signed structure (Table B3)
In NC, coherence norms are 0.29–0.44 of $\Vert u\Vert$. The $u_x$ ranks (48, 80, 111, 82) are within 7 % of the
population ranks ($u_0$: 45, 77, 110, 79); the $u_y$ ranks are lower (38, 39, 51, 47). Negative mass of $u_0$ is 4.04 (gauss), 4.60 (bump), 6.18 (narrow) and
9.77 (osc) × trace; $L^1$/trace is 9.1–20.5. In R1r/C2 the coherence ranks exceed the $u_0$ ranks by up to 26 % (C2 gauss: $u_y$ 58 against $u_0$ 46).

### 4.5 Resolution (Table B6)
- gauss at $h/2$ ($N=1792$): every rank is identical at all three $\tau$.
- bump: identical at $10^{-2}$ and within ±1 at $10^{-3}$, but **fails at $10^{-4}$** (188 → 195, +3.7 %). Its
  $\tau=10^{-4}$ ranks are therefore reported as resolution-limited lower bounds. The imaginary residual of the sampled
  bump transform drops from 1.9e-6 to 5.4e-8.

The gate level ($10^{-3}$) is resolved for both families.

### 4.6 Adapted coordinates (Table B7, Fig. 5)
- **Registered diagnostic.** On the scaled-polar grid $k=(\rho\cos\phi/\kappa,\rho\sin\phi/\lambda)$, ranks still
  grow: 21/18, 32/23, 51/34 (ρ/φ at $10^{-3}$, ε = 1/4, 1/8, 1/16) against Cartesian 21/22, 36/38, 63/67.
- **Post-hoc hypothesis**, declared in Amendment 2 before the run: the remaining growth comes from the scalar-force
  phase $e^{itc\cdot k}$, which moves the ring centre to $P=-ct$.
- **Test.** In the co-moving frame the polar ranks are 15/17, 17/17, 17/17, 17/17 for ε = 1/4…1/32, against lab-frame
  21/18 → 87/57. Prediction P1 is confirmed. The Cartesian ranks are identical in both frames (P2 confirmed).

At frozen $R$ the noncommuting state is therefore intrinsically low-rank (17 at $10^{-3}$, independent of $\varepsilon$)
in coordinates adapted to the characteristic cone of $\sum_jk_jG_j$ and co-moving with the scalar force. Those
coordinates depend on $F$, $c$ and $R$, so no global product format over $(R,P)$ has them once $R$ streams. They are
the transformed-basis remedy of model reduction [17], not a consequence of the Hermite closure. This result is
recorded as a lead outside HSALR; it does not change the decision.

## 5. Tasks 4–5 — not run
The spec runs Task 4 only if Task 3 demonstrates useful compressibility, and Task 5 only if Tasks 1–4 justify
continuing. G-T3 failed, so no tensor-factorised propagator, frozen-position or streaming prototype, or 2-D
conical-intersection model was built. Frozen-position results are not presented as QCLE validation.

## 6. Task 6 — decision (rules registered before execution; applied as written)
- **G-T3: FAIL** (Sec. 4.1).
- **N1** ("ranks grow prohibitively": NC gauss CR < 3 *and* rank fraction at ε = 1/16 not below ε = 1/4) is **not
  met**. CR = 1.687 < 3, but the fraction fell from 0.710 to 0.691 (−2.7 %). The rule is not reinterpreted, although
  the fraction is essentially flat and CR stays below 2.1 for every NC family.
- **N2** (Task 1 finds no operation beyond standard DLRA/TT components *and* G-T3 fails) is **met** (Secs. 1.2, 4.1).
- **N3** (structural invariants fail) is **not met**: all Task 2 invariants hold at ≤ 1.4e-14.

**Decision: NO-GO.** HSALR reduces to a conventional matrix-valued low-rank kinetic solver without a distinguishing
capability. In the Cartesian product formats such solvers use, the exact noncommuting states are not compressible
(CR ≤ 2.1 at $10^{-3}$).

## 7. Answer to the central question
> *Can the exact finite Hermite structure be incorporated into a compressed numerical representation that resolves full
> noncommuting QCLE dynamics without trajectory variance or dense four-dimensional phase-space storage, and does the
> resulting construction offer something beyond standard low-rank kinetic solvers?*

- **Incorporation: yes, trivially.** The physical sector is invariant and the lifting commutes with any compression
  of the nuclear variables (Table A1). Keeping the electronic index uncompressed respects the closure exactly.
- **Resolving noncommuting dynamics without dense storage: not in the formats the proposal implies.** The exact
  noncommuting frozen-$R$ states need 0.59–0.73 of the dense dimension at $10^{-3}$, and ranks grow almost as fast as
  that dimension (Sec. 4.3). No streaming or 4-D evidence was produced, because Tasks 4–5 were gated out.
- **Beyond standard solvers: no.** The Hermite structure supplies exactness of the sector, not a compression
  mechanism. The only compressible representation found is a co-moving characteristic-adapted frame (rank 17,
  ε-independent). It is frozen-$R$, post hoc, standard in concept [17] and not supplied by the Hermite structure. For
  LVC-type models with pure initial states, the established route to avoiding dense 4-D storage is wavefunction or
  density-matrix propagation (Sec. 1.4), not a phase-space low-rank format.

## 8. Negative results, deviations and incidents (preserved)
- G-T3 failed for all families. Oblique commuting and rank-one geometries are as incompressible as NC.
- Bump ranks at $\tau=10^{-4}$ are not resolution-converged (+3.7 % at $h/2$).
- **Development defects** (container, before the code manifest; recorded in Amendment 1): the first polynomial
  exponential chose branches on $t\sqrt\mu$ instead of $|t|\sqrt\mu$ (overflow for $t<0$). It also used the product
  formula for well-separated frequencies, losing accuracy as $\epsilon x_2/x_1$. Both were fixed before any VM run.
- **Stale transfer.** The Amendment 3 runbook commit reported "written", but the VM file still had the Amendment 2
  content (SHA-256 3cc5dad7…, 15 791 B instead of 362d27a3…, 16 857 B). The pre-execution manifest check failed and
  the tables run was **not started**. The file was re-transferred from a fresh staging path, re-verified, and only then
  run.
- **Container development states.** Two states were computed in the container to size the runs. They are disclosed
  in Amendment 1 and used nowhere. The gate had been registered before.
- **N1 boundary case.** The rule fails by a 2.7 % fraction decrease; it is reported as written (Sec. 6).

## 9. Execution record
**Table P. Logged runs** (host `claude`, Linux VM; 2 threads; per-run limits 120 s, 2 GB):

| run | wall s | peak RSS MB | content |
|---|---|---|---|
| `S20261114-03_G09J_T2` | 30.1 | 554 | Task 2, all parts |
| `…_T3_{gauss,bump,osc}_coarse` | 13.6 / 14.6 / 13.8 | 187–189 | ε = 1…1/8, 4 regimes, 5 t |
| `…_T3_narrow_coarse` | 50.0 | 284 | same, narrow |
| `…_T3_{gauss,bump,osc}_e16` | 34.2 / 34.7 / 34.8 | 277–281 | ε = 1/16 |
| `…_T3_narrow_e16_{R1a,R1r,C2,NC}` | 50.1 / 50.0 / 49.6 / 50.6 | 757–761 | ε = 1/16, N = 1792 |
| `…_T3_res` | 22.8 | 759 | h/2 resolution check |
| `…_T3_adapted` | 4.0 | 190 | registered polar diagnostic |
| `…_T3_comoving` | 21.9 | 364 | post-hoc co-moving test (Amendment 2) |
| `S20261114-03_G09J_tables` (table run, not an experiment) | 13.1 | 397 | tables, figures, CSV, summary |

All 42 Task 2–3 output hashes were re-verified on the VM after the runs. Code and runbook versions are in
`S20261114-03_code_manifest{,_amend1,_amend2,_amend3}.sha256`. The input SHA-256 of every table are recorded in
`G09J_figures/g09j_summary.json`. To reproduce, from the package root:
`python3 06_LOCAL_EXECUTION/run_logged.py --id <ID> --input … -- timeout 120 python3 08_CODE/scripts/g09j_T3.py {RUN} --tag … --regimes … --families … --eps … --times …`.

### References (bibliographic data checked during this gate)
1. L. Einkemmer, C. Lubich, SIAM J. Sci. Comput. 40, B1330–B1360 (2018).
2. L. Einkemmer, I. Joseph, J. Comput. Phys. 443, 110495 (2021).
3. L. Einkemmer, A. Ostermann, C. Scalone, J. Comput. Phys. 484, 112060 (2023).
4. W. Guo, J.-M. Qiu, conservative low-rank tensor method, arXiv:2201.10397.
5. K. Kormann, SIAM J. Sci. Comput. 37 (2015), semi-Lagrangian Vlasov in TT format.
6. O. Koch, C. Lubich (2007); C. Lubich, I. Oseledets (2014); C. Lubich, I. Oseledets, B. Vandereycken (2015).
7. G. Ceruti, C. Lubich, BIT 62, 23–44 (2022); G. Ceruti, J. Kusch, C. Lubich, BIT 62, 1149–1174 (2022).
8. Z. Peng, R. McClarren, M. Frank, J. Comput. Phys. 421, 109735 (2020).
9. S. Greene, V. Batista, JCTC 13, 4034–4042 (2017) (TT-SOFT); N. Lyu, M. Soley, V. Batista, JCTC (2022) (TT-SOKSL).
10. R. Borrelli, M. Gelin, J. Chem. Phys. 145, 224101 (2016).
11. C. Le Bris, P. Rouchon, Phys. Rev. A 87, 022125 (2013).
12. H. Wang, M. Thoss (ML-MCTDH); G. Vendrell, H.-D. Meyer, J. Chem. Phys. 134, 044135 (2011).
13. R. Cabrera, D. I. Bondar, K. Jacobs, H. A. Rabitz, Phys. Rev. A 92, 042122 (2015).
14. H. Mena, A. Ostermann, L.-M. Pfurtscheller, C. Piazzola, J. Comput. Appl. Math. 340, 602–614 (2018).
15. R. E. Lynch, J. R. Rice, D. H. Thomas, Numer. Math. 6, 185–199 (1964).
16. C. Greif, K. Urban, Appl. Math. Lett., doi:10.1016/j.aml.2019.05.013 (2019).
17. J. Reiss, P. Schulze, J. Sesterhenn, V. Mehrmann, SIAM J. Sci. Comput. 40(3), A1322–A1344 (2018).
18. S. Shao, Y. Shao, Dynamical low-rank methods for the Wigner equation I: separable difference potential,
    arXiv:2606.24190 (2026).
19. A conservative adaptive rank method for the Wigner–Poisson system, arXiv:2606.20234 (2026).
20. G. Wang, J. Hu, Dynamical tensor train approximation for kinetic equations, arXiv:2512.14950.
21. Domain-decomposition DLRA, point sources and large ranks, arXiv:2602.14854.
22. WavePacket III: quantum-classical simulations and surface hopping trajectories, arXiv:1902.05092 (QCLE exact for
    second-order potentials).

## Figures
- Fig. 1 — `G09J_figures/fig1_split.png`: Strang splitting error against steps, and the exact unsplit step.
- Fig. 2 — `G09J_figures/fig2_spectra.png`: NC spectra by family; gauss spectra by force regime.
- Fig. 3 — `G09J_figures/fig3_scaling.png`: rank and dense dimension against $1/\varepsilon$ and $t$ (NC).
- Fig. 4 — `G09J_figures/fig4_cr.png`: CR($10^{-3}$) by regime and family against the gate.
- Fig. 5 — `G09J_figures/fig5_adapted.png`: Cartesian, polar-lab and polar-co-moving ranks.
- Fig. 6 — `G09J_figures/fig6_fields.png`: $u_0(P,T)$ on a signed-log scale for R1r, C2 and NC.

All 400 states (ranks at three tolerances, dense dimensions, CR, norms, signed structure) are in
`G09J_figures/g09j_states.csv`. The singular-value spectra of every state are in the Task 3 run JSONs.

## Appendix T — all tables
Generated by run `S20261114-03_G09J_tables` from the VM outputs; identical to `G09J_figures/g09j_tables.md`.


Task 2 run `S20261114-03_G09J_T2`; Task 3 runs: `S20261114-03_G09J_T3_gauss_coarse`, `S20261114-03_G09J_T3_bump_coarse`, `S20261114-03_G09J_T3_osc_coarse`, `S20261114-03_G09J_T3_narrow_coarse`, `S20261114-03_G09J_T3_gauss_e16`, `S20261114-03_G09J_T3_bump_e16`, `S20261114-03_G09J_T3_osc_e16`, `S20261114-03_G09J_T3_narrow_e16_R1a`, `S20261114-03_G09J_T3_narrow_e16_R1r`, `S20261114-03_G09J_T3_narrow_e16_C2`, `S20261114-03_G09J_T3_narrow_e16_NC`, `S20261114-03_G09J_T3_res`, `S20261114-03_G09J_T3_adapted`, `S20261114-03_G09J_T3_comoving`.

### Table A1. Generator from the submitted operator (200 configurations × 16 k)

| check | full | traceless |
|---|---|---|
| $\Vert M_H B_u - B_u M\Vert_{\max}$ | 7.1e-15 | 3.6e-15 |
| $\Vert D_W M_H B_u - M\Vert_{\max}$ | 7.1e-15 | 7.1e-15 |
| G-skewness of $M_H$ on $V_2$ | 2.1e-14 | 1.8e-14 |

$B_u^T G B_u - I/2$: 6.7e-16; `u_form` against $M$: 3.6e-15. PASS = True.

### Table A2. Exponential of $M(k)$ against scipy `expm`

| form | max abs. error | max error / $\epsilon(1+\vert t\vert\rho)$ |
|---|---|---|
| two-sided SU(2) × SU(2) | 3.2e-13 | 1.20 |
| Newton matrix polynomial | 3.3e-13 | 2.92 |
| Hermitian eigendecomposition | 4.9e-13 | 4.87 |

6000 random (configuration, k, t) with $\vert t\vert\le 60$. Frequencies $c\cdot k\pm\vert\beta_+\vert\pm\vert\beta_-\vert$ agree with eig$(-iM)$ to 7.8e-14.

| special case (t ∈ {0.3, −2, 25, −60}) | max error, both closed forms |
|---|---|
| w=+2b | 1.1e-14 |
| w=-2b | 1.1e-14 |
| b.w=0 | 4.0e-14 |
| b=0 (at CI) | 9.2e-15 |
| k=0 | 8.2e-15 |
| b=0,k=0 | 0 |
| near-degenerate ladder (gap 1e-1 … 1e-13, t = 0.7, −25) | 1.1e-14 |

### Table A3. Invariants (100 configurations)

| property | max deviation |
|---|---|
| unitarity $U^\dagger U=I$ | 3.7e-15 |
| reality $U(-k)=\overline{U(k)}$ | 0 |
| $k=0$ block (trace) | 8.9e-16 |
| $\det U=e^{4itc\cdot k}$ | 7.0e-15 |
| semigroup | 6.9e-15 |
| reversibility | 3.7e-15 |
| $e^{tM_H}B_u=B_uU$ (full) | 9.1e-15 |
| $e^{tM_H}B_u=B_uU$ (traceless) | 1.4e-14 |
| G-norm on $V_2$ (relative) | 2.9e-15 |

### Table A4. Strang splitting of rotation and force (G09-H CI model, T = 6)

| $\vert k\vert$ | n = 6 | n = 60 | n = 600 | n = 6000 | order |
|---|---|---|---|---|---|
| 1 | 1.9e-2 | 1.9e-4 | 1.9e-6 | 1.9e-8 | 2.000 |
| 4 | 7.6e-2 | 7.0e-4 | 6.9e-6 | 6.9e-8 | 2.000 |
| 16 | 6.1e-2 | 2.8e-3 | 2.8e-5 | 2.8e-7 | 2.003 |

The unsplit two-sided step is exact in one step (Table A2).

### Table A5. Cost on $2^{20}$ k-points (median of 3, two threads)

| route | wall s | speed-up vs eigh | max rel. diff. vs eigh |
|---|---|---|---|
| two-sided apply | 1.23 | 4.31 | 2.7e-14 |
| Newton polynomial (4×4) | 1.78 | 2.98 | 2.9e-14 |
| G09-H eigh (`u_propagate`) | 5.30 | 1.00 | — |

### Table B1. Gate G-T3 (NC, τ = 1e-3, t = T = 6)

| family | N | $r^{lb}$ (m1, m2) | $r$ HOSVD (m1, m2) | dense $n$ | CR | rank fraction |
|---|---|---|---|---|---|---|
| gauss | 896 | 61, 65 | 63, 67 | 140 × 97 | 1.687 | 0.691 |
| bump | 896 | 89, 90 | 99, 100 | 250 × 170 | 2.090 | 0.588 |
| narrow | 1792 | 119, 119 | 122, 122 | 275 × 186 | 1.767 | 0.656 |
| osc | 896 | 85, 86 | 88, 88 | 192 × 121 | 1.588 | 0.727 |

(a) CR ≥ 10 for every family at ε = 1/16: **fail**. (b) gauss CR(1/16) = 1.687 ≥ CR(1/4) = 1.472: **pass**. G-T3: **FAIL**. N1 (CR < 3 and fraction at 1/16 not below 1/4: 0.691 vs 0.710): **not met**.

### Table B2. Common-basis ranks at ε = 1/16, t = T (HOSVD m1/m2 at τ = 1e-2, 1e-3, 1e-4)

| regime | family | τ=1e-2 | τ=1e-3 | τ=1e-4 | dense $n$ (1e-3) | CR (1e-3) | fraction |
|---|---|---|---|---|---|---|---|
| R1a | gauss | 4/1 | 4/1 | 4/1 | 135 × 9 | 8.60 | 0.111 |
| R1a | bump | 6/2 | 10/4 | 19/7 | 250 × 11 | 4.07 | 0.364 |
| R1a | narrow | 4/1 | 4/1 | 4/1 | 276 × 9 | 8.80 | 0.111 |
| R1a | osc | 5/2 | 7/2 | 8/2 | 183 × 11 | 5.92 | 0.182 |
| R1r | gauss | 32/31 | 50/49 | 63/62 | 111 × 82 | 1.88 | 0.598 |
| R1r | bump | 46/45 | 65/63 | 104/101 | 204 × 152 | 3.16 | 0.414 |
| R1r | narrow | 71/70 | 103/102 | 128/127 | 225 × 166 | 1.82 | 0.614 |
| R1r | osc | 53/52 | 77/75 | 92/90 | 152 × 101 | 1.45 | 0.743 |
| C2 | gauss | 36/35 | 57/56 | 73/71 | 135 × 92 | 1.94 | 0.609 |
| C2 | bump | 52/50 | 74/71 | 116/112 | 250 × 170 | 3.30 | 0.418 |
| C2 | narrow | 80/80 | 119/117 | 148/146 | 276 × 187 | 1.87 | 0.626 |
| C2 | osc | 58/57 | 87/86 | 105/103 | 186 × 114 | 1.52 | 0.754 |
| NC | gauss | 49/54 | 63/67 | 76/78 | 140 × 97 | 1.69 | 0.691 |
| NC | bump | 57/57 | 99/100 | 188/189† | 250 × 170 | 2.09 | 0.588 |
| NC | narrow | 98/99 | 122/122 | 143/142 | 275 × 186 | 1.77 | 0.656 |
| NC | osc | 71/72 | 88/88 | 102/101 | 192 × 121 | 1.59 | 0.727 |

† resolution-limited at τ = 1e-4 (Table B6).

### Table B3. Component ranks (own norm, τ = 1e-3), norms and signed structure at ε = 1/16, t = T

| regime | family | $u_0$ | $u_x$ | $u_y$ | $u_z$ | $\Vert u_x\Vert,\Vert u_y\Vert$ / $\Vert u\Vert$ | neg. mass / trace | $L^1$/trace |
|---|---|---|---|---|---|---|---|---|
| R1a | gauss | 1 | 1 | 1 | 1 | 0.122, 0.097 | 0.091 | 1.183 |
| R1a | bump | 3 | 3 | 3 | 3 | 0.158, 0.422 | 0.214 | 1.429 |
| R1a | narrow | 1 | 1 | 1 | 1 | 0.251, 0.351 | 0.243 | 1.487 |
| R1a | osc | 2 | 2 | 2 | 2 | 0.045, 0.037 | 1.318 | 3.636 |
| R1r | gauss | 41 | 45 | 50 | 42 | 0.122, 0.097 | 0.091 | 1.183 |
| R1r | bump | 56 | 59 | 55 | 57 | 0.158, 0.422 | 0.214 | 1.429 |
| R1r | narrow | 91 | 99 | 96 | 93 | 0.251, 0.351 | 0.243 | 1.487 |
| R1r | osc | 66 | 69 | 77 | 68 | 0.101, 0.081 | 1.468 | 3.937 |
| C2 | gauss | 46 | 53 | 58 | 48 | 0.112, 0.088 | 0.095 | 1.190 |
| C2 | bump | 63 | 68 | 63 | 64 | 0.152, 0.423 | 0.218 | 1.435 |
| C2 | narrow | 104 | 114 | 111 | 107 | 0.248, 0.351 | 0.246 | 1.491 |
| C2 | osc | 75 | 80 | 89 | 77 | 0.089, 0.071 | 1.465 | 3.931 |
| NC | gauss | 45 | 48 | 38 | 45 | 0.391, 0.348 | 4.044 | 9.089 |
| NC | bump | 77 | 80 | 39 | 77 | 0.411, 0.438 | 4.598 | 10.195 |
| NC | narrow | 110 | 111 | 51 | 111 | 0.439, 0.393 | 6.177 | 13.354 |
| NC | osc | 79 | 82 | 47 | 80 | 0.348, 0.290 | 9.768 | 20.536 |

### Table B4. Scaling exponents of the common rank $r=\max_a r_a(10^{-3})$ and of the dense dimension $n=\max_a n_a(10^{-3})$

$\alpha_\varepsilon$: slope against $1/\varepsilon$ over ε ∈ {1/4, 1/8, 1/16} at t = T; $\alpha_t$: slope against t over t ∈ {1.5, 3, 4.5, 6} at ε = 1/16.

| regime | family | $\alpha_\varepsilon(r)$ | $\alpha_\varepsilon(n)$ | $\alpha_t(r)$ | $\alpha_t(n)$ | r at ε = 1/4, 1/8, 1/16 | r at t = 1.5 … 6 |
|---|---|---|---|---|---|---|---|
| R1a | gauss | 0.00 | 0.90 | 0.00 | 0.97 | 4, 4, 4 | 4, 4, 4, 4 |
| R1a | bump | -0.07 | 0.91 | 0.00 | 0.91 | 11, 10, 10 | 10, 10, 10, 10 |
| R1a | narrow | 0.00 | 0.94 | 0.00 | 0.94 | 4, 4, 4 | 4, 4, 4, 4 |
| R1a | osc | -0.10 | 0.89 | 0.00 | 1.03 | 8, 7, 7 | 7, 7, 7, 7 |
| R1r | gauss | 0.82 | 0.88 | 1.09 | 0.94 | 16, 27, 50 | 11, 24, 37, 50 |
| R1r | bump | 0.69 | 0.88 | 0.81 | 0.89 | 25, 39, 65 | 21, 36, 50, 65 |
| R1r | narrow | 0.87 | 0.93 | 1.02 | 0.92 | 31, 56, 103 | 25, 50, 76, 103 |
| R1r | osc | 0.84 | 0.89 | 1.01 | 0.96 | 24, 42, 77 | 19, 38, 57, 77 |
| C2 | gauss | 0.83 | 0.90 | 1.07 | 0.97 | 18, 31, 57 | 13, 27, 42, 57 |
| C2 | bump | 0.70 | 0.91 | 0.81 | 0.91 | 28, 43, 74 | 24, 40, 57, 74 |
| C2 | narrow | 0.88 | 0.94 | 1.04 | 0.94 | 35, 64, 119 | 28, 57, 88, 119 |
| C2 | osc | 0.84 | 0.91 | 1.03 | 0.98 | 27, 47, 87 | 21, 42, 65, 87 |
| NC | gauss | 0.80 | 0.90 | 0.83 | 0.90 | 22, 38, 67 | 21, 37, 52, 67 |
| NC | bump | 0.76 | 0.91 | 0.75 | 0.91 | 35, 56, 100 | 35, 56, 78, 100 |
| NC | narrow | 0.84 | 0.95 | 0.86 | 0.94 | 38, 67, 122 | 37, 66, 94, 122 |
| NC | osc | 0.75 | 0.90 | 0.75 | 0.89 | 31, 51, 88 | 31, 50, 69, 88 |

### Table B5. NC, t = T: width scan (τ = 1e-3)

| family | ε | N | r HOSVD (m1, m2) | dense $n$ | CR | fraction |
|---|---|---|---|---|---|---|
| gauss | 1 | 96 | 8, 8 | 16 × 14 | 1.81 | 0.571 |
| gauss | 0.5 | 144 | 13, 13 | 24 × 20 | 1.54 | 0.650 |
| gauss | 0.25 | 256 | 21, 22 | 40 × 31 | 1.47 | 0.710 |
| gauss | 0.125 | 448 | 36, 38 | 73 × 53 | 1.53 | 0.717 |
| gauss | 0.0625 | 896 | 63, 67 | 140 × 97 | 1.69 | 0.691 |
| bump | 1 | 96 | 16, 14 | 25 × 20 | 1.27 | 0.700 |
| bump | 0.5 | 144 | 23, 20 | 41 × 31 | 1.49 | 0.645 |
| bump | 0.25 | 256 | 35, 32 | 71 × 51 | 1.68 | 0.627 |
| bump | 0.125 | 448 | 56, 56 | 131 × 91 | 1.91 | 0.615 |
| bump | 0.0625 | 896 | 99, 100 | 250 × 170 | 2.09 | 0.588 |
| narrow | 1 | 160 | 14, 13 | 25 × 19 | 1.43 | 0.684 |
| narrow | 0.5 | 256 | 23, 22 | 42 × 31 | 1.42 | 0.710 |
| narrow | 0.25 | 512 | 38, 37 | 74 × 53 | 1.51 | 0.698 |
| narrow | 0.125 | 896 | 67, 66 | 142 × 97 | 1.64 | 0.680 |
| narrow | 0.0625 | 1792 | 122, 122 | 275 × 186 | 1.77 | 0.656 |
| osc | 1 | 96 | 13, 12 | 21 × 16 | 1.23 | 0.750 |
| osc | 0.5 | 144 | 20, 18 | 33 × 24 | 1.25 | 0.750 |
| osc | 0.25 | 256 | 31, 29 | 55 × 37 | 1.28 | 0.784 |
| osc | 0.125 | 448 | 51, 50 | 101 × 65 | 1.41 | 0.769 |
| osc | 0.0625 | 896 | 88, 88 | 192 × 121 | 1.59 | 0.727 |

### Table B6. Resolution check (NC, ε = 1/16, t = T; h and h/2)

| family | N | HOSVD m1 (1e-2, 1e-3, 1e-4) | HOSVD m2 | components at 1e-4 | imag. residual |
|---|---|---|---|---|---|
| gauss | 896 | 49, 63, 76 | 54, 67, 78 | 59, 61, 52, 59 | 1.0e-16 |
| gauss | 1792 | 49, 63, 76 | 54, 67, 78 | 59, 61, 52, 59 | 1.1e-16 |
| bump | 896 | 57, 99, 188 | 57, 100, 189 | 148, 154, 60, 149 | 1.9e-6 |
| bump | 1792 | 57, 98, 195 | 57, 100, 196 | 151, 158, 60, 151 | 5.4e-8 |

Tolerance max(1, 2 %): gauss: τ=0.01 pass, τ=0.001 pass, τ=0.0001 pass; bump: τ=0.01 pass, τ=0.001 pass, τ=0.0001 FAIL.

### Table B7. Characteristic-adapted scaled-polar ranks (NC gauss, t = T; HOSVD ρ/φ)

Registered diagnostic (lab frame) and the post-hoc co-moving test of Amendment 2 (P1, P2).

| ε | Cartesian m1/m2 (1e-3) | polar lab (1e-2, 1e-3, 1e-4) | polar co-moving (1e-2, 1e-3, 1e-4) |
|---|---|---|---|
| 0.25 | 21/22 | 16/14, 21/18, 26/22 | 11/12, 15/17, 19/20 |
| 0.125 | 36/38 | 24/18, 32/23, 39/27 | 12/13, 17/17, 21/21 |
| 0.0625 | 63/67 | 39/27, 51/34, 62/41 | 12/12, 17/17, 22/21 |
| 0.03125 | — | 67/46, 87/57, 104/67 | 12/12, 17/17, 22/20 |

P1 (co-moving polar ranks ε-independent within ±20 %): **confirmed** (max rank at 1e-3: 17, 17, 17, 17). P2 (Cartesian ranks identical in both frames): **confirmed**. Lab-frame polar ranks reproduce the registered run: True.

