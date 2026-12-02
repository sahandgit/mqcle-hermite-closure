# G09-I — Closure-Derived Adaptive Wave-Kernel Propagation (CDAWP): derivation, implementation, benchmarks, novelty audit, decision

**Session:** S20261114-02 (agent, Claude). **Gate:** G09-I (opened by the researcher decision of 2026-11-13 23:50 America/Toronto).
**Preserved:** G06, G07, G08–G09, G09-F (NO-GO), G09-G (Decision C), G09-H (NO-GO; recorded as the researcher's signature
finding that no exact trajectory method can be constructed and that the approximate methods reduce to ZPE-type
corrections, which are not new). **G10 not started.** The manuscript, the submitted code and the verified G06–G09
implementations were not modified; only new files were added (`08_CODE/hgcp/g09i_{wave,bench,compose}.py`,
`08_CODE/scripts/g09i_{A,B,C,DE,F,G,G_fourierproj,audit,tables}.py`). Every number in this report comes from a logged
run in the Cowork Linux VM `claude` on the workstation (not native Windows), 2 threads, `timeout 120` per experiment,
peak RSS ≤ 1105 MB, longest experiment 67.3 s; 75 G09-I runs (Sec. 16). The submitted package was imported read-only
(`sys.dont_write_bytecode = True`); the newest mtime under `../src` was 1794514519.98 before and after.

## Classification: **NO-GO — no sufficient numerical innovation**

CDAWP is mathematically exact and its implementation is validated: for a single constant-force step it reproduces the
exact noncommuting four-component dynamics to ≤ 3.9e-13 at targets and 1e-10 on full fields, including the signed
momentum structure that PBME misses, with a cost per target that does not depend on the momentum width. It fails the
two other GO criteria:

1. **It does not stay practical as a propagator.** Exact composition of steps forms an evaluation tree with exactly
   $(N_q+1)^n$ leaf evaluations per target (fitted exponent 1.000); $n=3$ at $N_q=256$ costs 25.7 s for one target.
   Composition through a momentum-grid reconstruction is a semi-Lagrangian grid method. With noncommuting rotation it
   is splitting-limited and, at matched accuracy, about 20× slower than DG+Ω and about 330× slower than the Fourier
   propagator, which is exact here. A third route, single-kernel composition, does not exist: for real two-state
   Hamiltonians the force-plus-rotation symbol is never a single elliptical kernel (audit S2–S3).
2. **It has no defensible distinction from established methods.** After an orthogonal rotation of the Bloch vector
   and the linear change of momentum coordinates $y=\Gamma^{-1/2}P$, the frozen-$R$ force sector *is* unit-speed
   two-dimensional linear acoustics plus one stationary component, in a uniformly translating frame. This holds
   exactly, to 1.8e-14 over 200 random cases (audit S1). Its kernel is the classical Poisson formula. Evaluating that
   formula by quadrature, and time-stepping it with a projection or recovery step, are established procedures
   (evolution-Galerkin and Poisson-formula schemes). $\Gamma=F^{\sf T}F$ follows from the conventional QCLE without
   any Hermite representation.

The single distinctive capability observed, fast point queries of narrow analytic sources at one constant-force step,
is a property of the classical Poisson representation and not of a propagator. At $\varepsilon=1/16$ it runs 43–48×
faster than the alternatives for one target, but only 3.6× faster than one FFT for 100 targets. At $\varepsilon=1$
the FFT is faster for any number of targets.

**Answer to the final question (Sec. 15):** No.

---

## 0. Summary of findings

| # | Finding | Status |
|---|---|---|
| I1 | Frozen-$R$ physical force sector from the conventional QCLE: $D_tu_0=\nabla_P\!\cdot(F^{\sf T}\mathbf u)$, $D_t\mathbf u=F\nabla_Pu_0$, $D_t=\partial_t-\mathbf a\cdot\nabla_P$; $D_t^2u_0=\nabla\cdot\Gamma\nabla u_0$, $\Gamma=F^{\sf T}F$; symbol $\omega^2=k^{\sf T}\Gamma k$; rotation $\partial_t\mathbf u=2\mathbf b\times\mathbf u$. Same operator from the submitted Hermite generator: $G_{H,j}B_u=B_uG_j$. | Proven; SymPy-exact; intertwining 1.8e-15 with the submitted generator (11 modes) |
| I2 | Exact propagator $U(t)=e^{t\mathbf a\cdot\nabla}[I+S_t\mathcal A+I_t\mathcal A^2]$, $\mathcal A^3=-\mathcal K\mathcal A$; all four components; stable sinc forms; unitarity, trace conservation, stationary transverse modes. | Proven; residuals ≤ 1.6e-14 |
| I3 | Poisson-type kernels for any PSD $\Gamma$ (no rank switching): $S_t$ (weight $\sin\psi$), $I_t$ (weight $\sin\psi\cos\psi\ln\frac{1+\cos\psi}{\sin\psi}$), $C_t$ (gradient and Hessian forms). | Proven (Sec. 2.2); verified to 4.3e-15 |
| I4 | **Structural audit S1:** the force sector is exactly isotropic unit-speed 2-D linear acoustics in $y=M^{-1}P$ for $(u_0,Q^{\sf T}\mathbf u)$ plus a stationary $\hat n\cdot\mathbf u$. **S2:** with rotation, $\det(\lambda-H)=\lambda^4-\lambda^2(\vert Fk\vert ^2+4\vert \mathbf b\vert ^2)+4(\mathbf b\cdot Fk)^2$. **S3:** for real two-state Hamiltonians $\mathbf b\cdot\hat n\equiv0$, so the single-kernel (Klein–Gordon) case $\mathbf b\parallel\hat n$ never occurs. **S4:** the Klein–Gordon kernel itself is verified. | Verified 1.8e-14 / 4.0e-15 / 0 / 4.0e-15 |
| I5 | Rank transition without switching: error ≤ 8.6e-15 and cost 1.4–2.0e4 evaluations per point for $s_2=1\ldots10^{-6},0$; exact rank-one channels recovered (1.3e-11); certified E4 bound never exceeded (tight, 0.99999). | Validated |
| I6 | Source-aware geometric panels make the cost per target independent of the momentum width (0.9–2.2e4 for $\varepsilon=1\ldots1/16$, errors ≤ 3.2e-14). The uniform polar rule fails at $\varepsilon\le1/8$ (1.5e-4, then 0.77). | Validated |
| I7 | Noncommuting CI benchmark: 60 cases, smooth data ≤ 3.9e-13 at targets and ≤ 1.2e-10 on cuts, bump ≤ 7.8e-6; full field rel. $L^2$ 6.3e-11 with negative mass and TV reproduced to 6 digits; exact negative mass up to 1.35 × trace. PBME at the CI: populations exact, momentum-resolved errors 0.70–1.01, negative mass 100–180× too small. | Validated |
| I8 | $\eta_Q$ is not a bound: a ladder started at order 8 accepted errors 417× larger than $\eta_Q$ (1.2e-8 at tol 1e-10). Starting at order 16: err/$\eta$ ≤ 1.2. | Negative result; mitigated, not cured |
| I9 | Exact composition: leaf evaluations $=(N_q+1)^n$ per target exactly. Rotation needs splitting (Strang order 2.00; exact if all $\mathbf f_j\parallel\mathbf b$). Changing force blocks produce an antisymmetric $u$–$u$ block (1.97), so no single-ellipse equivalent exists. | Validated (decisive) |
| I10 | Grid reconstruction makes composition linear in $n$ but turns CDAWP into a semi-Lagrangian grid method: 8.2–8.6 s per step on 65², splitting-limited (0.156 / 0.032 / 0.0074 for $n$ = 1 / 2 / 4). DG+Ω reaches 7.6e-3 in 1.6 s and Fourier is exact in 0.10 s. | Validated (decisive) |
| I11 | Single constant-$F$ step on the G07 mesh: CDAWP gives 8.4× lower error than G07 DG–Chebyshev at 1.2× its time, or comparable error (1.16e-4 against 9.21e-5) 4.7× faster. The conventional Fourier route gives the same accuracy (1.19e-5) in 1.05 s, 27× faster than CDAWP. | Validated |
| I12 | Narrow widths: $\Vert u_0\Vert _{L^1}/\mathrm{trace}$ grows 2.25 → 11.3 for $\varepsilon=1\to1/16$; the local exponents 0.62, 0.59, 0.57, 0.55 tend to the Peral–Miyachi value $(d-1)/2=\tfrac12$ of 2-D acoustics. This explains the G09-H signed structures. | Validated; structural explanation |

---

## 1. Deliverable 1 — the anisotropic force wave equation from the closure

### 1.1 Conventions and operator domain
Two-state electronic Hamiltonian $h(R)=V_b(R)I_2+\mathbf b(R)\cdot\boldsymbol\sigma$, $\hbar=1$, physical Wigner density
$\rho_W=\tfrac12(u_0I_2+\mathbf u\cdot\boldsymbol\sigma)$, $u_0,\mathbf u$ real (Hermiticity). At a frozen nuclear
configuration $R$ only the momentum-space part of the QCLE acts:
$$\partial_t\rho_W=-i[h,\rho_W]+\tfrac12\textstyle\sum_j\{\partial_{R_j}h,\partial_{P_j}\rho_W\}_+ ,\qquad
\partial_{R_j}h=a_jI+\mathbf f_j\cdot\boldsymbol\sigma,\quad a_j=\partial_jV_b,\ \mathbf f_j=\partial_j\mathbf b .$$
With $\tfrac12\{a+\mathbf f\cdot\boldsymbol\sigma,\,c+\mathbf d\cdot\boldsymbol\sigma\}_+=(ac+\mathbf f\cdot\mathbf d)I+(a\mathbf d+c\mathbf f)\cdot\boldsymbol\sigma$
and $-i[\mathbf b\cdot\boldsymbol\sigma,\tfrac12\mathbf u\cdot\boldsymbol\sigma]=(\mathbf b\times\mathbf u)\cdot\boldsymbol\sigma$,
$$\partial_tu_0=\mathbf a\cdot\nabla u_0+\nabla\cdot(F^{\sf T}\mathbf u),\qquad
\partial_t\mathbf u=\mathbf a\cdot\nabla\mathbf u+F\nabla u_0+2\mathbf b\times\mathbf u,\qquad F=(\mathbf f_1\,|\,\mathbf f_2)\in\mathbb R^{3\times2}.$$
Scalar-force translation convention: $\partial_tv=\mathbf a\cdot\nabla v$ gives $v(P,t)=v(P+t\mathbf a,0)$. Without
rotation, with $D_t=\partial_t-\mathbf a\cdot\nabla_P$ (which commutes with $\nabla_P$ because $\mathbf a$ and $F$ are
constant at frozen $R$),
$$D_tu_0=\nabla_P\cdot(F^{\sf T}\mathbf u),\qquad D_t\mathbf u=F\nabla_Pu_0\ \Longrightarrow\ D_t^2u_0=\nabla\cdot(F^{\sf T}F\nabla u_0)=\nabla\cdot\Gamma\nabla u_0 .$$
Domain: $L^2(\mathbb R^2;\mathbb R^4)$ (or the torus for Fourier references). $\mathcal K=-\nabla\cdot\Gamma\nabla$ with
$D(\mathcal K)=\{v\in L^2:\ k^{\sf T}\Gamma k\,\hat v\in L^2\}$ is the Fourier multiplier $\omega(k)^2=k^{\sf T}\Gamma k\ge0$,
hence self-adjoint and nonnegative. For rank-two $F$, $\Gamma\succ0$ and $\omega^2\ge s_2^2|k|^2$, so $\mathcal K$ is
uniformly elliptic. Verified symbolically (SymPy residuals exactly 0; Table A, A1) and numerically: spectrum of $\Gamma$
equals the squared singular values, and the symbol agrees with an FFT to 1.6e-14 (A3).

### 1.2 Connection to the exact Hermite generator
The physical sector of the submitted Gaussian–Hermite generator obeys $G_{H,j}B_u=B_uG_j$, where $G_j=a_jI+A(\mathbf f_j)$
and $A(\mathbf q)=\begin{pmatrix}0&\mathbf q^{\sf T}\\\mathbf q&0\end{pmatrix}$, together with the exponentiated
intertwining. Checked with the submitted generator (11 Hermite modes, full and traceless conventions, with and
without rotation, 48 configurations) to 1.8e-15 (A2). The closure therefore propagates exactly the operator of
Sec. 1.1. Sec. 1.1 obtains that operator from the conventional QCLE alone: **the force symbol $\Gamma=F^{\sf T}F$ does
not need the Hermite representation, and the wave kernel is not inaccessible without it.**

---

## 2. Deliverables 2–3 — exact kernel representation and four-component reconstruction

### 2.1 Exact propagator
Let $\mathcal A=\sum_jA(\mathbf f_j)\partial_j$. Since $A(\mathbf q)^3=|\mathbf q|^2A(\mathbf q)$, in Fourier variables
$\mathcal A\to iA(Fk)$ and $\mathcal A^3=-\mathcal K\mathcal A$. Hence
$$U(t)=e^{t\mathbf a\cdot\nabla}\big[I+S_t\mathcal A+I_t\mathcal A^2\big],\qquad S_t=\frac{\sin t\sqrt{\mathcal K}}{\sqrt{\mathcal K}},\quad I_t=\frac{1-\cos t\sqrt{\mathcal K}}{\mathcal K}=\int_0^tS_s\,ds ,$$
with symbol $e^{it\mathbf a\cdot k}[I+iS(\omega)A+C(\omega)A^2]$, $A=A(Fk)$. Componentwise:
$$u_0(t)=e^{t\mathbf a\cdot\nabla}\big[C_tu_0+S_t\nabla\cdot(F^{\sf T}\mathbf u)\big],\qquad
\mathbf u(t)=e^{t\mathbf a\cdot\nabla}\Big[\mathbf u+F\nabla\big(S_tu_0+I_t\nabla\cdot(F^{\sf T}\mathbf u)\big)\Big],$$
where $C_t=I-\mathcal KI_t=\partial_tS_t$ and $\mathcal K^{-1}(I-C_t)=I_t$. Zero-frequency limits $S_t\to t$ and
$I_t\to t^2/2$ hold through the stable forms $S=t\,\mathrm{sinc}(t\omega)$ and $I=\tfrac{t^2}2\mathrm{sinc}^2(t\omega/2)$
(series residuals ≤ 1.1e-15; the naive $(1-\cos)/\omega^2$ has relative error 0.31 at $\omega=10^{-8}$). The closed
form agrees with `expm` and with `reference.exact_force_fourier` to 1.3e-14 (A4–A5). The vector part needs $\nabla$
and the Hessian of the source; this is the reconstruction cost that the specification asks not to hide.

**Transverse modes.** Write $\mathbf u=Q\mathbf w+(\hat n\cdot\mathbf u)\hat n$ with $Q=FM^{-1}$ (orthonormal columns,
$M=\Gamma^{1/2}$) and $\hat n\perp\mathrm{range}F$. Then $D_t(\hat n\cdot\mathbf u)=\hat n\cdot F\nabla u_0=0$: the
normal component only translates (4.5e-16, A8; 1.1e-16 on full fields, Table C2). In $y=M^{-1}P$ the in-range part
obeys $D_t\mathbf w=\nabla_yu_0$, so its curl is conserved (3.3e-16, A8). These are the electronic modes the scalar
wave equation does not determine.

**Norm, trace, positivity.** $A(\mathbf f_j)$ is symmetric and $\partial_j$ is skew, so $\mathcal A+\mathbf a\cdot\nabla$
is skew-adjoint on $L^2(\mathbb R^2;\mathbb R^4)$. $U(t)$ is therefore orthogonal and $\int(u_0^2+|\mathbf u|^2)\,dP$
(i.e. $\mathrm{Tr}\rho^2$) is conserved. $\partial_t\int u_0=\int\nabla\cdot(F^{\sf T}\mathbf u+\mathbf a u_0)=0$ for
decaying data. Positivity is **not** conserved: this is a wave equation. Unitarity 1.2e-15, reversibility 2.2e-15,
semigroup 7.3e-15, Taylor remainder order 3.994–4.000 (A7, A9).

### 2.2 Proof of the two-dimensional wave-kernel formula (Deliverable 2)
*Step 1 (reduction, audit S1).* With $y=M^{-1}P$ and $\kappa=Mk$: $\omega^2=k^{\sf T}\Gamma k=|\kappa|^2$, and
$T={\rm diag}(1,[Q^{\sf T};\hat n^{\sf T}])$ is orthogonal with $TA(Fk)T^{\sf T}=A_3(\kappa)\oplus0$. Therefore
$$U_F(k,t)=e^{it\mathbf a\cdot k}\,T^{\sf T}\big[U_{\rm ac}(\kappa,t)\oplus1\big]T,\qquad U_{\rm ac}(\kappa,t)=\exp\!\Big(it\begin{pmatrix}0&\kappa^{\sf T}\\\kappa&0\end{pmatrix}\Big),$$
which is unit-speed isotropic linear acoustics ("the wave equation system") for $(u_0,\mathbf w)$, plus one stationary
component, in the frame translating with the scalar force. Verified to 1.8e-14 (200 random $F,\mathbf a,k,t$).

*Step 2 (Poisson kernel).* In $\mathbb R^2$ let $K_t(z)=\frac{1}{2\pi}\frac{\mathbf 1_{|z|<t}}{\sqrt{t^2-|z|^2}}$. Then
$\hat K_t(\kappa)=\int_0^t\frac{rJ_0(|\kappa|r)}{\sqrt{t^2-r^2}}dr=\frac{\sin t|\kappa|}{|\kappa|}$ (classical Bessel
integral, checked to 1.1e-16, A6). So $S_tf=K_t*f$ in $y$. Substituting $z=t\sin\psi\,e_\theta$, with
$dz=t^2\sin\psi\cos\psi\,d\psi\,d\theta$ and $\sqrt{t^2-|z|^2}=t\cos\psi$, and returning to $P=My$:
$$\boxed{S_tf(P)=\frac t{2\pi}\int_0^{2\pi}\!\!\int_0^{\pi/2}\sin\psi\,f(P+t\sin\psi\,Me_\theta)\,d\psi\,d\theta.}$$
*Step 3.* $I_t=\int_0^tS_s\,ds$ has kernel $\frac1{2\pi}\operatorname{arccosh}(t/|z|)\mathbf 1_{|z|<t}$, i.e. weight
$\frac{t^2}{2\pi}\sin\psi\cos\psi\ln\frac{1+\cos\psi}{\sin\psi}$. $C_t=\partial_tS_t$ is obtained by differentiating
under the integral: $C_tf=S_tf/t+\frac t{2\pi}\iint\sin^2\psi\,(Me_\theta)\cdot\nabla f$. Equivalently
$C_tf=f+I_t\nabla\cdot\Gamma\nabla f$, with no finite differences in time. The two forms agree to ≤ 2.6e-13 and the
two $I_t$ forms to ≤ 4.8e-11 (run `B_forms`).

*Step 4 (normalisation).* $S_t1=t$ and $I_t1=t^2/2$ (≤ 7.1e-15). Plane waves give $\sin(\omega t)/\omega$ for
$\omega t\le45.7$, and Gaussians agree with Fourier (worst scaled residual 4.3e-15, A6). *PSD $\Gamma$:* the
$(\theta,\psi)$ integral has a fixed domain and a bounded integrand, so it is continuous in $M$ and the formula holds
for singular $M$. For $M=s\,\mathbf w\mathbf w^{\sf T}$ it reduces to 1-D d'Alembert along $\mathbf w$ (Sec. 3). The
classical Poisson formula is **not new**.

### 2.3 Rotation and the Klein–Gordon exception (audit S2–S4)
With $\Omega={\rm diag}(0,2[\mathbf b]_\times)$ the generator is $iH$, $H=A(Fk)-i\Omega$ Hermitian, and
$\det(\lambda-H)=\lambda^4-\lambda^2(|Fk|^2+4|\mathbf b|^2)+4(\mathbf b\cdot Fk)^2$ (S2, 4.0e-15). Only if
$\mathbf b\cdot Fk\equiv0$, i.e. $\mathbf b\parallel\hat n$, does the dispersion reduce to Klein–Gordon,
$\omega^2=k^{\sf T}\Gamma k+4|\mathbf b|^2$. In that case one kernel with weight $\sin\psi\cos(mt\cos\psi)$ propagates
force and rotation together (S4, 4.0e-15). For **real** two-state Hamiltonians (no $\sigma_y$), $\mathbf b(R)$ and all
$\mathbf f_j$ lie in the $x$–$z$ plane, so $\mathbf b\cdot\hat n\equiv0$ (S3, exactly 0; LVC normals $\pm e_y$). The
single-kernel route is closed for the molecular CI models of Reviewer 1, and rotation must be split.

---

## 3. Deliverable 4 — rank zero, one, two and near-degenerate (Table C1)
$F=U\Sigma V^{\sf T}$, $\Sigma={\rm diag}(s_1,s_2)$, $M=V\Sigma V^{\sf T}$.
- **Rank 0:** $U(t)$ is translation by $t\mathbf a$; exact (0.0).
- **Rank 1:** $F=s\,\mathbf e\mathbf w^{\sf T}$ gives three channels, $u(P,t)=\sum_{\alpha\in\{-,0,+\}}\Pi_\alpha u(P+t\mathbf g_\alpha,0)$,
  $\mathbf g_\pm=\mathbf a\pm s\mathbf w$, $\mathbf g_0=\mathbf a$, with $\Pi_\alpha$ the spectral projectors of
  $A(s\mathbf e)$ (2.1e-15, A10). CDAWP evaluated with the rank-one $F_1$ equals the channels to ≤ 1.3e-11.
- **Rank 2 and near-singular:** the elliptical kernel with no threshold switching. For $s_2=1\ldots10^{-6},0$ the error
  against Fourier is ≤ 8.6e-15 and the cost is 1.4–2.0e4 evaluations per point (no blow-up as the ellipse
  degenerates: panels come from exact ray–ellipse intersections). The distance to the rank-one channels is $\propto s_2$
  (0.56 at $s_2=1$, 9.5e-7 at $10^{-6}$).
- **Certified reduction (optional; never needed here):** by Duhamel and unitarity,
  $|U_F(k,t)-U_{F_1}(k,t)|\le t|(F-F_1)k|=ts_2|\mathbf v_2\cdot k|$, hence
  $\|(U_F-U_{F_1})u\|_{L^2}\le ts_2\|(\mathbf v_2\cdot\nabla)u\|$ (G08 bound E4). Measured truncation is 0.35–0.53 of
  the bound for smooth data and 0.99999 of it for plane waves (tight, never exceeded).

---

## 4. Deliverable 5 — adaptive wave-kernel quadrature
$q(\theta,\psi;P,t)=f(P+t\sin\psi\,Me_\theta)$. **Nodes:** periodic trapezoid in $\theta$, and Gauss–Legendre in $v$
with $\psi=\tfrac\pi2s(v)$, $s(v)=v^3(10-15v+6v^2)$ (endpoint clustering, a Sidi-type variable transformation). Both
converge exponentially for analytic integrands. **Source-aware geometric panels:** each source term has an effective
support ellipse $E_i=\{(x-c_i)^{\sf T}S_i(x-c_i)\le r_{\rm cut}^2\}$, $r_{\rm cut}=9.5$. (i) The $\theta$-arcs are
the directions whose ray meets $E_i$, found from the tangent directions; the full circle is used if $P\in E_i$.
(ii) For each $\theta$, the exact ray–ellipse interval $[\psi_{\rm in},\psi_{\rm out}]$. (iii) Targets whose
dependence disc $P+tM\mathbb B$ misses every $E_i$ are set to zero. Node count then depends on the variation of $f$
*along the clipped panel*, so it is independent of the momentum width $\sigma$. **Ladder:** orders
16, 24, 32, …, 1024 per direction (minimum 16; Sec. 12). The indicator is $\eta_Q=\|Q_{m+1}-Q_m\|_\infty$ over all
needed integrals, with joint (iso) or directional (aniso) refinement, and acceptance when $\eta_Q\le$ tol. **$\eta_Q$ is
an indicator, not a bound** (I8). **Reuse:** one node set per target serves all four components and all integrals
($S$, $I$, gradient-form $C$). Batching amortises overhead (19 ms → 5.0 ms per target from 1 to 1000 targets). Source
evaluations are *not* shared between targets; that capability was not achieved. **Source interface:** each term
supplies $f$, $\nabla f$ and $\nabla^2f$ (any order for Gaussians and cos-modulated Gaussians through the
complex-centre recursion; order ≤ 2 for the $C^\infty$ bump). **DG sources are not supported.** Their distributional
derivatives contain jump measures on element faces, which would need line integrals along the intersections of the
kernel with mesh edges; these were not implemented, and no correctness is claimed for DG input. Pseudocode:
Algorithms 1–4 (Sec. 13).

---

## 5. Deliverable 6 — convergence and independent references (Tables A, B1–B4, C2–C3; Fig. 1)
- **Fixed order (Table B1, Fig. 1a):** the geometric rule reaches ≤ 1.8e-14 in all nine cases (isotropic, anisotropic
  rotated 30°, near-singular; $t$ = 0.5, 2, 8). At $t=8$ the uniform rule stalls at 5.5e-9 (isotropic) and 2.6e-11
  (anisotropic) with 65,536 nodes, while geometric panels reach < 1e-12 at 16,384 nodes (isotropic).
- **Adaptive cost versus $t$ (Table B2, Fig. 1b):** geometric 4.2e3 / 2.3e4 / 1.5e4 evaluations per point at $t$ = 1 / 4 / 16 (errors ≤ 2.5e-14). The uniform rule needs 2.8e5 at $t=16$ and still has error 0.15.
- **Independent quadrature (B4):** QUADPACK `dblquad` agrees to 2.5e-14 ($S_t$) and 8.9e-14 ($I_t$) at 7.9–18.2 s per
  point, against 0.017–0.020 s for CDAWP.
- **Full four-component fields (Table C2):** rel. $L^2$ 2.7e-10 ($t=0.7$, 1869 points) and 1.3e-10 ($t=1.6$, 3318
  points). Trace drift 5.9e-11 / 9.0e-11; norm against the exact field 2.3e-15 / 2.2e-16.
- **Reversibility and semigroup through a two-level tree (C3):** 1.4e-10 and 1.5e-13 at $N_q=32^2$ (5.25e6 leaf points
  for 5 targets).
- **Compact-support bump (B4):** $C^\infty$ but not analytic at its edge, so convergence is algebraic (8.7e-7 at 128²,
  3.9e-8 at 192²). A double-exponential variant was not better.

---

## 6. Deliverables 7–8 — noncommuting CI benchmarks and stress tests (Tables D1–D4, E1–E3; Fig. 2)
**Suite (D1).** $h=\kappa x\sigma_z+\lambda y\sigma_x$ with $(\kappa,\lambda)\in\{(1,1),(1,0.5),(1,0.1)\}$, the same
rotated by 36° ($F\to FR(\pi/5)$, non-diagonal $\Gamma$), and two generic $F$ with scalar force. Data: pure-state
Gaussian with coherence, $C^\infty$ bump, mixed populations and coherences (three terms, one oscillatory), and signed
$\cos(k_0\cdot x)$ Gaussian; $T$ = 1, 3; 60 cases. Smooth families: ≤ 3.9e-13 at targets, ≤ 1.2e-10 along cuts,
coherences ≤ 2.9e-14. Bump: ≤ 7.8e-6. No target failed to converge. No positivity projection was applied anywhere.
**Signed structure (D2).** The exact solution develops negative mass up to 1.345 × trace and $L^1/\mathrm{trace}$ up to
3.69 (CI (1,1), $T=3$), smaller at small $\lambda$ (0.21 at $(1,0.1)$). Rotated configurations give identical global
metrics (rotation covariance). **Full field (D3):** rel. $L^2$ 6.3e-11 and 1.1e-10, absolute $L^1$ error 1.2e-10;
negative mass 0.534807 / 0.534807 and TV 5.13332 / 5.13332 (CDAWP / exact).
**PBME (D4, closed-form fiber propagator, Weyl readout, CI (1,1)).** Populations agree to 1e-16 (0.5089 / 0.0565).
Momentum-resolved rel. $L^2$ errors are 0.773 / 0.958 ($\rho_{11}$), 0.958 / 1.006 ($\rho_{22}$) and 0.697 / 0.934
(coherence) at $T$ = 1 / 3, and negative mass is 0.0012 / 0.0029 against exact 0.130 / 0.535. As G09-H warned,
populations alone cannot judge accuracy.
**Narrow widths (E1, Fig. 2).** $\sigma=0.3\varepsilon$, $\varepsilon=1\ldots1/16$. Geometric: ≤ 3.2e-14 at targets
and ≤ 2.6e-13 on cuts, at 0.9–2.2e4 evaluations per point with no growth. Uniform: 1.5e-4 at $\varepsilon=1/8$ (64 of
100 targets flagged non-converged) and 0.77 at $1/16$ (93 of 100). The exact $L^1/\mathrm{trace}$ grows 2.25 → 11.3 and
negative mass / trace 0.62 → 5.15. The local exponents of $L^1$ (0.62, 0.59, 0.57, 0.55) approach the Peral–Miyachi
value $\tfrac12$ for 2-D acoustics (S1 makes the link exact). A resolved full field needs about $4\times10^3$ to
$1.4\times10^5$ targets.
**Oscillatory data (E2).** $|k_0|=4\ldots32$: errors ≤ 1.4e-13 at 1.4e4–5.6e4 evaluations per point (≈ $|k_0|^{0.65}$).
**$\eta_Q$ stress (E3).** Generic force, mixed data, $T=3$, 155 targets, tol 1e-10. Ladder from order 8: max error
1.17e-8, 3 targets above tol, err/$\eta$ = 417 at order 12. From order 16: 1.15e-10, one target at 1.15 × tol,
err/$\eta$ ≤ 1.2.

---

## 7. Deliverable 9 — repeated propagation, rotation, changing directions (Tables F1–F4; Fig. 3)
- **Semigroup:** exact for constant $F$ (7.3e-15 for the symbol; 1.5e-13 through the evaluation tree).
- **Evaluation tree:** composing $n$ quadrature steps needs the previous field (with derivatives up to order 2) at every
  node, recursively, so the tree has exactly $(N_q+1)^n$ leaf evaluations per target (Table F2; fitted exponent 1.0014
  and 1.0007 for $N_q$ = 144, 256). Derivative order grows by 2 per level. $n=3$, $N_q=256$: 1.70e7 leaf evaluations
  and 25.7 s **per target**, error 6.1e-11. One resolved $\varepsilon=1$ field ($4\times10^3$ targets) would take
  about 29 h; $n=4$ is out of reach.
- **Rotation (F1):** $U_{\rm split}(\tau)=e^{\tau\Omega/2}U_F(\tau)e^{\tau\Omega/2}$ against $\exp[T(\Omega+i\sum k_jG_j)]$
  at $T=3$. Noncommuting $\mathbf b=(-0.1,0,0.3)$: rel. $L^2$ 0.55 → 4.6e-5 for $n=1\to128$, observed order → 2.00.
  Commuting (all $\mathbf f_j\parallel\mathbf b$): ≤ 4.9e-15 for every $n$. Through the tree ($T=1.2$) the error is
  splitting-limited: 0.187 / 0.028 / 0.012 for $n$ = 1 / 2 / 3, against symbol splitting 0.156 / 0.032 / 0.013 (F3).
- **Changing force directions (F3):** three frozen-$R$ blocks with different $F$. The composed symbol has antisymmetric
  $u$–$u$ block 1.97, whereas every single block has 0 (A11), so **no single ellipse is equivalent**. The tree is exact
  but costs the same $(N_q+1)^n$ (3 blocks, $N_q=256$: 25.7 s per target, error 1.0e-8).
- **Controlled reconstruction (F4):** after each step, evaluate on a sub-lattice and fit a quintic spline as the next
  source. On 65² ($h=0.141$), 8.2–8.6 s per step and rel. $L^2$ at $T=1.2$ of 0.156 / 0.0318 / 0.00744 for $n$ = 1 / 2 / 4,
  equal to the symbol splitting error to three digits. Local reconstruction + quadrature loss is 1.8e-3 / 1.4e-4 /
  1.3e-5. Off-lattice interpolation loss is 2.1e-5 (stride 3), and 1.5e-6 on 97² at 20.1 s per step.

**Scaling law (deliverable):** per target, exact composition costs $N_{\rm eval}\simeq(N_q+1)^n$. Reconstruction
costs $n\,N_{\rm grid}N_q$ in total plus spline costs, with a splitting error $\propto T\tau^2$ and no proven global
stability bound (quintic spline interpolation is not $L^2$-contractive; only $n\le4$ was measured). **Local
wave-kernel evaluation does not remain practical under repetition.** Making it linear in $n$ requires a global
momentum grid, the very structure CDAWP was meant to avoid.

---

## 8. Deliverable 10 — matched-accuracy runtime and memory (Tables G1–G3; Figs. 4–5)
**Single constant-$F$ step, G07 test problem (G1; bump, CI-type $F$, $T=1$, periodic 12×12; the G07 error measure
against an $N=512$ Fourier reference on the final adaptive mesh):**

| method | $e_{\rm tot}$ | wall [s] | peak RSS [MB] |
|---|---|---|---|
| G07 DG–Chebyshev, $p$ 2–4 / 4–6 | 2.65e-4 / 9.21e-5 | 9.5 / 24.5 | 225 / 495 |
| CDAWP → $p$ 4–6 mesh, tol 1e-4 | 1.16e-4 | 5.2 (4 chunks) | 121 per chunk |
| CDAWP → $p$ 2–4 mesh, tol 1e-6 | 6.36e-5 | 17.2 | 120 per chunk |
| CDAWP → $p$ 4–6 mesh, tol 1e-6 | 1.10e-5 (floor 1.08e-5) | 28.7 (1.12e8 evaluations at 35,724 points) | 122 per chunk |
| Fourier (torus) → $p$ 4–6 mesh, $N$ = 256 / 512 | 1.19e-5 / 1.08e-5 | 1.05 / 1.52 | 218 |

CDAWP beats G07 DG–Chebyshev on this test (8.4× lower error at 1.17× the time, or comparable error, 1.16e-4 against 9.21e-5, 4.7× faster). The
conventional Fourier route reaches CDAWP's accuracy 27× faster. This test is a single constant-coefficient step on a
torus, the Fourier method's native case. It shows that CDAWP is not the method of choice even where it beats DG.
**Force + noncommuting rotation, $T=1.2$ (G2, Fig. 4b):** DG+Ω Chebyshev 7.6e-3 / 1.29e-4 / 2.31e-4 in 1.6 / 5.4 /
8.9 s (200–526 MB); CDAWP reconstruction 0.156 / 0.032 / 0.0074 in 8.2 / 17.1 / 34.3 s (210 MB); Fourier exact
(3.5e-16 against $N=512$) in 0.10 s at $N=128$ (194 MB). At matched 7.5e-3 CDAWP is 21× slower than DG+Ω. Fourier is
exact and about 330× faster.
**Point queries (G3, Fig. 5; CI (1, 0.5), $T=2$):**

| $\varepsilon$ | targets | CDAWP [s] | pointwise $k$-space [s] | one FFT [s] |
|---|---|---|---|---|
| 1 | 1 / 10 / 100 | 0.023 / 0.057 / 0.47 | 0.029 / 0.034 / 0.13 | 0.009 (N=128) |
| 1/16 | 1 / 10 / 100 | 0.022 / 0.073 / 0.29 | 0.93 / 1.9 / 7.9 | 1.04 (N=1024) |

At $\varepsilon=1/16$ CDAWP is 43–48× faster for one target and about 3.6× faster than one FFT for 100 targets. The
FFT wins beyond about 350 targets. At $\varepsilon=1$ the FFT wins for any number of targets. Peak memory of the
pointwise run was 1048 MB, dominated by the reference and $k$-space arrays.

---

## 9. Deliverable 11 — error budget
$$\eta_{\rm total}\lesssim\eta_{\rm source}+\eta_{\rm quadrature}+\eta_{\rm rank}+\eta_{\rm time}+\eta_{\rm reconstruction}+\eta_{\rm boundary}+\eta_{\rm roundoff}$$
| term | definition | status | measured |
|---|---|---|---|
| $\eta_{\rm source}$ | $C^2$ error of the source representation on the dependence ellipse | 0 for analytic terms (exact derivatives); spline sources: interpolation error; DG sources: **not controlled** (unsupported) | spline 2.1e-5 (stride 3), 1.5e-6 (stride 2) |
| $\eta_{\rm quadrature}$ | $\lvert Q_mKf-Kf\rvert$ per target and integral | **empirical** ($\eta_Q$); exponential convergence for analytic integrands is proven, but the constants are not known a priori; $\eta_Q$ under-estimated by 417× once (E3) | ≤ 1e-13 against exact references for analytic data |
| $\eta_{\rm rank}$ | $\Vert (U_F-U_{F_1})u\Vert $ if a rank-one replacement is used | **proven** E4 bound $ts_2\Vert (\mathbf v_2\cdot\nabla)u\Vert $; 0 without reduction (default) | ratio 0.35–0.53 (smooth), 0.99999 (plane wave) |
| $\eta_{\rm time}$ | $\Vert (U_{\rm split}(\tau))^n-e^{T(\Omega+\mathcal A+\mathbf a\cdot\nabla)}\Vert $ on the data | 0 for a constant-$F$ block (exact formula); Strang local $O(\tau^3)$ and global $O(\tau^2)$ **proven**, constant estimated by the symbol-level splitting | order 2.00; e.g. 0.156 / 0.032 / 0.0074 |
| $\eta_{\rm reconstruction}$ | accumulated $\Vert (I-\Pi_h)v_b\Vert $ through steps | **empirical**; no global stability proof | 1.8e-3 → 1.3e-5 per step (local), 2.1e-5 interpolation |
| $\eta_{\rm boundary}$ | truncated Gaussian tails at $r_{\rm cut}=9.5$; periodic images in references | **proven** tail bound $e^{-r_{\rm cut}^2/2}\approx2.4\times10^{-20}$ (× polynomial factors for derivatives) | below roundoff |
| $\eta_{\rm roundoff}$ | $\epsilon_{\rm mach}\sum\lvert w_if_i\rvert/\lvert\sum w_if_i\rvert$ | proven estimate; the stable sinc forms remove cancellation | floor 1e-15–3e-13 (cuts near zeros) |

For exact rank-two constant-force propagation the continuum error is zero, and only evaluation, quadrature and source
errors remain (Tables B, C, D). Over repeated steps, the tree adds only quadrature error at each level (measured
6.1e-11 at $n=3$). Reconstruction errors add up roughly per step, but the total is dominated by splitting. The sum
above is an **accounting, not a certified bound**, because $\eta_{\rm quadrature}$ and $\eta_{\rm reconstruction}$ are
empirical.

---

## 10. Deliverable 12 — complexity and scalability
- **One step, one target:** $N_{\rm eval}=\sum_{\rm panels}n_\theta n_\psi$, independent of $\sigma$ (geometric). It
  is about 4e3–6e4 for analytic data, rises with oscillation like $|k_0|^{0.65}$, and reaches up to 2e5 for the
  non-analytic bump. Work per evaluation is $O(N_{\rm terms})$ including derivatives up to order 2. Memory is bounded by
  the node budget ($2.6\times10^5$ nodes per chunk; ≤ 0.5 GB).
- **One step, full field:** $N_{\rm targets}\times N_{\rm eval}$ with $N_{\rm targets}\propto\varepsilon^{-2}$
  (4.1e3 → 1.4e5, i.e. 4e7 → 1.3e9 evaluations for $\varepsilon=1\to1/16$), against FFT $O(N^2\log N)$ with
  $N^2\propto\varepsilon^{-2}$. The constant ratio is about $10^3$–$10^4$ in the FFT's favour.
- **$n$ steps:** tree $(N_q+1)^n$ per target (measured exactly); reconstruction $n(N_{\rm grid}N_q+N_{\rm grid}\log N_{\rm grid})$ with splitting error $O(T\tau^2)$.
- **Baselines:** DG–Chebyshev $O(N_{\rm dof}\,p\,m)$ per step, $m\propto\lambda\tau$ (degrees 84–144 here, Chebyshev
  tails ≤ 6.5e-11); Fourier $O(N^2\log N)$ per step, exact in time for constant coefficients including rotation.
- **Toward 4-D phase space (G10, not started):** $R$-advection changes $F(R)$ every step, so CDAWP would require
  reconstruction in 4-D phase space at every step. That is the regime of semi-Lagrangian, DG or FVEG solvers, which
  already exist.

---

## 11. Deliverable 13 — literature-grounded novelty assessment (Table N)
**Statements required by the specification.** The classical Poisson formula for the 2-D wave equation (method of
spherical means; Kirchhoff in 3-D, Poisson in 2-D) is **not new**. The force symbol $\Gamma=F^{\sf T}F$ and the whole
frozen-$R$ force-plus-rotation operator follow from the conventional QCLE (Sec. 1.1) without the Hermite
representation. The wave kernel is **not** inaccessible without the closure.

| precedent | governing operator | numerical representation | noncommuting electronic forces | adaptive quadrature | complexity | relation to closure / to CDAWP |
|---|---|---|---|---|---|---|
| Poisson / spherical-means formula (classical; e.g. arXiv:0904.3252) | scalar 2-D wave equation | exact disk integral | n/a (scalar) | none (analytic) | — | **The CDAWP kernel itself**, after $y=\Gamma^{-1/2}P$ (S1) |
| Evolution-Galerkin / FVEG (Lukáčová-Medviďová, Morton, Warnecke; Arun *et al.* 2009; convergence analysis arXiv:2511.00957) | first-order wave-equation system, linearised Euler, variable speed | exact evolution operator by bicharacteristic-cone integrals, approximated, plus projection and recovery each step | n/a, but the system **is** the force sector (S1) | cone integrals evaluated exactly for piecewise-polynomial data (handles discontinuities) | $O(N_{\rm cells})$ per step; stability analysed | CDAWP + reconstruction (Alg. 5, mode R) is an EG-type scheme, less general (analytic sources only, no stability theory) |
| Poisson-formula time stepping (Alpert–Greengard–Hagstrom 2000; Khutoryansky, arXiv:1904.04048) | scalar 2-D wave equation | spherical-means formula + polynomial interpolation on stencils + exact integration per step | n/a | exact integration | $O(N)$ per step | Same architecture as Alg. 5 mode R |
| Fast free-space wave potentials (PWTD: Ergin–Shanker–Michielssen 1998; 2-D: Lu *et al.* 2000; windowed Fourier projection: Al Hassanieh–Greengard–Barnett, arXiv:2604.07170) | scalar wave equation, retarded potentials | plane-wave / Fourier expansions with near-field quadrature | n/a | high-order local quadrature + fast far field | near-linear in sources × targets | Far more efficient for many-target evaluation of the same Green's function |
| FIO / butterfly and low-rank extrapolation (Candès–Demanet–Ying 2007, 2009; Fomel–Ying–Song 2013; Sun–Fomel–Ying 2016) | wave propagators as FIOs, heterogeneous **and anisotropic** media | low-rank separated symbols, FFT per step | n/a | none needed | $O(N\log N)$ per step | Handles the variable-coefficient composition that defeats kernel composition |
| QCLE solvers: Trotter/SSTP (MacKernan–Ciccotti–Kapral 2008), FBTS (Hsieh–Kapral 2013), PBME (Kim–Nassimi–Kapral 2008), Monte-Carlo QCLE (Santer–Manthe–Stock 2001), exact surface hopping (Wan–Schofield 2000), adaptive Gaussian / Rothe propagation (Horenko *et al.* 2002, 2004) | full QCLE | trajectories with momentum jumps, mapping trajectories, particles, adaptive Gaussian packets | jumps / sampling / packets | adaptive in space-time (Horenko) | trajectory or particle counts | None uses the frozen-$R$ acoustic structure; CDAWP is a sector evaluator, not a QCLE method |
| Hermite methods (AW-Hermite Vlasov: Holloway; Schumer–Holloway 1998; Delzanno 2015; Gauss–Hermite: Billing 1999; Hagedorn wave packets: Faou–Gradinaru–Lubich; Lasser–Lubich 2020) | Vlasov / Schrödinger | Hermite spectral bases | — | — | spectral | The closure gives exact finite Hermite invariance, but the kernel uses **no** Hermite structure (S1) |
| Matrix-valued semiclassics (FGA-SH: Lu–Zhou 2018) | matrix Schrödinger | frozen Gaussians + stochastic hopping | stochastic hops | — | Monte Carlo | Different regime; not a wave-kernel method |
| Rotating linear acoustics (f-plane rotating shallow water: Poincaré waves, $\omega^2=f^2+c^2\vert k\vert ^2$) | acoustics + Coriolis | classical | — | — | — | The $\mathbf b\parallel\hat n$ case (S4) is exactly this; excluded for real Hamiltonians (S3) |
| Endpoint-clustering variable transformations (Sidi 2009) + Gauss–Legendre | 1-D quadrature | variable transformation | — | standard | — | CDAWP's $\psi$-rule is an instance |

**Conclusion.** CDAWP is an established wave-kernel quadrature (Poisson / spherical means), applied to an operator
that is exactly 2-D linear acoustics. Its geometric panels (exact ray–ellipse clipping) are elementary and useful
engineering, not a new approximation mechanism. Its multi-step forms coincide in architecture with
evolution-Galerkin and Poisson-formula schemes. We found no QCLE paper that writes the frozen-$R$ force sector as
linear acoustics. The identification follows from a two-line change of variables, so it should be presented as an
observation and not claimed as a contribution.

---

## 12. Deliverable 14 — negative results, limitations, failures
1. **Exponential composition** ($(N_q+1)^n$) and **reduction to a grid method** under reconstruction (decisive; Sec. 7).
2. **Rotation requires splitting** for real Hamiltonians (S2–S3). The single-kernel Klein–Gordon route exists only for
   $\mathbf b\parallel\hat n$, which needs complex couplings.
3. **$\eta_Q$ premature acceptance** (417× under-estimate at order 12). Mitigated by a minimum order of 16 (≤ 1.2×),
   which is not a bound.
4. **Angular resolution:** the uniform polar rule degrades as $ts_1/\sigma$ grows (fails at $t=16$ and at
   $\varepsilon\le1/8$). Geometric panels fix this for localized sources, but they need explicit support ellipses.
5. **Non-analytic sources** (bump): only algebraic convergence (3.9e-8 at 192²); a DE transform did not help.
6. **DG input unsupported** (distributional derivatives). The analytic-source interface cannot take G06/G07 output
   directly.
7. **No sharing of source evaluations across nearby targets.** Only Python overhead is amortised.
8. **Full fields are expensive:** 1.3e9 evaluations at $\varepsilon=1/16$, against one FFT.
9. **The reconstruction scheme has no global stability proof.**
10. **Provenance incidents (recorded, not hidden):**
    - One run (`…DE_Ewidth_0.0625`) was killed by an agent tool-call error (bridge cap). It is preserved in state
      RUNNING and was rerun as `_v2`.
    - One stale transfer (`g09i_DE.py` 4ae91f99…, runbook 6beb062b…) was caught by the destination hash check before
      any run and re-committed (3a2426d7…, fce2ad54…).
    - One tables run listed itself as RUNNING in its provenance table. It is preserved and was rerun as `_v2`
      (Amendment 7).
    - The runbook's Stage A–B, C and D/E records contained some values from container development runs; they are
      corrected in the runbook errata, as were the audit residuals first quoted in Amendment 7 (Sec. 16). This report uses only VM values.

---

## 13. Algorithms 1–6 (definitions, inputs, outputs, criteria)
**Notation.** A source $f=\sum_iw_ig_i$ with terms $g_i$ (Gaussian with centre $c_i$, inverse covariance $S_i$,
optional $k_0$ and phase; or a bump), and a weight vector $w_i\in\mathbb R^4$ over $(u_0,u_x,u_y,u_z)$. Each term
provides `derivs(X, order)`, its support ellipse $E_i$ and `key`. Tolerances are absolute, $\mathrm{tol}=\mathrm{tol}_{\rm rel}\cdot\max|u|$.

**Algorithm 1 — rank classification and force representation.**
Input $F\in\mathbb R^{3\times2}$, $\mathbf a$, $t$, optional $\tau_{\rm rank}$ and data seminorm $\beta=\|(\mathbf v_2\cdot\nabla)u\|$.
1. SVD $F=U\Sigma V^{\sf T}$, $s_1\ge s_2\ge0$.
2. If $s_1=0$: mode = TRANSLATE.
3. Else if $s_2=0$ exactly: mode = CHANNELS; return $\mathbf g_{\pm,0}$ and $\Pi_{\pm,0}$.
4. Else mode = KERNEL with $M=V\Sigma V^{\sf T}$, $\Gamma=M^2$. No threshold switching.
5. Optional: if $\tau_{\rm rank}$ is given and $ts_2\beta\le\tau_{\rm rank}$, set $F\leftarrow s_1\mathbf u_1\mathbf v_1^{\sf T}$, mode = CHANNELS, and record $\eta_{\rm rank}=ts_2\beta$.

Output: mode, $M$, $\eta_{\rm rank}$.

**Algorithm 2 — adaptive $S_t$, $I_t$, gradient-form $C_t$ at a target $P$.**
Input $P$, $t$, $M$, terms $\{g_i\}$, tol, ladder $\mathcal L=(16,24,32,48,\dots,1024)$, mode iso/aniso, $n_{\rm sub}$, node budget $B$.
For each term $i$:
- (a) If $E_i\cap(P+tM\mathbb B)=\emptyset$, its contribution is 0.
- (b) Panels: $\theta$-arcs $\mathcal T_i$ (tangent directions; full circle if $P\in E_i$), split into $n_{\rm sub}$ sub-arcs; for each $\theta$-node, $[\psi_{\rm in},\psi_{\rm out}]$ from the ray–ellipse quadratic, intersected with $[0,\pi/2]$.
- (c) At level $(n_\theta,n_\psi)$: Gauss–Legendre on arcs (trapezoid on the full circle); in $\psi$, Gauss–Legendre after $s(v)$. Nodes $X_{ab}=P+t\sin\psi_b\,Me_{\theta_a}$. Weights:
  - $W^S=\frac t{2\pi}\sin\psi\,\omega_{ab}$
  - $W^I=\frac{t^2}{2\pi}\sin\psi\cos\psi\ln\frac{1+\cos\psi}{\sin\psi}\,\omega_{ab}$
  - $W^G=\frac t{2\pi}\sin^2\psi\,\omega_{ab}$

  Evaluate $(g,\nabla g,\nabla^2g)(X_{ab})$ once and form $Q=\big(\sum W^Sg,\ \sum W^S\nabla g,\ \sum W^I\nabla^2g,\ \sum W^G(Me_\theta)\cdot\nabla g\big)$, chunked so that each chunk has ≤ $B$ nodes.
- (d) $\eta_Q=\|Q^{(m)}-Q^{(m-1)}\|_\infty$. Accept if $\eta_Q\le$ tol; otherwise move to the next level (iso: both directions; aniso: the direction with the larger change).
- (e) At the top level, flag the target non-converged.

Output: $Q$ summed over terms, $\eta_Q$, evaluation count, flags. *Criterion:* $\eta_Q\le$ tol (indicator, not a bound).

**Algorithm 3 — $C_t$ and the four-component reconstruction.**
Input: $Q$ for $u_0$ and $\mathbf u$ at $\tilde P=P+t\mathbf a$ (moving frame).
1. $\mathrm{Sdiv}=\sum_j\mathbf f_j\cdot S_t[\partial_j\mathbf u]$.
2. $C_tu_0=u_0(\tilde P)+\sum_{jl}\Gamma_{jl}I_t[\partial_j\partial_lu_0]$ (Hessian form), cross-checked by the gradient form.
3. $u_0(P,t)=C_tu_0+\mathrm{Sdiv}$.
4. $\mathbf u(P,t)=\mathbf u(\tilde P)+F\big(S_t[\nabla u_0]+\sum_j I_t[\nabla\partial_j(\mathbf f_j\cdot\mathbf u)]\big)$.

Output: $(u_0,\mathbf u)(P,t)$. Required source derivatives: orders 1–2 of all components.

**Algorithm 4 — four-component coupled-force propagation on a target set.**
Input: targets $\{P_k\}$, $(F,\mathbf a,t)$, source, $\mathrm{tol}_{\rm rel}$.
1. Algorithm 1.
2. TRANSLATE / CHANNELS: closed form.
3. KERNEL: batch targets (chunk ≤ 4096), apply Algorithm 2 to all components on one shared node set per target, then Algorithm 3.

Output: a $4\times N$ field, per-target $\eta_Q$, evaluation counts and non-converged flags.

**Algorithm 5 — repeated propagation with optional rotation.**
Input: blocks $(F_b,\mathbf a_b,\Omega_b,\tau_b)$, $b=1..n$, and mode $\in\{$TREE, RECON$\}$.
1. Rotation half steps $e^{\tau\Omega/2}$ are pointwise $3\times3$ rotations (exact); $U_{\rm split}=e^{\tau\Omega/2}U_F(\tau)e^{\tau\Omega/2}$. Exact if $[\Omega,A(\mathbf f_j)]=0$ for all $j$.
2. TREE: block $b$'s field is a lazy source whose `derivs(X, order)` runs Algorithm 4 on block $b-1$ with `order + 2` at every node. Cost $(N_q+1)^n$ per target; derivative order $2n$ at the leaves.
3. RECON: after each block, evaluate on a lattice (spacing $h$) and fit a quintic spline as the next source. Record the local loss $\|v-\Pi_hv\|$ at off-lattice checks.

Output: final field and a ledger ($\eta_{\rm time}$ from the symbol-level splitting estimate or step halving; $\eta_{\rm recon}$ per step).

**Algorithm 6 — observables and error accounting.**
- Pointwise: $\rho_{11,22}=(u_0\pm u_z)/2$ and $\rho_{12}=(u_x-iu_y)/2$.
- Global (needs a full field): trace, $\|\rho\|_2^2$, $L^1(u_0)$, negative mass, TV, $\int|\rho_{12}|$.
- Ledger per target: $\eta_Q$, $\eta_{\rm rank}$, $\eta_{\rm time}$, $\eta_{\rm recon}$, $\eta_{\rm boundary}=\max_i|w_i|e^{-r_{\rm cut}^2/2}$ (× derivative factors) and $\eta_{\rm roundoff}=\epsilon_{\rm mach}\sum|W g|$.
- Report the sum as an accounting (Sec. 9). Never apply a positivity projection.

---

## 14. Deliverable 15 — recommendation for the JCP revision
1. **Do not present CDAWP as a new algorithm.** It would not survive a referee who knows the Poisson formula and the
   evolution-Galerkin literature. It also does not answer Reviewer 1's request for a practical propagator for a
   challenging multidimensional demonstration.
2. **Optional short remark (theory section or appendix), clearly attributed as classical.** "At a frozen nuclear
   configuration the exact (closure-preserved) force sector is two-dimensional linear acoustics in momentum space,
   with sound-speed tensor $\Gamma=F^{\sf T}F$ (Poisson kernel)." This explains *why* noncommuting forces create
   signed, oscillatory momentum distributions with $L^1$ growth $\propto\sigma^{-1/2}$, and why population-level
   agreement of PBME hides momentum-resolved errors of order one (Table D4). It supports, without overstating, the
   G09-H diagnostic findings.
3. **Exact single-step references.** The CDAWP evaluator and the Fourier symbol give machine-precision benchmark
   values for frozen-$R$ CI tests. They may be used for validation figures, labelled as reference computations.
4. **Algorithmic content for Reviewer 1.** The validated G06/G07 adaptive DG–Chebyshev propagator remains the only
   practical propagator produced so far, with Fourier references where the coefficients are constant. Any 4-D
   phase-space demonstration (G10) should be planned around it, after independent review of G09-I, as the
   specification requires.

---

## 15. Final scientific decision
**NO-GO — no sufficient numerical innovation.** The GO criteria require correctness, practicality across the relevant
tests, and a defensible distinction. Correctness holds for a single constant-force step and, by second-order
splitting, for rotation. Practicality fails for repeated propagation (Sec. 7–8). Distinction fails because the
operator is linear acoustics and the method is the classical kernel with standard quadrature, and with
evolution-Galerkin-type time stepping (Sec. 11). REVISE is rejected: the computational value is not *unresolved*. It
is resolved negatively, both by measurement and by structure (A11, S2–S3, Sec. 10). A better quadrature would not
change the exponential composition or the reduction to grid methods. The only way forward would turn CDAWP into an
existing method.

**Final question.** *Can the exact continuous wave propagation associated with Gaussian–Hermite closure be transformed
into a practical, localized, adaptive numerical method that accurately resolves noncommuting-force dynamics without a
dense global momentum grid or unstable signed-trajectory resampling?*
**No.** It can be made localized, adaptive and accurate **for one constant-force step at a moderate number of
targets**: about 1e-13 accuracy, cost independent of the momentum width, no grid, no resampling. Propagation requires
changing generators (rotation, changing $F$, nuclear advection). Their exact composition grows as $(N_q+1)^n$, and
the only linear-cost alternative reconstructs on a momentum grid, which is what the method set out to avoid. The
continuous wave propagation is also not specific to the closure: it is classical 2-D linear acoustics, reachable from
the conventional QCLE.

---

## 16. Execution record
- **Host:** Cowork Linux VM `claude` (Linux-6.8.0-138-generic-x86_64, Python 3.10.12, 2 CPUs), through
  `06_LOCAL_EXECUTION/run_logged.py` (`registered_host: false`; `workflow.py init` not executed), `timeout 120`,
  2 threads. Peak RSS checked: ≤ 1105 MB. Over-ceiling calculations: none.
- **Runs (75):** A 1, B 9, C 5, DE 26 (25 DONE + 1 killed, preserved), F 8, G 23, audit 1, tables 2 (Table P). Every
  output was staged and its SHA-256 compared with the run manifest after transfer. 0 mismatches across all stages;
  input hashes matched local copies (F/G: 214; tables_v2: 145 run outputs).
- **Code manifests:** `S20261114-02_code_manifest{,_amend1,…,_amend7}.sha256`. Runbook `S20261114-02_RUNBOOK.md` with
  Stage A–G records, Amendments 1–7 (each written before its runs) and two errata (Stage A–B, C, D/E values; Amendment 7 audit values).
- **Hashes of report assets:** see `S20261114-02_docs_manifest.sha256`.

### References (bibliographic data checked during this session)
- M. Lukáčová-Medviďová, K. W. Morton, G. Warnecke, *Evolution Galerkin methods for hyperbolic systems in two space dimensions*, preprint 97-44, Univ. Magdeburg; *Finite volume evolution Galerkin (FVEG) methods for hyperbolic problems*, SIAM J. Sci. Comput. 26, 1–30 (2004).
- M. Lukáčová-Medviďová, J. Saibertová, G. Warnecke, J. Comput. Phys. 183, 533–562 (2002); with Y. Zahaykah, Appl. Math. 49, 415–439 (2004).
- K. R. Arun, M. Kraft, M. Lukáčová-Medviďová, P. Prasad, J. Comput. Phys. 228, 565–590 (2009).
- *Convergence analysis for a finite volume evolution Galerkin method for multidimensional hyperbolic systems*, arXiv:2511.00957.
- B. Alpert, L. Greengard, T. Hagstrom, *An integral evolution formula for the wave equation*, J. Comput. Phys. 162, 536–543 (2000).
- N. M. Khutoryansky, *Explicit stencil computation schemes generated by Poisson's formula for the 2D wave equation*, arXiv:1904.04048.
- A. A. Ergin, B. Shanker, E. Michielssen, J. Comput. Phys. 146, 157–180 (1998); M. Lu, J. Wang, A. A. Ergin, E. Michielssen, J. Comput. Phys. 158, 161–185 (2000).
- N. G. Al Hassanieh, L. Greengard, A. H. Barnett, arXiv:2604.07170.
- E. Candès, L. Demanet, L. Ying, SIAM J. Sci. Comput. 29, 2464–2493 (2007); Multiscale Model. Simul. 7, 1727–1750 (2009).
- S. Fomel, L. Ying, X. Song, Geophys. Prospect. 61, 526–536 (2013); J. Sun, S. Fomel, L. Ying, Geophysics 81, S39–S54 (2016).
- I. Horenko, M. Weiser, B. Schmidt, C. Schütte, J. Chem. Phys. 120, 8913–8923 (2004); I. Horenko, C. Salzmann, B. Schmidt, C. Schütte, J. Chem. Phys. 117, 11075–11088 (2002).
- M. Santer, U. Manthe, G. Stock, J. Chem. Phys. 114, 2001–2012 (2001).
- C.-Y. Hsieh, R. Kapral, J. Chem. Phys. 138, 134110 (2013); H. Kim, A. Nassimi, R. Kapral, J. Chem. Phys. 129, 084102 (2008); D. MacKernan, G. Ciccotti, R. Kapral, J. Phys. Chem. B 112, 424 (2008).
- C.-C. Wan, J. Schofield, J. Chem. Phys. 112, 4447–4459 (2000).
- J. Lu, Z. Zhou, Math. Comp. 87, 2189–2232 (2018).
- C. Lasser, C. Lubich, Acta Numerica 29, 229–401 (2020); E. Faou, V. Gradinaru, C. Lubich, *Computing semi-classical quantum dynamics with Hagedorn wavepackets* (HAL hal-00777664).
- J. W. Schumer, J. P. Holloway, J. Comput. Phys. 144 (1998); G. L. Delzanno, J. Comput. Phys. 301 (2015); V. Roytershteyn, G. L. Delzanno, Front. Astron. Space Sci. 5:27 (2018); G. D. Billing, J. Chem. Phys. 110, 5526–5537 (1999).
- A. Sidi, Math. Comp. 78, 1593–1612 (2009).
- Poisson's formula as the $n=2$ spherical-means solution: arXiv:0904.3252. Poincaré-wave dispersion $\omega_+=\sqrt{k^2+f_0^2}$: arXiv:2112.04691.
- Peral–Miyachi $L^1$ growth for wave propagators: see the G09-H report's reference list.

---

## Figures
- Fig. 1 — `G09I_figures/fig1_quadrature.png`: fixed-order convergence and adaptive cost versus $t$.
- Fig. 2 — `G09I_figures/fig2_narrow_width.png`: error and cost versus width; signed structure of the exact solution.
- Fig. 3 — `G09I_figures/fig3_repeated.png`: composition cost $(N_q+1)^n$ against $nN_q$; Strang order.
- Fig. 4 — `G09I_figures/fig4_matched.png`: matched-accuracy cost (G07 problem; force + rotation).
- Fig. 5 — `G09I_figures/fig5_points.png`: point-query workloads.

---

## Appendix T — all tables (generated by run `S20261114-02_G09I_tables_v2` from the VM outputs; verbatim)

### Table P. Logged experiment runs (host `claude`, Linux VM; 2 threads; per-run limits 120 s, 2 GB; table-generation runs excluded)

| stage | runs | DONE | not DONE (preserved) | max wall [s] | max peak RSS [MB] |
|---|---|---|---|---|---|
| A | 1 | 1 | - | 10.7 | 265 |
| B | 9 | 9 | - | 61.9 | 1105 |
| C | 5 | 5 | - | 43.4 | 306 |
| DE | 26 | 25 | DE_Ewidth_0.0625 (RUNNING) | 67.3 | 1042 |
| F | 8 | 8 | - | 45.6 | 478 |
| G | 23 | 23 | - | 26.2 | 1048 |
| audit | 1 | 1 | - | 1.1 | 75 |

### Table A. Stage A identities

| check | PASS | residual / value |
|---|---|---|
| A1 force system, wave equation, symbol, rotation (SymPy) | True | exact 0 |
| A2 G_H,j B_u = B_u G_j and exp-intertwining, 11 Hermite modes, submitted generator | True | 1.8e-15 |
| A3 spectrum of Gamma = squared singular values; symbol vs FFT | True | 1.6e-14 |
| A4 closed-form multiplier vs expm and reference.py | True | 1.3e-14 |
| A5 reconstruction identity; stable sinc limits at w -> 0 | True | 4.3e-15 |
| A6 Poisson kernel: constants, plane waves (w t <= 45.7), Gaussians; Bessel J0 check | True | 4.3e-15; 1.1e-16 |
| A7 unitarity / reversibility / semigroup | True | 1.2e-15 / 2.2e-15 / 7.3e-15 |
| A8 transverse (normal) component stationary | True | 4.5e-16 |
| A9 small-t Taylor remainder order | True | orders 3.994, 3.999, 4.000, 4.000 |
| A10 rank 0 / rank-1 channels / E4 bound (max diff/bound) | True | 0.0e+00 / 2.1e-15 / 0.99999 |
| A11 two-block product: antisymmetric u-u block (single block) | True | 1.536 (0) |

### Table B1. Fixed-order wave-kernel quadrature versus exact Fourier reference (relative max error)

| geometry | t | rule | best error | nodes at best | nodes for error < 1e-12 |
|---|---|---|---|---|---|
| iso | 0.5 | uniform | 2.0e-15 | 4096 | 1024 |
| iso | 0.5 | geometric | 2.0e-15 | 4096 | 1024 |
| iso | 2.0 | uniform | 2.6e-15 | 9216 | 9216 |
| iso | 2.0 | geometric | 2.5e-15 | 9216 | 9216 |
| iso | 8.0 | uniform | 5.5e-09 | 65536 | not reached |
| iso | 8.0 | geometric | 8.2e-15 | 147456 | 16384 |
| aniso_rot30 | 0.5 | uniform | 1.4e-15 | 4096 | 1024 |
| aniso_rot30 | 0.5 | geometric | 1.4e-15 | 4096 | 1024 |
| aniso_rot30 | 2.0 | uniform | 3.0e-15 | 9216 | 9216 |
| aniso_rot30 | 2.0 | geometric | 2.7e-15 | 9216 | 9216 |
| aniso_rot30 | 8.0 | uniform | 2.6e-11 | 65536 | not reached |
| aniso_rot30 | 8.0 | geometric | 1.8e-14 | 65536 | 65536 |
| near_singular | 0.5 | uniform | 1.5e-15 | 4096 | 1024 |
| near_singular | 0.5 | geometric | 1.6e-15 | 4096 | 1024 |
| near_singular | 2.0 | uniform | 3.8e-15 | 9216 | 9216 |
| near_singular | 2.0 | geometric | 3.8e-15 | 9216 | 9216 |
| near_singular | 8.0 | uniform | 6.1e-13 | 65536 | 65536 |
| near_singular | 8.0 | geometric | 1.8e-14 | 147456 | 65536 |

### Table B2. Adaptive evaluation versus propagation time (tol 1e-10)

| t | rule | max error | evaluations / point | seconds |
|---|---|---|---|---|
| 1.0 | geometric | 2.3e-13 | 4161 | 0.16 |
| 1.0 | uniform | 2.3e-13 | 4161 | 0.14 |
| 4.0 | geometric | 7.1e-15 | 22667 | 0.72 |
| 4.0 | uniform | 7.1e-15 | 32139 | 0.86 |
| 16.0 | geometric | 2.5e-14 | 14598 | 0.62 |
| 16.0 | uniform | 1.5e-01 | 278961 | 13.18 |

### Table B3. Ladder indicator eta_Q: achieved error versus requested tolerance

| geometry | tol | mode | max error | fraction > tol | max err/eta | evaluations / point |
|---|---|---|---|---|---|---|
| iso | 0.0001 | iso | 1.6e-05 | 0.0 | 2.1e-01 | 5861 |
| iso | 1e-06 | iso | 9.1e-10 | 0.0 | 1.8e-03 | 9829 |
| iso | 1e-08 | iso | 2.1e-12 | 0.0 | 9.1e-01 | 11961 |
| iso | 1e-10 | iso | 3.9e-15 | 0.0 | 2.5e+00 | 18858 |
| iso | 1e-12 | iso | 2.6e-15 | 0.0 | 6.7e+00 | 21735 |
| iso | 0.0001 | aniso | 9.9e-05 | 0.0 | 1.6e+00 | 7459 |
| iso | 1e-06 | aniso | 9.6e-07 | 0.0 | 1.6e+00 | 13409 |
| iso | 1e-08 | aniso | 1.0e-08 | 0.0033333333333333335 | 1.6e+00 | 18547 |
| iso | 1e-10 | aniso | 9.9e-11 | 0.0 | 1.6e+00 | 26522 |
| iso | 1e-12 | aniso | 9.6e-13 | 0.0 | 1.1e+01 | 32927 |
| aniso_rot30 | 0.0001 | iso | 2.0e-05 | 0.0 | 4.3e-01 | 5387 |
| aniso_rot30 | 1e-06 | iso | 1.6e-09 | 0.0 | 3.6e-03 | 7980 |
| aniso_rot30 | 1e-08 | iso | 8.8e-12 | 0.0 | 3.9e-02 | 12080 |
| aniso_rot30 | 1e-10 | iso | 7.0e-15 | 0.0 | 4.4e+00 | 16224 |
| aniso_rot30 | 1e-12 | iso | 7.2e-15 | 0.0 | 2.7e+01 | 22489 |
| aniso_rot30 | 0.0001 | aniso | 9.7e-05 | 0.0 | 1.1e+00 | 6538 |
| aniso_rot30 | 1e-06 | aniso | 9.7e-07 | 0.0 | 1.1e+00 | 11762 |
| aniso_rot30 | 1e-08 | aniso | 9.3e-09 | 0.0 | 1.0e+00 | 16978 |
| aniso_rot30 | 1e-10 | aniso | 9.9e-11 | 0.0 | 2.1e+00 | 24226 |
| aniso_rot30 | 1e-12 | aniso | 9.9e-13 | 0.0 | 1.7e+01 | 33890 |
| near_singular | 0.0001 | iso | 1.3e-04 | 0.0033333333333333335 | 3.4e+00 | 4294 |
| near_singular | 1e-06 | iso | 2.6e-08 | 0.0 | 6.9e-02 | 6412 |
| near_singular | 1e-08 | iso | 2.2e-11 | 0.0 | 3.8e-03 | 10325 |
| near_singular | 1e-10 | iso | 3.3e-15 | 0.0 | 2.1e+00 | 13004 |
| near_singular | 1e-12 | iso | 7.6e-15 | 0.0 | 1.1e+01 | 19431 |
| near_singular | 0.0001 | aniso | 1.0e-04 | 0.0033333333333333335 | 1.2e+00 | 6591 |
| near_singular | 1e-06 | aniso | 9.6e-07 | 0.0 | 1.2e+00 | 11887 |
| near_singular | 1e-08 | aniso | 9.6e-09 | 0.0 | 1.0e+00 | 18596 |
| near_singular | 1e-10 | aniso | 9.7e-11 | 0.0 | 1.0e+00 | 22114 |
| near_singular | 1e-12 | aniso | 9.8e-13 | 0.0 | 3.7e+00 | 34426 |

### Table B4. Independent quadrature (QUADPACK dblquad) and the compact-support bump

| quantity | value |
|---|---|
| max abs difference of S_t f, CDAWP vs QUADPACK | 2.5e-14 |
| max abs difference of I_t f, CDAWP vs QUADPACK | 8.9e-14 |
| QUADPACK seconds per point (range) | 7.9-18.2 |
| CDAWP seconds per point (range) | 0.017-0.020 |
| bump: reference self-convergence 768 vs 1536 | 6.2e-07 |
| bump geometric n = 32 | 1.6e-03 (1024 nodes) |
| bump geometric n = 64 | 4.3e-05 (4096 nodes) |
| bump geometric n = 128 | 8.7e-07 (16384 nodes) |
| bump geometric n = 192 | 3.9e-08 (36864 nodes) |
| bump geometric-de n = 32 | 3.4e-03 (1024 nodes) |
| bump geometric-de n = 64 | 1.5e-04 (4096 nodes) |
| bump geometric-de n = 128 | 2.2e-06 (16384 nodes) |
| bump geometric-de n = 192 | 1.5e-07 (36864 nodes) |

### Table C1. Rank transition s2 -> 0 (no threshold switching)

| s2 | CDAWP vs Fourier | evals/pt | CDAWP(F) vs rank-1 channels | E4 bound (rel) | measured truncation (rel) | CDAWP(F1) vs channels |
|---|---|---|---|---|---|---|
| 1.0 | 2.1e-15 | 20192 | 5.6e-01 | 1.8e+00 | 9.6e-01 | 1.3e-11 |
| 0.3 | 1.9e-15 | 16001 | 2.8e-01 | 1.4e+00 | 5.4e-01 | 8.1e-15 |
| 0.1 | 7.7e-15 | 15553 | 9.0e-02 | 5.8e-01 | 2.0e-01 | 7.8e-15 |
| 0.03 | 6.9e-15 | 14837 | 2.8e-02 | 1.7e-01 | 6.2e-02 | 8.2e-15 |
| 0.01 | 8.3e-15 | 14943 | 9.5e-03 | 5.8e-02 | 2.1e-02 | 8.4e-15 |
| 0.001 | 8.6e-15 | 15755 | 9.5e-04 | 5.8e-03 | 2.1e-03 | 8.4e-15 |
| 0.0001 | 7.5e-15 | 14413 | 9.5e-05 | 5.8e-04 | 2.1e-04 | 7.0e-15 |
| 1e-06 | 7.7e-15 | 14335 | 9.5e-07 | 5.8e-06 | 2.1e-06 | 7.9e-15 |
| 0.0 | 7.6e-15 | 14137 | 7.7e-15 | 0.0e+00 | 0.0e+00 | 7.7e-15 |

### Table C2. Full four-component reconstruction on a full field (versus exact Fourier)

| t | points | evals/pt | rel L2 (all) | rel L2 rho11 / rho22 / coherence | trace drift | norm drift | n.u translation |
|---|---|---|---|---|---|---|---|
| 0.7 | 1869 | 13606 | 2.7e-10 | 1.5e-10 / 4.0e-10 / 2.9e-10 | 5.9e-11 | 2.3e-15 | 1.1e-16 |
| 1.6 | 3318 | 42719 | 1.3e-10 | 8.3e-11 / 2.1e-10 / 1.2e-10 | 9.0e-11 | 2.2e-16 | 1.1e-16 |

### Table C3. Reversibility and semigroup through a two-level evaluation tree (5 targets, t = 0.6)

| n (nodes per direction) | reversibility max abs | semigroup max abs | leaf points |
|---|---|---|---|
| 24 | 5.2e-07 | 4.0e-11 | 1664645 |
| 32 | 1.4e-10 | 1.5e-13 | 5253125 |

### Table D1. Benchmark suite: 60 cases (8 force configurations x 4 data families x T = 1, 3; bump at 6 forces)

| data family | cases | max rel error (points) | max rel error (cuts) | max coherence error | evals/pt (range) | nonconverged |
|---|---|---|---|---|---|---|
| bump | 12 | 7.8e-06 | 5.1e-06 | 1.8e-06 | 6696-196072 | 0 |
| gauss | 16 | 2.0e-13 | 8.5e-11 | 7.7e-15 | 3780-44096 | 0 |
| mixed | 16 | 2.0e-13 | 1.1e-10 | 4.6e-15 | 14396-203651 | 0 |
| signed | 16 | 3.9e-13 | 1.2e-10 | 2.9e-14 | 4234-62579 | 0 |

### Table D2. Signed structure of the exact solution (Gaussian data, ratios to the conserved trace)

| force | singular values | T | negative mass / trace | L1(u0) / trace | TV(u0) |
|---|---|---|---|---|---|
| generic_a | 0.924/0.493 | 1.0 | 0.201 | 1.402 | 3.09 |
| generic_a | 0.924/0.493 | 3.0 | 0.900 | 2.801 | 5.13 |
| generic_b | 1.64/0.27 | 1.0 | 0.115 | 1.229 | 2.88 |
| generic_b | 1.64/0.27 | 3.0 | 0.654 | 2.308 | 4.69 |
| ci_1_1 | 1/1 | 1.0 | 0.437 | 1.874 | 3.75 |
| ci_1_1 | 1/1 | 3.0 | 1.345 | 3.690 | 6.43 |
| ci_1_0.5 | 1/0.5 | 1.0 | 0.230 | 1.460 | 3.25 |
| ci_1_0.5 | 1/0.5 | 3.0 | 0.947 | 2.894 | 5.29 |
| ci_1_0.1 | 1/0.1 | 1.0 | 0.027 | 1.055 | 2.47 |
| ci_1_0.1 | 1/0.1 | 3.0 | 0.210 | 1.419 | 3.30 |
| ci_1_1_rot36 | 1/1 | 1.0 | 0.437 | 1.874 | 3.75 |
| ci_1_1_rot36 | 1/1 | 3.0 | 1.345 | 3.690 | 6.43 |
| ci_1_0.5_rot36 | 1/0.5 | 1.0 | 0.230 | 1.460 | 3.25 |
| ci_1_0.5_rot36 | 1/0.5 | 3.0 | 0.947 | 2.894 | 5.29 |
| ci_1_0.1_rot36 | 1/0.1 | 1.0 | 0.027 | 1.055 | 2.47 |
| ci_1_0.1_rot36 | 1/0.1 | 3.0 | 0.210 | 1.419 | 3.30 |

### Table D3. Full-field evaluation (all metrics from the CDAWP field versus the exact field)

| force | data | T | points | rel L2 | abs L1 error (all comps) | neg mass CDAWP / exact | TV CDAWP / exact |
|---|---|---|---|---|---|---|---|
| ci_1_0.5 | gauss | 3.0 | 3695 | 6.3e-11 | 1.2e-10 | 0.534807 / 0.534807 | 5.13332 / 5.13332 |
| ci_1_0.1_rot36 | mixed | 1.0 | 1363 | 1.1e-10 | 1.1e-10 | 0.001419 / 0.001419 | 1.82871 / 1.82871 |

### Table D4. PBME (closed-form fiber propagator, Weyl readout) versus the exact solution at the CI (1, 1)

| T | populations exact | populations PBME | rel L2 rho11 | rel L2 rho22 | rel L2 coherence | neg mass exact | neg mass PBME |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.5089/0.0565 | 0.5089/0.0565 | 0.773 | 0.958 | 0.697 | 0.1303 | 0.0012 |
| 3.0 | 0.5089/0.0565 | 0.5089/0.0565 | 0.958 | 1.006 | 0.934 | 0.5355 | 0.0029 |

### Table E1. Narrow-width series (CI (1, 0.5), T = 2, sigma = 0.3 eps)

| eps | ref N | geometric max error (points / cut) | geometric evals/pt | uniform max error | uniform evals/pt | L1/trace | neg/trace | full-field points (est.) |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 192 | 6.2e-15 / 2.2e-15 | 9889 | 1.8e-15 | 10099 | 2.25 | 0.62 | 4.07e+03 |
| 0.5 | 384 | 8.5e-15 / 7.3e-15 | 22275 | 8.4e-15 | 31562 | 3.45 | 1.23 | 7.25e+03 |
| 0.25 | 512 | 8.1e-15 / 2.1e-13 | 19827 | 1.6e-14 | 96033 | 5.21 | 2.10 | 1.62e+04 |
| 0.125 | 1024 | 1.4e-14 / 2.6e-13 | 12905 | 1.5e-04 | 132611 | 7.72 | 3.36 | 4.46e+04 |
| 0.0625 | 1536 | 3.2e-14 / 2.1e-13 | 8952 | 7.7e-01 | 132193 | 11.30 | 5.15 | 1.43e+05 |

### Table E2. Signed oscillatory data cos(k0.x) Gaussian (geometric rule)

| k0 magnitude | max error | evals/pt | norm2 (conserved) | L1(u0) of exact | negative mass of exact | TV(u0) of exact |
|---|---|---|---|---|---|---|
| 4.0 | 2.2e-15 | 14441 | 0.3497 | 0.8335 | 0.2791 | 3.92 |
| 8.0 | 8.7e-15 | 17708 | 0.2836 | 0.5022 | 0.2353 | 4.30 |
| 16.0 | 3.5e-14 | 29996 | 0.2827 | 0.3844 | 0.1922 | 5.98 |
| 32.0 | 1.4e-13 | 55606 | 0.2827 | 0.3659 | 0.1829 | 8.68 |

### Table E3. eta_Q stress test (155 targets, tol_rel 1e-10, generic force, mixed data, T = 3)

| ladder start | max error | targets with error > tol | eta at worst target | order at worst | max err/eta (err > 1e-13) | evals/pt |
|---|---|---|---|---|---|---|
| start8 | 1.2e-08 | 3 | 9.3e-11 | 12 | 417.4 | 147367 |
| start16 | 1.1e-10 | 1 | 9.5e-11 | 48 | 1.2 | 150125 |

### Table F1. Strang splitting e^{tau Om/2} U_F(tau) e^{tau Om/2} versus exp[T(Om + i k.G)], T = 3

| n | tau | rel L2 (noncommuting) | observed order | rel L2 (commuting) |
|---|---|---|---|---|
| 1 | 3.0 | 5.5e-01 | - | 4.6e-16 |
| 2 | 1.5 | 3.1e-01 | 0.84 | 6.2e-16 |
| 4 | 0.75 | 6.0e-02 | 2.36 | 9.3e-16 |
| 8 | 0.375 | 1.2e-02 | 2.29 | 1.1e-15 |
| 16 | 0.1875 | 3.0e-03 | 2.03 | 9.6e-16 |
| 32 | 0.09375 | 7.4e-04 | 2.01 | 1.2e-15 |
| 64 | 0.046875 | 1.8e-04 | 2.00 | 4.9e-15 |
| 128 | 0.0234375 | 4.6e-05 | 2.00 | 4.7e-15 |

### Table F2. Exact evaluation tree for n steps (constant F, T = 1.2): leaf evaluations per target

| N_q | n | leaf evaluations / target | (N_q + 1)^n | seconds / target | max rel error |
|---|---|---|---|---|---|
| 144 | 1 | 145 | 145 | 0.000365 | 6.7e-04 |
| 144 | 2 | 21025 | 21025 | 0.0597 | 6.0e-06 |
| 144 | 3 | 3048625 | 3048625 | 5.2 | 6.4e-08 |
| 256 | 1 | 257 | 257 | 0.00031 | 1.4e-04 |
| 256 | 2 | 66049 | 66049 | 0.0684 | 6.5e-08 |
| 256 | 3 | 16974593 | 16974593 | 25.7 | 6.1e-11 |
| 576 | 1 | 577 | 577 | 0.00178 | 2.5e-07 |
| 576 | 2 | 332929 | 332929 | 0.279 | 3.0e-12 |

### Table F3. Force + rotation through the tree (b = (-0.1, 0, 0.3), T = 1.2) and changing force blocks

| case | nq | n / blocks | leaf / target | s / target | max rel error | splitting error of the symbol |
|---|---|---|---|---|---|---|
| force+rotation | 16 | 1 | 257 | 0.000952 | 1.9e-01 | 1.6e-01 |
| force+rotation | 16 | 2 | 66049 | 0.0695 | 2.8e-02 | 3.2e-02 |
| force+rotation | 16 | 3 | 16974593 | 25.6 | 1.2e-02 | 1.3e-02 |
| force+rotation | 20 | 1 | 401 | 0.000401 | 1.9e-01 | 1.6e-01 |
| force+rotation | 20 | 2 | 160801 | 0.133 | 2.8e-02 | 3.2e-02 |
| 3 changing blocks | 12 | 2 | 21025 | 0.0187 | 7.4e-06 | 0 (exact composition) |
| 3 changing blocks | 12 | 3 | 3048625 | 4.96 | 1.3e-06 | 0 (exact composition) |
| 3 changing blocks | 16 | 2 | 66049 | 0.0662 | 1.0e-07 | 0 (exact composition) |
| 3 changing blocks | 16 | 3 | 16974593 | 25.7 | 1.0e-08 | 0 (exact composition) |
| 3 changing blocks | 20 | 2 | 160801 | 0.142 | 5.8e-10 | 0 (exact composition) |

### Table F4. Controlled reconstruction (quintic spline on a sub-lattice; force + rotation, T = 1.2)

| steps | stride (h) | grid | s / step | quadrature nodes | rel L2 at T | symbol splitting error | local recon+quad loss | interpolation loss (off-lattice) |
|---|---|---|---|---|---|---|---|---|
| 1 | 3 (0.1406) | 65^2 | 8.16 | 1081600 | 1.6e-01 | 1.6e-01 | 1.8e-03 | 2.1e-05 |
| 2 | 3 (0.1406) | 65^2 | 8.54 | 2163200 | 3.2e-02 | 3.2e-02 | 1.4e-04 | 2.1e-05 |
| 4 | 3 (0.1406) | 65^2 | 8.58 | 4326400 | 7.4e-03 | 7.4e-03 | 1.3e-05 | 2.1e-05 |
| 1 | 2 (0.09375) | 97^2 | 20.07 | 2408704 | 1.6e-01 | 1.6e-01 | 1.8e-03 | 1.5e-06 |

### Table G1. G07 test problem (bump, CI-type F, T = 1, periodic box 12 x 12): matched-accuracy cost on the same adaptive mesh

| method | e_tot | e_dyn | source evaluations | wall [s] | DOF / component |
|---|---|---|---|---|---|
| G07 DG-Chebyshev (L2, p 2-4) | 2.7e-04 | 2.6e-04 | - | 9.5 | 13544 |
| G07 DG-Chebyshev (L2, p 4-6) | 9.2e-05 | 9.2e-05 | - | 24.5 | 26913 |
| CDAWP -> p 2-4 mesh, tol 1e-6 | 6.4e-05 | 6.5e-06 | 6.34e+07 | 17.2 | 13544 |
| CDAWP -> p 4-6 mesh, tol 1e-4 | 1.2e-04 | 1.2e-04 | 2.04e+07 | 5.2 | 26913 |
| CDAWP -> p 4-6 mesh, tol 1e-6 | 1.1e-05 | 1.9e-06 | 1.12e+08 | 28.7 | 26913 |
| Fourier (torus N = 256) -> p 4-6 mesh | 1.2e-05 | 5.0e-06 | - | 1.05 | 26913 |
| Fourier (torus N = 512) -> p 4-6 mesh | 1.1e-05 | 0.0e+00 | - | 1.52 | 26913 |

### Table G2. Force + noncommuting rotation (T = 1.2): DG+Omega Chebyshev, CDAWP reconstruction, Fourier

| method | error at T | wall [s] | DOF | note |
|---|---|---|---|---|
| DG+Omega L1 p4 | 7.6e-03 | 1.61 | 14400 | Chebyshev degree 84, tail 4.0e-11 |
| DG+Omega L1 p6 | 1.3e-04 | 5.40 | 28224 | Chebyshev degree 135, tail 4.8e-11 |
| DG+Omega L2 p4 | 2.3e-04 | 8.90 | 57600 | Chebyshev degree 144, tail 6.5e-11 |
| CDAWP recon n = 1, stride 3 | 1.6e-01 | 8.2 | 65^2 | splitting-limited |
| CDAWP recon n = 2, stride 3 | 3.2e-02 | 17.1 | 65^2 | splitting-limited |
| CDAWP recon n = 4, stride 3 | 7.4e-03 | 34.3 | 65^2 | splitting-limited |
| Fourier N = 128 | 3.5e-16 | 0.10 | 128^2 | exact exponential per mode |
| Fourier N = 256 | 3.5e-16 | 0.33 | 256^2 | exact exponential per mode |
| Fourier N = 512 | reference | 1.24 | 512^2 | exact exponential per mode |

### Table G3. Point-query workloads (CI (1, 0.5), T = 2, sigma = 0.3 eps)

| eps | targets | CDAWP s | CDAWP evals/pt | CDAWP error | k-space quadrature s | k-space nodes/pt | FFT full grid s (N) | FFT error |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 1 | 0.023 | 8256 | 6.3e-17 | 0.029 | 15129 | 0.009 (128) | 2.4e-15 |
| 1.0 | 10 | 0.057 | 9690 | 8.0e-16 | 0.034 | 17956 | 0.009 (128) | 2.4e-15 |
| 1.0 | 100 | 0.473 | 10465 | 1.4e-15 | 0.131 | 18769 | 0.009 (128) | 2.4e-15 |
| 0.0625 | 1 | 0.022 | 8256 | 3.7e-15 | 0.931 | 630436 | 1.041 (1024) | 1.6e-14 |
| 0.0625 | 10 | 0.073 | 10816 | 5.1e-15 | 1.895 | 1054729 | 1.041 (1024) | 1.6e-14 |
| 0.0625 | 100 | 0.292 | 8399 | 2.4e-14 | 7.858 | 1199025 | 1.041 (1024) | 1.6e-14 |

### Table N. Structural audit (novelty-relevant identities)

| identity | residual | PASS |
|---|---|---|
| S1 U_F = exp(i t a.k) T^T [U_acoustic(Mk) (+) 1] T (200 random F, a, k, t) | 1.8e-14 | True |
| S2 det(lam - H) = lam^4 - lam^2 (w.w + 4 b.b) + 4 (b.w)^2, w = Fk (500 random) | 4.0e-15 | True |
| S3 real Hamiltonians: max abs cos(b, n) (200 random) | 0.0e+00 | True |
| S4 Klein-Gordon Poisson-type kernel vs Fourier | 4.0e-15 | True |
| S5 smallest max-norm of [Om, A(f_j)] over the LVC configurations | 8.0e-02 | True |

