# G09-G — Closure-Preserving Adaptive Hermite Propagation (CPAHP): derivation, proofs, validation, decision

**Session:** S20261113-02 (agent, Claude). **Gate:** G09 (G09-G registered here). **G09-F-C7 NO-GO preserved.** G10 not
started. The manuscript, the submitted code and the verified G06–G09 implementations were not modified; only new files
were added (`08_CODE/hgcp/g09g_sector.py`, `08_CODE/scripts/g09g_{algebra,level1,level2,tables}.py`).
All numerical evidence was produced in the Cowork Linux VM `claude` (not native Windows) through
`06_LOCAL_EXECUTION/run_logged.py`, 2 threads, `timeout 120` per experiment, peak RSS ≤ 248 MB; 18 runs, 97 output and input hashes verified
(`06_LOCAL_EXECUTION/session_records/S20261113-02_vm_verify_final.json`). One run (`..._L2_timeU`, v1) was
killed by the bridge-call limit and is preserved in the audit trail (Sec. 10).

**Decision: C — no sufficient new algorithmic contribution** (accepted by the researcher in the G09-H specification,
2026-11-13). On physical data CPAHP is the conventional four-field
subsystem-QCLE solver (Strang splitting with exact sub-flows, DG in momentum, common-mesh adaptivity) written in Hermite
coordinates: the two are related by the exact linear change of variables $\mathbf c=(I\otimes B_u)\mathbf u$, which every
consistent nuclear discretization, polynomial propagator and transfer preserves automatically. The eleven-field form
costs about three times as much (measured 3.05× wall time) and adds no accuracy. What G09-G does add is mathematical:
a verified and sharpened closure theorem (explicit assumptions), and a set of structural results about the Hermite
coefficient system (Hilbert–Schmidt-metric skewness on every $\mathcal V_K$, an exactly invariant excitation-block
decomposition, failure of the Hermite-metric norm and of the $W$-weighted readout off the physical sector, and
$W$-skewness of the order-truncated PBME hierarchy). These support the closure theorem; they do not make a new
algorithm.

---

## 0. Summary of findings

| # | Finding | Status |
|---|---|---|
| F1 | $(I-\mathcal P_K)\mathcal L_{\rm MQCLE}\mathcal P_K=0$ for every $K\ge0$, every $N$, every number of bath coordinates, both trace conventions; the force/excess cancellation needs only a symmetric $\partial\mathbb H$ used consistently in both terms; order preservation of the rotation needs $[\mathbb H,\mathbb J]=0$, i.e. a Hermitian $h$. | Proven; independently verified in exact rational arithmetic (N = 2, K ≤ 5; N = 3, K ≤ 3) |
| F2 | PBME: $(I-\mathcal P_K)\mathcal L_{\rm PB}\mathcal P_K=\tfrac14\sum_{j,ik}\partial_j\mathbb H_{ik}\,\mathsf U^{ik}\partial_{P_j}$ restricted to the top orders, $\mathsf U^{ik}\mathrm{He}_{\mathbf n}=\mathrm{He}_{\mathbf n+\mathbf e_i+\mathbf e_k}$; nonzero for every $K$; this is the action of a different generator, not truncation error. | Proven; verified (raising part exact, quartic leak of physical data has rank 4) |
| F3 | The submitted matrices satisfy $\mathsf R_HB_u=B_u\Omega$, $\mathsf G_{H,j}B_u=B_uG_j$ in both trace conventions to $\le1.3\times10^{-16}$; an inconsistent (mixed) convention breaks them (≥ 0.33). | Verified |
| F4 | The coefficient generator is skew on every $\mathcal V_K$ in the Hilbert–Schmidt metric $G_{\mathbf m\mathbf n}\propto\int\phi^2\mathrm{He}_{\mathbf m}\mathrm{He}_{\mathbf n}\,dz$, not in the Hermite metric $W={\rm diag}(\mathbf n!)$. $\|\mathbf c\|_W$ is not conserved, even on the physical sector ($\|B_u\mathbf u\|_W^2=3u_0^2+2|\mathbf u|^2$, $\|B_u\mathbf u\|_G^2=\tfrac12(u_0^2+|\mathbf u|^2)$). | Proven; verified to $10^{-16}$ |
| F5 | $\mathcal V_2^{\rm even}$ (N = 2) = vacuum (1) ⊕ physical (4) ⊕ two-coherence (6), $G$-orthogonal, each block invariant; the $W$-orthogonal complement of the physical sector is not invariant. $D_G=(B_u^{\sf T}GB_u)^{-1}B_u^{\sf T}G$ commutes with the dynamics; the manuscript's $D_W$ does not off the sector (vacuum contamination enters $u_0$ with weight 1/3). | Proven (Fock-space argument); verified |
| F6 | Physical-sector intertwining survives any nuclear discretization, polynomial propagator, splitting and adaptive transfer that acts identically on every Hermite component; counterexamples break it at $10^{-3}$–$10^{-1}$. | Proven; verified (Levels I–II) |
| F7 | Strang A (stream ∣ exact rotation+force) is second order on resolved meshes (2.03, 2.01, 2.00, 2.00); Yoshida-4 fourth order (4.08, 4.02, 4.00); on an under-resolved mesh both orders degrade (Yoshida-4 plateaus at the spatial-error level). The specification's composition (rotation and force split) is 1.6–1.8 % less accurate. | Validated (VM, exact quantum reference) |
| F8 | Common-mesh modal-tail adaptivity preserves sector, trace and the norm ledger exactly, and the 11-field and 4-field adaptive runs coincide when the indicator uses the $G$ metric; it was **less** accurate than uniform meshes at equal degrees of freedom in the Level II test. | Validated; efficiency negative |
| F9 | On physical data CPAHP ≡ conventional 4-field solver (exact linear change of variables; iterates equal to $\le1.2\times10^{-14}$). | Proven; verified |

---

## 1. Deliverable 1 — the closure theorem

### 1.1 Six objects (manuscript notation, `01_THEORY/NOTATION_AND_REPRESENTATION_POLICY.md`)

1. $\hat\rho(t)$: full operator on nuclear ⊗ electronic Hilbert space (von Neumann equation).
2. $\hat\rho_W(R,P,t)$: partial Wigner transform over the nuclei; its exact evolution is the partial Wigner–Moyal equation;
   the QCLE truncates it at first order in the nuclear Moyal bracket (exact when $H_W$ is at most quadratic in $(R,P)$
   with coupling linear in $R$, as in the Level II model).
3. $\rho_m(x,R,P,t)$: MMST mapping density; it evolves under $\partial_t\rho_m=-i\mathcal L_m\rho_m$,
   $i\mathcal L_m=i\mathcal L_m^{\rm PB}+i\mathcal L_m'$, $i\mathcal L_m^{\rm PB}\rho_m=-\{H_m,\rho_m\}_{\mathcal X}$,
   $i\mathcal L_m'=\tfrac{\hbar}{8}\sum_{ij}\partial_R\mathbb H_{ij}\partial^2_{x_ix_j}\partial_P$ (the excess term).
4. $\tilde\rho(z,R,P,t)=\phi(z)\sum_{\mathbf n}c_{\mathbf n}(R,P,t)\mathrm{He}_{\mathbf n}(z)$, $z=\sqrt{2/\hbar}\,x$,
   $\phi=(2\pi)^{-N}e^{-z\cdot z/2}$, $\tilde\rho\,dz=\rho_m\,dx$; probabilists' Hermite polynomials.
5. The physical sector: $\mathbf c=B\,{\rm vec}(\rho_W)$, $B$ built from $\Pi_{\lambda\lambda'}(z)$; for N = 2 it is
   4-dimensional inside the 11-dimensional $\mathcal V_2^{\rm even}$ ($1+N(2N+1)$ modes, $N^2$ physical).
6. Larger invariant spaces: every $\mathcal V_K=\{\phi\,Q:\ \deg Q\le K\}$, its parity subspaces, and (new, Sec. 2.4) the
   excitation blocks $\mathcal B_{n,m}$ inside them.

### 1.2 Theorem 1 (Hermite-order closure of the mapping QCLE)

*Hypotheses.* $N\ge1$ electronic states, $d\ge1$ bath coordinates. $h(R)$ Hermitian, $V_b(R)$ real, both $C^1$ in $R$
(bounded derivatives for the well-posedness statement (c)). $\mathbb H=\begin{pmatrix}{\rm Re}\,h&-{\rm Im}\,h\\{\rm Im}\,h&{\rm Re}\,h\end{pmatrix}$,
$H_m=P^2/2M+V_b+\tfrac1{2\hbar}(x^{\sf T}\mathbb Hx-\hbar\,{\rm Tr}\,h)$ (the manuscript's Eq. Hm). The same $\partial_R\mathbb H$
appears in $\partial_RH_m$ and in $i\mathcal L_m'$ ("consistent convention"; both the full convention $(h,V_b)$ and the
traceless convention $(\bar h,\ V_b+N^{-1}{\rm Tr}\,h)$ qualify). Coefficient fields $c_{\mathbf n}\in C^1$ (or $H^1$) in
$(R,P)$ on $\mathbb R^{2d}$ with decay, or on a torus.

*Statement.* (a) For every $K\ge0$, $\mathcal L_m$ maps $\mathcal V_K\otimes C^1$ into $\mathcal V_K\otimes C^0$, i.e.
$(I-\mathcal P_K)\mathcal L_m\mathcal P_K=0$ for any projector $\mathcal P_K$ with range $\mathcal V_K$; in coefficients
$$\partial_t\mathbf c=-\tfrac PM\!\cdot\!\nabla_R\mathbf c+\mathsf R(R)\mathbf c+\sum_j\mathsf G_j(R)\,\partial_{P_j}\mathbf c,\quad
\mathsf R=-\sum_{ij}K_{ij}\mathsf N^{ij},\ K=\hbar^{-1}\mathbb J\mathbb H,\quad
\mathsf G_j=\partial_jV_b\,\mathbb 1+\tfrac14\sum_{ik}\partial_j\mathbb H_{ik}\mathsf T^{ik}.$$
(b) $\mathsf R$ preserves the Hermite order exactly; $\mathsf G_j$ maps order $k$ into orders $k$ and $k-2$; parity is
conserved. (c) Since $\mathcal L_m$ is skew-adjoint in $L^2(dz\,dR\,dP)$ (Theorem 2), solutions with given data are
unique, so the solution of the closed coefficient system is the solution of the mapping QCLE:
$e^{t\mathcal L_m}(\mathcal V_K\otimes H^1)\subset\mathcal V_K\otimes H^1$.

*Proof.* (i) Conjugation identities (verified symbolically with $\phi=e^{-z\cdot z/2}$):
$\phi^{-1}\partial_i(\phi Q)=(\partial_i-z_i)Q$ and
$\phi^{-1}\partial_i\partial_j(\phi Q)=[(z_iz_j-\delta_{ij})-\mathcal T_{ij}]Q$, $\mathcal T_{ij}=z_i\partial_j+z_j\partial_i-\partial_i\partial_j$.
(ii) Rotation: $\partial_t\tilde\rho\supset-(Kz)\cdot\nabla_z\tilde\rho$; on $\phi Q$ this gives
$\phi[-(Kz)\cdot\nabla Q+(z^{\sf T}Kz)Q]$. $K$ is antisymmetric iff $[\mathbb H,\mathbb J]=0$, which holds for the real form
of every Hermitian $h$; then $z^{\sf T}Kz=0$ and $-(Kz)\cdot\nabla$ preserves the degree. (In the Hermite basis
$z_j\partial_i=a_j^\dagger\partial_i+\partial_j\partial_i$; the second part is annihilated by $K_{ij}=-K_{ji}$, giving
$\mathsf N^{ij}\mathrm{He}_{\mathbf n}=n_i\mathrm{He}_{\mathbf n-\mathbf e_i+\mathbf e_j}$.)
(iii) Force + excess: with $\partial_RH_m=\partial V_b+\tfrac14\sum\partial\mathbb H_{ij}(z_iz_j-\delta_{ij})$ (using
${\rm Tr}\,\partial\mathbb H=2\,{\rm Tr}\,\partial h$) and $-i\mathcal L_m'\supset-\tfrac14\sum\partial\mathbb H_{ij}\partial_{z_i}\partial_{z_j}\partial_P$,
$$\phi^{-1}\Big[\partial_RH_m\,\partial_P(\phi Q)-\tfrac14\sum\partial\mathbb H_{ij}\partial_i\partial_j\partial_P(\phi Q)\Big]
=\Big[\partial V_b+\tfrac14\sum_{ij}\partial\mathbb H_{ij}\,\mathcal T_{ij}\Big]\partial_PQ .$$
The raising parts cancel identically: $(z_iz_j-\delta_{ij})=a_i^\dagger a_j^\dagger+\mathcal T_{ij}$ with
$a_i^\dagger=z_i-\partial_i$, and the excess term supplies exactly $-a_i^\dagger a_j^\dagger$. $\mathcal T_{ij}$ preserves
the degree ($z\partial$) or lowers it by two ($\partial\partial$); this needs only symmetry of $\partial\mathbb H$.
(iv) The stream term acts on $\mathbf c$ only. Hence (a) and (b); $\mathsf T^{ij}$ has entries
$n_j\delta_{\mathbf m,\mathbf n+\mathbf e_i-\mathbf e_j}+n_i\delta_{\mathbf m,\mathbf n-\mathbf e_i+\mathbf e_j}+n_i(n_j-\delta_{ij})\delta_{\mathbf m,\mathbf n-\mathbf e_i-\mathbf e_j}$,
exactly the submitted `hermite_T_matrices`. (c) follows from the energy identity of Theorem 2. ∎

*Which assumption does what.* Hermiticity of $h$ is used only for the rotation ($K$ antisymmetric) and, in Sec. 2.4, for
the excitation-number conservation that makes the physical sector invariant. The force/excess cancellation holds for
any symmetric $\partial\mathbb H$ (control: a generic, non-$\mathfrak u(N)$ symmetric $\partial\mathbb H$ keeps every
$\mathcal V_K$ closed — T1 last row — but moves physical data out of the physical sector by 58 % of the force action).
Inconsistent use of $\partial\mathbb H$ in the force and the excess term (the "mixed" convention) leaves an uncancelled
$\mathbb 1$-proportional raising term in Ran $B$ (intertwining defect ≥ 0.33).

*Independent verification* (`g09g_algebra.py`, run `S20261113-02_G09G_algebra`): the generator terms were applied to
$\phi\,\mathrm{He}_{\mathbf n}$ in exact rational arithmetic through the conjugation identities, and the results expanded
in Hermite polynomials by exact monomial inversion; no ladder formula was used.

| N | K | convention | source modes | ΔK rotation | ΔK MQCLE force | ΔK PBME force | max ∣Δ∣ vs submitted R, G |
|---|---|---|---|---|---|---|---|
| 2 | 4 | full | 70 | 0..0 | −2..0 | −2..2 | 1.8e−15, 4.4e−16 |
| 2 | 4 | traceless | 70 | 0..0 | −2..0 | −2..2 | 8.9e−16, 1.1e−16 |
| 2 | 5 | full | 126 | 0..0 | −2..0 | −2..2 | 8.9e−16, 8.9e−16 |
| 3 | 3 | full | 84 | 0..0 | −2..0 | −2..2 | 8.9e−16, 4.4e−16 |
| 3 | 3 | traceless | 84 | 0..0 | −2..0 | −2..2 | 8.9e−16, 2.2e−16 |
| 2 | 4 | generic sym. ∂ℍ | 70 | 0..0 | −2..0 | −2..2 | — |

No parity violations. The PBME raising part equals $\tfrac14\sum\partial\mathbb H_{ik}\mathrm{He}_{\mathbf n+\mathbf e_i+\mathbf e_k}$ exactly in every case.

### 1.3 The PBME generator

$\mathcal L_{\rm PB}=\mathcal L_m+\mathcal U$, $\ \mathcal U=\tfrac14\sum_{j,ik}\partial_j\mathbb H_{ik}\,\mathsf U^{ik}\,\partial_{P_j}$ (minus the excess term), pure raising by two.
Therefore $(I-\mathcal P_K)\mathcal L_{\rm PB}\mathcal P_K=(I-\mathcal P_K)\,\mathcal U\,\mathcal P_K$, which maps orders
$K-1\to K+1$ and $K\to K+2$ and is nonzero whenever $\partial_R\mathbb H\neq0$. Inside $\mathcal V_2$, $\mathcal U$ also
raises order 0 to order 2; on physical data ($c_0=u_0$) this is
$\tfrac14\sum\partial\mathbb H_{ij}(z_iz_j-\delta_{ij})\,u_0=\big[\tfrac14\sum_{\lambda\lambda'}\partial h_{\lambda'\lambda}\Pi_{\lambda\lambda'}-\tfrac14{\rm Tr}\,\partial h\big]u_0$:

* traceless convention: purely physical (G-fraction 1.0), the in-frame term
  $\partial_t\rho_W|_{\rm PB}-\partial_t\rho_W|_{\rm QCLE}=\tfrac14(\partial_R\bar h)\partial_P{\rm Tr}\,\rho_W$ (manuscript Eq. inframe; verified to $10^{-16}$);
* full convention: an additional vacuum component $-\tfrac14{\rm Tr}\,\partial h\,u_0\,\mathbf e_0$ (G-fraction 0.385 in the test), i.e. the PBME leaves the physical block already within $\mathcal V_2$.

The quartic leak $(I-\mathcal P_2)\mathcal U B_u$ has rank 4 (every physical direction leaks). This is the dynamics of
independent classical trajectories in $(x,R,P)$ — a different generator — and not a truncation error of any Hermite
discretization. A Hermite discretization of the PBME does incur truncation error in addition (Sec. 6).

---

## 2. Deliverable 2 — closed equations

### 2.1 Coefficient system and the physical form

$\partial_t\mathbf c=\mathcal L_{H}\mathbf c$ with $\mathcal L_H=-\tfrac PM\cdot\nabla_R\otimes\mathbb 1+\mathsf R(R)+\sum_j\mathsf G_j(R)\partial_{P_j}$
(Theorem 1). For N = 2, $\mathbf c=B_u\mathbf u$, $B_u=B\mathsf P$ (real, $11\times4$),
$\rho_W=\tfrac12(u_0\mathbb 1+\mathbf u\cdot\boldsymbol\sigma)$, $h=\tfrac12({\rm Tr}\,h)\mathbb 1+\mathbf b\cdot\boldsymbol\sigma$, $\mathbf f_j=\partial_j\mathbf b$:
$$\boxed{\partial_t\mathbf u=-\frac PM\cdot\nabla_R\mathbf u+\Omega(R)\mathbf u+\sum_jG_j(R)\,\partial_{P_j}\mathbf u},\qquad
\Omega=\frac2\hbar\begin{pmatrix}0&0\\0&[\mathbf b]_\times\end{pmatrix},\quad
G_j=\big(\partial_jV_b+\tfrac12\partial_j{\rm Tr}\,h\big)\mathbb 1_4+\begin{pmatrix}0&\mathbf f_j^{\sf T}\\\mathbf f_j&0\end{pmatrix}.$$
Signs: streaming from $-\{P^2/2M,\cdot\}$; rotation from $-\tfrac i\hbar[h,\rho_W]$, i.e. $\partial_t\mathbf u=\tfrac2\hbar\mathbf b\times\mathbf u$;
force from $\tfrac12\{\partial_jH_W,\partial_{P_j}\rho_W\}_+$. $\Omega^{\sf T}=-\Omega$, $G_j^{\sf T}=G_j$.

*Derivation from the Hermite equations (not assumed).* For any left inverse $D$ of $B_u$,
$\partial_t\mathbf u=D\,\partial_t\mathbf c=D\mathcal L_HB_u\mathbf u$; the intertwining relations
$\mathsf R_HB_u=B_u\Omega$, $\mathsf G_{H,j}B_u=B_uG_j$ give $D\mathcal L_HB_u=\mathcal L_{\rm phys}$, so
$G_j=D\,\mathsf G_{H,j}B_u$ *is* the combined nuclear force operator obtained from the Hermite coefficient equations.
Verified with the submitted `rotation_matrix`/`force_matrix`, complex Hermitian $h$, $\hbar=0.7$, two bath coordinates with
$[G_x,G_y]\neq0$ and $[\Omega,G_j]\neq0$: defects $\le1.3\times10^{-16}$ (both conventions); mixed convention ≥ 0.33.

*Relation to the subsystem QCLE.* The u-form is the Pauli decomposition of the subsystem QCLE (manuscript Eq. qcle), and
the manuscript's four-field solver evolves $(A,C,b_R,b_I)$, an invertible linear image of $\mathbf u$. On the physical
sector the Hermite system, the u-form and the four-field system are the same dynamics in three coordinate systems.
The Fourier symbol of the combined force is $i(\mathbf a\cdot\mathbf k\,\mathbb 1+A(F\mathbf k))$, $A^3=|F\mathbf k|^2A$,
with the closed-form exponential already given in SI S6.4.

### 2.2 Trace conventions

The two consistent conventions agree on Ran $B_u$ and differ elsewhere (verified): the force difference is the rank-one
operator $(\partial{\rm Tr}\,h/N)(\mathbb 1-\tfrac14\sum_i\mathsf T^{ii})$, which in $\mathcal V_2^{\rm even}$ acts only on the
vacuum ($-\tfrac12\partial{\rm Tr}\,h$ for N = 2); the rotation difference acts only on the two-coherence block. Physical
observables are convention-independent; anything read off non-physical components is not (Sec. 2.4).

### 2.3 Theorem 2 (metric structure)

(a) $\mathcal L_m$ is skew-adjoint in $L^2(dz\,dR\,dP)$: the Poisson part is a divergence-free flow; the excess
term $-\tfrac\hbar8\sum\partial_R\mathbb H_{ij}(R)\partial_{x_i}\partial_{x_j}\partial_P$ is a product of commuting factors
(self-adjoint $\partial_{x_i}\partial_{x_j}$, skew $\partial_P$, multiplication by a function of $R$ only), hence skew.
Restricted to the invariant $\mathcal V_K$ the inner product is $\int\mathbf c^{\sf T}G_K\mathbf c'\,dR\,dP$,
$(G_K)_{\mathbf m\mathbf n}=\int\phi^2\mathrm{He}_{\mathbf m}\mathrm{He}_{\mathbf n}dz/\int\phi^2dz$ — the Hilbert–Schmidt
inner product of the mapping-space operators. Hence $\mathsf R^{\sf T}G+G\mathsf R=0$ and $G\mathsf G_j=\mathsf G_j^{\sf T}G$
on every $\mathcal V_K$, the $G$-norm is conserved for all (physical or not) data, and frozen-$R$ symbols have purely
imaginary spectra with eigenvector condition number $\le{\rm cond}(G)^{1/2}$.
(b) In $W={\rm diag}(\mathbf n!)$ (the $L^2(\phi^{-1}dz)$ norm of $\tilde\rho$): $\mathsf R$ is $W$-skew, $\mathsf G_j$ is not
$W$-symmetric (the $W$-adjoint of $\partial_i\partial_j$ is $a_i^\dagger a_j^\dagger$, removed by the closure). So
$\|\mathbf c\|_W$ is not conserved, not even on the physical sector: $B_u^{\sf T}WB_u={\rm diag}(3,2,2,2)$,
$B_u^{\sf T}GB_u=\tfrac12\mathbb 1$. Analytic counterexample: one bath coordinate, $u_0=g(P)$, $u_z=0$ initially and
$\mathbf f\parallel\hat z$; after the characteristics separate $\int u_0^2=\int u_z^2=\tfrac12\int g^2$, so
$\|\mathbf c\|_W^2$ falls from $3\int g^2$ to $\tfrac52\int g^2$ while $\|\mathbf c\|_G^2=\tfrac12\int g^2$ is unchanged.
Bound: $\|\mathbf c(t)\|_W\le\kappa^{1/2}\|\mathbf c(0)\|_W$, $\kappa={\rm cond}(W^{-1}G)$ ($\kappa^{1/2}=3.19$ on $\mathcal V_2^{\rm even}$; observed transient growth 1.93).
(c) PBME: $\mathcal L_{\rm PB}$ is a Liouvillian that preserves $|z|$ along trajectories, hence skew in both
$L^2(\phi^{-1}dz)$ and $L^2(dz)$; truncating the PBME hierarchy by Hermite order is the $W$-Galerkin projection, so the
order-truncated PBME hierarchy is $W$-skew (stable) but not $G$-skew; its $G$-Galerkin truncation is $G$-skew.

Verified (T2): $G$-skew/symmetric defects $\le1.1\times10^{-16}$ on $\mathcal V_2^{\rm even},\mathcal V_4^{\rm even},\mathcal V_3^{\rm odd}$ (N = 2) and
$\mathcal V_2^{\rm even}$ (N = 3), both conventions; $W$-symmetry defect of $\mathsf G_j$ 0.016–0.058; order-truncated PBME
($K_{\max}=2,4,6$): $W$-symmetry defect 0, max real eigenvalue $\le2.5\times10^{-14}$, $G$-symmetry defect 0.21–0.37.

### 2.4 Theorem 3 (excitation blocks)

The mapping QCLE is the operator QCLE on the mapping Fock space (SI S2) with the number-conserving
$\hat H=P^2/2M+V_b+\sum h_{\lambda\lambda'}\hat a^\dagger_\lambda\hat a_{\lambda'}$. Commutators and anticommutators with
number-conserving operators preserve the blocks $\hat P_n\hat\rho\hat P_m$, which are mutually Hilbert–Schmidt orthogonal.
The Wigner functions of block $(n,m)$ are $\phi\times$(polynomials of degree $n+m$), so
$\mathcal V_K=\bigoplus_{n+m\le K}\mathcal B_{n,m}$ ($G$-orthogonal, each block invariant; real combinations of $(n,m)$ and
$(m,n)$). For N = 2: $\mathcal V_2^{\rm even}=\mathcal B_{00}(1)\oplus\mathcal B_{11}(4)\oplus\mathcal B_{20,02}(6)$, $\mathcal V_2^{\rm odd}=\mathcal B_{10,01}(4)$.
$\mathcal B_{11}={\rm Ran}\,B_u$ recovers Kelly et al.'s invariance; $\mathcal B_{00}$ (vacuum) is transported by the bare
$\partial V_b$ (full convention) or by $\partial V_b+\partial{\rm Tr}\,h/N$ (traceless).

Consequences (verified): off-diagonal block norms $\le1.4\times10^{-16}$; the $G$-orthogonal complement of Ran $B_u$ is
invariant ($\le7\times10^{-17}$), the $W$-orthogonal complement is not (0.11–0.25); $\langle\mathbf e_0,\Pi_{aa}\rangle_W=1$ but
$\langle\mathbf e_0,\Pi_{aa}\rangle_G=0$; $D_W\mathbf e_0=(1/3,0,0,0)$, $D_G\mathbf e_0=0$. Hence $D_G$ satisfies
$D_Ge^{t\mathcal L_H}=e^{t\mathcal L_{\rm phys}}D_G$ on all of $\mathcal V_2$, whereas $D_W$ mixes the vacuum into the trace.
Also: the $G$-orthogonal projection of a general mapping density onto $\mathcal V_K$ commutes with the dynamics (an
invariant subspace of a skew operator has an invariant orthogonal complement); truncation by order ($W$-orthogonal)
does not, because higher orders feed lower ones.

---

## 3. Deliverable 3 — CPAHP construction

### Component A — exact finite Hermite representation

* **Full sector** $\mathcal V_K$ (here $\mathcal V_2^{\rm even}$, 11 fields): state $\mathbf c(R,P)\in\mathbb R^{11}$ per nuclear
  dof; generator of Theorem 1; no truncation of raised modes is ever needed (Theorem 1b).
* **Physical subspace** Ran $B_u$ (4 fields): $\mathbf c=B_u\mathbf u$, generator $\mathcal L_{\rm phys}$ (Sec. 2.1).
* **Why the 4-field form is not a complexity improvement:** it *is* the conventional two-state subsystem QCLE
  ($N^2$ real fields, the manuscript's four-field solver up to an invertible linear map). The 11-field form carries
  $1+N(2N+1)$ fields for the same physics ($\times2.75$ for N = 2); per step the eigenbasis transforms scale with the field
  count and the small electronic exponentials with its square or cube. Measured: 3.05× wall time (Level II, VM).

### Component B — structure-preserving propagation

$\mathcal L_H=\mathcal L_{\rm stream}+\mathcal L_{\rm rot}+\mathcal L_{\rm force}$:
$\mathcal L_{\rm stream}=-\tfrac PM\cdot\nabla_R\otimes\mathbb 1$; $\mathcal L_{\rm rot}=\mathsf R(R)$ (pointwise in $(R,P)$);
$\mathcal L_{\rm force}=\sum_j\mathsf G_j(R)\partial_{P_j}$ (the combined, non-commuting force; not split by direction or by Hermite order).

*Discretization used (Level II):* Fourier collocation in $R$ (Nyquist derivative removed) × orthonormal Legendre DG in $P$
(central flux, periodic, nonuniform $h$ and $p$), one common nuclear mesh for all fields:
$L_h=-\tfrac1M D_R\otimes X_P+\sum_i e_ie_i^{\sf T}\otimes[\Omega(R_i)\otimes I+G(R_i)\otimes S_P]$ (and its lift).
Exact sub-flows: stream — $X_P$ is diagonal in the Gauss nodes of each cell (Golub–Welsch), so $e^{\tau L_{\rm stream}}$ is a
Fourier shift per node; rotation+force — $S_P=V{\rm diag}(i\mu)V^{\sf H}$ ($S_P$ skew), so per node and per $\mu_k$ one needs
$e^{\tau(\Omega_i+i\mu_kG_i)}$ ($4\times4$ skew-Hermitian; for the lift, $G$-orthonormal coordinates $\mathbf y=L_G^{\sf T}\mathbf c$).
Frozen $R$ with two momentum dimensions (Level I): G06 rectangle DG with mortars and the certified Chebyshev–Bessel propagator.

*Compositions compared* (all intertwine, Sec. 4): Lie; **Strang A** $=S(\tfrac{\Delta t}2)\,F_{\rm rot+force}(\Delta t)\,S(\tfrac{\Delta t}2)$;
Strang B (the specification's) $=S(\tfrac{\Delta t}2)R(\tfrac{\Delta t}2)F(\Delta t)R(\tfrac{\Delta t}2)S(\tfrac{\Delta t}2)$; Yoshida-4
(triple jump of Strang A); unsplit Chebyshev–Bessel of $L_h$ (semi-discrete exact to $10^{-13}$ per substep).
Symmetry alone does not give second order: the BCH error $\Delta t^3\big(\tfrac1{12}[B,[B,A]]-\tfrac1{24}[A,[A,B]]\big)$ involves
second-order differential operators with $P$-growing coefficients ($[A,B]=-\tfrac1M(P\Omega'+PG'\partial_P-G\partial_R)$),
so second order needs $H^2$ regularity with $P$-moments — continuum — and, discretely, a solution without significant
unresolved content; the semi-discrete commutators scale like $\|D_R\|\,\|S_P\|$. Measured (F7, Sec. 7): clean orders on a
resolved mesh even at $\Delta t\Lambda=13$–$216$, order reduction on an under-resolved mesh.
**Recommendation:** Strang A (one exact electronic+force sub-flow; the manuscript's existing SI S6 scheme in DG form), or
Yoshida-4 when the spatial error is small; Strang B is never better (extra $[\Omega,G]$ error, extra sub-flow); the
unsplit Chebyshev propagator is the reference and is competitive when $T\Lambda$ is moderate.

### Component C — adaptive nuclear discretization

Common $P$-mesh for every field and every $R$-node (keeps the tensor structure that makes $L_h$ exactly skew); G07-style
Legendre modal tails (energy of the top mode per cell, all fields and nodes combined) with a pulled-back metric
(Euclidean in $\mathbf u$, or $G$ in $\mathbf c$ — equivalent since $B_u^{\sf T}GB_u=\tfrac12\mathbb 1$); actions: p-raise, h-split at
$p_{\max}$, p-lower, sibling merge; one safety layer; dof cap; transfer = $L^2$ projection with exact Gauss rules, the same
scalar matrix for every field; refinement is an isometry, coarsening loses exactly the recorded ledger.
Adapting fields or Hermite components independently is excluded (counterexamples in Sec. 4).

---

## 4. Deliverable 4 — propositions, proofs, counterexamples

Write the discrete Hermite generator as $L_{H,h}=\sum_\alpha A_\alpha\otimes\mathsf M_\alpha$ with scalar nuclear matrices
$A_\alpha$ (stream, $D_R\otimes X_P$, node-diagonal coefficient matrices, $S_j$, products of these) and constant
electronic matrices $\mathsf M_\alpha$ ($\mathbb 1$, the rotation and force matrices of a basis of Hermitian $h$), and
$L_{{\rm phys},h}=\sum_\alpha A_\alpha\otimes M_\alpha$ with $\mathsf M_\alpha B_u=B_uM_\alpha$.

**P1 (discrete intertwining).** If every $A_\alpha$ is the same for all fields (common mesh, flux, quadrature and
evaluation points), then $L_{H,h}(I\otimes B_u)=(I\otimes B_u)L_{{\rm phys},h}$ exactly. *Proof:*
$(A\otimes\mathsf M)(I\otimes B_u)=A\otimes\mathsf MB_u=A\otimes B_uM=(I\otimes B_u)(A\otimes M)$. ∎
**P2.** $e^{tL_{H,h}}(I\otimes B_u)=(I\otimes B_u)e^{tL_{{\rm phys},h}}$ (power series).
**P3 (polynomials).** For a *fixed* polynomial $p$ (Chebyshev–Bessel with common $\Lambda$ and degree, Taylor, RK
stability polynomials) $p(L_{H,h})(I\otimes B_u)=(I\otimes B_u)p(L_{{\rm phys},h})$; for products of sub-flow exponentials
(any splitting whose sub-generators are sub-sums of the $A_\alpha\otimes\mathsf M_\alpha$) likewise. Floating point:
deviations at roundoff (≤ 1.2e−14 over 64 Strang steps; 2.3e−13 after 3660 Chebyshev matvecs). Polynomial approximation
error is separate (Sec. 6). *Data-dependent* polynomials (Arnoldi/Lanczos, step-size control): Krylov spaces are images,
$\mathcal K_m(L_H,(I\otimes B_u)v)=(I\otimes B_u)\mathcal K_m(L_{\rm phys},v)$, so the sector is preserved for any inner product;
the iterates equal $(I\otimes B_u)\times$(4-field iterates) only if $B_u^{\sf T}\Gamma B_u\propto\mathbb 1$ for the inner product
$\Gamma$ used — true for $G$, false for Euclidean ($B_u^{\sf T}B_u={\rm diag}(2,2,2,1)$) and for $W$.
Observed (Arnoldi $m=8$, Krylov error $1.4\times10^{-4}$): Euclidean — in sector to $4\times10^{-16}$ but $3.8\times10^{-6}$ away from the
4-field iterate; $G$ — equal to $2.8\times10^{-12}$.
**P4 (transfer).** For a common scalar transfer $T$, $T_H=T\otimes\mathbb 1$ gives $T_H(I\otimes B_u)=(I\otimes B_u)T$. With
orthonormal bases, injection satisfies $T^{\sf T}T=I$ (isometric; measured $J^{\sf T}J-I=2.7\times10^{-15}$), $L^2$ coarsening is the
orthogonal projection $T^{\sf T}$, $\|T^{\sf T}v\|\le\|v\|$, loss $=\|(I-TT^{\sf T})v\|^2$ (Pythagoras; measured to $7.6\times10^{-12}$
relative). The same holds in $G\otimes L^2$. State-dependent mesh decisions are identical for the 11- and 4-field solvers
iff the indicator is invariant (computed with a pulled-back metric).
**Counterexamples** (measured $\varepsilon_{\rm phys}$, G metric): order-0 Hermite row coarsened alone $1.46\times10^{-2}$; order-2
rows alone $1.46\times10^{-2}$; componentwise limiter $3.7\times10^{-3}$; force split into its order-preserving and lowering
parts (each alone does not intertwine) 0.24–0.25 after one step; mixed trace convention (generator level) ≥ 0.33.
A Strang split of the force by bath direction stays in the sector ($\le1.2\times10^{-15}$) but adds the
$[G_x\otimes S_x,G_y\otimes S_y]$ error (one-step errors $9.6\times10^{-3},1.3\times10^{-3},1.6\times10^{-4}$, local order 3) — zero for
commuting forces.
**P5 (trace).** $t(\mathbf u)=\int u_0$: rotation does not act on $u_0$; stream and force terms are discrete divergences
($k=0$ Fourier mode of $D_R$ is zero; the cell-average functional annihilates the central-flux $S_P$ on a periodic mesh,
because the test function 1 has no jumps); $L^2$ transfer onto spaces containing the constants preserves $\int$.
Measured drifts ≤ 1.4e−12 (trace = 1).
**P6 (Hermiticity).** $B_u$ and all generators are real, so real fields ↔ Hermitian $\rho_W$; complex intermediates (FFT,
eigenbases) are projected back to real parts (roundoff).
**P7 (norm stability).** On a tensor nuclear mesh the 4-field $L_{{\rm phys},h}$ is Euclidean-skew: $D_R$ skew ⊗ $X_P$
symmetric; (node-diagonal symmetric) ⊗ $\Omega$ antisymmetric; (node-diagonal) ⊗ $S_P$ skew ⊗ $G_j$ symmetric. Exact
sub-flows are orthogonal (measured $|\Delta\|\mathbf u\||\le2.5\times10^{-13}$). The lift is $G$-skew
($|\Delta\|\mathbf c\|_G|\le3.7\times10^{-14}$); $\|\mathbf c\|_W$ is not conserved (Level I: −3.0 %, −3.9 %; Level II: range
0.962–0.998). On non-tensor (jointly refined $R$–$P$) meshes the variable-coefficient terms need a split (skew-symmetrized)
form to keep exact skewness — not implemented.
**P8 (positivity).** Not preserved and not a property of the exact solution: the exact (QCLE = quantum) $\rho_W(R,P)$ of
the Level II model has minimum eigenvalue −0.143 against a maximum of 0.25 ($t\ge3\pi/4$); the numerical field −0.049 at
nodes at $T$. No positivity claim is made.

---

## 5. Deliverable 5 — novelty comparison

| Comparison | Exact relation to CPAHP | Properties specific to the Hermite structure | Shared / from elsewhere |
|---|---|---|---|
| 1. Conventional 4-field subsystem QCLE (manuscript's RK4 and Strang solvers) | On Ran $B_u$: exact linear change of variables $\mathbf c=(I\otimes B_u)\mathbf u$; identical iterates for consistent choices (≤ 1.2e−14) | none for physical data | all physics; CPAHP adds ×2.75 fields |
| 2. Standard (central-flux) DG for the subsystem QCLE | Same as 1 with DG in $P$ | none | skewness, norm and trace conservation are DG/central-flux properties |
| 3. Adaptive QCLE schemes (e.g. Horenko–Weiser–Schmidt–Schütte 2004: Rothe/TRAIL with adaptive Gaussian/Dirac particles and global error control) | Different discretization class (particles vs grid DG) | none | adaptivity here is standard hp-DG with common mesh (G07) |
| 4. PBME | Different generator (no excess term) | closure distinguishes MQCLE from PBME; PBME leaks into all higher orders; its order-truncated hierarchy is W-skew | the leakage is model difference, not numerical error; manuscript already shows $D_4$ is not a quantitative error indicator |
| 5. Mapping discretization without closure (generic truncated Hermite/grid in $x$) | Needs truncation of raised modes even for the MQCLE | exact closure (Theorem 1) | closure is the manuscript's contribution, not CPAHP's |

Explicitly: **CPAHP restricted to physical data and the conventional adaptive 4-field DG–Strang solver are related by
an exact linear change of variables; this is a basis transformation, not a new dynamical approximation.**
Properties genuinely tied to the Hermite structure exist only off the physical sector: exact propagation of arbitrary
$\mathcal V_K$ data with block-wise conserved $G$-norms (e.g. mapping densities estimated from trajectory ensembles), a
contamination-free readout $D_G$, and a common framework hosting the closed MQCLE and the open (W-skew) PBME hierarchy.
Their usefulness was not demonstrated here (Level IV not run), and the manuscript already found the related leakage
diagnostic non-quantitative. In a brief literature search we did not find a DG grid solver for the subsystem QCLE; DG
methods for Wigner/Liouville-type quantum kinetic equations exist (e.g. Gamba–Gualdani–Sharp 2009). This is not a claim
of absence.

---

## 6. Deliverable 6 — error budget

$\eta_{\rm total}\lesssim\eta_{\rm repr}+\eta_{\rm spatial}+\eta_{\rm time}+\eta_{\rm Cheb}+\eta_{\rm adapt}+\eta_{\rm boundary}$ is used as a
bookkeeping device, not as a proven bound: a rigorous sum would need stability of the propagator in one norm across all
stages, which holds for the skew semi-discrete operator and orthogonal transfers (Euclidean for 4 fields, $G$ for 11),
but individual estimates below are partly empirical.

| Source | Definition | Rigorous bound? | Measurement | Accumulates? | Controls |
|---|---|---|---|---|---|
| $\eta_{\rm repr}$ (a) Hermite truncation | $\|(I-\mathcal P_K)\tilde\rho\|$ | **exactly 0** for data in $\mathcal V_K$ (Theorem 1) | — | no | $K$ |
| (b) initial projection of a general $\rho_m$ | $\|(I-\mathcal P^G_K)\rho_m(0)\|_G$ | yes: with the $G$-orthogonal projector the retained part evolves exactly (Thm 3); order truncation feeds discarded orders into retained ones | projection residual | no (G-projection) | $K$, projector |
| (c) restriction to the physical sector | block $\mathcal B_{11}$ | exact for physical data | $\varepsilon_{\rm phys}$ | — | — |
| (d) imperfect discrete representation | $\varepsilon_{\rm phys}(t)$ | 0 in exact arithmetic for consistent operations (P1–P4) | $\varepsilon_{\rm phys}$, $\|\mathbf c-B_u\mathbf u\|$ | roundoff only | consistency |
| (e) QCLE vs quantum (physics, not numerics) | — | — | exact quantum reference | — | model; 0 for Level II |
| $\eta_{\rm spatial}$ | $\|u_h(t)-\Pi_hu(t)\|$ | central-flux DG: standard a priori estimates for smooth linear hyperbolic systems give suboptimal $O(h^{p})$; not certified here | convergence studies vs exact quantum | yes (no dissipation; dispersive growth) | $h_P,p,n_R$ |
| $\eta_{\rm time}$ | $\|U_{\Delta t}^n u_h-e^{TL_h}u_h\|$ | BCH: $O(T\Delta t^2)$ with double commutators; needs $H^2$ + P-moments (continuum) and discrete smoothness | vs unsplit Chebyshev; Richardson | yes | $\Delta t$, scheme |
| $\eta_{\rm Cheb}$ | polynomial error per substep | yes: certified Bessel tail $\le{\rm tol}\,\|v\|$ in the skew norm (G06); ×cond$(G)^{1/2}$ = 3.2 in Euclidean $\mathbf c$ | norm change; tolerance | additive over substeps | tol, $z_{\max}$ |
| $\eta_{\rm adapt}$ | transfer loss + under-resolution between adaptations | loss: exact ledger; under-resolution: none | ledger; adaptive vs uniform | yes | tol$_r$, tol$_c$, buffer, frequency |
| $\eta_{\rm boundary}$ | periodic box truncation | no | box enlargement | slowly | $L_R,L_P$ |

Measured on the Level II model (VM): spatial — $n_R$: $1.0\times10^{-1}\to4.6\times10^{-3}\to6.4\times10^{-6}$ (24, 32, 48 points; floor
set by $P$); $P$ ($p=3$): $6.0\times10^{-1},6.3\times10^{-2},8.9\times10^{-4},1.3\times10^{-4}$ for 8, 16, 32, 64 cells (observed orders 3.25,
6.14, 2.79), $p$ = 1…6 at 16 cells: $4.6\times10^{-1}\to2.4\times10^{-4}$ (non-monotone at low and even $p$ — a known central-flux
trait); time — see T4; Chebyshev — norm drift $\le1.1\times10^{-12}$; adaptivity — ledger $5.8\times10^{-11}$ (norm²); boundary —
box $\pm8\to\pm10$ changes the error from $6.377\times10^{-6}$ to $6.380\times10^{-6}$. Consistency check: resolved mesh,
Yoshida-4 with 128 steps: $\eta_{\rm time}=5.5\times10^{-6}$, $\eta_{\rm spatial}=6.4\times10^{-6}$, total vs quantum $8.1\times10^{-6}$.

---

## 7. Deliverable 7 — validation ladder

### Level I (frozen $R$, two momentum dimensions; run `S20261113-02_G09G_L1_*`)

Exact reference: trigonometric interpolant evolved mode by mode with $e^{\tau(\Omega+i\mathbf k\cdot G)}$ and projected in
closed form onto the DG space. Cases: commuting ($\mathbf b\parallel\mathbf f_x\parallel\mathbf f_y$) and non-commuting
(2-D conical intersection $h=\kappa R_x\sigma_z+\lambda R_y\sigma_x$ at $(0.3,-0.2)$ plus a trace tilt).

| mesh | case | $\|\mathbf c-B_u\mathbf u\|/\|\mathbf c\|$ | traceless vs full | $\varepsilon_{\rm phys}$ | error vs exact | $\Delta\|\mathbf u\|$ | $\Delta\|\mathbf c\|_G$ | $\Delta\|\mathbf c\|_W$ | Δ trace |
|---|---|---|---|---|---|---|---|---|---|
| uniform 12², p=4 | commuting | 4.1e−16 | 2.4e−16 | 4.9e−16 | 1.03e−3 | −2.7e−14 | −2.4e−14 | −2.97 % | −3.4e−13 |
| uniform 12², p=4 | non-commuting | 3.9e−16 | 2.0e−16 | 4.6e−16 | 1.05e−3 | −3.1e−14 | −2.7e−14 | −3.95 % | −3.9e−13 |
| refined anisotropic (hanging faces) | commuting | 3.8e−16 | 2.1e−16 | 4.3e−16 | 5.04e−3 | −1.5e−14 | −1.7e−14 | −2.97 % | −1.6e−13 |
| refined anisotropic | non-commuting | 4.6e−16 | 1.9e−16 | 4.9e−16 | 5.54e−3 | −3.0e−14 | −2.8e−14 | −3.95 % | −3.1e−13 |

Non-physical $\mathcal V_2$ data (physical + vacuum + two-coherence): $G$-norm and every block $G$-norm conserved to
$5.5\times10^{-14}$; $\|\mathbf c\|_W$ range 0.958–1.000; $\|D_G\mathbf c-\mathbf u\|\le6\times10^{-16}$ while
$\|D_W\mathbf c-\mathbf u\|=6.5\times10^{-2}$; $D_G$ is convention-independent ($1.8\times10^{-14}$), $D_W$ is not ($3.8$–$6.1\times10^{-3}$);
the vacuum amplitude equals an independent scalar DG propagation to $2.4\times10^{-15}$.
Spatial convergence (4 fields, vs projected exact): $p=3$: $3.0\times10^{-2}\to2.4\times10^{-5}$ (h = 2 → 0.25); $p=2$: $1.1\times10^{-1}\to5.6\times10^{-5}$;
$p$ = 1…7 at 8² cells: $1.2\times10^{-1}\to2.7\times10^{-5}$.

### Level II (full composition; runs `S20261113-02_G09G_L2_*_v2`)

Model: $M=\omega=\hbar=1$, $h(R)=c_1R\,\mathbb 1+(gR+\epsilon)\sigma_z+\Delta\sigma_x$, $V_b=R^2/2$, $(c_1,g,\epsilon,\Delta)=(0.3,0.6,0.2,0.4)$;
coherent state $(R_0,P_0)=(1,0.5)$ on diabat 0; $T=2\pi$; box $[-8,8)^2$. Reference: exact quantum dynamics
(harmonic-oscillator basis, 100 functions per state; basis change to 140 alters coefficients by $5\times10^{-15}$),
partial Wigner transform by quadrature (matches the analytic $t=0$ Wigner function to $4.5\times10^{-15}$ and the
populations from $\psi$ to $2.5\times10^{-14}$). Population of diabat 0: 1 → 0.566 ($t=\pi$) → 0.634 ($T$).

![Temporal convergence](G09G_figures/g09g_time.png)

*Figure 1.* Error of the split propagators against the unsplit semi-discrete solution. Left: resolved mesh (32 cells,
$p=5$, $n_R=48$). Right: under-resolved mesh (32 cells, $p=4$, $n_R=64$). Strang A and Strang B overlap (B is 1.6–1.8 %
larger). Dotted: spatial error against the exact quantum solution.

| mesh | scheme | errors for $n$ = 16…256 (Yoshida 8…128) | observed orders | Richardson est. / true |
|---|---|---|---|---|
| resolved | Lie | 1.79e−1 … 9.74e−3 | 1.16, 1.03, 1.00, 1.00 | 1.950e−2 / 1.948e−2 |
| resolved | Strang A | 8.28e−2, 2.02e−2, 5.03e−3, 1.25e−3, 3.14e−4 | 2.03, 2.01, 2.00, 2.00 | 1.255e−3 / 1.255e−3 |
| resolved | Strang B | 8.42e−2, 2.06e−2, 5.12e−3, 1.28e−3, 3.19e−4 | 2.03, 2.01, 2.00, 2.00 | 1.278e−3 / 1.277e−3 |
| resolved | Yoshida-4 | 3.28e−1, 1.95e−2, 1.20e−3, 7.52e−5, 5.49e−6 | 4.08, 4.02, 4.00, 3.78 | 7.52e−5 / 7.52e−5 |
| under-resolved | Strang A | 8.29e−2, 2.04e−2, 5.43e−3, 1.80e−3, 4.82e−4 | 2.03, 1.91, 1.59, 1.90 | 2.05e−3 / 1.80e−3 |
| under-resolved | Yoshida-4 | 3.29e−1, 1.97e−2, 2.73e−3, 2.26e−3, 1.83e−3 | 4.06, 2.85, 0.27, 0.31 | 2.42e−3 / 2.26e−3 |

All runs: $|\Delta\|\mathbf u\||\le2.5\times10^{-13}$, trace drift $\le2.4\times10^{-13}$.

![Spatial convergence](G09G_figures/g09g_space.png)

*Figure 2.* Spatial convergence against the exact quantum solution (unsplit propagation).

11 vs 4 fields (Strang A, 64 steps, both conventions): $\|\mathbf c-B_u\mathbf u\|/\|\mathbf c\|\le1.2\times10^{-14}$, traceless vs full
$\le1.3\times10^{-14}$, $\varepsilon_{\rm phys}\le5.1\times10^{-15}$, $G$-norm drift $3.7\times10^{-14}$, $\|\mathbf c\|_W$ range 0.962–0.998, unsplit
Chebyshev $2.3\times10^{-13}$; wall time 11/4 = 3.05.

Adaptivity (Yoshida-4, 64 steps, adapt every 2 steps; 4 fields):

| tol$_r$ | buffer | mean $P$ dofs | error vs quantum | uniform mesh | $P$ dofs | error |
|---|---|---|---|---|---|---|
| 2e−6 | 1 | 69 | 4.77e−3 | 24 cells, p=3 | 96 | 1.80e−3 |
| 2e−7 | 1 | 111 | 2.18e−3 | 32 cells, p=3 | 128 | 9.27e−4 |
| 2e−8 | 1 | 228 | 1.52e−3 | 48 cells, p=4 | 240 | 8.08e−5 |
| 2e−7 | 0 | 135 | 5.20e−3 | 32 cells, p=4 | 160 | 2.20e−3 |
| 2e−7 | 2 | 123 | 1.67e−3 | 16 cells, p=3 | 64 | 6.30e−2 |

Structure: the 11-field adaptive run with the $G$-metric indicator follows the same mesh sequence as the 4-field run and
agrees with it to $2.4\times10^{-14}$; $\varepsilon_{\rm phys}=1.2\times10^{-14}$; trace change $4.5\times10^{-14}$; norm² change $-5.82\times10^{-11}$ =
−ledger. Efficiency: at equal dof counts the uniform meshes were more accurate. A plausible cause — wave reflection
and dispersion at abrupt resolution changes in a non-dissipative central-flux discretization, and the reactive
(one-adaptation-late) refinement — is an untested hypothesis.

### Level III (2-D conical intersection, 4-D phase space) — plan, not run

Model: $h=\kappa R_x\sigma_z+\lambda R_y\sigma_x$, $V_b=\tfrac12M\omega^2(R_x^2+R_y^2)$, $M=\omega=\hbar=1$, $\kappa=1$, $\lambda=0.8$; coherent
state at $(R_x,R_y)=(2,0)$, $P=0$, on the $\sigma_z=+1$ diabat (minimum at $R_x=-\kappa$, so the packet crosses the
intersection twice per period); $T=2\pi$; box $[-8,8)^2$ in $R$ and $P$, periodic with negligible edge mass verified by
enlargement. Because $H$ is quadratic with linear coupling, the QCLE is exact and a 2-D Schrödinger solution is an
independent reference; with an anharmonic $V_b$ the QCLE-vs-quantum difference must be reported separately from
numerical error. Resource estimate from Level II: a resolved per-field grid ($48^2$ Fourier × $(32\cdot6)^2$ DG) has
$8.5\times10^7$ dofs (2.7 GB per 4-field state); a coarse grid ($32^2\times80^2$, $6.6\times10^6$ dofs per field, 210 MB per state)
needs $6.6\times10^6$ small exponentials per distinct sub-step (≈ 25 s on the VM) and ≈ 128 steps, i.e. ≈ 1 h per run —
about 30× the 120 s limit. Requirements: 8–16 cores, 16–32 GB, 1–3 h per converged run, checkpointing; acceptance:
$\varepsilon_{\rm phys}\le10^{-12}$, trace drift $\le10^{-11}$, norm drift $\le10^{-10}$, population/coherence error vs quantum
$\le10^{-3}$ with demonstrated $h$, $p$, $\Delta t$ convergence.

### Level IV (PBME leakage vs observables) — plan, not run

Deterministic PBME hierarchy by order truncation ($K=2,4,6,8$: 11, 46, 130, 295 fields; $W$-skew, hence stable — Theorem
2c) on the Level II grids ($\le2.7\times10^6$ dofs, 22 MB). The truncated PBME force spectrum grows with $K$, so the unsplit
Chebyshev degree ($\propto T\Lambda_K$) reaches ~$10^4$ matvecs (~$10^3$ s on the VM at $K=8$): feasible only with
checkpointed chunks ≤ 120 s, or for $K\le4$ directly. Protocol: (i) convergence in $K$ against trajectory PBME (submitted
`pbme.py`) within sampling error; (ii) PBME vs exact (= QCLE) populations; (iii) correlation of $\|(I-\mathcal P_2)\mathbf c\|_G(t)$
with the population error, reported without asserting universality (the manuscript already found $D_4$ non-quantitative).

---

## 8. Evaluation against the specification's criteria

* **Mathematical innovation.** The closure theorem is the manuscript's. New here: explicit assumptions, Theorem 2
  (metric structure), Theorem 3 (blocks), the readout and convention results, the PBME truncation stability. No new
  finite-dimensional *algorithm* follows from them for the QCLE.
* **Structural reliability.** Yes — exactly, and for a structural reason (Kronecker form), under propagation and adaptivity;
  but the conventional 4-field solver has the same reliability trivially.
* **Physical usefulness.** Same observables as the 4-field solver; no capability beyond it was demonstrated.
* **Practicality.** Implementable; 1D-bath runs take ≤ 82 s on the VM; 2-D baths exceed the resource limits (Level III plan).
* **Computational efficiency.** 11 fields ≈ 3× the cost of 4 for identical results; adaptivity did not beat uniform meshes
  in the test.

---

## 9. Algorithm specification (as validated; physical sector, with the 11-field lift as an option)

**A. Inputs.** $h(R)$ Hermitian $N\times N$ (here N = 2), $V_b(R)$, $M$, $\hbar$; initial $\rho_W(R,P,0)$ (or a $\mathcal V_K$ mapping
density); box $[-L_R,L_R)^d\times[-L_P,L_P)^d$, periodic; tolerances: Chebyshev tol (1e−13), adaptivity tol$_r$, tol$_c$,
buffer, $p_{\min},p_{\max}$, dof cap, $h_{\min}$; time step or scheme.
**B. State.** $\mathbf u\in\mathbb R^{4\times n_R\times n_P}$ ($u_0$ trace, $(u_x,u_y,u_z)$ Bloch), orthonormal DG coefficients in $P$ at
each $R$-node; optional lift $\mathbf y=L_G^{\sf T}(I\otimes B_u)\mathbf u\in\mathbb R^{11\times n_R\times n_P}$ ($G$-orthonormal). Readouts:
$\rho_W=\tfrac12(u_0\mathbb 1+\mathbf u\cdot\boldsymbol\sigma)$; from coefficients use $D_G$, not $D_W$, unless data are physical.
**C. Operators.** $L_{\rm stream}=-\tfrac1MD_R\otimes X_P$; $L_{\rm rot}={\rm diag}_i\,\Omega(R_i)$; $L_{\rm force}={\rm diag}_i\sum_jG_j(R_i)\otimes S_{P_j}$
(lift: $L_G^{\sf T}\mathsf R_HL_G^{-\sf T}$, $L_G^{\sf T}\mathsf G_{H,j}L_G^{-\sf T}$).
**D. Adaptivity.** Common 1-D (or tensor) $P$-mesh; indicator $t_K=\sum_{\rm fields,nodes}(\text{top Legendre mode})^2$ with a
pulled-back metric; flag $t_K>{\rm tol}_r\sum_K\|\mathbf u_K\|^2$ plus a buffer layer; p-raise / h-split at $p_{\max}$ / p-lower /
sibling merge; transfer $T$ = exact $L^2$ projection, same for all fields; ledger += $\|\mathbf u\|^2-\|T\mathbf u\|^2$.
**E. Propagator.** Strang A (or Yoshida-4) with exact sub-flows; reference/alternative: unsplit Chebyshev–Bessel with
$z=\tau\Lambda\le200$ per substep, $\Lambda=\max|k|\max|P_{\rm node}|/M+\max_i(\|\Omega_i\|+\|G_i\|\max|\mu|)$, degree from the certified tail.
**F. Observables.** Populations $\tfrac12\int(u_0\pm u_z)$, coherences $\tfrac12\int(u_x\mp iu_y)$, nuclear densities
$\int u_0\,dP$, $\int u_0\,dR$; diagnostics: trace, $\|\mathbf u\|$ (or $\|\mathbf c\|_G$), ledger, $\varepsilon_{\rm phys}$ (lift), Richardson estimate.
**G. Pseudocode.**
```
precompute nodes/weights (Golub-Welsch) per cell, D_R symbol k (Nyquist 0), S_P = V diag(i mu) V^H
for each R_i, k: E_RF[i,k] = exp(tau (Omega_i + i mu_k G_i))       # 4x4 (or 11x11 in G-coordinates), via eigh
u = Pi_h rho_W(0)                                                   # L2 projection per node
for n = 1..N_steps:
    if n % n_adapt == 0:
        t = tails(u, metric); mesh' = decide(t, tol_r, tol_c, buffer, caps)
        if mesh' != mesh: T = L2_transfer(mesh, mesh'); u = T u (all fields); ledger += |u|^2 - |T u|^2; rebuild S_P, V, E_RF
    u = STREAM(u, dt/2)          # nodal transform Q, FFT in R, multiply exp(-i dt/2 k P_node / M), inverse
    u = RF(u, dt)                # u V^*, per (i,k) E_RF[i,k] @, back with V   (real GEMMs)
    u = STREAM(u, dt/2)
    record trace, norm, observables
```
Cost per step: stream $O(Fn_Pn_R\log n_R+Fn_Rn_P(p+1))$; RF $O(Fn_Rn_P^2)$ with dense $V$ ($O(Fn_Rn_P\log n_c\,(p+1))$ possible with
FFT over cells on uniform meshes) + $O(n_Rn_PF^2)$; precompute $O(n_Rn_PF^3)$ per sub-step size and mesh; memory
$O(n_Rn_PF^2)$ complex. $F=4$ fields, or 11 for the lift.
**H. Verification tests.** Intertwining and $\varepsilon_{\rm phys}$ (lift) at roundoff; trace and norm drift at roundoff;
temporal order on a resolved mesh vs unsplit Chebyshev; spatial convergence vs an exact solution (Fourier reference at
frozen $R$; quantum reference for quadratic models); transfer isometry and ledger; counterexamples must fail
(componentwise transfer, order-split force, mixed convention).

---

## 10. Execution record

Runs (VM `claude`, Linux, Python 3.10.12, numpy 2.2.6, scipy 1.15.3, sympy 1.14.0; 2 threads; `timeout 120`):
`S20261113-02_g09f_regression_before` (4 passed), `_G09G_algebra` (12.3 s), `_G09G_L1_{equiv,conv,nonphys,transfer}`
(14.0, 10.2, 2.9, 3.3 s), `_G09G_L2_{ref,timeR}` (v1; 7.2, 118.6 s), `_G09G_L2_timeU` (v1; **killed**: the bridge call hosting
it reached its own 178 s limit; manifest state RUNNING, preserved), `_G09G_L2_{ref,timeR,timeU,spaceP,spaceR,equiv,adapt}_v2`
(7.6, 63.8, 59.4, 50.4, 58.9, 51.2, 82.0 s; peak RSS ≤ 248 MB), `_G09G_tables` (4.2 s), `_g09f_regression_after` (4 passed).
`g09g_level2.py` v2 replaces complex GEMMs/einsum by real GEMMs/batched matmul (≈ 5× faster in the VM); v1 and v2
timeR results agree to $6\times10^{-9}$ relative in the error values (~$3\times10^{-14}$ absolute); v1 is kept in
`session_records/superseded/`. Destination hashes were verified after every transfer; staged copies of all evidence files
were verified against the VM manifests. The newest mtime under `../src` was unchanged (1794514519.98) and no file under
`../src` is newer than the runbook. `workflow.py init` not executed; lock patch not applied.

---

## 11. Classification

**Proven mathematics.** Theorem 1 (closure, all $K$, $N$, $d$, both conventions; assumptions isolated); PBME raising
structure; Theorem 2 (G-skewness on every $\mathcal V_K$; W-norm non-conservation incl. physical sector; bound $\kappa^{1/2}$;
PBME skew in both metrics; order truncation = W-Galerkin); Theorem 3 (excitation blocks; $G$-orthogonal invariant
complements; $D_G$ commutes with the dynamics; G-projection of initial data commutes with the dynamics); P1–P8.
**Validated numerical results.** Exact-rational closure check; code-matrix intertwining (both conventions); metric and block
structure; Level I equivalence/convergence/non-physical/transfer results; Level II temporal and spatial convergence,
equivalence, conservation and adaptivity against an exact quantum reference (VM, hashed).
**Proposed but untested.** Reflection/dispersion at hp-resolution jumps as the cause of the adaptive inefficiency; split
(skew-symmetrized) forms for jointly refined $R$–$P$ meshes; FFT-over-cells eigenbasis transforms; the Level III protocol;
the Level IV protocol and any usefulness of PBME-leakage diagnostics; the general $\mathcal B_{nm}$ block decomposition
beyond $\mathcal V_2^{\rm even}$ (proven, numerically checked only there).
**Potentially novel contributions** (to the extent we know; literature status not established): coefficient-space
statements of Theorems 2–3 and their consequences for $W$-based diagnostics ($\varepsilon_{\rm phys}$, $D_W$), the trace
convention's action on the vacuum/coherence blocks, the vacuum leak of the full-convention PBME inside $\mathcal V_2$, and
the W-skewness of the order-truncated PBME hierarchy. These are theory-level remarks, modest, and largely corollaries of
excitation-number conservation and Kelly et al.'s commuting projector.
**Previously established numerical techniques.** Strang/Yoshida splitting with exact sub-flows (the manuscript's SI S6
already uses the stream ∣ electronic+force Strang split), central-flux DG (skew, conservative), Chebyshev–Bessel propagation
with certified tails (G06), hp-adaptivity with $L^2$ transfer and modal-tail indicators (G07), Fourier collocation,
Golub–Welsch nodal diagonalization, Arnoldi/Krylov exponentials, adaptive QCLE propagation (Horenko et al. 2004).

---

## 12. Recommendation for the JCP revision and decision

1. Keep the Gaussian–Hermite closure theorem as the primary contribution; state its hypotheses explicitly (Hermitian $h$
   for the rotation; consistent $\partial\mathbb H$ in force and excess term; any $K$, $N$, $d$; both trace conventions).
2. Present direct coefficient propagation only as verification of closure, as the submitted text already does ("we do not
   propose the coefficient equations as a faster route"). Do not present CPAHP as a new algorithm; if a numerical method
   is described, describe the conventional four-field solver (Strang with exact sub-flows) and say that its Hermite lift is
   an exact linear change of variables.
3. Optional, if the researcher wants a strengthened theory section: a short remark that the coefficient generator is skew
   in the Hilbert–Schmidt metric on every $\mathcal V_K$ (not in $W$), that $\mathcal V_K$ splits into invariant excitation blocks,
   and that the physical readout should be the $G$-orthogonal one for non-physical data. These are corollaries and must be
   labelled as such. (No manuscript change has been made.)
4. The deterministic PBME hierarchy (stable by Theorem 2c) is the only Hermite-specific numerical direction with a
   possible capability beyond the 4-field solver; it is a separate question and is not started (G10 not started).

**Decision: C — No sufficient new algorithmic contribution.** CPAHP is the conventional adaptive DG–Strang QCLE solver
expressed in Hermite coordinates; its structure preservation is automatic and its lift costs ≈ 3× more. Preserve the
closure theorem as the primary contribution and keep the conventional four-field strategy for numerical results. The
G09-F-C7 NO-GO stands unchanged.

---

### References (verified bibliographic data)

* G.-Y. Kim (H. Kim), A. Nassimi, R. Kapral, "Quantum–classical Liouville dynamics in the mapping basis", J. Chem. Phys. **129**, 084102 (2008).
* A. Nassimi, S. Bonella, R. Kapral, "Analysis of the quantum–classical Liouville equation in the mapping basis", J. Chem. Phys. **133**, 134115 (2010), doi:10.1063/1.3480018.
* A. Kelly, R. van Zon, J. Schofield, R. Kapral, "Mapping quantum–classical Liouville equation: projectors and trajectories", J. Chem. Phys. **136**, 084101 (2012), doi:10.1063/1.3685420.
* I. Horenko, M. Weiser, B. Schmidt, C. Schütte, "Fully adaptive propagation of the quantum–classical Liouville equation", J. Chem. Phys. **120**, 8913 (2004), doi:10.1063/1.1691015.
* I. M. Gamba, M. P. Gualdani, R. W. Sharp, "An adaptable discontinuous Galerkin scheme for the Wigner–Fokker–Planck equation", Commun. Math. Sci. **7**, 635 (2009).

Generated tables: `runs/S20261113-02_G09G_tables/g09g_tables.md` (T1–T7). Figures: `G09G_figures/` (copies of the run outputs).
