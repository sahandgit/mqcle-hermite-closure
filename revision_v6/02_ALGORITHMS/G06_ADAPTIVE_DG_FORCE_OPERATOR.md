# G06 — Adaptive skew-adjoint DG operator for the combined frozen-R force step

**Status (2026-11-12): G06 PASSED (11/11 checks, 12/12 tests) on the user's workstation.** The machine is the Cowork Linux VM on the Intel N95 host, with 2 cores and about 3 GB of RAM. See the provenance note at the end.
**Scope:** the force substep at frozen $R$ only. There is no drift, no electronic rotation, no mode switching, no time-dependent refinement and no full-QCLE claim.

Code: `08_CODE/hgcp/`. Tests: `08_CODE/tests_g06/test_g06.py`. Evidence: `runs/S20261112-01_G06_evidence/g06_evidence.json`. The JSON records the SHA-256 of every `hgcp` module and of the three submitted source files used.

---

## 1. Problem and notation

At frozen $R$ the force substep for the Pauli coordinates $u=(u_0,u_x,u_y,u_z)$ of $\rho_W$ is

$$\partial_t u=\sum_{j=1}^{2}G_j\,\partial_{P_j}u,\qquad
G_j=(\partial_jV_b)I_4+\begin{pmatrix}0&\mathbf f_j^T\\ \mathbf f_j&0\end{pmatrix}=G_j^T,\qquad \mathbf f_j=\partial_{R_j}\mathbf b .$$

Here $G_j$ does not depend on $P$, and in general $[G_x,G_y]\neq0$. The momentum box carries an adaptive quadtree whose leaves $K$ have individual degrees $p_K$. The mesh may be h- and p-nonconforming, with no 2:1 balance assumed. Each leaf carries the orthonormal tensor Legendre basis $\psi_{ab}=\psi_a(P_x)\psi_b(P_y)$, so the mass matrix is $M=I$ (verified by quadrature to $1.6\times10^{-15}$).

## 2. Scheme

The scheme is a central-flux DG weak form (dossier Eq. 10):

$$(\partial_t u,v)_K=-(G_ju,\partial_jv)_K+\langle G_n\{u\},v^-\rangle_{\partial K},\qquad \{u\}=\tfrac12(u^-+u^+).$$

**Factorization.** Because $G_j$ is independent of $P$, the form factorizes as $B(u,v)=\sum_j G_j\otimes b_j(u,v)$, with the scalar forms

$$b_j(u,v)=-\sum_K(u,\partial_jv)_K+\sum_{F}\int_F n_j[v]\{u\},\qquad [v]=v^--v^+ .$$

Hence $S=\sum_jG_j\otimes S_j$ and $L_h=(I_4\otimes M)^{-1}S$. The scalar matrices $S_j$ depend only on the mesh, never on $R$. A new $R$ costs only a $4\times4$ contraction per unknown, and $R$-dependence never enters the momentum stencil.

**Mortar segments.** Every face integral runs over the positive-length intersection of two neighbouring edges, or of an edge with the box boundary. On a segment both traces are single polynomials of degrees $p^\pm$. Gauss–Legendre with $\max(p^-,p^+)+1$ points is therefore exact, and no projection or interpolation between traces is ever made.

**Boundary.** At the box boundary the exterior state is zero, $\{u\}=u^-/2$; periodic identification is also available.

**Exactness in floating point.** The reference derivative matrix is used in closed form, $D_{ac}=2s_as_c$ for $c<a$ with $a-c$ odd (otherwise 0), where $s_a=\sqrt{(2a+1)/2}$. Integration by parts, $D+D^T=rr^T-ll^T$, then holds bit for bit.

## 3. Results that are proved, each with its numerical verification

**Theorem 1 (skew-adjointness on any h/p-nonconforming mesh).** If volume and segment integrals are exact, then $b_j(u,v)+b_j(v,u)=0$ for all broken polynomials. Hence $S_j^T=-S_j$, $S^T=-S$ and $L_h^TM_h+M_hL_h=0$.

*Proof.* The volume terms sum to $-\sum_K\int_{\partial K}n_juv$. On each segment, $[v]\{u\}+[u]\{v\}=u^-v^--u^+v^+$, which cancels them exactly. At a zero-exterior segment the face term $n_ju^-v^-$ cancels the volume remainder. $\square$

*Verified:*
- On seven meshes the largest relative $\|S+S^T\|/\|S\|$ is $3.3\times10^{-15}$. The meshes cover uniform; 2:1 and 4:1 hanging faces; $p=1..4$ mixed degrees; mixed h/p; periodic; and anisotropic boxes.
- In a random non-orthonormal basis, where $M'=T^TT$ and $\mathrm{cond}\,M'\le118$, the $L^TM+ML$ residual is $8\times10^{-16}$.
- **Exact sympy assembly** of $b_x,b_y$ on a hand-specified 5-leaf mesh with h/p nonconformity uses face lists written independently of `mesh.faces()`. $S+S^T$ vanishes to 60 digits, and the numerical matrix agrees to $3.6\times10^{-15}$ on entries of order 7.7.
- **Negative control:** integrating hanging segments with the coarse edge's Gauss rule gives a relative skew residual of 0.20–0.81, so the defect is detected.
- **Consistency:** global quadratics are differentiated exactly on interior leaves, to $4.6\times10^{-15}$.

**Theorem 2 (Galerkin restriction).** Suppose the leaf set has finest level $L$ and maximal degree $p_{\max}$, and let $V_f$ be the uniform space at level $L$ and degree $p_{\max}$. Then $V_a\subset V_f$, and with the exact injection $P$ ($P^TP=I$):

$$S_j^{(a)}=P^TS_j^{(f)}P .$$

On fine faces interior to an adaptive leaf the jumps vanish, so $b_j^{(f)}=b_j^{(a)}$ on $V_a$.

*Verified* on five nonconforming meshes, including periodic and 4:1:
- the residual is $\le1.5\times10^{-15}$ and $P^TP-I\le3.1\times10^{-15}$;
- $R=P^T$, the $L^2$ projection, preserves every leaf integral, so the trace mode survives DG coarsening.

This is an independent check of every hanging and p-nonconforming segment, because the uniform operator is conforming.

**Corollary 3 (certified spectral bound).** Let $\rho(p)=\sup_\theta\|\hat S(\theta)\|_2$ be the 1D uniform central-flux symbol on the reference element. It is computed on 4096 angles plus a Lipschitz remainder $\|r\|\|l\|\,\pi/4096$, giving $\rho=0.50,\,2.00,\,4.04,\,6.64,\,9.84$ for $p=0..4$. Theorem 2 and the principal-submatrix argument give $\|S_j\|_2\le\sigma_j=2\rho(p_{\max})/h_j^{\min}$ for every adaptive mesh. Writing $\Gamma=F^TF=\sum_r\gamma_rw_rw_r^T$:

$$\|L_h\|_2\le\Lambda=\sum_j|a_j|\sigma_j+\Big(\sum_r\gamma_r\big(\textstyle\sum_j|w_{rj}|\sigma_j\big)^2\Big)^{1/2}.$$

*Measured tightness* $\Lambda/\|L_h\|_2$, with the bound never violated:
- uniform meshes: 1.005–1.10;
- adaptive meshes: 1.10–1.57;
- for comparison, the entrywise $\infty$-norm bound gives 1.8–3.1.

The Chebyshev degree drops accordingly, for example 19 vs 22 and 16 vs 20 at tolerance $10^{-13}$.

**Proposition 4 (patch independence and graph locality).** A leaf's diagonal block $-(\partial_jv,u)_K+\tfrac12\int_{\partial K}n_jvu$ does not depend on its neighbours. The principal submatrix of $S$ on any leaf set therefore equals the operator assembled on that set alone with zero exterior. A degree-$m$ polynomial in $L_h$ needs only the $m$-hop halo of the input support.

*Verified* on a 124-leaf, 3-level, $p=1..3$ mesh with 52 hanging segments:
- patch vs global polynomial difference is **0.0** for $m=2,4,6$;
- the independent patch assembly matches the principal submatrix to $1.1\times10^{-14}$;
- a halo of $m-1$ fails, with relative errors $3.4\times10^{-3}$, $1.3\times10^{-5}$ and $1.9\times10^{-8}$.

**Proposition 5 (trace).**
- *Balance law:* $\tfrac{d}{dt}\int u_0=t(L_hu)=\tfrac12\sum_{\text{bdry}}\int n\cdot(Gu)_0$. Verified to $3.1\times10^{-15}$ relative. The zero-exterior closure transmits half the physical flux, which is energy-neutral but not transparent.
- *Periodic case:* $L_h^T w_{\rm tr}=0$ to $3\times10^{-16}$.
- *Chebyshev:* if the $m$-hop halo stays inside the box, $t(W_mv)=(1-2\sum_{\text{even }l>m}J_l(z))\,t(v)$. This is predicted to $\le10^{-17}$. Replacing $J_0$ by $1-2\sum_{\text{even }2\le l\le m}J_l$ conserves trace to $1.4\times10^{-17}$, at a cost of at most $2\delta_m$.

**Proposition 6 (physical Hermite sector).** The submitted $G_{H,j}$ and $R_H$ (`src/mqcle/hermite`, imported read-only) satisfy $G_{H,j}B_u=B_uG_j$ and $R_HB_u=B_u\Omega$ in both trace conventions, with error $\le4.4\times10^{-16}$. Because $S_j$ is scalar, $L^{(11)}(B_u\otimes I)=(B_u\otimes I)L^{(4)}$.

*Verified:* discrete intertwining $1.9\times10^{-16}$. After a degree-24 propagation of the lifted 11-mode state, the residual $\|(I-BD)c\|_W/\|c\|_W$ is $1.4\times10^{-16}$, and the readout matches the 4-component result to $2.4\times10^{-16}$.

*Also:* $B_u^TWB_u=\mathrm{diag}(3,2,2,2)$. The manuscript's coefficient norm is therefore a weighted, *non-conserved* norm on the sector; the conserved norm is $\int\mathrm{Tr}\rho_W^2$.

**Chebyshev action, real arithmetic.** Let $X=L_h/\Lambda$ (skew) and $C_l=i^lT_l(-iX)$. Then $C_{l+1}=2XC_l+C_{l-1}$ with $C_0=I$ and $C_1=X$, and $W_m=J_0I+2\sum_{l\le m}J_lC_l$, with $\|e^{\tau L}-W_m\|\le\delta_m=2\sum_{l>m}|J_l|$ as certified in V6. No complex arithmetic is used.

*Verified* in 18 cases (3 meshes × $\tau\in\{0.004,0.02,-0.013\}$ × tolerance $\{10^{-8},10^{-13}\}$) against dense `expm`, `eigh` and `expm_multiply`. The ratio error/certified tail is $\le0.77$ in every case.

**Why the joint operator is needed.** On the same mesh, directional Lie and Strang splitting of $G_x\partial_x+G_y\partial_y$ have one-step errors of $4.0\times10^{-2}$ and $3.5\times10^{-3}$ at $\tau=0.02$, with observed local orders 1.99 and 3.00 and $\|[L_x,L_y]\|=961$. The combined Chebyshev operator is exact to the certified tail.

## 4. Spatial accuracy against the continuum (force kernel only)

The exact continuum solution comes from the Fourier multiplier. Its projection onto any leaf is closed-form, via $\int_{-1}^1P_ae^{iw\xi}=2i^aj_a(w)$. The setup:
- reference grid $N=1024$ on $[-4,4]^2$; halving to $N=512$ changes the reference by $1.2\times10^{-7}$ for the bump and $3\times10^{-16}$ for the Gaussian;
- DG box $[-1.5,1.5]^2$, $\tau=0.08$, $\kappa=1$, $\lambda=0.8$;
- compact bump identical to the V6 prototype;
- runs `S20261112-01_G06_conv_*`.

| method | unknowns (4 comps, in box) | rel. $L^2$ error | Chebyshev degree | work proxy (flops) |
|---|---:|---:|---:|---:|
| CD (V6 prototype) N=128 | 9 216 | $2.99\times10^{-2}$ (reproduces CL-05) | 15 | $8.3\times10^{5}$ |
| CD N=256 | 36 864 | $7.67\times10^{-3}$ | 21 | $4.6\times10^{6}$ |
| CD N=512 | 147 456 | $1.93\times10^{-3}$ | 29 | $2.6\times10^{7}$ |
| CD N=1024 | 589 824 | $4.83\times10^{-4}$ | 43 | $1.5\times10^{8}$ |
| DG p=3, h=0.25 | 9 216 | $7.39\times10^{-3}$ | 22 | $2.7\times10^{7}$ |
| DG p=3, h=0.125 | 36 864 | $7.34\times10^{-4}$ | 32 | $1.6\times10^{8}$ |
| DG p=4, h=0.125 | 57 600 | $1.56\times10^{-4}$ | 40 | $4.8\times10^{8}$ |
| DG p=4, h=0.0625 | 230 400 | $9.50\times10^{-6}$ | 61 | $3.0\times10^{9}$ |
| **DG hp-adaptive** (p=4 inside $\|P\|_\infty\le0.75$, p=2 outside) | 21 312 | $1.56\times10^{-4}$ | 40 | $1.45\times10^{8}$ |

**Findings, stated as measured:**
1. **Per unknown, DG with $p=3,4$ is 4–50× more accurate than central differences.** For $p=2$ the gain is about 1.3× near $2\times10^4$ unknowns and about 5× near $8\times10^4$.
2. **Per unit of work** (generic CSR application; a crude proxy), **central differences are cheaper above roughly $2$–$7\times10^{-4}$ error** on uniform meshes, by up to 6× at $7\times10^{-3}$. Central differences converge as $h^2$ (ratios 3.6, 3.9, 4.0, 4.0). At equal work ($1.5\times10^8$), hp-adaptive DG gives $1.6\times10^{-4}$ against $4.8\times10^{-4}$ for central differences. At $10^{-5}$, DG p=4 needs about 6× less work than central differences extrapolated as $h^2$.
3. **The hp-adaptive mesh matches uniform p=4 accuracy with 2.7× fewer unknowns.** This is trivial for compact support (the outer leaves stay empty). For the Gaussian with generic forces the adaptive mesh costs a factor of 1.3 in error ($1.25\times10^{-4}$ vs $9.6\times10^{-5}$).
4. **Central-flux DG loses one order for odd $p$.** Observed rates are about 1 for $p=1$ and about 3 for $p=3$; for even $p$, 3.3–4.1 for $p=2$ and 4–5 for $p=4$. Recommendation: use even $p$ in the wave mode.
5. **The p-enrichment estimator $\|u_{p+1}-u_p\|$ has effectivity 0.75–1.28** over 27 cases on three problems, including generic noncommuting forces with all Pauli components and $\partial V_b\ne0$. It is a usable but **uncertified** spatial indicator for G07.
6. **The left-half-refined mesh**, whose interface passes through the solution, shows no interface pathology. Its error ($6.4\times10^{-3}$) lies between the coarse ($7.4\times10^{-3}$) and fine ($7.3\times10^{-4}$) uniform errors.

![G06 convergence](../runs/S20261112-01_G06_figure_r2/g06_convergence_bump_CI.png)

## 5. What G06 does *not* establish

- **No certified a posteriori bound on spatial error.** The error is measured by refinement or estimated by p-enrichment.
- **No automatic halo enlargement.** Boundary contact is only reported, as `halo_touches_boundary`.
- **No coefficient thresholding with certified omitted energy.** This belongs to G07/G10.
- **No 4D $(R,P)$ discretization.** Inside a 4D cell $G_j(R)$ varies with $R$. Skew-symmetry survives if the same $R$-quadrature is used for a term and its transpose, but this is not yet built or tested.
- **No drift, rotation, splitting, translation mode or switching.**
- **Runtime numbers are single-threaded Python/SciPy on a 2-core VM.** They are implementation-dependent and kernel-only.

## 6. Provenance

| run id | content |
|---|---|
| `S20261112-01_repro_pytest` | 18/18 V6 algebra tests |
| `S20261112-01_repro_test_local_wave` | sparse-expm test, run in a copy; identical to recorded values |
| `S20261112-01_repro_proto_N128` | N=128 prototype; all metrics reproduced |
| `S20261112-01_G06_pytest` | 12/12 G06 tests (67 s) |
| `S20261112-01_G06_evidence` | `g06_evidence.json`, 11/11 checks (72 s, peak RSS 260 MB) |
| `S20261112-01_G06_conv_bumpCI_DG`, `_bumpCI_CD`, `_gaussCI`, `_gaussGeneric_DG` | convergence data |
| `S20261112-01_G06_figure` | FAILED (stale plot script committed); kept for the audit trail |
| `S20261112-01_G06_figure_r2` | figure |

Each run directory has a `manifest.json` with command, host, exit code, wall time, peak child RSS and SHA-256 of inputs and outputs. The runs were made with `06_LOCAL_EXECUTION/run_logged.py`, because `workflow.py launch` requires host registration that is still pending.
