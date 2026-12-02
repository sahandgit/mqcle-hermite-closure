# G09-H — Closure-corrected trajectory methods (HCCT) and the invariant-block alternative: theory, novelty, proof of concept, decision

**Session:** S20261114-01 (agent, Claude). **Gate:** G09 (G09-H registered here). **G09-F-C7 NO-GO and G09-G Decision C
preserved.** G10 not started. The manuscript, the submitted code and the verified G06–G09 implementations were not
modified; only new files were added (`08_CODE/hgcp/g09h_fiber.py`, `08_CODE/scripts/g09h_{algebra,frozen,lvc,tables,gproj}.py`).
All numerical evidence was produced in the Cowork Linux VM `claude` on the user's workstation (not native Windows) through
`06_LOCAL_EXECUTION/run_logged.py`, 2 threads, `timeout 120` per experiment; longest experiment 33.0 s, peak RSS ≤ 723 MB;
20 runs, every output hash verified on the VM and again after staging (Sec. 13). The newest mtime under `../src` was
1794514519.98 before and after; no bytecode was written into the submitted package.

**Classification: NO-GO.** The exact Gaussian–Hermite cancellation does create one new exact operation — an exact
*Zeno product representation* of the mapping QCLE by PBME flows interleaved with fiber projections onto
$\mathcal V_2$, completed by a nilpotent vacuum correction — and it yields new, verified structural results about PBME.
But every way of turning that operation into a trajectory method either (i) carries signed weights whose second moment
grows by a factor ≥ 1.80 (theoretical minimum; ×5.7–12 measured) per projection while the projection count needed for
a fixed accuracy grows like $\eta^2$ ($\eta=|\Delta f|t/\sigma_P$, ≈ 5–60 in realistic models), or (ii) aggregates the
fibers on a nuclear phase-space mesh, at which point it is a semi-Lagrangian/particle-in-cell solver of the subsystem
QCLE (G09-G Decision C again), or (iii) is a perturbative expansion in the excess term whose required order grows
linearly in $\eta$. The per-trajectory forms coincide in mechanism with known re-sampling ("jump") schemes (JFBTS, jump
PLDM/spin-PLDM, iterative linearized propagation) and momentum-shift corrections (SSTP/TBQC); the exact corrections
cannot be realized by any measure-preserving independent-trajectory dynamics (Proposition 4), consistent with the
entangled-trajectory result of Kelly *et al.* (2012). The closure therefore does not convert into a practical new
algorithm; it converts into an exact *diagnosis* of PBME.

---

## 0. Summary of findings

| # | Finding | Status |
|---|---|---|
| H1 | Operator identity behind the closure: $z_iz_j-\delta_{ij}=a^\dagger_ia^\dagger_j+\mathsf T_{ij}$ on Hermite polynomials; exact force $\mathsf G=\partial V_b+\tfrac14\partial\mathbb H{:}\mathsf T$ never raises; PBME force $\mathsf G^A=\mathsf G+\mathsf U$, $\mathsf U=\tfrac14\partial\mathbb H{:}a^\dagger a^\dagger$; $C=L-A=-\sum_\alpha\mathsf U_\alpha\partial_{P_\alpha}$ is pure raising by two. $(I-\mathcal P_K)L\mathcal P_K=0$, $(I-\mathcal P_K)A\mathcal P_K=(I-\mathcal P_K)\mathsf U\mathcal P_K\partial_P\neq0$. | Proven; verified exactly (0.0) for $K=2..6$ (T1) |
| H2 | Metrics: $A$ is skew in the Hermite metric $W$ and in $L^2(dz)$; $L$ is skew in the Hilbert–Schmidt metric $G$ on every $\mathcal V_K$ but not in $W$ (defect 0.06–0.43). | Proven; verified |
| H3 | **Zeno representation (Theorem 2):** $\lim_n(\mathcal P_2e^{(t/n)A}\mathcal P_2)^n=e^{t(L|_{\mathcal V_2}+\mathcal P_2\mathsf U\mathcal P_2\partial_P)}$ and $\lim_n[\mathcal P_2e^{(t/n)A}\mathcal P_2(I-\tfrac tn\mathcal P_2\mathsf U\mathcal P_2\partial_P)]^n=e^{tL}|_{\mathcal V_2}$. | Proven in finite dimensions; continuum under (H1)–(H3); verified, order → 1 (0.97) |
| H4 | **In-sector defect (Theorem 3):** in the traceless convention the Zeno generator keeps the physical sector and replaces the boost $G_\alpha=(a+t)I+\begin{pmatrix}0&\mathbf f^{\sf T}\\\mathbf f&0\end{pmatrix}$ by $G'_\alpha=(a+t)I+\begin{pmatrix}0&\mathbf f^{\sf T}\\\tfrac32\mathbf f&0\end{pmatrix}$ — forced by $W$-symmetry and $B_u^{\sf T}WB_u={\rm diag}(3,2,2,2)$. Consequences: at $t=0^+$ the state-dependent part of PBME's force on an initially occupied diabat is $\tfrac54$ of the exact one, an empty diabat acquires a momentum dipole $\tfrac14 f$, and the Zeno limit is the QCLE with $\mathbf f\to\sqrt{3/2}\,\mathbf f$ in $\tilde u=D^{1/2}u$. | Proven; $\kappa=0.500000000000$ (spread $10^{-16}$) |
| H5 | **$W$-skew obstruction (Prop. 4):** no measure-preserving independent-trajectory flow, followed by $W$-projection, reproduces $L$; a $G$-orthogonal projection does not either ($-\tfrac12\mathbf f$ defect, other entries 0.24–1.39, sector leak ≥ 0.094). | Proven; verified |
| H6 | Per-trajectory projection is unbiased but costs a second-moment factor ≥ $\|K(z,\cdot)\phi\|_{L^1}^2$ per projection: average 4.79 ($\mathcal V_2$) / 1.80 (physical); plain re-sampling 11 / 4 (stationary average), measured growth ×12.0 / ×5.7. | Proven (bounds); measured |
| H7 | Deterministic Zeno products converge as $O(\eta^2/n)$: frozen-$R$, $\varepsilon=0.5$ ($\eta=7.2$): PBME rel. $L^2$ error of $\rho_{22}(\mathbf P)$ 1.02 → ZPC$_{256}$ 0.10; $\varepsilon=0.25$ ($\eta=14.4$): 1.02 → 0.27. Without the correction the Zeno limit is *worse* than PBME ($\rho_{22}$: 1.09–2.89 vs 1.02–1.35). | Validated (exact Fourier reference) |
| H8 | Systematic correction expansion in $C$: orders needed for 1 % grow linearly, ≈ $2.7\eta_k$ (1, 2, 4, 7, 11 orders at $\eta_k$ = 0.5–4). | Validated |
| H9 | Noncommuting obstruction: exact frozen-$R$ momentum densities have $L^1$ norm growing as $\varepsilon^{-0.62}$ (commuting control $\varepsilon^{-0.05}$) with negative mass up to 3.40; PBME stays at 0.859 + (0.34–0.38) for every $\varepsilon$. | Validated; Peral–Miyachi exponent $(d-1)/2=\tfrac12$ asymptotically |
| H10 | 1-D avoided crossing (exact quantum = QCLE): removing leakage (Zeno limit) cuts the momentum-marginal error of PBME from 0.47 to 0.14 ($\rho_{11}$, $t=T$) but leaves the population error unchanged (0.069 → 0.070); per-trajectory ZP standard error 0.005 → 0.019 → 0.19 → 2.2 → 3.5×10³ for 0, 1, 3, 7, 15 projections ($4\times10^5$ trajectories). | Validated |

---

## 1. Deliverable 1 — the computational opportunity created by exact Hermite cancellation

### 1.1 Representation, pairing, metrics and domains (verified independently)

Submitted convention: mapping variables $z=\sqrt{2/\hbar}\,(r_1..r_N,p_1..p_N)\in\mathbb R^{2N}$,
$\rho_W(X,z)=q(X,z)\,\phi(z)$, $\phi=(2\pi)^{-N}e^{-|z|^2/2}$ (the oscillator vacuum), $q=\sum_{\mathbf n}c_{\mathbf n}(X)\,{\rm He}_{\mathbf n}(z)$,
$X=(R,P)\in\mathbb R^{2d}$. $\mathcal V_K$ = polynomials of total order ≤ K times $\phi$; $\mathcal P_K$ = Hermite truncation.

* **Inner products.** $W={\rm diag}(\mathbf n!)$: $\langle\rho,\rho'\rangle_W=\int\rho\rho'\phi^{-1}dz\,dX=\sum\mathbf n!\,c_{\mathbf n}c'_{\mathbf n}$, i.e.
  $L^2(\phi\,dz)$ for $q$; $\mathcal P_K$ is the $W$-orthogonal projector. The Hilbert–Schmidt metric of G09-G is
  $G_{\mathbf m\mathbf n}\propto\int\phi^2{\rm He}_{\mathbf m}{\rm He}_{\mathbf n}dz$, i.e. the plain $L^2(dz)$ inner product of $\rho_W$.
* **Observable pairing.** $\langle O,\rho\rangle=\int O\rho\,dz\,dX=\sum_{\mathbf n}o_{\mathbf n}\,\mathbf n!\,c_{\mathbf n}$ for
  $O=\sum o_{\mathbf n}{\rm He}_{\mathbf n}$; the pairing adjoint of a coefficient matrix $X$ is $W^{-1}X^{\sf T}W$. In function space
  $A^\dagger=-A$, $C^\dagger=-C$, $L^\dagger=-L$ with respect to Lebesgue measure (odd-order operators with coefficients
  independent of the differentiated variables). Physical observables are Weyl symbols of number-conserving mapping
  operators (order ≤ 2): $|\lambda\rangle\langle\lambda|\mapsto\tfrac14({\rm He}_2(z_\lambda)+{\rm He}_2(z_{N+\lambda}))$.
* **Boundary conditions.** Decay at infinity in $X$ (periodic boxes in the numerics, with edge mass monitored), Gaussian
  decay in $z$ built into $\mathcal V_K$; integration by parts produces no boundary terms on $\mathcal V_K\otimes\mathcal S(\mathbb R^{2d})$.
* **Domain facts used below.** (D1) The PBME flow conserves Lebesgue measure and $|z|$ (frozen-$R$ rotation is in
  $SO(2N)$), so $e^{tA}$ is unitary in **both** $L^2_W$ and $L^2(dz\,dX)$. (D2) $L$ maps $\mathcal V_K\otimes\mathcal S$ into itself for
  every $K$ and is skew in $G$ there; it is not $W$-skew (T1, column "G exact W-sym defect": 0.064–0.432).
  (D3) On observables $L^\dagger$ maps order $d$ to orders $\{d,d+2\}$ (adjoint of no-raising), so
  $\mathcal P_K^*e^{tL^\dagger}\mathcal P_K^*=e^{t\mathcal P_K^*L^\dagger\mathcal P_K^*}$: truncating physical observables at order 2 is exact;
  $A^\dagger$ has no such property.

### 1.2 Theorem 1 (exact cancellation in operator form)

With $a^\dagger_i=z_i-\partial_i$ (raising on Hermite polynomials), $\partial_i$ (lowering) and
$\mathsf T^{ij}=a^\dagger_i\partial_j+a^\dagger_j\partial_i+\partial_i\partial_j$ (the submitted `hermite_T_matrices`):
$$
L=-\tfrac PM\!\cdot\!\nabla_R+\mathsf R+\sum_\alpha\mathsf G_\alpha\partial_{P_\alpha},\qquad
\mathsf G_\alpha=\partial_\alpha V_b+\tfrac14\sum_{ij}\partial_\alpha\mathbb H_{ij}\mathsf T^{ij},
$$
$$
A=-\tfrac PM\!\cdot\!\nabla_R+\mathsf R+\sum_\alpha\mathsf G^A_\alpha\partial_{P_\alpha},\qquad
\mathsf G^A_\alpha=\partial_\alpha V_b+\tfrac14\sum_{ij}\partial_\alpha\mathbb H_{ij}(z_iz_j-\delta_{ij})=\mathsf G_\alpha+\mathsf U_\alpha,
\quad \mathsf U_\alpha=\tfrac14\sum_{ij}\partial_\alpha\mathbb H_{ij}a^\dagger_ia^\dagger_j ,
$$
so $C=L-A=-\sum_\alpha\mathsf U_\alpha\partial_{P_\alpha}$. The whole content of the closure is the polynomial identity
$z_iz_j-\delta_{ij}=a^\dagger_ia^\dagger_j+\mathsf T_{ij}$: the excess term removes exactly the doubly-raising part of the
PBME force, so $(I-\mathcal P_K)L\mathcal P_K=0$ for every $K$, while $(I-\mathcal P_K)A\mathcal P_K=(I-\mathcal P_K)\sum_\alpha\mathsf U_\alpha\mathcal P_K\,\partial_{P_\alpha}$
(raising from orders $K-1,K$ to $K+1,K+2$). **Verification (run `G09H_algebra`, T1):** the identity, the absence of
raising in $L$ and the equality "raising part of $A$ = $\mathsf U$" hold with error exactly 0.0 for $K=2,\dots,6$
(15–210 modes, generic complex $h$, trace parts present); $\|(I-\mathcal P_K)A\mathcal P_K\|$ = 1.6–13.9 at the random bath point.

### 1.3 Physical sector versus larger invariant spaces

Physical sector (4) ⊂ number-conserving sector (vacuum ⊕ single excitation, 5) ⊂ $\mathcal V_2^{\rm even}$ (11) ⊂ $\mathcal V_K$:
$L$ leaves all of them invariant, PBME none. In the traceless convention the Zeno generator (Sec. 1.4) leaves the
physical sector invariant (leak $3.3\times10^{-16}$); in the full convention it leaks into the vacuum/coherence blocks
(≥ 0.028). The larger $\mathcal V_K$ ($K\ge4$) are invariant under $L$ but carry nothing for physical data; Zeno projection
onto $\mathcal V_K$ with $K\ge4$ retains the PBME leakage up to order $K$ and interpolates between the $\mathcal V_2$-Zeno limit
($K=2$) and PBME ($K\to\infty$).

### 1.4 Theorem 2 (Zeno representation of the exact MQCLE by projected PBME)

Let $P=\mathcal P_2$ and $C_{2\leftarrow0}=P C P=-\sum_\alpha P\mathsf U_\alpha P\,\partial_{P_\alpha}$ (it maps the vacuum coefficient to
order 2 and is nilpotent on $\mathcal V_2$). Then

1. $PAP=L|_{\mathcal V_2}-C_{2\leftarrow0}$ (from H1: $PLP=LP$ and $PCP=C_{2\leftarrow0}$).
2. **Finite dimensions** (any finite nuclear discretization, or a fixed Fourier wavevector at frozen $R$):
   $(Pe^{\tau A}P)^n\to e^{tPAP}P$ and $[Pe^{\tau A}P\,(I+\tau C_{2\leftarrow0})]^n\to e^{tL}P$, $\tau=t/n$, with error $O(t^2/n)$.
   *Proof.* $Pe^{\tau A}P=P+\tau PAP+O(\tau^2)$, $(I+\tau C_{2\leftarrow0})=e^{\tau C_{2\leftarrow0}}$ exactly (nilpotency), then the
   Lie product formula. ∎
3. **Continuum.** Under (H1) $e^{tA}$ unitary on $L^2_W$ [proved, D1], (H2) the closure of $PAP$ on
   $\mathcal V_2\otimes C_c^\infty$ generates a contraction group [hypothesis; $PAP$ is a $W$-skew first-order symmetric hyperbolic
   system with smooth coefficients], Chernoff's product formula with $F(\tau)=Pe^{\tau A}P$ (contractions, $F'(0)=PAP$
   on the core) gives statement 2 strongly. For the corrected product the factor $I+\tau C_{2\leftarrow0}$ is unbounded and
   stability (H3) is a hypothesis; it is supported numerically (observed order 0.97, Sec. 8).
4. **Local defect.** $Pe^{\tau A}P-e^{\tau PAP}=\tfrac{\tau^2}{2}PA(I-P)AP+O(\tau^3)$ with
   $PA(I-P)AP=\sum_{\alpha\beta}P\mathsf G^A_\alpha(I-P)\mathsf U_\beta P\,\partial_{P_\alpha}\partial_{P_\beta}$: the leakage error is a matrix-valued
   second derivative in momentum, so the global Zeno bias scales as $t\tau|\Delta f|^2/\sigma_P^2=\eta^2/n$.

The operation that becomes possible is therefore precise: **PBME trajectories plus fiber projection onto $\mathcal V_2$ plus
a nilpotent vacuum correction represent the exact MQCLE exactly in the limit $n\to\infty$.** This is closure-dependent
(it uses $(I-\mathcal P_2)L\mathcal P_2=0$ and the explicit raising structure) and is not a change of basis.

### 1.5 Theorem 3 (the in-sector defect: PBME is the $W$-symmetric shadow of the $G$-symmetric QCLE)

In the traceless convention, on the physical sector in $u=(u_0,\mathbf u)$, $\rho_W=\tfrac12(u_0I+\mathbf u\cdot\boldsymbol\sigma)$:
$$
PAP|_{\rm phys}=\Omega+\sum_\alpha G'_\alpha\partial_{P_\alpha},\qquad
G'_\alpha=(a_\alpha+t_\alpha)I+\begin{pmatrix}0&\mathbf f_\alpha^{\sf T}\\ \tfrac32\mathbf f_\alpha&0\end{pmatrix},
\qquad
L|_{\rm phys}:\ G_\alpha=(a_\alpha+t_\alpha)I+\begin{pmatrix}0&\mathbf f_\alpha^{\sf T}\\ \mathbf f_\alpha&0\end{pmatrix}.
$$
*Proof.* The defect $P\mathsf U_\alpha P$ acts only on the vacuum coefficient and, with $\partial\mathbb H$ traceless, produces the
symbol of a traceless physical operator, so $G'_\alpha-G_\alpha$ is nonzero only in the $(\mathbf u,u_0)$ block: $G'_\alpha=G_\alpha+\kappa\,
\mathbf f_\alpha e_0^{\sf T}$. $PAP$ is $W$-skew (D1 and $W$-orthogonality of $P$), so $DG'_\alpha$ is symmetric with
$D=B_u^{\sf T}WB_u={\rm diag}(3,2,2,2)$; symmetry of the $(0,\mathbf u)$ entries gives $3\mathbf f=2(1+\kappa)\mathbf f$, i.e. $\kappa=\tfrac12$. ∎
**Verified:** $\kappa=0.500000000000$ with spread $1.1\times10^{-16}$ over six random bath points (run `G09H_algebra`);
$D={\rm diag}(3,2,2,2)$ exactly (run `G09H_lvc_zeno`).

Consequences (exact):
* PBME and its Zeno shadow agree to first order in time ($Pe^{\tau A}P=P+\tau PAP+O(\tau^2)$). For an initially occupied
  diabat 1 and $\mathbf f_\alpha=f\hat z$: $\tfrac{d}{dt}\langle P_\alpha\rangle_{11}=-(a+t+\tfrac54f)$ instead of $-(a+t+f)$, and the
  empty diabat acquires a momentum dipole $\tfrac{d}{dt}\int P_\alpha\rho_{22}=+\tfrac14f$ (exact: 0). (Independently re-derived from
  Gaussian moments of the PBME weight $|z_1|^2-1$.)
* In $\tilde u=D^{1/2}u$ the Zeno limit is the ordinary QCLE with $\mathbf f\to\sqrt{3/2}\,\mathbf f$: branching speeds
  $a\pm\sqrt{3/2}|\mathbf f|$ instead of $a\pm|\mathbf f|$ (visible as the enlarged cone in Fig. 2).
* The instantaneous action of the excess term on physical observables (Nassimi–Bonella–Kapral's "excess coupling
  term" as seen in the physical sector) is exactly $C_{2\leftarrow0}$; this separates PBME's error into an in-sector part (the $\tfrac32$ boost) and a leakage part (orders ≥ 4
  flowing back through $\mathsf G^A$).

### 1.6 Proposition 4 ($W$-skew obstruction)

Let $A'$ generate any flow on $(R,P,z)$ that preserves $\phi(z)\,dz\,dR\,dP$ (any Hamiltonian mapping dynamics with any force
law that conserves $|z|$). Then $PA'P$ is $W$-skew. If $PA'P=L$ on the physical sector, $L|_{\rm phys}$ would be $W$-skew,
i.e. $DG_\alpha$ symmetric, i.e. $3\mathbf f_\alpha=2\mathbf f_\alpha$ — false whenever the forces are state dependent. ∎ Hence an exact
correction of independent trajectories through fiber projection requires an operation that is **not** a measure-preserving
flow: signed derivative events, density-dependent (entangled) dynamics, or aggregation. Projecting in the
Hilbert–Schmidt metric instead does not help: the $G$-Zeno generator has the opposite defect $-\tfrac12\mathbf f$ in the
$(\mathbf u,u_0)$ block, further defects of size 0.24–1.39, and leaks out of the physical sector (≥ 0.094) (run `G09H_gproj`;
independent of the ambient truncation, max difference 0.0 for $K=4,6,8$).

### 1.7 Variation-of-constants identities and the exact error equation

$e^{tL}-e^{tA}=\int_0^te^{(t-s)L}Ce^{sA}ds=\int_0^te^{(t-s)A}Ce^{sL}ds$ and
$\Delta\langle O(t)\rangle=\int_0^t\langle e^{(t-s)L^\dagger}O,Ce^{sA}\rho_0\rangle ds$ (pairing of Sec. 1.1) — verified on a truncated
frozen-$R$ fiber (130 modes) to $5.6\times10^{-15}$ (both orderings) and $1.7\times10^{-15}$ (pairing). For physical data the
second ordering and the closure give $\Delta\rho(t)=\int_0^te^{(t-s)A}C\,e^{sL}\rho_0\,ds$ with $e^{sL}\rho_0\in\mathcal V_2$, so a
physical observable needs only the order-≤4 Hermite projection of $O\circ\Phi^{\rm PBME}_{t-s}$ (because $C^\dagger$ lowers by
two): $\Delta\langle O\rangle=\int_0^t\langle P_2C^\dagger P_4(O\circ\Phi_{t-s}),e^{sL}\rho_0\rangle ds$. Equivalently, for $\delta=\rho-\rho^A$:
$\delta_{>2}=-\rho^A_{>2}$ and $\partial_t\delta_{\le2}=L_{\le2}\delta_{\le2}-C_{2\leftarrow0}\rho^A_0+\mathsf G^A_{2\leftarrow4}\partial_P\rho^A_4$ — the PBME error
is driven only by the vacuum raising and by the order-4 Hermite moment of the PBME ensemble. Closing either form still
requires $e^{sL}$ or $e^{(t-s)L^\dagger}$, i.e. the subsystem QCLE; a Duhamel identity is not by itself an algorithm.

---

## 2. Deliverable 2 — Candidate A: Hermite-closure-corrected trajectories (HCCT)

Each mechanism suggested in the specification follows from the operator equations above.

**M1 — signed trajectory weights (per-trajectory projection).** A trajectory $(X,z,w)$ is the fiber $w\,\delta_z$; its
$W$-projection is $w\,K(z,\cdot)\phi$ with $K(z,z')={\rm He}(z')^{\sf T}K_m{\rm He}(z)$, $K_m={\rm diag}(1/\mathbf n!)$ ($\mathcal V_2$) or
$P_{\rm phys}{\rm diag}(1/\mathbf n!)$ (physical). Re-sampling $z'\sim\phi$ with weight $w\,K(z,z')$:
*Lemma A1 (unbiasedness).* $E_{z'}[f(z')K(z,z')]=(\mathcal P^*f)(z)$ for every test function $f$; by the tower property the
re-sampled ensemble is an unbiased estimator of $(Pe^{\tau A}P)^{n}$ (verified: max $z$-score 2.98 over 30 estimates, T5).
*Lemma A2 (variance).* For plain re-sampling $E[w'^2\mid z]=w^2K(z,z)$ with $E_\phi K(z,z)={\rm rank}$ (11 or 4); for **any**
single-sample unbiased scheme $E[w'^2\mid z]\ge w^2\|K(z,\cdot)\phi\|_{L^1}^2$ (Cauchy–Schwarz), with averages 4.79 and 1.80
(T1). Factors compound along the path: the measured second moment grows ×12.0 ($\mathcal V_2$) and ×5.7 (physical) per
projection (heavy tails; the sample second moments at ≥ 7 projections are lower bounds). For comparison the PBME initial
weight itself costs a factor $E q^2=5$ (min 2.03).

**M2 — sparse/matrix-valued Hermite coefficients carried by trajectories.** A trajectory carrying the exact closed fiber
$c\in\mathcal V_2$ (11 numbers, or $u\in\mathbb R^4$) cannot move with one force when $\sum_\alpha k_\alpha\mathsf G_\alpha\not\propto I$; exact
transport splits along its eigenvectors (the "moving channels" of G09), and for noncommuting directions the splitting is
wave-like (Sec. 2.4). No new mechanism was found; excluded by the specification.

**M3 — localized correction events.** The nilpotent factor $I+\tau C_{2\leftarrow0}$ adds $-\tau\sum_\alpha P\mathsf U_\alpha P\,\partial_{P_\alpha}$
of the vacuum coefficient. For a trajectory, $\partial_P\delta_{P_k}\approx(\delta_{P_k-h}-\delta_{P_k+h})/(2h)$: a signed child pair at
$P_k\pm he_\alpha$ with weight $\pm\tau c_0/(2h)$ and order-2 fiber $P\mathsf U_\alpha Pe_0$. Bias $O(h^2)$, variance per event
$\propto(\tau|\mathbf f|/h)^2$ (or $\propto\tau/h^2$ per unit time with Russian-roulette spawning). This is the momentum-shift
mechanism of SSTP/TBQC and the pair creation of signed-particle Wigner Monte Carlo.

**M4 — weak-form propagation with controlled Hermite residual.** Depositing trajectory fibers on a nuclear mesh (PIC) or
tracing PBME characteristics backward from mesh nodes with Gauss–Hermite fiber cubature (semi-Lagrangian) makes the
projection deterministic and the Hermite residual zero by construction; Theorem 2(2) then applies to the discretization.
The result is a mesh solver of the 11-field (equivalently 4-field) system on a $2d$-dimensional phase-space mesh — the
subsystem QCLE in the sense of G09-G Decision C.

**M5 — observable-directed corrections.** The Dyson/Picard series in $C$ around PBME needs, at first order, only the
order-≤4 fiber projection of the PBME-propagated observable (Sec. 1.7). Its convergence was measured directly (T6): the
order needed for 1 % grows ≈ $2.7\eta_k$; every additional order is one more nested correction event (factor $N_q$ in
cost or $\kappa$ in variance), so the cost is exponential in $\eta$.

### 2.1 Stochastic estimator: expectation and variance (ZPC-S)

Expectation: unbiased for the $n$-segment product (Lemma A1); the product approximates $e^{tL}$ with bias
$b(n)\approx c_b\eta^2/n$ (Theorem 2(4)). Variance: $\ge\sigma_0^2\,\bar\kappa^{\,n-1}/N$ with $\bar\kappa\ge1.80$ (physical, ideal importance
sampling) and $5.7$ (plain), plus the M3 event variance. For relative accuracy $\delta$: $n\approx c_b\eta^2/\delta$ and
$N\approx\sigma_0^2\bar\kappa^{\,c_b\eta^2/\delta}/\delta^2$.

### 2.2 Deterministic forms: approximation and convergence

On any finite discretization the ZPC product converges as $O(1/n)$ (Theorem 2); observed orders 0.89, 0.94, 0.97 for
$n$ = 128→256→512→1024 (noncommuting) and 0.83, 0.91, 0.95 (commuting) at sample wavevectors (T2); momentum-resolved
errors in Sec. 8. The asymptotic regime starts only at $n\gtrsim\eta_k$ (pre-asymptotic orders 0.1–0.4 for $n\le32$).

### 2.3 Noncommuting-force obstruction (specification §4)

*Proposition 5.* At frozen $R$ with $\Omega=0$ and $G_\alpha=a_\alpha I+A(\mathbf f_\alpha)$, $\mathbf f_1\nparallel\mathbf f_2$, the solution is
$\hat u(\mathbf k,t)=e^{it\mathbf a\cdot\mathbf k}[\Pi_0+\Pi_+e^{it|F^{\sf T}\mathbf k|}+\Pi_-e^{-it|F^{\sf T}\mathbf k|}]\hat u_0$, $F=[\mathbf f_1\,\mathbf f_2]$: half-wave groups on
$\mathbb R^2$, which are unbounded on $L^1$; on data of momentum width $\varepsilon$ their $L^1\to L^1$ norm grows like
$(t/\varepsilon)^{1/2}$ (Peral; Miyachi: exponent $(d-1)/2$). A signed-particle representation that converges to $u(t)$
needs total absolute weight $\ge\|u(t)\|_{L^1}$; PBME and any fixed-weight independent-trajectory mapping method have
bounded total variation (weights fixed, readout bounded because $|z|$ is conserved). With commuting forces the
propagator is a one-dimensional wave group, bounded on $L^1$. **Measured** (with rotation and tilt, $T=6$, T4/Fig. 3):
$\|\rho_{11}\|_{L^1}+\|\rho_{22}\|_{L^1}$ grows as $\varepsilon^{-0.621}$ for $\varepsilon\in[1/16,1/4]$ (commuting control $\varepsilon^{-0.053}$);
negative mass of $\rho_{11}$ reaches 3.40 at $\varepsilon=1/16$; PBME stays at 0.859 + (0.34–0.38) for every $\varepsilon$. A proposed
finite-trajectory approximation with $m$ correction events has total absolute weight $\lesssim\bar\kappa^{m/2}$; reaching
$\|u\|_{L^1}\sim(t/\varepsilon)^{1/2}$ needs $m\gtrsim\log(t/\varepsilon)/\log\bar\kappa$ events at minimum, while the Zeno bias needs
$m\gtrsim\eta^2$ — the second requirement dominates.

---

## 3. Candidate B — propagation on the Hilbert–Schmidt-orthogonal invariant blocks (rejected)

$\mathcal V_2^{\rm even}$ = vacuum (1) ⊕ physical (4) ⊕ two-coherence (6), $G$-orthogonal and invariant (G09-G F5).
1. *Block diagonalization without large matrices?* Yes: a constant 11×11 $G$-orthogonal change of basis (G09-G).
2. *Low-dimensional analytic propagation?* Yes: each block is a small symmetric hyperbolic system; the physical block is
   the subsystem QCLE.
3. *Observables from selected blocks?* Physical observables depend only on the physical block; for physical data the
   other blocks vanish identically.
4. *Error estimate/diagnostic unavailable to a conventional solver?* Only for PBME: its $W$-content outside the physical
   sector (0.27–0.44, T3) and its order-4 content measure leakage. They are **not** error estimators: the Zeno limit has
   zero block leakage yet rel. $L^2$ errors 1.1–2.9 (T3), because the in-sector defect lives inside the physical block.
5. *Computational advantage?* None: seven extra fields carry no information for physical data (3.05× cost measured in
   G09-G).
Larger $\mathcal V_K$ ($K\ge4$) blocks only re-admit PBME leakage (Sec. 1.3). **Rejected** (no distinct numerical capability).

---

## 4. Deliverable 3 — literature-based novelty comparison

| Mechanism | What was already known | What the Gaussian–Hermite theorem adds | New computational operation? | Provable property | Practical capability |
|---|---|---|---|---|---|
| Physical-space invariance, entangled trajectories | Kelly, van Zon, Schofield, Kapral (2012): the MQCL operator commutes with the physical projector; exact solution needs an ensemble of **entangled** trajectories; PBME admits independent trajectories but does not commute with the projector | Invariance of every $\mathcal V_K$; PBME leakage = pure raising $\mathsf U$; Zeno representation; $\kappa=\tfrac12$ defect; Prop. 4 sharpens "entangled trajectories needed" into a $W$-skew obstruction | No (entangled or aggregated dynamics remain necessary) | Theorems 2–3, Prop. 4 | Diagnosis of PBME, not a solver |
| Excess coupling term | Nassimi, Bonella, Kapral (2010): the neglected term is a fraction of the back reaction; for populations/coherences its effect enters indirectly | Exact form $C=-\tfrac14\partial\mathbb H{:}a^\dagger a^\dagger\partial_P$; its in-sector part is the $\tfrac32$ boost deformation; error = in-sector + order-4 back-flow; $\tfrac54$ initial force | No | Theorem 3, error equation | Quantified error budget (Sec. 8) |
| Re-sampling ("jumps") at intermediate times | JFBTS (Hsieh & Kapral 2013): jumps where the orthogonality approximation is lifted, Monte Carlo sampled, systematically improvable; jump PLDM / spin-PLDM (Mannouch & Richardson 2020); iterative linearized propagation (Dunkel, Bonella, Coker 2008; Huo & Coker 2010); focused sampling (Bonella & Coker 2003) | A closure-defined projection kernel and the exact Zeno limit for PBME | **No** — ZPC-S is a jump/re-sampling scheme with a different kernel | Unbiasedness, variance bound, $O(\eta^2/n)$ bias | Exponential variance in the number of jumps (as in all such schemes) |
| Trajectory branching / Dyson expansions | SSTP (MacKernan, Kapral, Ciccotti 2002) and Trotter surface hopping (MacKernan, Ciccotti, Kapral 2008): Dyson/Trotter terms with momentum shifts, weights and signs, reliable for short times; MASH (Mannouch & Richardson 2023) with a quantum-jump route to the QCLE | The nilpotent correction acts only on the vacuum coefficient; first-order corrections need only order-≤4 fiber data | No — M3 is a momentum-shift event | Orders needed ≈ $2.7\eta$ | Only for $\eta\lesssim1$ |
| Adaptive Gaussian/Dirac QCLE propagation | Horenko, Salzmann, Schmidt, Schütte (2002): surface-hopping Gaussian phase-space packets; Horenko, Weiser, Schmidt, Schütte (2004): fully adaptive Gaussian/Dirac particles with conversion, conical intersections | Fiber closure (each particle's electronic fiber is exactly 4- or 11-dimensional) | No | — | Equivalent to G09-G/G09 channel approaches |
| Subsystem-QCLE grid/DG solvers | Submitted independent grid solver; G09-G CPAHP (Decision C) | — | Aggregated ZPC (M4) is one more such solver | Theorem 2 on the mesh | Curse of dimensionality in $2d$ |
| Signed particles, control variates | Signed-particle Wigner MC and the sign problem (Nedjalkov, Kosina, Selberherr 2004; Sellier 2015); particle annihilation and its curse of dimensionality (Shao & Xiong 2020; Xiong & Shao 2023); $\delta f$ as control variates (Aydemir 1994, as discussed by Hatzky *et al.* 2019) | PBME is a natural control variate, but the correction process needs exact or correlated companion dynamics (Prop. 4) | No | — | Weight growth, annihilation mesh |

Conclusion: no mechanism survives as algorithmically novel; the novel content is the set of structural statements
(Theorems 2–3, Propositions 4–5, the error decomposition).

---

## 5. Deliverable 4 — explicit selection and rejection

| Candidate / mechanism | Verdict | Reason (evidence) |
|---|---|---|
| A-M1 per-trajectory projection | Selected as the trajectory form of the strongest candidate, then **rejected** on feasibility | variance ×5.7–12 per projection (T5, T7), $n\gtrsim\eta^2$ needed (T3); same mechanism as jump schemes |
| A-M2 matrix weights / moving channels | Rejected | noncommuting splitting (Prop. 5); excluded by the specification without a new mechanism |
| A-M3 momentum-dipole events | Rejected as stand-alone; used only inside ZPC | SSTP/TBQC mechanism; variance ∝ $(\tau|\mathbf f|/h)^2$ |
| A-M4 aggregated deterministic ZPC | Rejected on novelty | a mesh solver of the subsystem QCLE (G09-G Decision C) |
| A-M5 correction expansion | Rejected on scope | orders ≈ $2.7\eta$ (T6); perturbative |
| **ZPC (Zeno-projected PBME with nilpotent correction)** | **Strongest candidate; derived completely (Sec. 6); final verdict NO-GO** | exact limit (Theorem 2), but no practical regime (Secs. 8–9) |
| B invariant blocks | Rejected | no distinct numerical capability (Sec. 3) |

---

## 6. Deliverable 5 — the selected algorithm: ZPC, full equations and pseudocode

**State.** Trajectories $\{(R_k,P_k,z_k,w_k)\}_{k=1}^N$; each represents the fiber $w_k\delta_{z_k}$ (q-coefficients
$w_k{\rm He}(z_k)/\mathbf n!$). **Exact target.** $e^{tL}$ on physical data. **Approximation.**
$\mathcal Z_n=[Pe^{\tau A}P(I+\tau C_{2\leftarrow0})]^{n-1}Pe^{\tau A}P$, $\tau=t/n$ (the final projection is free for order-≤2
observables). **Readout.** $\langle O\rangle=\tfrac1N\sum_kw_kO(X_k,z_k)$ with $O$ the Weyl symbol of a physical operator.

```
ALGORITHM ZPC-S (stochastic, per trajectory)
input : h(R), dh(R), V_b(R), mass M; initial physical density u0(R,P) (4 fields) and sampler g(R,P);
        final time t; segments n (tau = t/n); PBME substep dt (tau/dt integer);
        kernel Km = Pphys diag(1/n!) (or diag(1/n!) on V2); dipole spacing h; spawn probability p; N
init  : for k = 1..N: (R_k,P_k) ~ g; z_k ~ N(0, I_2N); w_k = [u0(R_k,P_k)^T B_u^T He(z_k)] / g(R_k,P_k)
for s = 1..n:
    for every trajectory: repeat tau/dt times
        P <- P - dt/2 * grad_R H_m(R, z);  R <- R + dt/2 * P/M
        z <- exp(K(R) dt) z                       # exact frozen-R mapping rotation, K = J Hbar(R)
        R <- R + dt/2 * P/M;  P <- P - dt/2 * grad_R H_m(R, z)
    if s < n:
        for every trajectory k:
            c_k <- w_k * Km He(z_k)               # projected fiber (11 coefficients)
            for every nuclear direction a, with probability p:      # nilpotent in-sector correction
                spawn (R_k, P_k - h e_a, fiber  U_a e0, weight -tau c_k[0] / (2 h p))
                spawn (R_k, P_k + h e_a, fiber  U_a e0, weight +tau c_k[0] / (2 h p))
        for every trajectory and child j (fiber coefficients c_j):
            z' ~ N(0, I_2N);  w_j <- c_j . He(z');  z_j <- z'          # signed re-sampling
output: <O> = mean_j w_j O(R_j, P_j, z_j),  standard error = std_j(w_j O_j)/sqrt(N)
stop  : fixed n; refine n (Richardson indicator Z_n - Z_{n/2}) only while the standard error stays below tolerance
```

```
ALGORITHM ZPC-D (deterministic, aggregated; semi-Lagrangian form)
state : c(X_i) in R^11 on a nuclear phase-space mesh {X_i} (equivalently u in R^4)
step  : for each mesh node X_i and each Gauss-Hermite cubature node (zeta_q, w_q) (exact to order >= 5 in 2N dims):
            (X', zeta') <- PBME characteristic traced backward over tau from (X_i, zeta_q)
            q' <- c(X') . He(zeta')                  # interpolation of c at X'
        c_new(X_i) <- sum_q w_q q' He(zeta_q)/n!
        c_new <- c_new - tau * sum_a U_a D_{P_a} c_new    # nilpotent correction, mesh derivative D_P
```

**Error sources.** (i) Zeno bias $O(\eta^2/n)$ (Theorem 2(4)); (ii) Lie splitting of the correction, $O(\tau)$, absorbed in
(i); (iii) M3 finite difference $O(h^2)$; (iv) PBME integrator $O(dt^2)$; (v) statistics (Sec. 2.1); (vi) for ZPC-D the
mesh interpolation $O(\Delta X^p/\tau)$ and the cubature error. There is **no Hermite-sector error**: the $W$-projection is
exact and the closure guarantees that the exact solution lies in $\mathcal V_2$.

---

## 7. Deliverable 6 — proofs and hypotheses

| Statement | Status |
|---|---|
| Theorem 1 (operator identity, no-raising, PBME raising) | Proven (algebraic); verified exactly |
| Adjoints, pairing, observable truncation (D3), unitarity of $e^{tA}$ in $W$ and $L^2(dz)$ (D1) | Proven |
| Theorem 2, finite-dimensional form (any discretization, any fixed $\mathbf k$) | Proven (Lie product formula) |
| Theorem 2, continuum, uncorrected product | Proven under (H2) (Chernoff) |
| Theorem 2, continuum, corrected product | Hypothesis (H3); numerical evidence: order → 0.97 |
| Theorem 3 ($\kappa=\tfrac12$), its $t=0^+$ corollaries and the $\sqrt{3/2}$ rescaling | Proven; verified to $10^{-16}$ |
| Proposition 4 ($W$-skew obstruction), $G$-projection counterexample | Proven; verified |
| Lemma A1 (unbiasedness), Lemma A2 (variance lower bound) | Proven; verified (z ≤ 2.98) |
| Compounding of the per-projection factor along a path (exponential growth) | Measured, not proven in general (heavy-tailed weights) |
| Proposition 5 (operator-norm growth $(t/\varepsilon)^{1/2}$ for $\Omega=0$) | Proven via Peral–Miyachi; growth for the specific Gaussian data with $\Omega\ne0$ measured (exponent 0.62) |
| Bias constant $c_b\eta^2$ | Derived from the local defect; consistent with T2/T3 |

---

## 8. Deliverable 7 — independent numerical validation

### Level 0 (runs `G09H_algebra`, `G09H_gproj`)
Theorem 1, the metrics, $\kappa$, the kernels and the Duhamel identities: Sec. 1 and T1 of `G09H_figures/g09h_tables.md`.

### Level I — frozen-position two-dimensional model with exact Fourier solution (runs `G09H_frozen_*`)
Frozen point $(x_0,y_0)=(0.3,-0.2)$ of $h=\kappa x\sigma_z+\lambda y\sigma_x$ (+ tilt (0.10, 0.05)), $\kappa=0.6$, $\lambda=0.4$:
$\mathbf b=(\lambda y_0,0,\kappa x_0)$, $\mathbf f_1=(0,0,\kappa)$, $\mathbf f_2=(\lambda,0,0)$ (noncommuting); control $\mathbf f_2=(0,0,\lambda)$ (commuting).
Initial state: diabat 1 times an isotropic momentum Gaussian of width $\varepsilon$; $T=6$. Exact: $\hat u(\mathbf k,t)=e^{t(\Omega+i\sum k_\alpha G_\alpha)}\hat u_0$.
PBME without sampling: $c(\mathbf k,t)=M(\mathbf k,t)c(\mathbf k,0)$ with the closed-form fiber propagator
$M_{\mathbf m\mathbf n}(\mathbf k,\tau)=e^{i\tau\mathbf k\cdot\mathbf s}\det(I-\tfrac i2S_{\mathbf k})^{-1/2}\tfrac1{\mathbf m!}E_\Sigma[{\rm He}_{\mathbf m}(e^{K\tau}z){\rm He}_{\mathbf n}(z)]$ (complex
Gaussian/Wick; $S_{\mathbf k}=\sum k_\alpha\int_0^\tau e^{K^{\sf T}s}D_\alpha e^{Ks}ds$, $\Sigma=(I-\tfrac i2S_{\mathbf k})^{-1}$). ZP$_n=M(\mathbf k,t/n)^n$,
ZPC$_n$ with the factor $I-i\tau\mathbf k\cdot\mathsf U$.

*Validation (T2):* $M(0,t)=e^{tR_H}$ to $1.7\times10^{-16}$; Wick vs an independent sparse Hermite-truncated exponential
($K=10$): $3.9\times10^{-11}$ (noncommuting), $5.8\times10^{-10}$ (commuting); 11-mode lift vs 4-field exact $3.2\times10^{-15}$.

*Accuracy (T3, Fig. 1–2; relative $L^2$ error over the momentum grid, Weyl-symbol readout; integrated populations are
identical for all methods, 0.8588, because $\mathbf k=0$ is exact):*

| method | NC, ε=0.5: ρ11 / ρ22 / ρ12 | NC, ε=0.25: ρ11 / ρ22 | C, ε=0.5: ρ11 / ρ22 | ⟨P₁⟩₁₁ (exact −4.306) |
|---|---|---|---|---|
| PBME | 0.938 / 1.016 / 0.901 | 0.983 / 1.017 | 0.883 / 1.289 | −1.362 |
| Zeno limit (defect only) | 1.195 / 1.094 / 0.739 | 1.553 / 1.310 | 1.170 / 2.015 | −5.232 |
| ZP$_{16}$ (uncorrected) | 0.831 / 0.800 / 0.634 | 0.951 / 0.932 | 0.790 / 1.260 | −4.747 |
| ZP$_{256}$ (uncorrected) | 1.112 / 1.024 / 0.699 | 1.348 / 1.145 | 1.081 / 1.870 | −5.230 |
| ZPC$_{16}$ | 0.693 / 0.647 / 0.538 | 0.895 / 0.899 | 0.640 / 0.355 | −4.210 |
| ZPC$_{64}$ | 0.368 / 0.316 / 0.245 | 0.684 / 0.613 | 0.364 / 0.179 | −4.308 |
| ZPC$_{256}$ | 0.130 / 0.102 / 0.079 | 0.361 / 0.273 | 0.138 / 0.072 | −4.306 |

PBME misses the cone structure almost entirely (Fig. 2); the uncorrected Zeno projection converges to the wrong ($\tfrac32$-boost)
dynamics, with a larger cone; only the corrected product converges, at the slow rate $\eta^2/n$.

*Obstruction (T4, Fig. 3):* Sec. 2.3. *Stochastic realization (T5):* unbiased (max z 2.98); second moment
11 → 303 → 4.5×10⁴ → 6.1×10⁸ → 1.3×10¹³ ($\mathcal V_2$ kernel) for 0, 1, 3, 7, 11 projections with $2\times10^5$ trajectories.
*Correction expansion (T6):* orders 1, 2, 4, 7, 11 for 1 % at $\eta_k$ = 0.5, 1, 2, 3, 4.

### Level II — one-dimensional avoided crossing (runs `G09H_lvc_*`; T7, Fig. 5)
G09-G linear vibronic model ($M=\omega=\hbar=1$; $c_1=0.3$, $g=0.6$, $\epsilon=0.2$, $\Delta=0.4$; coherent state (1, 0.5) on diabat 1;
$T=2\pi$; $\eta\approx gT/\sigma_P=5.3$). The coupling is linear and $V_b$ harmonic, so the exact quantum solution is the
exact QCLE: an independent reference. Eulerian check against it: populations $1.2\times10^{-5}$, coherence
$6.9\times10^{-5}$, momentum marginals $7.3\times10^{-4}$ / $9.9\times10^{-4}$.

| method | trajectories | max pop. error | max SE | ρ11(T/2) | ρ22(T/2) | ρ11(T) | ρ22(T) | ⟨P⟩₁₁(T) (exact −0.050) |
|---|---|---|---|---|---|---|---|---|
| Zeno limit (Eulerian) | — | 0.070 | — | 0.073 | 0.229 | 0.140 | 0.328 | −0.013 |
| PBME | 4×10⁵ | 0.069 | 0.005 | 0.237 | 0.353 | 0.471 | 0.523 | 0.262 |
| ZP, 1 projection | 4×10⁵ | 0.091 | 0.019 | 0.214 | 0.333 | 0.385 | 0.447 | 0.131 |
| ZP, 3 projections | 4×10⁵ | 0.138 | 0.191 | 0.352 | 0.448 | 1.030 | 1.615 | 0.304 |
| ZP, 7 projections | 4×10⁵ | 2.985 | 2.242 | 1.861 | 1.632 | 17.9 | 19.6 | −7.95 |
| ZP, 15 projections | 4×10⁵ | 3.6×10³ | 3.5×10³ | 238 | 211 | 2.1×10⁴ | 4.9×10³ | — |

(Marginal errors are relative $L^2$ on 0.25-wide momentum bins; PBME noise floor 0.024. The ZPC limit is the exact
solution by Theorem 2 and is therefore the Eulerian reference itself.) Error budget: the leakage part of PBME's error
dominates the momentum marginals (0.471 → 0.140 for $\rho_{11}(T)$ when leakage is removed), the in-sector defect
dominates the populations (0.069 vs 0.070) and the state-2 marginal (0.328). The per-trajectory realization cannot
reach either limit: one projection already raises the standard error fourfold and three projections make the marginals
noise-dominated.

**Runtime and memory (manifests):** every experiment 3.3–33.0 s wall, peak RSS 118–723 MB; PBME with $4\times10^5$
trajectories 27.2 s; per-trajectory ZP 27.8–32.7 s at the same trajectory count.

---

## 9. Deliverable 8 — computational scaling and error analysis

| Quantity | ZPC-S (per trajectory) | ZPC-D (aggregated) |
|---|---|---|
| Electronic states $N_s$ | kernel rank $N_s^2$ (physical) or $1+N_s(2N_s+1)$ ($\mathcal V_2$); per-projection cost $O(N\,N_s^3)$; $\bar\kappa$ grows with rank (plain: = rank) | $N_s^2$ fields per mesh node |
| Nuclear DOF $d$ | $\eta_\alpha$ per direction; noncommuting directions add $L^1$ growth $(t/\varepsilon)^{(d-1)/2}$, i.e. total absolute weight and $N\gtrsim(t/\varepsilon)^{d-1}/\delta^2$ | mesh $M^{2d}$ (curse of dimensionality) |
| Trajectories / basis | $N\approx\sigma_0^2\bar\kappa^{\,n}/\delta^2$ | $M^{2d}\times$ cubature nodes ($\ge2N_s$-dimensional rule) |
| Simulation time $t$ | $\eta\propto t\Rightarrow n\propto t^2$, $N\propto\bar\kappa^{\,c t^2}$ | $n\propto t^2$ steps for fixed bias (or a higher-order splitting) |
| Tolerance $\delta$ | $n\approx c_b\eta^2/\delta$, $N\approx\bar\kappa^{\,c_b\eta^2/\delta}/\delta^2$ (exponential in $1/\delta$) | algebraic in $1/\delta$, but $M^{2d}$ |

Realistic $\eta$: 1-D model here 5.3; frozen-$R$ tests 7.2–14.4; Tully-type crossings (force differences
0.02–0.06 a.u., interaction times 400–1000 a.u., $\sigma_P\approx$ 0.5–1) about 10–60; vibronic conical intersections
($\kappa/\omega\sim1$, $\omega t\sim10$–20, $\sigma_P=1/\sqrt2$) about 15–30. With $\bar\kappa\ge1.8$ and $n\gtrsim\eta^2$ the
per-trajectory method is infeasible; the aggregated method is the subsystem-QCLE solver.

---

## 10. Deliverable 9 — plan for the multidimensional conical-intersection benchmark (Reviewer 1)

*(A plan; not executed. It does not depend on the HCCT and is not G10 work unless the researcher opens it.)*
* **Model.** Two-mode linear vibronic conical intersection: $V_b=\tfrac12\sum_j\omega_j^2Q_j^2$,
  $h(Q)=\begin{pmatrix}E_1+\kappa_1Q_x&\lambda Q_y\\\lambda Q_y&E_2+\kappa_2Q_x\end{pmatrix}$ (tuning mode $x$, coupling mode $y$).
  The coupling is linear and the bath harmonic, so the QCLE is exact; $\mathbf f_x\propto(\kappa_1-\kappa_2)\hat z$ and $\mathbf f_y\propto\lambda\hat x$
  are noncommuting (Prop. 5) — the regime where PBME is weakest.
* **References.** Exact quantum dynamics (split-operator FFT on a 128² grid × 2 states, or a 2-D oscillator basis) =
  exact QCLE; partial Wigner transforms by quadrature for momentum-resolved checks.
* **Methods compared.** (1) The validated physical-sector/Hermite solver extended to two nuclear modes (Fourier in $Q$,
  DG in $P$; 4-D phase space, ≈ 48⁴ cells × 4 fields ≈ 170 MB per field), checkpointed in ≤ 120 s segments;
  (2) PBME (and MASH/FSSH as standard baselines if requested); (3) closure diagnostics (physical-frame residual at
  roundoff; PBME leakage and the $\tfrac32$-defect analysis of Theorem 3).
* **Observables.** Diabatic/adiabatic populations, coherences, reduced nuclear densities in $Q$, momentum marginals,
  branching ratios, physical-frame residuals, wall time and memory.
* **Validation ladder.** $\lambda=0$ (commuting; one-dimensional channels) → frozen-$Q$ limit (this report's Level I) →
  full 4-D runs with grid convergence; acceptance: populations within $10^{-3}$ of the exact quantum result, momentum
  marginals reported with convergence evidence.
* **Resource plan.** 2 cores, 2 GB, 120 s per experiment: Strang steps with exact rotation+force sub-flows; restarts from
  hash-verified checkpoints; estimated 10–40 segments per production run.

---

## 11. Evaluation against the specification's success criteria

| Criterion | ZPC (selected) | Evidence |
|---|---|---|
| Mathematical distinction | **Met** — projection + nilpotent correction, not a basis change | Theorem 2 |
| Closure dependence | **Met** — the limit is exact only because $(I-\mathcal P_2)L\mathcal P_2=0$ | Theorems 1–2 |
| Numerical correctness | **Met** — converges to independent references; unbiased stochastic form | T2, T3, T5 |
| Physical usefulness | **Not met** — no affordable $n$ improves PBME materially; uncorrected projection is worse than PBME | T3, T7 |
| Practical feasibility | **Not met** — variance ×5.7–12 per projection with $n\gtrsim\eta^2$; aggregated form needs a $2d$-dimensional mesh | T5, T7, Sec. 9 |
| Novelty | **Not met** for the algorithm (jump/re-sampling, momentum-shift events, mesh solvers); met for the structural results | Sec. 4 |

---

## 12. Classification and Deliverable 10 — recommendation

**NO-GO.** All investigated mechanisms reduce to known QCLE methods (jump/re-sampling schemes, momentum-shift branching,
entangled or aggregated trajectories, mesh solvers of the subsystem QCLE), require a solver as expensive as the
reference, or lack a controllable approximation at affordable cost. The answer to the final research question is
negative for this route: exact cancellation of the Hermite raising terms does not become a practical mechanism that
corrects PBME trajectories; it becomes an exact account of *why* PBME is wrong and of *what* any correction must contain.

Recommendation for the JCP revision (researcher's decision; nothing has been changed in the manuscript):
1. Do not present a closure-derived trajectory algorithm as the numerical innovation.
2. Optionally report, as an analytical consequence of the closure, Theorem 2 (Zeno representation), Theorem 3
   ($\tfrac32$ boost, $\tfrac54$ initial force, $\sqrt{3/2}$ branching speeds) and the measured split of PBME's error into
   in-sector and leakage parts. They are exact, closure-dependent and verified, and they connect the theorem precisely
   to Kelly *et al.* (2012) and Nassimi *et al.* (2010).
3. Answer Reviewer 1's benchmark request with the two-mode conical-intersection plan of Sec. 10, using the validated
   physical-sector solver against exact quantum dynamics, with PBME and the closure diagnostics as comparisons.

---

## 13. Execution record

Runbook `06_LOCAL_EXECUTION/session_records/S20261114-01_RUNBOOK.md` (written before execution; two amendments);
code manifests `S20261114-01_code_manifest.sha256` (10 files), `_amend1` (`g09h_tables.py` header fix),
`_amend2` (`g09h_gproj.py`). All files were verified on the VM by SHA-256 before execution.

| Run (`S20261114-01_G09H_…`) | Wall s | Peak RSS MB | Result |
|---|---|---|---|
| algebra | 16.2 | 224 | PASS |
| frozen_valid | 3.3 | 150 | PASS |
| frozen_zeno_{nc,c}_e{0.5,0.25} | 31.3–31.5 | 287–290 | PASS ×4 |
| frozen_obstruct_{nc,c} | 33.0 / 30.7 | 711 / 723 | PASS ×2 |
| frozen_mc | 12.2 | 175 | PASS |
| frozen_dyson | 12.5 | 244 | PASS |
| lvc_ref / lvc_zeno | 11.4 / 11.2 | 118 | PASS ×2 |
| lvc_pbme | 27.2 | 322 | done |
| lvc_zp{2,4,8,16} | 27.8–32.7 | 328–356 | done |
| tables | 6.0 | 109 | superseded by tables_v2 (header fix only; figures byte-identical) |
| tables_v2 | 5.7 | 109 | done |
| gproj | 15.9 | 182 | PASS |

Verification: 63 output hashes of the first 18 runs checked on the VM after execution (no mismatch; inputs unchanged;
`../src` mtime unchanged; no new `.pyc` under `../src`); every staged result file (27 + 6 + 1) re-checked against its
run manifest in the workspace. Provenance incident: one bridge commit (runbook with Amendment 2) delivered stale
content (the previous version); detected by the destination hash check, corrected by an in-place append on the VM and
re-verified (final runbook SHA-256 `fc11e973…`). No experiment depended on that file. Local dry runs in the cloud
workspace were used only to test the scripts; reported numbers come from the VM runs (they agree with the dry runs to
the printed digits, including the seeded Monte Carlo values).

### References (bibliographic data verified during this session)
* A. Kelly, R. van Zon, J. Schofield, R. Kapral, *J. Chem. Phys.* **136**, 084101 (2012).
* A. Nassimi, S. Bonella, R. Kapral, *J. Chem. Phys.* **133**, 134115 (2010).
* H. Kim, A. Nassimi, R. Kapral, *J. Chem. Phys.* **129**, 084102 (2008).
* C.-Y. Hsieh, R. Kapral, *J. Chem. Phys.* **137**, 22A507 (2012); *J. Chem. Phys.* **138**, 134110 (2013).
* C.-Y. Hsieh, J. Schofield, R. Kapral, *Mol. Phys.* **111**, 3546 (2013).
* D. MacKernan, R. Kapral, G. Ciccotti, *J. Phys.: Condens. Matter* **14**, 9069 (2002).
* D. Mac Kernan, G. Ciccotti, R. Kapral, *J. Phys. Chem. B* **112**, 424 (2008).
* J. R. Mannouch, J. O. Richardson, *J. Chem. Phys.* (2023), doi:10.1063/5.0139734 (MASH); arXiv:2007.05048 (spin-PLDM II).
* J. E. Runeson, J. O. Richardson, *J. Chem. Phys.* **151**, 044119 (2019).
* E. R. Dunkel, S. Bonella, D. F. Coker, *J. Chem. Phys.* **129**, 114106 (2008); P. Huo, D. F. Coker, *J. Chem. Phys.* **133**,
  184108 (2010); **137**, 22A535 (2012); S. Bonella, D. F. Coker, *J. Chem. Phys.* **118**, 4370 (2003).
* A. Donoso, C. C. Martens, *Phys. Rev. Lett.* **87**, 223202 (2001).
* I. Horenko, C. Salzmann, B. Schmidt, C. Schütte, *J. Chem. Phys.* **117**, 11075 (2002); I. Horenko, M. Weiser, B. Schmidt,
  C. Schütte, *J. Chem. Phys.* **120**, 8913 (2004).
* M. Nedjalkov, H. Kosina, S. Selberherr, LNCS **2907**, 178 (2004); J. M. Sellier, *J. Comput. Phys.* **297**, 254 (2015);
  S. Shao, Y. Xiong, *SIAM J. Numer. Anal.* **58**, 2589 (2020); Y. Xiong, S. Shao, *SIAM J. Sci. Comput.* (2023),
  doi:10.1137/22M1498279.
* R. Hatzky *et al.*, *J. Plasma Phys.* (2019), doi:10.1017/S0022377819000096 (on Aydemir 1994, $\delta f$ as control variates).
* P. Exner, T. Ichinose, arXiv:math-ph/0302060; *Ann. Henri Poincaré* (2021), doi:10.1007/s00023-020-01014-z
  (Zeno product formulae); P. R. Chernoff, *J. Funct. Anal.* **2**, 238 (1968) (product formula).
* J. C. Peral, *J. Funct. Anal.* **36**, 114 (1980) ($L^p$ estimates for the wave equation; with Miyachi 1980, exponent $(d-1)|1/p-1/2|$).

Figures: `02_ALGORITHMS/G09H_figures/` — `g09h_frozen_zeno.png` (Fig. 1), `g09h_frozen_maps.png` (Fig. 2),
`g09h_obstruction.png` (Fig. 3), `g09h_cost.png` (Fig. 4), `g09h_lvc.png` (Fig. 5); tables `g09h_tables.md` (T1–T8).
