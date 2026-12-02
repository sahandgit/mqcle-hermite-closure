# G09-O — Closure-corrected trajectories (CCT): derivation, error theorems, sensitivity equations, originality

Session S20261115-03 (v2: sign of the PBME first-order coefficient corrected, runbook Amendment 1; v1 archived
byte-exact as `12_ARCHIVE/S20261115-03_G09O_CCT_DERIVATION_v1.md`). Instruction: `06_LOCAL_EXECUTION/session_records/S20261115-03_G09O_SPEC.md` (verbatim). Written
before any G09-O code. Status of each statement: **[P]** proved here (proof or proof sketch with stated hypotheses),
**[V]** to be verified numerically (runbook gates), **[L]** literature statement (sources in §8).

## 1. Setting (closure convention of the manuscript)

$x=(z,R,P)$, $z=\sqrt2(r,p)\in\mathbb R^{2N}$, $\varphi(z)=(2\pi)^{-N}e^{-|z|^2/2}$, $\mathbb H(R)={\rm blockdiag}(h(R),h(R))$,
$\mathbb J=\begin{pmatrix}0&I\\-I&0\end{pmatrix}$, $H_m=\tfrac{P^2}{2M}+V_b(R)+\tfrac14(z^{\sf T}\mathbb H z-{\rm tr}\,\mathbb H)$. The mapping QCLE for the
mapping density $\tilde\rho=\varphi\,p$ is $\partial_t\tilde\rho=L\tilde\rho$, $L=A+C$:
$$A\rho=-f\cdot\nabla\rho,\quad f=\big(\mathbb J\mathbb H(R)z,\ P/M,\ -\partial_RV_b-\tfrac14(z^{\sf T}\partial_R\mathbb Hz-{\rm tr}\,\partial_R\mathbb H)\big),\qquad
C\rho=-\tfrac14\sum_j(\partial_{R_j}\mathbb H)_{ik}\,\partial_{z_i}\partial_{z_k}\partial_{P_j}\rho .$$
$A$ is the PBME Liouvillian (Poisson bracket, ${\rm div}f=0$ because $\mathbb J\mathbb H$ is antisymmetric); $C$ is the excess
coupling term (Kim–Nassimi–Kapral 2008 in $(r,p)$ variables: $-\tfrac18\partial h(\partial_r\partial_r+\partial_p\partial_p)\partial_P$; with
$\partial_r=\sqrt2\partial_z$ the coefficient is $-\tfrac14$; also G09-H, H1). Observables: $\langle O\rangle(t)=\int O\,\tilde\rho(t)\,dx$ with
$O=\psi(z)B(R,P)$, $\psi$ the W-dual readout of a one-body electronic operator (degree ≤ 2: $\psi_0=\tfrac{|z|^2}{4}-1$ for the
identity, $\psi_z=\tfrac14z^{\sf T}{\rm blockdiag}(\sigma_z,\sigma_z)z$, …). Physical sector: $\varphi V_2\otimes\mathcal S(R,P)$.

## 2. Dyson formulas and the CCT approximation [P]

Variation of constants with the exact propagator on the right (well posed: $e^{sL}\rho_0$ is the exact physical solution,
i.e. the four-field QCLE solution, by the closure theorem):
$$e^{tL}\rho_0=e^{tA}\rho_0+\int_0^te^{(t-s)A}Ce^{sL}\rho_0\,ds
=e^{tA}\rho_0+\underbrace{\int_0^te^{(t-s)A}Ce^{sA}\rho_0\,ds}_{D_1(t)\rho_0}+R_2(t)\rho_0,$$
$$R_2(t)=\int_0^t\!ds\int_0^s\!ds'\;e^{(t-s)A}Ce^{(s-s')A}Ce^{s'L}.$$
**CCT:** $\langle O\rangle_{\rm CCT}(t)=\langle O,e^{tA}\rho_0\rangle+\langle O,D_1(t)\rho_0\rangle$. Exact error:
$E_{\rm CCT}(t)=\langle O,R_2(t)\rho_0\rangle$; PBME error $E_{\rm PBME}(t)=\langle O,(D_1+R_2)\rho_0\rangle$.

## 3. Pathwise (observable-side) estimator [P]

$A^\dagger=f\cdot\nabla$ generates $e^{\tau A^\dagger}O=O\circ\Phi_\tau$ ($\Phi_\tau$ = PBME flow); $e^{sA}\rho_0=\rho_0\circ\Phi_{-s}$
(Liouville, unit Jacobian); three integrations by parts give $C^\dagger=+\tfrac14\sum_j(\partial_j\mathbb H)_{ik}\partial_{z_i}\partial_{z_k}\partial_{P_j}$
(coefficients depend on $R$ only). Hence
$$\langle O,D_1(t)\rho_0\rangle=\int_0^tds\int dx_0\,\rho_0(x_0)\,\kappa_t(s;x_0),\qquad
\kappa_t(s;x_0)=\big[C^\dagger(O\circ\Phi_{t-s})\big](\Phi_sx_0).$$
Each trajectory corrects itself: $\kappa_t(s;x_0)$ is the third-order response of the observable at time $t$ to an
infinitesimal displacement of the trajectory's own state at time $s$ (two mapping directions, one momentum direction),
contracted with $\partial\mathbb H(R_s)$. No density, no branching, no trajectory coupling.
**Exact sampling weights.** $\rho_0=\varphi(z)p_0(z)W(R,P)$ with $p_0\in V_2$ the physical representation of the initial
electronic density matrix ($|1\rangle\langle1|$: $p_0=z_1^2+z_3^2-1$) and $W\ge0$ the nuclear Wigner function (Gaussian here).
(i) standard: $z_0\sim\varphi$, $(R_0,P_0)\sim W$, $w=p_0(z_0)$; (ii) sign-optimal: $z_0\sim\varphi|p_0|/Z$, $w=Z\,{\rm sgn}\,p_0(z_0)$,
$Z=E_\varphi|p_0|=4e^{-1/2}-1$ (exact sampling: $X=z_1^2+z_3^2$ from $\propto|X-1|e^{-X/2}$, uniform phase). Estimator
$\hat O_N=\tfrac1N\sum_n w_n\big[O(x^n_t)+\sum_q\omega_q\kappa_t(s_q;x_0^n)\big]$ (composite Gauss–Legendre $\omega_q$): unbiased up to
the $s$-quadrature and time-step errors; ${\rm Var}\,\hat O_N=\big(E[w^2Y^2]-E[wY]^2\big)/N$, $Y=O(x_t)+\int_0^t\kappa_t\,ds$.

## 4. Gaussian–Hermite selection rules [P]

(S1) $\varphi^{-1}\partial_{z_i}(\varphi{\rm He}_n)=-{\rm He}_{n+e_i}$, hence $C(\varphi{\rm He}_n\,g)=-\tfrac14\sum(\partial_j\mathbb H)_{ik}\varphi{\rm He}_{n+e_i+e_k}\,\partial_{P_j}g$:
**$C$ raises the Hermite grade by exactly two.** (S2) The closure theorem: $e^{tL}$ preserves $\varphi V_2\otimes\mathcal S$; the exact
density has grades ≤ 2 for all $t$. (S3) $\int\psi\,\varphi{\rm He}_m\,dz=0$ for $|m|>\deg\psi$; physical readouts ($\deg\psi\le2$)
see only grades ≤ 2. (S4) Degree counting for $A^\dagger=f\cdot\nabla$: the mapping part preserves the $z$-degree, $(P/M)\cdot\nabla_R$
raises the $P$-degree only on $R$-dependent terms, $f_P\cdot\nabla_P$ lowers the $P$-degree and raises the $z$-degree by ≤ 2;
$C^\dagger g\ne0$ requires $z$-degree ≥ 2 and $\nabla_Pg\ne0$, and lowers both.

## 5. Error theorems

**Hypotheses.** (H1) $h,V_b\in C^\infty$ with bounded derivatives of order ≥ 1 (≥ 2 for $V_b$); (H2) $\rho_0=\varphi p_0W$,
$p_0\in V_2$, $W$ Schwartz; (H3) $O=\psi B$, $\deg\psi\le2$, $B\in C^\infty$ with polynomially bounded derivatives;
(H4) the four-field QCLE is well posed in weighted Sobolev spaces (symmetric hyperbolic, smooth coefficients). Under
(H1) $|z|$ is conserved by $\Phi_t$, $(R,P)$ grow at most linearly, and $s\mapsto e^{\pm sA}g$, $s\mapsto e^{sL}\rho_0$ are smooth
into Schwartz-type spaces on $[0,T]$, so every pairing below is finite and Taylor expansion with remainder applies.

**Theorem 1 (physical observables) [P].** Expanding $R_2$ ($\int\!\!\int ds'ds=t^2/2$, the three first moments $t^3/6$):
$$E_{\rm CCT}(t)=\tfrac{t^2}{2}\langle O,C^2\rho_0\rangle+\tfrac{t^3}{6}\langle O,(AC^2+CAC+C^2L)\rho_0\rangle+O(t^4).$$
$C^2\rho_0$ and $C^2L\rho_0$ have grades ≥ 4 (S1, S2) and are invisible to $O$ (S3). Hence
$$E_{\rm CCT}(t)=\tfrac{t^3}{6}\big[\langle A^\dagger O,C^2\rho_0\rangle+\langle C^\dagger O,AC\rho_0\rangle\big]+O(t^4)=O(t^3),$$
whereas $E_{\rm PBME}(t)=t\langle O,C\rho_0\rangle+O(t^2)$ with $\langle O,C\rho_0\rangle=\langle C^\dagger O,\rho_0\rangle=+\tfrac14\sum\int(\partial_j\mathbb H)_{ik}(\partial_{z_i}\partial_{z_k}\psi)(\partial_{P_j}B)\rho_0$,
non-zero only through the momentum dependence of $B$ and the grade-0 (trace) part of $p_0$.

**Proposition 2 (refinements by degree counting) [P for the stated bounds; higher generic orders V].**
(a) *Momentum-resolved* ($\nabla_PB\ne0$, e.g. $B=\cos k\cdot P$): $E_{\rm PBME}=O(t)$, $E_{\rm CCT}=O(t^3)$, coefficient of Thm 1
generically non-zero. (b) *Position-resolved, momentum-integrated* ($B=B(R)$): $C^\dagger O=0$ and $A^\dagger O$ has $z$-degree ≤ 2, so
both $t^3$ terms vanish: $E_{\rm CCT}=O(t^4)$; $E_{\rm PBME}=\tfrac{t^2}{2}\langle C^\dagger A^\dagger O,\rho_0\rangle+O(t^3)=O(t^2)$. (c) *Integrated
populations/coherences* ($B$ const): every length-2 word with one $C$ and every length-4 word of $R_2$ has a vanishing adjoint
chain (S4): $E_{\rm PBME}=O(t^3)$, $E_{\rm CCT}=O(t^5)$. Degree counting allows higher orders in specific models (e.g. linear
coupling); measured orders are reported, the bounds above are what is claimed.

**Proposition 3 (density error) [P].** As a signed distribution on the full mapping phase space,
$\rho_{\rm CCT}(t):=e^{tA}\rho_0+D_1(t)\rho_0=\rho(t)-\tfrac{t^2}{2}C^2\rho_0+O(t^3)$: the CCT density error is $O(t^2)$ and lies in
grades 4 and 6 (unphysical). PBME: $e^{tA}\rho_0-\rho(t)=-tC\rho_0+O(t^2)$, grades 2 (physical) and 4. Probe: the grade-4
readout $\psi_4=(z_1^2+z_3^2)^2-8(z_1^2+z_3^2)+8$ (orthogonal to $V_2$; exact value 0 for all $t$ by S2) with $B=P^2$:
$\langle\psi_4P^2,C^2\rho_0\rangle\ne0$, so $E_{\rm CCT}=O(t^2)$, $E_{\rm PBME}=O(t)$.

**Proposition 4 (trace) [P].** $\psi_0=|z|^2/4-1$ is invariant along $\Phi_t$ and $P$-independent, so
$C^\dagger(\psi_0\circ\Phi_\tau)=C^\dagger\psi_0=0$: the CCT correction to the total population vanishes pathwise; PBME and CCT
conserve the trace exactly (individual populations are not bounded to [0,1]).

**Remark (long times).** No uniform-in-$t$ bound holds: the first-order term grows secularly with the number of excess
interactions; G09-H measured that the order needed for 1 % accuracy grows ≈ $2.7\eta$ with $\eta\approx gt/\sigma_P$ [V: CCT is
expected to help only while $\eta\lesssim1$].

## 6. Trajectory-sensitivity equations [P]

**General (forward jets per node).** For a node $s$ and directions $(v,e_P)$, $X(\tau)=x_{s+\tau}$ and the jets
$X_a=\partial_\alpha X,\ X_b=\partial_\beta X,\ X_{aa}=\partial_\alpha^2X,\ X_{ab}=\partial_\alpha\partial_\beta X,\ X_{aab}=\partial_\alpha^2\partial_\beta X$ of
$\Phi_\tau(x_s+\alpha v+\beta e_P)$ obey (Faà di Bruno for $\dot X=f(X)$)
$$\dot X_a=Df[X_a],\ \dot X_b=Df[X_b],\ \dot X_{aa}=Df[X_{aa}]+D^2f[X_a,X_a],\ \dot X_{ab}=Df[X_{ab}]+D^2f[X_a,X_b],$$
$$\dot X_{aab}=Df[X_{aab}]+D^2f[X_{aa},X_b]+2D^2f[X_a,X_{ab}]+D^3f[X_a,X_a,X_b],$$
$X_a(0)=v$, $X_b(0)=e_P$, others 0, and $\partial_v^2\partial_P(O\circ\Phi_\tau)(x_s)=O'''[X_a,X_a,X_b]+O''[X_{aa},X_b]+2O''[X_{ab},X_a]+O'[X_{aab}]$
at $\tau=t-s$. With $\partial\mathbb H=\sum_m\lambda_mv_mv_m^{\sf T}$: $\kappa=\tfrac14\sum_m\lambda_m\partial_{v_m}^2\partial_P(O\circ\Phi_{t-s})(x_s)$. (Adjoint
alternative: one backward sweep of $(\nabla u,\nabla^2u,\nabla^3u)$ per output time and observable; cost trade-off only.)

**Two-level reduction.** With $c=(z_r+iz_p)/2$, $s_0=|c|^2=\tfrac{|z|^2}{4}$, $S_a=c^\dagger\sigma_ac=\tfrac14z^{\sf T}\mathbb S_az$ ($\mathbb S_a$ the real forms
of $\sigma_a$; $|S|=s_0$), the PBME flow closes on $y=(s_0,S,R,P)$:
$$\dot s_0=0,\quad\dot S=2\,b(R)\times S,\quad\dot R=P/M,\quad\dot P=-V_b'(R)-\mu_0(R)(s_0-1)-\boldsymbol\mu(R)\cdot S,$$
for $h=h_0(R)I+b\cdot\sigma$, $\partial_Rh=\mu_0I+\boldsymbol\mu\cdot\sigma$. All W-dual readouts are functions of $y$ ($\psi_0=s_0-1$, $\psi_a=S_a$;
$\psi_4=4(s_0+S_z)^2-16(s_0+S_z)+8$), so $u(s,\cdot)=O\circ\Phi_{t-s}$ depends on $z$ only through $(s_0,S)$. The chain rule
($\partial_{z_i}s_a=\tfrac12(\mathbb S_az)_i$, $\partial^2_{z_iz_k}s_a=\tfrac12(\mathbb S_a)_{ik}$) and the Pauli algebra give, with $\sigma_0=I$, $a,b,e\in\{0,x,y,z\}$:
$$C^\dagger U=\tfrac14\,\partial_P\Big[\tfrac14\sum_{ab}Q_{ab}\,\partial_{s_a}\partial_{s_b}U+\tfrac12\sum_a\tau_a\,\partial_{s_a}U\Big],\quad
Q_{ab}=\sum_e{\rm tr}\big((\sigma_a\mu\sigma_b+\sigma_b\mu\sigma_a)\sigma_e\big)s_e,\quad \tau_a=2\,{\rm tr}(\mu\sigma_a).$$
The reduced jets use $f(y)$ above; $Df,D^2f,D^3f$ follow by differentiation (they involve $b',b'',b'''$, $\mu$-derivatives and
$V_b''$–$V_b''''$); directions are the eigenvectors of $Q(y_s)$, plus a first-order mixed jet along $\tau$. Degree in $(s_0,S)$
is half the $z$-degree, so the selection rules of §4 read: physical readouts are affine in $(s_0,S)$, $C^\dagger$ lowers the
$s$-degree by one. [V: reduced operator = $z$-space operator on random polynomials; jets = finite differences.]

**Moving-nucleus model (continuity with G09-G/H).** Linear vibronic model $H=\tfrac{P^2}{2}+\tfrac{R^2}{2}+c_1R+(gR+\epsilon)\sigma_z+\Delta\sigma_x$
($M=\omega=\hbar=1$; $c_1=0.3$, $g=0.6$, $\epsilon=0.2$, $\Delta=0.4$), coherent state $(R_0,P_0)=(1,0.5)$ on diabat 1. Here
$\mu_0=c_1$, $\boldsymbol\mu=(0,0,g)$, $b=(\Delta,0,gR+\epsilon)$, so $D^2f$ has only the $R$–$S$ entries $2\,b'\times$ and $D^3f=0$. Moving
nuclei, electronic coupling $\Delta\neq0$, state-dependent forces $\pm g$ (back-reaction). The Hamiltonian is quadratic in
$(R,P)$ with linear operator coupling, so the QCLE equals full quantum dynamics: an exact reference (harmonic-oscillator
basis) and an independent check of the QCLE grid solver.

## 7. What the tests must show (detailed gates in the runbook)
Short-time orders per Theorem 1 and Proposition 2 for momentum-resolved, position-resolved and integrated observables;
the density probe at $O(t^2)$; trace correction ≡ 0; unbiasedness (Monte Carlo vs deterministic quadrature); variance and
long-time error against PBME; dt/quadrature convergence and finite-difference agreement of the sensitivities (no hidden
grid, kernel or density estimate).

## 8. Comparison and originality

* **Established [L].** The Dyson expansion; SSTP (Mac Kernan, Kapral, Ciccotti 2002) propagates with a discretised
first-order truncation of the Dyson form in short segments, with momentum jumps/branching (adiabatic basis); Trotter
surface hopping (2008); momentum-jump approximations; JFBTS jumps (Hsieh & Kapral 2013); jump/spin-PLDM and MASH
(Mannouch & Richardson). Excess coupling term identified (Kim, Nassimi, Kapral 2008); its Duhamel form written but its
evaluation called difficult because of the convolution and not performed (Nassimi, Bonella, Kapral 2010). Exact MQCLE needs
entangled trajectories (Kelly, van Zon, Schofield, Kapral 2012). **Closest precedent:** quantum corrections to the
truncated Wigner approximation (Polkovnikov 2003; review 2010): the dropped third-order derivative term is restored
perturbatively as the non-linear response of observables to infinitesimal "quantum jumps" along classical trajectories
(finite-difference kicks or stochastic jumps with non-positive weights). PBME ↔ TWA and $C$ ↔ the cubic Moyal term: CCT
is that device applied to the mapping QCLE. Tangent/adjoint sensitivity transport is standard numerical analysis.
* **G09-H (our earlier work).** §1.7 wrote the Duhamel error equations and noted that closing them needs the exact
propagator; M5 (observable-directed Dyson/Picard series) was evaluated deterministically on a frozen fiber and rejected
on scope (orders ≈ 2.7η); M3 realised the correction as finite-difference momentum-dipole *events* (branching, $O(h^2)$
bias, variance ∝ $(\tau|f|/h)^2$); ZPC used projection/re-sampling (variance growth ×5.7–12 per projection). CCT differs
from all three: first-order truncation only, PBME propagators on both sides, exact derivative transport per trajectory,
no events, projections or re-sampling.
* **Precise candidate novelty.** (N1) A computable, branch-free trajectory estimator of the first-order excess-coupling
correction of the mapping QCLE — the quantity left unevaluated by Nassimi et al. — via exact sensitivity transport of the
PBME flow; *methodologically an instance of the TWA non-linear-response device*. (N2) **The closure selection-rule
theorems** (Thm 1, Props 2–4): CCT error $O(t^3)$ for all physical observables, $O(t^4)$/$O(t^5)$ for momentum-integrated ones,
$O(t^2)$ density error confined to grades ≥ 4, exact trace — specific to the Gaussian–Hermite closure; no counterpart found
in the TWA or QCLE literature. (N3) The reduced two-level form of $C^\dagger$ ($Q$, $\tau$) — derivation-level. The Dyson
expansion, the first-order truncation and the response-to-jumps idea are **not** claimed.
