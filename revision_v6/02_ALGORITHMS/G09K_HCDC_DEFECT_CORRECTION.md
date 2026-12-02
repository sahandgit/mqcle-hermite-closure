# G09-K — Hermite-closure-driven defect correction (HCDC): derivation, exact toy test, Monte Carlo sources, decision

Session S20261114-04. Spec `06_LOCAL_EXECUTION/session_records/S20261114-04_G09K_SPEC.md` (SHA-256 d463c53b…); runbook
`S20261114-04_RUNBOOK.md` with Amendments 1–3 (each written before the runs it governs). All numbers below come from
logged runs on the Cowork Linux VM `claude` (not native Windows), 2 threads, `timeout 120`, peak RSS ≤ 332 MB. Tables
and figures: `02_ALGORITHMS/G09K_figures/` (byte-identical to run `S20261114-04_G09K_tables`).

**Classification: NO-GO** (recommendation; independent review requested, §10).
Gates: K1 PASS · K3 PASS · K4 PASS · **K5 FAIL** (criterion iii) · K6 not executed (stop rule) · K7 NO-GO.

The decisive result is an exact identity (Theorem T, §1.5). If the PBME ensemble is transported exactly, the HCDC
estimate equals the exact physical-sector QCLE propagation of the ensemble's initial coefficients:
$\hat g_P(t)+\delta[\hat g](t)=e^{tL_P}P\hat g(0)$. The trajectories after $t=0$ cancel identically. On the VM the residual is
$4.6\times10^{-14}$ over 60 batches × 8 modes × 4 times. HCDC therefore requires the complete physical-sector QCLE
propagator, which is the registered NO-GO condition. Its error is the initial sampling error: median 0.069 at
N = 10⁵, the same at every t. This is why the pre-registered criterion "HCDC ≤ 0.2 × PBME" fails at t = 0.2 (ratio
0.611) and t = 0.5 (0.317), and passes only at t = 1 (0.140), where PBME's bias is 0.49.

---

## 0. What was asked and what was established

| Item (spec deliverable) | Result | Where |
|---|---|---|
| 1 Exact derivation, operators | Error equation and Duhamel form proved and verified. Source = in-sector vacuum term + order-4 feedback; orders ≥ 6 enter only indirectly. Theorem T proved. | §1, Table 1 |
| 2 Deterministic toy model | δ_in is O(t) and δ₄ is O(t²), with the predicted leading coefficients. The order-4 part dominates once tk ≳ 0.5. | §3, Tables 3–5, Fig. 1–2 |
| 3 Gaussian-moment reference | Wick with complex covariance matches Gauss–Hermite to 1.6e-15 (all 46 modes) | §2, Table 2 |
| 4 Independent QCLE comparison | Three u-space propagators agree to 1.2e-16. HCDC acceptance 5.3e-15 (GL), 3.0e-14 (DOP853). | §2, Table 2 |
| 5 Monte Carlo weak sources | Unbiased with N^(−1/2) convergence, but usable-source criterion (iii) fails | §4, Tables 6–8, Fig. 3–5 |
| 6 Localized correction | not executed (K5 failed; stop rule) | §5 |
| 7 vs PBME and direct QCLE | vs PBME: §4. vs direct QCLE: Theorem T shows HCDC is direct QCLE applied to the sampled initial data. | §4–5 |
| 8 Complexity, error budget | Cost ≥ QCLE propagation of the physical sector plus N × nodes × modes moment work. Error = initial sampling error + defect-representation error. | §6 |
| 9 Novelty audit | no new operation survives (defect correction, δf/control variates, moment-guided MC, micro–macro) | §7 |
| 10 Recommendation | NO-GO | §8 |

---

## 1. Mathematics (K1)

### 1.1 Conventions (manuscript and SI; unchanged)

The conventions follow the manuscript and SI and are unchanged.

* Mapping variables: $z=(2/\hbar)^{1/2}x$ with $x=(r_1,r_2,p_1,p_2)$, and $\varphi(z)=(2\pi)^{-2}e^{-|z|^2/2}$.
* Density expansion: $\tilde\rho=\varphi\sum_{\mathbf n}c_{\mathbf n}\mathrm{He}_{\mathbf n}$ in probabilists' Hermite polynomials. The metric is $W=\mathrm{diag}(\mathbf n!)$.
* Hamiltonian: traceless convention.
* Projectors:
  * $P$ projects onto $V_2$, the even modes of order ≤ 2 (11 modes: the vacuum $c_{\mathbf 0}=\mathrm{Tr}\rho_W$ and 10 of order 2).
  * $Q_4$ projects onto the 35 order-4 modes; $Q_{\ge6}$ onto the rest.
* Physical sector: $\mathrm{Ran}\,\mathsf B_u$, with $u=(u_0,\mathbf u)$ the Pauli components of $\rho_W$.
* Readouts:
  * $\mathsf D_W$, the manuscript's readout;
  * $\mathsf D_G$, the G-orthogonal projection, which commutes with the dynamics;
  * $S_{\rm sym}$, the mapping-symbol readout (SI).

Generators:

* Exact mapping QCLE: $L=-\tfrac PM\partial_R+\mathsf R+\mathsf G_H\partial_P$, with $\mathsf G_H=\partial V_b+\tfrac14\sum\partial\mathbb H_{ij}\mathsf T^{ij}$. It leaves $V_2$ invariant (the closure theorem). Its restriction is $L_P=PLP$.
* PBME: $A=L+\tfrac14\sum\partial\mathbb H_{ij}\mathsf U^{ij}\partial_P$, where $\mathsf U$ is the raising part.

Every term of $A$ is first order with coefficients at most quadratic in $z$, so $A$ changes the Hermite order by 0 or ±2.

### 1.2 Error equation and Duhamel solution

Let $f=e^{tL}f_0$ with $f_0\in\mathrm{Ran}\,\mathsf B_u$, let $g=e^{tA}f_0$, and let $\delta=f-Pg$.

$$\partial_t(Pg)=PAPg+PAQ_4g+PAQ_{\ge6}g,\qquad PAQ_{\ge6}=0,$$

so

$$\boxed{\dot\delta=L_P\delta+S(t),\quad S=(L_P-PAP)Pg-PAQ_4g,\quad \delta(0)=0,\qquad
\delta(t)=\int_0^te^{(t-s)L_P}S(s)\,ds.}$$

In the frozen-$R$ Fourier form ($\hat f(k)=\int e^{-ik\cdot P}f\,dP$) this reads
$L_P=i\sum_jk_j\mathsf G_{H,j}$, $S_{\rm in}=i\sum_jk_j(\mathsf G_{H,j}-A^{(j)}_{PP})\hat g_P$ and $S_4=-i\sum_jk_jA^{(j)}_{P4}\hat g_4$, where
$A^{(j)}_{mn}=\tfrac1{m!}\mathbb E_\varphi[\mathrm{He}_m\,a_j\,\mathrm{He}_n]$.

### 1.3 The four distinctions requested by the spec (verified in K1, Table 1)

1. **Sector preservation.** $L$ leaves $\mathrm{Ran}\,\mathsf B_u$ invariant, and the vacuum, physical and coherence blocks of $V_2$ are invariant under $L_P$ (2.2e-16).
2. **PBME's in-sector force error.** $\mathsf G_H-A_{PP}$ is nonzero only in the vacuum column (off-column 2.2e-16), and its image lies in $\mathrm{Ran}\,\mathsf B_u$ (5.6e-17). Its readout is $\tfrac14\sum_j(\partial_{R_j}\bar h)\partial_{P_j}\mathrm{Tr}\rho_W$ (4.4e-16 with $\mathsf D_W$ and $\mathsf D_G$). PBME therefore mis-evolves the physical coefficients through $\mathrm{Tr}\rho_W$ alone; this is the manuscript's in-frame result.
3. **Order-4 leakage and feedback.**
   * Leakage: $Q_4AP\neq0$.
   * Feedback: $PAQ_4=P\mathsf G_HQ_4$, the lowering block of the *exact* force (2.2e-15; stacked rank 19).
   * No direct coupling from higher orders: $PAQ_{\ge6}=0$ exactly.
4. **Orders ≥ 6.** They act indirectly, because they drive $\hat g_4(t)$ through $Q_4AQ_6$. Truncating the PBME Hermite evolution at order K misestimates the order-4 moments by 2.27, 1.49, 0.68 and 0.26 at t = 1 for K = 4, 6, 8, 10 (Table 5, Fig. 2). The source therefore needs the full PBME distribution and cannot come from a low-order PBME closure.

The correction is the sum of both source terms. Keeping only the in-sector term leaves an error of exactly $\Vert\delta_4\Vert$, which grows as $t^2$ and reaches the PBME error at t = 1 (§3).

### 1.4 Consistency check (sign settled against the mapping equations)

For physical initial data, $Q_4g(0)=0$, so $\dot\delta(0)=(L_P-PAP)f_0$. The PBME-minus-QCLE generator difference is $PAP-L_P$, and its readout is $+\tfrac14\sum_j(\partial_{R_j}\bar h)\partial_{P_j}\mathrm{Tr}\rho_W$ (K1(e)). Hence $\dot\delta(0)$, being exact minus PBME, has the opposite sign; there is no discrepancy.

The check was also made independently of the derivation. From the exact u-space solution and the exact PBME moments, $\Vert(\hat f-\hat g_P)/t-S_{\rm in}(0)\Vert/\Vert S_{\rm in}(0)\Vert=9.2\times10^{-6}$–$5.0\times10^{-5}$ at $t=10^{-5}$ for all eight k, i.e. $O(t)$ (Table 4).

### 1.5 Theorem T (telescoping) — the decisive result

**Theorem.** Let $m(s)$ be any solution of the complete PBME hierarchy $\dot m=Am$ (all Hermite orders), and set

$$F(t)=Pm(t)+\int_0^te^{(t-s)L_P}\big[(L_P-PAP)Pm(s)-PAQ_4m(s)\big]ds .$$

Then $F(t)=e^{tL_P}Pm(0)$.

*Proof.* The ingredients are $\tfrac{d}{dt}Pm=PAPm+PAQ_4m$ (using $PAQ_{\ge6}=0$) and $\tfrac{d}{dt}\int_0^t e^{(t-s)L_P}S\,ds=S(t)+L_P\int_0^t e^{(t-s)L_P}S\,ds$. Combining them gives
$\dot F=PAPm+PAQ_4m+(L_P-PAP)Pm-PAQ_4m+L_P(F-Pm)=L_PF$, with $F(0)=Pm(0)$. ∎

**Corollary 1 (Monte Carlo).** Consider the weighted empirical measure $\nu_s=\frac1N\sum_iw(z_i)\delta(z-z_i)\delta(P-P_{s,i})$ transported by the exact PBME characteristics.

* Its weak Hermite moments $\hat m_{\mathbf n}(k,s)=\frac1N\sum_iw\,\mathrm{He}_{\mathbf n}(z_i)e^{-ik\cdot P_{s,i}}/\mathbf n!$ satisfy the same hierarchy exactly.
* This holds because $a_j(z)\mathrm{He}_{\mathbf n}(z)=\sum_mA^{(j)}_{mn}\mathrm{He}_{\mathbf m}(z)$ pointwise (exact polynomial algebra, K1(c)) and $A^{(j)}$ is W-symmetric.
* Hence the HCDC estimate built from one ensemble equals $e^{tL_P}P\hat m(0)$. That is the exact QCLE propagation of the sampled initial physical coefficients, independent of the trajectories' dynamics. Its $\mathsf D_G$-readout error does not depend on $t$, because $\mathsf D_G$ commutes with the dynamics and the u-space propagator $e^{it\,k\cdot G}$ is unitary.
* With inexact (numerical) trajectories, $\dot m=Am+r$ and $F(t)=e^{tL_P}Pm(0)+\int_0^te^{(t-s)L_P}Pr(s)\,ds$.

**Corollary 2 (general R-dependent problems).** The proof uses only three facts, all of which hold for the manuscript's general mapping QCLE:

* $L$ preserves $V_2$;
* $A$ changes the Hermite order by at most 2;
* the ensemble is transported exactly by PBME.

With numerical trajectories, only the integration residuals $r$ survive, propagated by $e^{(t-s)L_P}$; nothing else of the trajectory dynamics survives.

**Corollary 3 (finite representation).** Suppose $\delta$ is propagated on a nuclear basis or grid ($L_h$, projected source). The output is then $e^{tL_P}P\hat m(0)$ plus the representation error of the defect equation. HCDC therefore needs a physical-sector QCLE solver on the $(R,P)$ representation, exactly as direct QCLE does.

**Verification on the VM.**

* With exact moments: Theorem T *is* the K3 acceptance identity, 5.3e-15 (GL) and 3.0e-14 (DOP853).
* With Monte Carlo moments, per batch: $\Vert F-e^{tL_P}P\hat m(0)\Vert_W/\Vert f\Vert_W\le4.6\times10^{-14}$, the $\mathsf D_G$ readout ≤ 3.7e-14, and $|E_{\rm HCDC}-E_{\rm init}|\le2.7\times10^{-14}$. These cover 60 batches (N = 10³, 10⁴, 10⁵) × 8 k × 4 t (Fig. 5).

Theorem T sharpens the G09-H §1.7 remark that "a Duhamel identity is not by itself an algorithm". The HCDC Duhamel identity, driven by the ensemble's own moments, reconstructs exactly the QCLE evolution of the ensemble's initial data.

### 1.6 Erratum to G09-H §1.7 (settled by K3; G09-H file not modified)

For $\delta=\rho-\rho^A$ (with $C=L-A$) the verified equation is
$\partial_t\delta_{\le2}=L_{\le2}\delta_{\le2}+C_{2\leftarrow0}\rho^A_0-\mathsf G^A_{2\leftarrow4}\partial_P\rho^A_4$.

G09-H displays both source terms with the opposite sign, which is the equation of $\rho^A-\rho$. That is inconsistent with its stated $\delta$ and with its own $\delta_{>2}=-\rho^A_{>2}$. Its qualitative statement (the error is driven only by the vacuum raising and the order-4 moment) is correct.

---

## 2. Toy model and exact references (K2–K3)

**Model.**

* Hamiltonian $h=\kappa x\sigma_z+\lambda y\sigma_x$ with $\kappa=1$, $\lambda=\tfrac12$, $\hbar=1$.
* Frozen position $R_0=(0,0)$, where $h=0$ but the force gradients do not commute.
* Initial state $\rho_W=\mathrm{diag}(g_\sigma,0)$ with σ = 1.

**PBME.** The initial physical mapping density is $\varphi(z)\,w(z)\,g_\sigma(P)$ with $w=z_1^2+z_3^2-1$. Its coefficients are $\mathsf B_u(1,0,0,1)^{\sf T}$: $c_{\mathbf0}=c_{(2,0,0,0)}=c_{(0,0,2,0)}=1$ (6.7e-16). The forces are

$$a_x=\tfrac\kappa4(z_1^2-z_2^2+z_3^2-z_4^2),\qquad a_y=\tfrac\lambda2(z_1z_2+z_3z_4),$$

and they equal the submitted `grad_mapping_hamiltonian_R` to 8.9e-16. The submitted PBME vector field gives $\dot P=-a$ (1.1e-16).

Exact PBME follows by characteristics: $g=\varphi\,w\,g_\sigma(P+t\,a(z))$.

* **Reference A (exact QCLE).** $\hat u(k,t)=e^{it\,k\cdot G}\hat u_0$ in u-space, computed three ways: scipy `expm`, the two-sided SU(2) form (G09-J) and the G06 `exact_force_fourier`. They agree to 1.2e-16. Sector invariance $e^{tL}\mathsf B_u u_0=\mathsf B_ue^{tM}u_0$ holds to 1.2e-16.
* **Reference B (exact PBME moments).** $\hat g_{\mathbf n}=e^{-\sigma^2|k|^2/2}Z\,\mathbb E_\Sigma[w\mathrm{He}_{\mathbf n}]/\mathbf n!$, with $C(k)=\sum_jk_jD_j/4$, $\Sigma=(I-2itC)^{-1}$, $Z=\det(I-2itC)^{-1/2}$ (principal root per factor) and memoized Isserlis recursion. It agrees with factorised 2-D Gauss–Hermite quadrature to 1.6e-15 relative (n = 128; n = 96 vs 128: 1.4e-15) for all 46 modes, 8 k and 4 t.
* **Correction ODE.** Gauss–Legendre Duhamel quadrature (40 nodes, exact 11 × 11 propagators) against DOP853 (rtol 1e-13): 7.1e-14.
* **Acceptance (K3).** $\max_{k,t}\Vert\hat g_P+\hat\delta-\hat f\Vert_W/\Vert\hat f\Vert_W=5.3\times10^{-15}$ against the registered threshold 1e-10. **PASS.**

The grid is t ∈ {0.05, 0.2, 0.5, 1} and k ∈ {(1,0), (0,1), (2,0), (0,2), (1,1), (1.5,−1.5), (−1,2), (0.5,0.25)}.

## 3. Deterministic correction (K4) — **PASS**

**Short times.** $\delta_{\rm in}/t\to S_{\rm in}(0)$ and $\delta_4/t^2\to-\tfrac12(i\sum k_jA_{P4})(i\sum k_jA_{4P})\hat f_0$:

* relative deviations at $t=10^{-4}$: ≤ 1.6e-4 and ≤ 2.6e-4;
* they decrease with order 1.0000;
* fitted orders of the norms: 0.9999998–1.0000000 and 1.9999994–2.0000000 (Table 4).

**Physical sector.** The PBME physical-sector residual $\epsilon_{\rm phys}(\hat g_P)$ reaches 0.577. The corrected field has $\epsilon_{\rm phys}\le1.3\times10^{-15}$.

**Split of the PBME error** (Table 3, Fig. 1; medians over k of W-norms relative to ‖f‖):

| t | PBME error | ‖δ_in‖ | ‖δ₄‖ | error left by in-only correction (= ‖δ₄‖) | in-only worse than PBME |
|---|---|---|---|---|---|
| 0.05 | 0.017 | 0.017 | 1.6e-3 | 1.6e-3 | 0/8 |
| 0.2 | 0.069 | 0.067 | 0.025 | 0.025 | 0/8 |
| 0.5 | 0.198 | 0.163 | 0.143 | 0.143 | 0/8 |
| 1 | 0.459 | 0.302 | 0.456 | 0.456 | 5/8 |

Omitting the order-4 term leaves a persistent error that grows as $t^2$ and equals the PBME error by t = 1. The two parts interfere destructively. Their W-cosine, computed arithmetically from the K34_main norms, has median −0.025, −0.099, −0.244 and −0.445 at t = 0.05, 0.2, 0.5 and 1 (range at t = 1: −0.635 to −0.155).

Relative errors depend on (k, t) only through tk: rows (1,0), t = 1 and (2,0), t = ½ coincide. This is because the envelope $e^{-\sigma^2|k|^2/2}$ factors out of a k-local linear problem.

## 4. Monte Carlo weak sources (K5) — **FAIL**

**Estimator.** Sampling: $z\sim\mathcal N(0,I_4)$, $P_0\sim g_\sigma$, exact characteristics $P_s=P_0-s\,a(z)$. The estimator is

$$\hat m_{\mathbf n}[\psi,s]=\frac1{N\mathbf n!}\sum_iw(z_i)\mathrm{He}_{\mathbf n}(z_i)\psi(P_{s,i}).$$

It is unbiased: $\mathbb E\,\hat m=\int\varphi g_\sigma w\mathrm{He}_{\mathbf n}\psi(P_0-sa)/\mathbf n!=\int\psi(P)\,g_{\mathbf n}(P,s)\,dP$ (unit Jacobian).

* Momentum derivatives act on $\psi=e^{-ik\cdot P}$; no histograms are used.
* Moments are estimated at the 40 Gauss–Legendre nodes of each t, at the four endpoints and at s = 0 (165 nodes), for all 46 modes and 8 k.
* N ∈ {10³, 10⁴, 10⁵}, 20 independent batches each, seeds `SeedSequence(2026111404, (i_N, b))`.
* One ensemble per batch supplies the PBME baseline, the sources and the HCDC estimate (read out with $\mathsf D_G$).
* No stochastic Hermite re-projection is performed.

**Pre-registered criterion** (runbook K5 and Amendment 2; Table 6):

| criterion | N = 10³ | N = 10⁴ | N = 10⁵ | threshold | result |
|---|---|---|---|---|---|
| (i) within-batch \|z\| > 3 | 0.33 % | 0.20 % | 0.21 % | ≤ 1 % | pass |
| (ii) RMS-error slopes vs N | moments −0.493, readout −0.503 | | | [−0.6, −0.4] | pass |
| (iii) median_k E_HCDC / median_k E_PBME at N = 10⁵ | t = 0.2: **0.611** | t = 0.5: **0.317** | t = 1: 0.140 | ≤ 0.2 | **fail** |

The batch-scatter variant of (i) is a diagnostic only (the reason is given in Amendment 2): 1.05 %, 0.38 % and 1.34 %, against a Student-t(19) expectation of 0.74 %. The K5 outcome does not depend on this choice.

**Why (iii) fails** (Table 7, Fig. 4). By Corollary 1 the HCDC error is the error of the sampled initial coefficients propagated exactly. That error is identical at every t: median 0.069 at N = 10⁵, per k 0.017–0.190.

It grows with |k| because each sample contributes $e^{-ik\cdot P_0}$ of modulus 1, while the mean is $e^{-|k|^2/2}$. The ratio of $E_{\rm init}$ between k = (−1,2) and (0.5,0.25) is 11.0, against the envelope ratio $e^{(5-0.3125)/2}=10.4$.

PBME at the same N carries its bias plus the same kind of noise: median 0.113, 0.218, 0.494 at t = 0.2, 0.5, 1, against exact-moment bias 0.077, 0.218, 0.497. HCDC therefore trades PBME's bias for the initial sampling noise. It wins by 5× only where the bias exceeds about 5 × 0.069, which here means t ≈ 1.

**Variance and rare weights** (Table 8). The weights $h_{\mathbf n}=w\mathrm{He}_{\mathbf n}/\mathbf n!$ are heavy-tailed but have finite variance:

| Hermite order | max \|h\|/RMS over 2 × 10⁶ samples | kurtosis |
|---|---|---|
| 0 | 13 | 9.0 |
| 2 | 92 | median 137 |
| 4 | 359 | median 2.9e3, max 1.4e4 |

The order-4 source is very noisy. Its median relative standard error is 12.2, 4.75 and 1.31 at N = 10³, 10⁴, 10⁵; the in-sector source's is 0.371, 0.113 and 0.027.

In the correlated estimator this noise cancels sample by sample against the noise of the PBME baseline (Theorem T). A post-hoc diagnostic (not pre-registered; Amendment 3) combined the baseline of batch b with the sources of batch b + 1. The median error rises to 0.070, 0.077, 0.086 and 0.098 at t = 0.05, 0.2, 0.5, 1, against 0.069 for the correlated estimator.

## 5. K6 (localized correction, same-basis comparison) — not executed

K5 is the first failed gate, so K6 was not run and no other algorithm was started. Theorem T (Corollary 3) already fixes the structure of the K6 comparison:

* HCDC in a basis = exact QCLE of the sampled initial data + the Galerkin error of the defect equation + sampling noise;
* direct QCLE in the same basis = the Galerkin error of the full equation, with no sampling noise;
* both need the same physical-sector QCLE operator on the same $(R,P)$ basis.

A Galerkin advantage of HCDC would require the defect to be much more compressible than the field. At t = 1 the defect is 0.46 ‖f‖ (median, Table 3), so this is not a regime in which defect correction gains much. This expectation is untested.

Amendment 2 recorded a flaw in the registered K6 capability criterion, which is vacuous when every direct-QCLE basis is cheaper than HCDC. It also recorded the matched-budget correction, should K6 ever be run.

## 6. Complexity and error budget

* **HCDC cost per output time.**
  * O(N·n_s·n_modes·n_test) weighted accumulations; in K5, 10⁵ × 165 × 46 × 8 per batch, i.e. 5.4–6.1 s per batch on the VM plus 1.1 s setup per run (Table 9).
  * n_s applications of the physical-sector QCLE propagator to the source. In general problems this is a QCLE solve on an $(R,P)$ representation.
  * Readout.
* **Direct QCLE in the same representation.** One QCLE propagation of the known initial data. In the toy model this is a single 4 × 4 matrix exponential per (k, t), and it is exact.
* **HCDC error.**
  * Sampling error of the initial coefficients: $\propto N^{-1/2}$, amplified like $e^{\sigma^2|k|^2/2}$ for sampled nuclear initial conditions.
  * Duhamel quadrature: ≤ 5e-14 here.
  * Representation error of the defect equation: not tested.
  * There is no PBME bias left and no information from the trajectories.
* **Measured.** K5 used 2.22 × 10⁶ trajectories and 163 s of VM wall time in total. HCDC readout RMS error is 0.996, 0.297 and 0.098 at N = 10³, 10⁴, 10⁵, against zero for the exact Fourier QCLE.

## 7. Novelty audit (focused prior-art comparison)

| Prior method | Relation to HCDC | Does a new operation survive? |
|---|---|---|
| Defect correction: Zadunaisky (1976); Stetter (1978); Böhmer, Hemker & Stetter (1984) | HCDC is a defect correction whose defect equation is solved with the exact operator. Theorem T is the variation-of-constants identity that makes such a correction exact for whatever data the baseline actually solved. The efficiency of classical defect correction comes from solving the defect equation with the *cheap* solver (iterated defect correction); here that would mean PBME, which reintroduces leakage. | no |
| δf particle methods and their control-variate reading: Parker & Lee (1993); Aydemir (1994) | δf has particles carry the deviation from a known control. HCDC reverses the roles (particles carry the baseline, a deterministic field carries the correction). With exact correction propagation the reversal brings no reduction (Theorem T). | no |
| Moment-guided Monte Carlo: Degond, Dimarco & Pareschi (2011) | Both use particle moments as the source/closure of a deterministic solver. In HCDC the deterministic part is the complete physical-sector QCLE, not a reduced moment system, so there is no dimensional reduction. | no |
| Micro–macro decompositions: Lemou & Mieussens (2008) and particle variants | Same structural split. | no |
| QCLE trajectory schemes: SSTP and Trotter surface hopping (MacKernan, Kapral & Ciccotti 2002, 2008); FBTS (Hsieh & Kapral 2012); mapping projectors and entangled trajectories (Kelly et al. 2012) | Kelly et al. established that PBME does not commute with the physical projector and that the full mapping QCLE needs entangled trajectories. HCDC's exactness comes from the deterministic exact propagator, not from trajectories; it yields neither an independent-trajectory solution nor a cheaper exact one. | no |
| Internal: G09-H §1.6–1.7 | G09-H proved that no measure-preserving flow realises $L$ on the physical sector and stated the Duhamel identity. G09-K adds Theorem T: the identity driven by the ensemble's own moments telescopes, so the trajectories drop out. | Theorem T is a negative structural result, not an algorithm |

## 8. Decision (K7)

| K7 condition (spec) | Status |
|---|---|
| Correction equation independently verified | yes (K1; K3 5.3e-15 and 3.0e-14; finite-difference check) |
| Deterministic source reproduces exact QCLE evolution | yes, but as an identity (Theorem T) |
| Trajectory moments converge with interpretable uncertainty | yes ((i), (ii)); the usable-source criterion fails on (iii) |
| Localized correction propagated stably | not tested (K6 not executed) |
| HCDC improves PBME at controlled total cost | no for t ≤ 0.5 at N = 10⁵ (0.611, 0.317); at t = 1 (0.140) only by replacing bias with initial sampling noise |
| Distinctive capability vs direct QCLE in the same basis | no: HCDC *is* direct QCLE propagation of the sampled initial data and needs the same operator (Corollaries 1–3) |
| Survives a focused prior-art comparison | no new operation (§7) |

**NO-GO** by the registered clause: "correction requires essentially the same information and cost as the complete QCLE field". It requires exactly the complete physical-sector QCLE propagator, and its output is the QCLE field of the sampled initial data. K8 is not proposed. No other algorithm is started.

## 9. Relevance to the revision (manuscript and submitted code unchanged)

**Reviewer 2** asked whether the Hermite representation supports a trajectory-based approximation limiting PBME leakage without an (R,P) grid. For the HCDC route the answer is a theorem: an exact trajectory-driven correction telescopes to the QCLE propagation of the initial data and needs the physical-sector QCLE operator on an (R,P) representation. Together with G09-H §1.6 (no measure-preserving flow realises $L$ on the physical sector), this bounds what any PBME-based correction can achieve.

**Reviewer 1.** HCDC does not supply a new practical algorithm. Three verified statements about PBME's error structure may be quotable, if the researcher wishes:

* PBME's error is driven only by its vacuum raising, at O(t), and by the order-4 Hermite moment fed back through the exact lowering block, at O(t²).
* The order-4 moment depends on all higher orders (Table 5).
* Correcting only the in-sector term fails by t ≈ 1.

## 10. Independent review requested (before any further expansion)

1. Proof of Theorem T and its general validity (Corollary 2: $PAQ_{\ge6}=0$ for the general mapping PBME and exact ensemble transport).
2. VM verification of Theorem T (`g09k_K5_gate.json`, `telescoping`; Fig. 5).
3. The K5 (iii) failure analysis (initial-sampling noise against PBME bias), including whether the registered 5× improvement requirement was appropriate. It was pre-registered and is not changed here.
4. Whether any HCDC variant escapes Theorem T without an (R,P) QCLE solver (e.g. an approximate correction propagator that keeps the physical sector). Any such variant is a new proposal and is not started here.

## 11. Reproducibility

**Code** (manifests `S20261114-04_code_manifest{,_amend1,_amend2,_amend3}.sha256`):

| file | SHA-256 |
|---|---|
| `08_CODE/hgcp/g09k_hcdc.py` | a357aa20… |
| `08_CODE/scripts/g09k_K1.py` | 775984d1… |
| `08_CODE/scripts/g09k_K34.py` | 7638c8b7… |
| `08_CODE/scripts/g09k_K5.py` | b86acacb… |
| `08_CODE/scripts/g09k_K5_gate.py` | 6cbb7567… |
| `08_CODE/scripts/g09k_tables.py` | d4985050… |

Dependencies, unchanged: `g09g_sector.py` 40939131…, `g09h_fiber.py` c03baa86…, `g09j_prop.py` 811b32e2…, `reference.py` 1404eaa1….

**Runs** (all on host `claude`, exit 0):

| run | wall s | RSS MB | main output |
|---|---|---|---|
| K1 | 4.9 | 93 | `g09k_K1.json` 6cf2ba0e… |
| K34_main | 20.1 | 144 | 144ec1d2… |
| K34_dop | 13.6 | 83 | b6cb806e… |
| K5_N1e3 | 10.4 | 138 | json 4e26b0db…, npz a2f17c80… |
| K5_N1e4 | 20.2 | 178 | json 85615b1b…, npz 51a5f450… |
| K5_N1e5_b00_05 / b05_10 / b10_15 / b15_20 | 32.9 / 31.8 / 31.9 / 31.8 | ≤ 332 | json 193e87e3… / fc53a13f… / 19047e00… / d838080e… |
| K5_gate | 4.0 | 236 | c39181fe… |
| tables | 8.7 | 170 | `g09k_tables.md` f1a4d3cd…, `g09k_summary.json` 2f500e32…, figures fig1 67e4814c…, fig2 9896e474…, fig3 bf296e39…, fig4 e1c5f61c…, fig5 9696aabb… |

All run names carry the prefix `S20261114-04_G09K_`.

**Seeds.** Entropy 2026111404; spawn keys (i_N, b).

**Transfers.** Every transfer was hash-verified at the destination before execution. The newest mtime under `../src` stayed 1794514519.98 throughout.

**Disclosed development steps** (no gate value taken from them):

* GH node counts were raised (40/48 → 96/128) before registration.
* The K4 short-time criterion was made scale-free before registration, and a sign error in development code was fixed.
* A complete container dry run of K5 preceded Amendment 2; its definitions and outcome are disclosed there.

**Preserved.** The manuscript, the submitted code, the G06–G09J implementations and reports (including G09-H, whose erratum is recorded here only) and all failed runs are preserved.

## References

* P. E. Zadunaisky, Numer. Math. 27, 21–39 (1976). doi:10.1007/BF01399082
* H. J. Stetter, Numer. Math. 29, 425–443 (1978).
* K. Böhmer, P. Hemker, H. J. Stetter, in *Defect Correction Methods*, Computing Suppl. 5, 1–32 (Springer, 1984). doi:10.1007/978-3-7091-7023-6_1
* S. E. Parker, W. W. Lee, Phys. Fluids B 5, 77–86 (1993). doi:10.1063/1.860870
* A. Y. Aydemir, Phys. Plasmas 1, 822–831 (1994). doi:10.1063/1.870740
* P. Degond, G. Dimarco, L. Pareschi, Int. J. Numer. Meth. Fluids 67, 189–213 (2011). doi:10.1002/fld.2345
* M. Lemou, L. Mieussens, SIAM J. Sci. Comput. 31, 334–368 (2008). doi:10.1137/07069479X
* D. MacKernan, R. Kapral, G. Ciccotti, J. Phys.: Condens. Matter 14, 9069–9076 (2002); D. Mac Kernan, G. Ciccotti, R. Kapral, J. Phys. Chem. B 112, 424–432 (2008).
* C.-Y. Hsieh, R. Kapral, J. Chem. Phys. 137, 22A507 (2012). doi:10.1063/1.4736841
* A. Kelly, R. van Zon, J. Schofield, R. Kapral, J. Chem. Phys. 136, 084101 (2012). doi:10.1063/1.3685420
