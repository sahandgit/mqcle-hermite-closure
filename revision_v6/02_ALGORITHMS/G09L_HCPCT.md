# G09-L — Hermite-closure-preserving correlated trajectories (HCPCT): frozen-R toy test and decision

Session S20261114-05. Spec `06_LOCAL_EXECUTION/session_records/S20261114-05_G09L_SPEC.md` (SHA-256 6ce8f280…); runbook
`S20261114-05_RUNBOOK.md` with Amendments 1–2 (gates written before any code; each amendment before the runs it governs).
All numbers come from logged runs on the Cowork Linux VM `claude` (2 threads, ≤ 120 s, ≤ 553 MB). Tables and figures:
`02_ALGORITHMS/G09L_figures/` (byte-identical to run `S20261114-05_G09L_tables`).

**Classification: MATHEMATICALLY VALID — ALGORITHMIC NOVELTY NOT ESTABLISHED.** STRUCTURAL PASS, NUMERICAL PASS, NOVELTY
FAIL. On physical data the 11-component HCPCT solution *is* the $\mathsf B_u$-lift of the four-field Gaussian-packet Galerkin
solution: independently integrated, they agree to ≤ 2.2e-13 on all six lattices up to t = 100. HCPCT does not warrant
further development as a new algorithm.

## 1. Interacting-packet equations (derivation)

Coefficient equation at frozen $R_0$ (manuscript Eqs. coeff, RG): $\partial_t\mathbf c=\sum_j\mathsf G_{H,j}\partial_{P_j}\mathbf c$, $\mathsf G_{H,j}=a_jI+H_j$.
Ansatz $\mathbf c_h=\sum_b\psi_b(P,t)\mathbf q_b(t)$ with $\psi_b=(\pi w^2)^{-1/2}e^{-|P-P_b(t)|^2/2w^2}$, $\dot P_b=-a$, so $\partial_t\psi_b=a\cdot\nabla_P\psi_b$.
Weak form with test function $\psi_a$:

$$\sum_bM_{ab}\dot{\mathbf q}_b+\underbrace{\sum_b\langle\psi_a,\partial_t\psi_b\rangle\mathbf q_b}_{=\sum_{b,j}a_jD_{ab,j}\mathbf q_b}=\sum_{b,j}D_{ab,j}(a_jI+H_j)\mathbf q_b
\;\Longrightarrow\;\sum_bM_{ab}\dot{\mathbf q}_b=\sum_{b,j}D_{ab,j}H_j\mathbf q_b .$$

The connection term cancels the scalar advection only because every centre moves with $-a$ at fixed width; other
trajectories or widths leave $\sum_b\langle\psi_a,\partial_t\psi_b\rangle\mathbf q_b-\sum_ja_jD_j\mathbf q\neq0$ and need their own basis-evolution
terms.

**Exact matrices.** $\psi_a\psi_b=M_{ab}(\pi w^2)^{-1}e^{-|P-\bar P|^2/w^2}$, $\bar P=\tfrac12(P_a+P_b)$, hence
$M_{ab}=e^{-|P_a-P_b|^2/4w^2}$ and $D_{ab,j}=\int\psi_a\partial_j\psi_b=\frac{P_{b,j}-P_{a,j}}{2w^2}M_{ab}=-D_{ba,j}$. They depend only on centre
differences, so they are time independent under common translation. Fourier transform: $\hat\psi_a(k)=2\sqrt\pi\,w\,e^{-w^2|k|^2/2-ik\cdot P_a}$.

**M1 verification (S6).** Analytic M and D against independent quadrature: ≤ 8.9e-16. D is exactly antisymmetric. The
connection term computed by the chain rule from the centre motion equals $\sum_ja_jD_j$ to 1.7e-16. M is time
independent to 1.7e-16. cond(M) = 287, 3.9e3, 1.6e4, 3.6e4, 5.9e4 and 8.2e4 (P3 … R50).

## 2. Hermite raising/excess cancellation (built independently)

The two contributions were built from numpy's probabilists' Hermite algebra (`hermemulx`, `hermeder`), not from the earlier
ladder code:

* PBME force: multiplication by $(z_iz_k-\delta_{ik})$, giving $X_{ik}$, so $G^{\rm PB}_j=a_jI+\tfrac14\sum\partial_j\mathbb H_{ik}X_{ik}$.
* Excess term: $\varphi^{-1}\partial_{z_i}\partial_{z_k}\varphi$, giving $Y_{ik}$, so $G^{\rm ex}_j=-\tfrac14\sum\partial_j\mathbb H_{ik}Y_{ik}$ (manuscript Eq. mqcle-excess in z).

Verified identities (run `S20261114-05_G09L_M1`):

| identity | residual |
|---|---|
| $X_{ik}=U_{ik}+T_{ik}$ with the manuscript's T (even modes ≤ 4 → ≤ 6, all pairs) | 0 exactly; pointwise 5.5e-16 |
| $Y_{ik}=U_{ik}$ (the excess term is pure raising) | 0 exactly; pointwise 1.9e-15 |
| $U_{\rm PB}+U_{\rm ex}$ (coefficient level) | 0 exactly |
| packet level $\Vert P_4K_{\rm PB}P_2\Vert_F$ / $\Vert P_4K_{\rm ex}P_2\Vert_F$ / sum, for P3, P5, P7 | 5.39 / 5.39 / 0; 10.84 / 10.84 / 0; 16.25 / 16.25 / 0 |
| retained $(G^{\rm PB}+G^{\rm ex})\vert_{V_2}$ vs the submitted exact matrices; leakage V₂ → degree 4 | 2.8e-17; 0 |
| $H_j\mathsf B_u=\mathsf B_uA_j$; semidiscrete $K_{11}(I\otimes\mathsf B_u)=(I\otimes\mathsf B_u)K_4$ | 5.6e-17; 9.9e-17 |

The cancellation is exact at the packet level because both terms are assembled with the same $D_j$. The excess term
raises the vacuum into degree 2 inside $V_2$ (entry 0.25) as well as degree 2 into degree 4. That is why PBME differs from
the exact generator *within* the physical sector (the in-frame term), not only by leakage.

## 3. Stability and physical-sector statements (proofs, then numbers)

**Theorem E (equivalence).**
1. $(M\otimes I_{11})(I\otimes\mathsf B_u)=(I\otimes\mathsf B_u)(M\otimes I_4)$ and $K_{11}(I\otimes\mathsf B_u)=(I\otimes\mathsf B_u)K_4$, where $K_{11}=\sum D_j\otimes H_j$ and $K_4=\sum D_j\otimes A_j$.
2. So for $\mathbf q(0)=(I\otimes\mathsf B_u)\mathbf U(0)$, the function $(I\otimes\mathsf B_u)\mathbf U(t)$ solves the 11-field system.
3. By uniqueness, $\mathbf q(t)=(I\otimes\mathsf B_u)\mathbf U(t)$. Physical-sector preservation is the same statement. ∎

**Norm conservation.**
* Four-field: $A_j$ is symmetric and $D_j$ antisymmetric, so $K_4$ is skew and $\tfrac{d}{dt}\mathbf U^{\sf T}(M\otimes I)\mathbf U=2\mathbf U^{\sf T}K_4\mathbf U=0$.
* Eleven-field: $(I\otimes G)K_{11}=\sum D_j\otimes GH_j$ is skew iff $GH_j$ is symmetric. The latter is verified (1.4e-16), so $\mathbf q^{\sf T}(M\otimes G)\mathbf q$ is conserved, with $G$ the Hilbert–Schmidt metric of G09-G.

**Measured, all six lattices** (S7–S9 and M2 runs):
* $K_4$ exactly skew; $(I\otimes G)K_{11}$ skew to ≤ 3.2e-16.
* Norm drift ≤ 3.1e-14 up to t = 100.
* $\max|\mathrm{Re}\,\lambda|/\max|\lambda|\le4.5\times10^{-14}$.
* $\epsilon_{\rm phys}\le4.2\times10^{-13}$.
* Equivalence residual ≤ 2.2e-13.

**Trace.** Constant functions are not in the Gaussian span, so $\int u_{0,h}\,dP=2\sqrt\pi w\sum_bU^{(0)}_b$ is not conserved. The
drift at t = 1 is −8.1e-2 (P3), −3.0e-2 (P7), 2.4e-2 (P9), −4.0e-3 (R60) and 3.9e-4 (R50); exact = 0.

I added the M-orthogonal projection that keeps $\int u_{0,h}$ fixed (four-field). It holds the trace to ≤ 1.0e-15 but
destroys norm conservation, as the derivation predicts: $\tfrac{d}{dt}\Vert\mathbf U\Vert_M^2=-2\,\tau(\mathbf U)\,\mu(\mathbf U)$, with $\tau$ the trace and $\mu$ the
multiplier. The M-norm drift at t = 1 is 2.8e-2 (P3) to −3.5e-5 (R50). The effect on the L² error is negligible (R50:
1.345e-3 vs 1.343e-3). Pointwise positivity is not claimed.

## 4. Independent comparisons and convergence (gates N1–N3, Tables 2–5, Fig. 1–2)

**References.**
* **A (exact QCLE).** Closed form of $e^{itk\cdot G}$, matching scipy `expm` to 2.3e-16.
  * L² errors by Parseval on a k-grid (K = 14, Δk = 0.07). An independent P-space route (inverse FFT plus P-trapezoid) agrees to 7.7e-14 relative. Grid refinement (K = 18, Δk = 0.05) changes the errors by ≤ 1.4e-17.
  * The exact norm matches the analytic value to 7.8e-15.
* **B.** The four-field packet Galerkin.
* **C1.** Complete PBME from exact characteristics $P_t=P_0-t(a+a(z))$ with Wick moments.
* **C2.** Degree-two-projected PBME, exact in Fourier.
* **C3.** Projected PBME in the same packet basis.

**HCPCT relative L² error e(t) against Reference A** (D_G readout; D_W and Reference B identical to the digits shown):

| lattice | packets | h / w | e(0.05) | e(0.2) | e(0.5) | e(1) | e(1)/best approx. |
|---|---|---|---|---|---|---|---|
| P3 | 9 | 0.9 / 0.75 | 0.0142 | 0.0545 | 0.1055 | 0.1117 | 1.40 |
| P5 | 25 | 0.9 / 0.75 | 8.07e-3 | 0.0308 | 0.0590 | 0.0642 | 1.67 |
| P7 | 49 | 0.9 / 0.75 | 6.14e-3 | 0.0235 | 0.0454 | 0.0510 | 1.83 |
| P9 | 81 | 0.9 / 0.75 | 5.38e-3 | 0.0206 | 0.0402 | 0.0461 | 1.92 |
| R60 | 121 | 0.72 / 0.6 | 2.70e-3 | 4.52e-3 | 7.17e-3 | 8.87e-3 | 1.59 |
| R50 | 169 | 0.6 / 0.5 | 7.45e-4 | 8.60e-4 | 1.08e-3 | 1.34e-3 | 1.61 |

* **N2 PASS.** Monotone decrease P3 → P5 → P7.
* **N3 PASS.** P9 → R60 → R50, with $e_{\rm R50}(1)/e_{\rm P9}(1)=0.029$ against ≤ 0.1.
* **Why the spec sequence stalls.** It enlarges the domain at fixed $h/w$ and saturates at a resolution floor: P7 → P9 improves e(1) only from 0.051 to 0.046. This is the aliasing limit predicted in the runbook, which motivated the pre-registered refinement family. Refinement at fixed $h/w$ (fixed conditioning) converges, and Galerkin stays within a factor 1.0–1.9 of the best approximation in the same span.
* **Field errors at t = 1, R50:** ρ₁₁ 8.4e-4, ρ₂₂ 3.2e-4, ρ₁₂ 2.3e-4. Integrated population 1.00027 (exact 1).
* **Initial representation.** Exact for the w = σ lattices (6.9e-17). For w < σ, the projection error is 2.5e-3 (R60) and 7.4e-4 (R50).

**PBME at t = 1:**

| method | error |
|---|---|
| C1, complete PBME (symbol readout = D_G) | 0.452 |
| C1, D_W readout | 0.408 |
| C2, projected PBME exact | 0.276 |
| C3, projected PBME in the R50 basis | 0.276 |
| HCPCT, R50 | 1.34e-3 |

The difference HCPCT − C3, in the identical discretization, is 0.276 (relative M-norm). It is exactly the excess
term's action inside $V_2$, the vacuum-column (in-frame) term of G09-H/K.

## 5. Novelty assessment (spec §10)

**A. New numerical operation?**
* No. The paired cancellation is the correct assembly of the exact generator: the retained matrices equal the submitted ones to 2.8e-17.
* Assembling both terms with one $D_j$ makes the cancellation exact at the discrete level. This is a consistency property of any Galerkin discretization that uses a common basis, not a new operation.

**B. Anything beyond four-field QCLE propagation?**
* No (Theorem E; E1 ≤ 2.2e-13).
* HCPCT carries 11 instead of 4 unknowns per packet; the extra 7 (vacuum and coherence) stay at ≤ 4e-13.
* Dense linear-algebra cost grows by $(11/4)^3\approx21$.

**C. Does the arbitrary-order hierarchy enable a distinct operation?** No such operation is identified:
* On physical data the exact generator never leaves $V_2$, so no higher order is ever populated.
* The hierarchy's only nontrivial content is the PBME-versus-exact difference. That gives leakage diagnostics for *approximate* methods (manuscript; G09-K), not a new solver capability.
* Couplings to PBME trajectories were already shown to telescope (G09-K Theorem T) or to be impossible with measure-preserving flows (G09-H Prop. 4).
* The $G$-skewness of the 11-field system is the four-field skewness transported by $\mathsf B_u$.
* No nonphysical sector was propagated to manufacture a difference.

**D. Prior art.**
* Wan & Schofield (2000, 2002) solve the QCLE in the force basis by multithreads. HCPCT's packets carry no force-basis threads; on physical data they are a fixed Gaussian-basis Galerkin of the same four-field equation.
* Horenko, Salzmann, Schmidt & Schütte (2002) propagate QCLE densities and coherences with Gaussian phase-space packets of variable width. Horenko, Weiser, Schmidt & Schütte (2004) make the Gaussian/Dirac particle propagation fully adaptive with global error control. HCPCT on physical data is a restricted (fixed-width, common-translation) member of this four-field Gaussian-packet class.
* Kelly, van Zon, Schofield & Kapral (2012) show that the full mapping QCLE commutes with the physical projector and requires entangled trajectories, while PBME admits independent trajectories but does not commute. HCPCT's coupling is a linear Galerkin coupling; it is neither the entangled-trajectory construction nor an independent-trajectory method.

**What HCPCT adds.** A verified statement: assembling the PBME and excess terms in one packet basis reproduces exactly the
four-field packet Galerkin (Theorem E, with explicit residuals). This is a validation/consistency result for the
manuscript's closure, not an algorithm.

## 6. Limitations and assumptions

* **Model scope.** Frozen $R_0$ with $h(R_0)=0$: there is no nuclear streaming or electronic rotation, and a single momentum width (σ = 0.75), with t ≤ 1 (norm checks to 100).
* **Connection-term cancellation.** It holds only for fixed-width, common-translation packets.
* **Refinement family.** The resolution family (P9, R60, R50) was added to the spec's lattices before any numerical run, with the justification recorded in the runbook.
* **Trace.** It is not conserved by the packet Galerkin. Enforcing it breaks norm conservation.
* **Development steps (disclosed in Amendment 1).** Two measurement-code corrections in M1, made before its VM run, with no threshold change. Container development runs of M2 were used for timing only.

## 7. Decision

STRUCTURAL PASS, NUMERICAL PASS and NOVELTY FAIL give **MATHEMATICALLY VALID — ALGORITHMIC NOVELTY NOT ESTABLISHED.** HCPCT
should not be developed further as a new method; no other algorithm is started. Theorem E and the packet-level
cancellation residuals can serve as a validation statement for the manuscript (closure ⇒ exact lift of four-field
Galerkin), if the researcher wishes. No one-dimensional or conical-intersection extension without authorization.

## 7a. Reproducibility

**Code:**

| file | SHA-256 |
|---|---|
| `08_CODE/hgcp/g09l_hcpct.py` | 7318effd… |
| `08_CODE/scripts/g09l_M1.py` | 1b24777f… |
| `08_CODE/scripts/g09l_M2.py` | 5d89fd03… |
| `08_CODE/scripts/g09l_tables.py` | 214aa281… |

Dependencies unchanged: `g09k_hcdc.py` a357aa20…, `g09g_sector.py` 40939131…, `g09h_fiber.py` c03baa86….

**Runs** (all prefixed `S20261114-05_G09L_`, exit 0):

| run | wall s | RSS MB | output |
|---|---|---|---|
| M1 | 9.5 | 531 | bd44cf53… |
| M2_REF | 20.6 | 109 | c9894679… |
| M2_P3 | 7.0 | 121 | 9a65a7d0… |
| M2_P5 | 11.5 | 133 | d14394bc… |
| M2_P7 | 19.3 | 180 | 42c974f3… |
| M2_P9 | 28.5 | 264 | caed343c… |
| M2_R60 | 45.4 | 386 | d277e98b… |
| M2_R50 | 67.9 | 553 | 6818eedb… |
| tables | 2.9 | 79 | `g09l_tables.md` 9963b47c…, `g09l_summary.json` c5b036c8…, fig1 3d36a444…, fig2 d5ea846f… |

The calculations are deterministic. The newest mtime under `../src` stayed 1794514519.98.

## References

* C.-C. Wan, J. Schofield, J. Chem. Phys. 113, 7047 (2000); 116, 494 (2002).
* I. Horenko, C. Salzmann, B. Schmidt, C. Schütte, J. Chem. Phys. 117, 11075 (2002).
* I. Horenko, M. Weiser, B. Schmidt, C. Schütte, J. Chem. Phys. 120, 8913 (2004). doi:10.1063/1.1691015
* A. Kelly, R. van Zon, J. Schofield, R. Kapral, J. Chem. Phys. 136, 084101 (2012). doi:10.1063/1.3685420
* Internal: G09-G (CPAHP ≡ four-field solver), G09-H Prop. 4, G09-K Theorem T.
