# G09-P — Independent mathematical and numerical validation of closure-corrected trajectories (CCT)

Session S20261115-04 · instruction `06_LOCAL_EXECUTION/session_records/S20261115-04_G09P_SPEC.md` (sha256 5ba438af…) ·
runbook `S20261115-04_RUNBOOK.md` (gates registered before code; Amendments 1–7, each written before the runs it governs;
failed and superseded runs preserved) · checkpoints `S20261115-04_CHECKPOINTS.md`. All computation ran in the Cowork Linux
VM (host `claude`; 2 cores, 2 GB; every logged run < 120 s; production runs from `S20261115-04_QUEUE_v2.json`). Manuscript,
SI, submitted code, V6 package, G09-O derivations v1/v2, reports and run logs are unchanged; no manuscript text was edited.

## 0. Gate record and recommendation

| Gate | Result | Evidence |
|---|---|---|
| P0 G09-O reproducibility | **PASS** | 34 manifest entries, 49 runs, 26 independently recomputed quantities identical (`…_P0`) |
| P1 independent algebra | **FAIL (formal)** — no mathematical error found | P1a–f, P1h, P1i pass. P1g missed its own 10⁻³ rule: every failing entry is either the L1 initial-value quadrature error (\|measured − Taylor\| = 1.00 U₁) or the order-5 Taylor truncation for σ_y. The same rule applied to F2 data passes at t = 0.003125 (max 3.1×10⁻⁴; P2c) |
| P2 repartitioning | **PASS** | algebra exact; a₁, a₂ closed forms exact to 3×10⁻¹⁷; QCLE A ≡ B; QCLE vs quantum 8.5×10⁻¹³ |
| P3 numerical convergence | **PASS** | U for every value at T8; all momentum-resolved CCT errors at t = 0.8, 1.6 resolved |
| P4 nonlinear model | **FAIL (formal)** — registration errors | every measured order equals its analytic Taylor order; the registered predictions were wrong for ψ_I cos P, ψ_I sin P and ψ_I R in the traceless NL model (tr h′ = 0); σ_y Taylor truncation at t = 0.0125 |
| P5 statistical reliability | **FAIL (formal)** on P5c | P5a and P5b pass (max \|z\| = 2.53). Cumulative-s.e. slopes leave [−0.65, −0.35] for the ψ₄P² probe and for σ_zR, ψ_IR at t = 1.6 (standard sampler), identically for PBME and CCT (tails of the sampling weights) |
| P6 novelty | **PASS** (citation rule) | machinery established; contribution narrow (§8) |

**Registered outcome: REVISE.** A P1 failure blocks GO, and NO-GO AS A NOVEL ALGORITHM requires P1 to pass. None of the
three formal failures is a failure of CCT; all three are defects of our own registered tests, documented with numbers below.
The numerical GO criteria themselves are met: against traceless PBME (partition B), CCT gives resolved improvements for
8, 9, 9 of 9 physical observables at t = 0.1, 0.2, 0.4 and no resolved reversal at any T8 time.

What REVISE means here (no new algorithm; no benchmark started):
1. Re-register the Taylor comparison (threshold consistent with the 10 U resolution rule; Taylor order ≥ 6) and the P4c
   order predictions (analytic leading orders), then re-run the analysis only. The existing data indicate PASS.
2. Settle the novelty framing (§8). CCT is not a new class of algorithm: it is a deterministic evaluation, by trajectory
   sensitivities of the kind introduced by Polkovnikov (2003), of the first-order excess-coupling correction that Nassimi,
   Bonella and Kapral (2010) wrote in convolution form and did not evaluate. If this framing is judged insufficient for
   the revision, step 1 leads to NO-GO AS A NOVEL ALGORITHM, with every verified result below retained.
3. Restrict claims to short times (§7: s.e. ratio up to 771 at t = 2π) and use the traceless partition B by default.

## 1. Verified equations (deliverable 1)

Notation as in the instruction: $z=(z_r,z_p)$, $c=(z_r+iz_p)/2$, $\hbar=1$, $\varphi=(2\pi)^{-N}e^{-|z|^2/2}$,
$\mathbb H=$ real form of $h$, $p_{\hat\rho}=4c^\dagger\hat\rho c-\operatorname{tr}\hat\rho$,
$\psi_{\hat A}=c^\dagger\hat A c-\tfrac12\operatorname{tr}\hat A$; densities $\rho_W$, $\rho_m$, $\hat\rho$ and weights $\psi$ kept distinct.

| Eq. | Statement | Verification | Run |
|---|---|---|---|
| (1) | $H_m=\sum P^2/2M+V_b+\tfrac14[z^T\mathbb Hz-\operatorname{tr}\mathbb H]$ | identical to manuscript eq:Hm (l. 238) with $x=z/\sqrt2$; Hamilton's equations | P1a_r2 |
| (2) | $\dot z=J\mathbb Hz$, $\dot P=-V_b'-\tfrac14(z^T\mathbb H'z-\operatorname{tr}\mathbb H')$ | symbolic | P1a_r2 |
| (3)–(5) | $A=-f\cdot\nabla$, $C=-\tfrac14\sum(\partial_R\mathbb H)_{ik}\partial_{z_i}\partial_{z_k}\partial_P$ | $L(\varphi p_{\hat\rho})=\varphi p_{\mathcal L\hat\rho}$ identically, N = 2, 3, generic $h(R)$, $V(R)$, $\hat\rho(R,P)$; A alone and A − C fail. Sign and normalisation of C follow from the subsystem QCLE (manuscript eq:qcle), not from numerics; agrees with manuscript eq:mqcle-excess and eq:excess-raise | P1a_r2 |
| (6)–(9) | $\int\varphi\,p_{\hat\rho}\psi_{\hat A}=\operatorname{tr}(\hat\rho\hat A)$; $p=z_1^2+z_3^2-1$ | Wick (N = 2, 3), independent symbolic | P1a_r2 |
| (10)–(11) | Duhamel identity with remainder R2 | 8×8 random generators, t = 0.7: 3.9×10⁻¹⁶ | P1a_r2 |
| (12) | $A^\dagger=f\cdot\nabla$, $C^\dagger=+\tfrac14\sum(\partial_R\mathbb H)_{ik}\partial_{z_i}\partial_{z_k}\partial_P$ | exact Gaussian-weighted pairing on random polynomials (non-zero pairing) | P1a_r2 |
| (14)–(17) | Hermite raising; $C^2\rho_0\in V_4\oplus V_6$; $\langle O,C^2\rho_0\rangle=0$ for grade ≤ 2 | exact (§2) | P1a_r2 |
| (22)–(26) | jet equations incl. $D^3f$; third-order readout | symbolic chain rule; truncated-Taylor AD vs hand-coded jets (NL) | P1i_r2 |
| (27)–(28) | reduced flow; reduced $C^\dagger$ with $Q^*_{ab}=\tfrac14z^TS_a\mathbb H'S_bz$, $\tau^*_a=\tfrac12\operatorname{tr}(\mathbb H'S_a)$ | equals Eq. (12) on 5 random nonlinear polynomials and on the zero-pullback function $(s_0^2-\lvert S\rvert^2)g$ | P1h |
| (34) | $E[p_0]=1$, $E[p_0\psi_I]=1$, $E[p_0\psi_I^2]=3/2$ | exact | P1a_r2 |
| (35) | $\dot E_{\rm PBME}(0)=\tfrac14\operatorname{tr}(h'\hat A)\langle B'(P)\rangle_W$ | all 20 (partition, observable) pairs, 3×10⁻¹⁷ | P2a |
| (36)–(37) | $a_1^{(A)}[\cos P]=-(c_1/2)e^{-1/4}\sin P_0=-0.0560066$, $a_1^{(B)}=0$; $a_1[\sigma_z\cos P]=-(g/2)e^{-1/4}\sin P_0=-0.112013$ in both | exact | P2a |

The QCLE-reduction residuals, adjoint pairings and Wick identities were derived and coded independently of the G09-O
implementation (`g09p_p1a.py`, `g09p_p1h.py`, `g09p_sym.py`).

## 2. Hermite rules, error expansion and bounds (deliverable 2)

*Raising.* With $D_i=\partial_{z_i}$ acting on $\varphi\,q$, $D_i(\varphi He_n)=-\varphi He_{n+e_i}$ (checked for all
$|n|\le3$). Hence $C(\varphi He_n\,g(R,P))=-\tfrac14\sum(\partial_R\mathbb H)_{ik}\,\varphi He_{n+e_i+e_k}\,\partial_Pg$ raises
the Hermite grade by exactly two (manuscript eq:excess-raise).

*Proposition (physical sector).* $p_0=He_2(z_1)+He_2(z_3)+1\in V_0\oplus V_2$, so $C\rho_0\in V_2\oplus V_4$ and
$C^2\rho_0\in V_4\oplus V_6$. Physical observables $\psi_{\hat A}B(R,P)$ have grade ≤ 2, so by Hermite orthogonality
$\langle O,C^2\rho_0\rangle=0$; symbolically, every moment of degree ≤ 2 of $C^2\rho_0$ vanishes while a degree-4 moment
does not (P1f).

*Error expansion.* $E_{\rm PBME}(t)=t\langle C^\dagger O,\rho_0\rangle+O(t^2)$. Words with at least two C's start at
$t^2$, whose coefficient is $\tfrac12\langle O,C^2\rho_0\rangle=0$; therefore $E_{\rm CCT}=O(t^3)$. This is a lower bound;
the cubic coefficient is non-zero in the test model, e.g. $d_3[\sigma_z\cos P]=-0.018482$ (A) — not inferred from
numerics at round-off.

*Class bounds rechecked with new code* (generic $h_0,b_x,b_z,V$; a vanishing chain function implies a vanishing word):
PBME integrated ≥ 4 (A³C first non-vanishing), PBME position-resolved 2, CCT position-resolved ≥ 6 (witness A⁴CC), CCT
integrated ≥ 8 for σ_z and σ_x (witness A⁶CC for σ_z). **Correction:** for σ_y the two-C chains A³CA²C, A⁴CAC, A⁵CC of
length 7 do not vanish, so only the general bound O(t⁷) holds; Proposition 3(c) of the G09-O study notes
over-generalised from σ_z, σ_x (P1w runs). These are state-independent bounds; state-specific Taylor coefficients up to
order 5 are in `…_P1g_*`.

*Taylor check.* The reference-free correction ⟨ΔO⟩ = E_PBME − E_CCT matches $\sum_n(c_n-d_n)t^n$ to ≤ 5.4×10⁻⁶
relative (A, t = 0.003125, 0.0125). With the F2 best estimates (P2c), errors and corrections match their Taylor
polynomials at t = 0.003125 to ≤ 3.1×10⁻⁴ (A and B) and to ≤ 2.0×10⁻⁵ in the NL model.

## 3. Sensitivity equations (deliverable 3)

Jets $X_a,X_b,X_{aa},X_{ab},X_{aab}$ obey Eqs. (22)–(25) with
$\dot X_{aab}=Df\,X_{aab}+D^2f(X_{aa},X_b)+2D^2f(X_a,X_{ab})+D^3f(X_a,X_a,X_b)$; Eq. (26) gives the third-order readout.
For the NL model $D^3f_P=-24\beta\,u_Rv_Rw_R$ and $D^3f_S=2b''\times(u_Rv_Rw_S+\text{perms})$, $\partial^3_R\dot P=-24\beta$.
An automatic-differentiation flow in truncated Taylor arithmetic (independent of the hand-coded $Df,D^2f,D^3f$) agrees with
the jets to 4.1×10⁻¹⁶ (jets), 1.3×10⁻¹³ (readouts), 5.1×10⁻¹⁶ (κ) on 5 trajectories × 3 nodes; omitting $D^3f$ changes
$X_{aab}$ by 38 %. The general runner reproduces the G09-O runner on partition A to 2.3×10⁻¹³ (P1i_r2). Production uses
R-dependent $Q$ and $\tau$ and retains $D^3f$ (`08_CODE/hgcp/g09p_cct.py`).

## 4. Repartitioning (deliverable 4)

A: $V=\tfrac12M\omega^2R^2$, $h=c_1R\,I+(gR+\varepsilon)\sigma_z+\Delta\sigma_x$. B: $V=\tfrac12M\omega^2R^2+c_1R$,
$h=(gR+\varepsilon)\sigma_z+\Delta\sigma_x$; $c_1=0.3$, $g=0.6$, $\varepsilon=0.2$, $\Delta=0.4$, $M=\omega=1$, $R_0=1$, $P_0=0.5$.
Algebra (P2a): $\mathcal L^{(A)}=\mathcal L^{(B)}$ exactly; $A^{(A)}\ne A^{(B)}$ and $C^{(A)}\ne C^{(B)}$ on physical
densities, but $L^{(A)}(\varphi p)=L^{(B)}(\varphi p)$. Scalar PBME forces: $-c_1(s_0-1)$ (A) vs $-c_1$ (B). Second-order
coefficients (P2b, exact to 3×10⁻¹⁷ against the independent word expansion):
$a_2^{(A)}[\psi_IB]=[\tfrac12c_1M\omega^2R_0+\tfrac54c_1^2+c_1g+\tfrac34g^2]\langle B\rangle_W$,
$a_2^{(B)}[\psi_IB]=\tfrac34g^2\langle B\rangle_W$ for $B\in\{\cos P,\sin P\}$ (0.48697 and 0.18453 for $\cos P$).

Required conclusions (resolution labels from §5):
1. *PBME's leading scalar-force error disappears in B — yes, resolved.* $a_1^{(B)}[\psi_I\cos P]=a_1^{(B)}[\psi_I\sin P]=0$;
   fitted PBME orders A 0.79/1.03 → B 2.02/1.93 (Taylor 1 → 2); at t = 0.0125, \|E\| for ψ_I cos P falls from 6.2×10⁻⁴ (A) to
   2.9×10⁻⁵ (B).
2. *CCT's advantage survives against traceless PBME — yes, resolved.* CCT B vs PBME B: 6, 7, 7, 8, 9, 9, 9, 9 of 9
   resolved improvements at T8, the rest unresolved, no reversal. Median \|E_PBME,B\|/\|E_CCT,B\| over the nine:
   2.3×10⁵, 5.3×10⁴, 3.3×10³, 866, 266, 2.8×10³, 863, 24.5.
3. *CCT A and CCT B are consistent with the same exact QCLE — yes.* Both reproduce their own Taylor coefficients at
   t = 0.003125 (≤ 3.1×10⁻⁴); CCT orders ≥ 3 for all momentum observables (σ_z cos P: Taylor 3 in both; ψ_I cos P: 3 in A,
   4 in B); CCT B − CCT A unresolved for all nine at t = 0.003125. At finite times they differ, as allowed: CCT B is the
   more accurate for 8 of 9 at t = 0.8 and 1.6.
4. *Coherences and traceless electronic observables — accurate where resolved.* σ_x: PBME O(t⁴) (fit 4.00); the CCT
   error (9.3×10⁻¹⁵ at t = 0.0125, 1.1×10⁻¹¹ at 0.1) is below U through t = 0.2, and its slope 9.6 comes from the
   pre-asymptotic window 0.4–1.6 (consistent with, not a proof of, the ≥ 8 bound); σ_y: PBME O(t⁵) (fit 5.01), CCT below
   resolution through t = 0.4; at t = 1.6 CCT B reduces the σ_x error from 9.9×10⁻² to 4.0×10⁻³.
5. *The physical reference is invariant — yes.* The QCLE generators coincide (P2a), the grid solutions coincide
   (identically, because the solver assembles the same force matrix — not an independent test), the full quantum
   Hamiltonian is the same operator, and QCLE vs quantum is 8.5×10⁻¹³ (80 vs 120 states: 2.4×10⁻¹⁵).
6. *The CCT/PBME ordering changes for one observable.* σ_z cos P at t = 1.6: resolved reversal in A
   (\|E_PBME\| = 7.37×10⁻³, \|E_CCT\| = 1.81×10⁻²; G09-O at L1: 7.72×10⁻³, 1.73×10⁻²) but resolved improvement in B
   (6.77×10⁻² → 1.08×10⁻³). The A reversal reflects an unusually small PBME A error (9× smaller than PBME B), not a CCT
   defect; it is retained, not removed. PBME B vs PBME A is mixed (at t = 1.6: 4 better, 5 worse).

## 5. Converged error tables (deliverable 5)

Reference: full quantum (120 HO states) = subsystem QCLE for this linear model (model-specific equality, 8.5×10⁻¹³).
Levels (Amendment 3; the registered S* rule needed > 1.8×10⁵ points per CCT level and was infeasible under 120 s): block
S = {0.003125 … 0.4} best F2 (6,5,8) = 19 200 points, second F1 L1 (A: G09-O runs A/B; B: new); block L = {0.8, 1.6} best
F1 L2 = 39 690 points, second F2 (6,5,8). Production (n_q, Δt) = (4, 0.01) / (4, 0.02), hmax 0.4.
U = Δ_q + Δ_t + Δ_x + 2.4×10⁻¹⁵. Subset refinements (×35) bound Δ_q ≤ 4.4×10⁻¹¹ / 1.5×10⁻⁸ and Δ_t ≤ 4.6×10⁻¹⁰ /
2.5×10⁻⁷ (S / L); Δ_x dominates. Maximum U, block S / L: PBME A 1.7×10⁻⁷ / 7.2×10⁻⁴, CCT A 1.9×10⁻⁷ / 1.3×10⁻³, PBME B
6.3×10⁻⁹ / 1.3×10⁻³, CCT B 6.6×10⁻⁹ / 1.9×10⁻³. Unresolved physical entries (of 72): PBME A 4, PBME B 8, CCT A 32,
CCT B 34 — CCT errors at small t lie below U and are reported as unresolved, not as zero. Full tables: Appendix T1–T3.
Slopes (T3) come from the first three consecutive resolved times; a window starting at t ≥ 0.1 is not an asymptotic
order (e.g. CCT A ψ_I cos P: 0.91 from t = 0.4). Asymptotic orders are established by the Taylor comparison (§2).
Figure: `G09P_figures/g09p_fig_partition.png`.

## 6. Nonlinear-force experiment (deliverable 6)

$h=[gR+\varepsilon+\alpha R^2]\sigma_z+\Delta\sigma_x$, $V=\tfrac12M\omega^2R^2+\beta R^4$, α = 0.05, β = 0.01. Reference:
subsystem-QCLE grid, (L, n) = (8, 128) vs (10, 160) with Richardson in Δt: ≤ 1.7×10⁻¹³ for t ≤ 0.4 (QCLE ≠ quantum
here; no quantum comparison is claimed). CCT/PBME: F2 (6,5,8) best, F1 L1 second, (4, 0.01); max U(CCT) = 2.5×10⁻⁸.
- Taylor coefficients reproduced at t = 0.003125 (max 2.0×10⁻⁵); at t = 0.0125 σ_y deviates by 3.75×10⁻³ (order-5
  truncation; formal failure of the inherited P1g rule).
- Orders (Taylor in brackets): PBME σ_z cos P 0.97 [1], σ_z sin P 1.01 [1], ψ_I cos P 2.01 [2], ψ_I sin P 1.97 [2],
  σ_zR 2.00 [2], ψ_IR 4.00 [4]; CCT σ_z cos P 2.92 [3], σ_z sin P 3.02 [3], ψ_I cos P 4.04 [4], ψ_I sin P 3.6 [4,
  window from 0.025], ψ₄P² 2.00 [2]; position-resolved CCT unresolved; trace correction exactly 0. The registered
  windows [0.8, 1.2] and [1.8, 2.2] were wrong for the three ψ_I observables because tr h′ = 0 in this model.
- CCT improves on PBME for 9 (t ≤ 0.05) and 10 (t ≥ 0.1) of 11 entries, with no reversal (T4).
- D³f (post-registered diagnostic, Amendment 6): its effect on the correction grows ≈ t^5.5 and reaches 3.9×10⁻⁸ for σ_zR
  at t = 0.4 (U = 2.7×10⁻¹¹, \|E_CCT\| = 4.2×10⁻⁸), 2.2×10⁻⁸ for σ_z cos P (U = 1.2×10⁻⁸) and 2.1×10⁻⁷ for ψ₄P²; at
  t ≤ 0.1 it is below resolution. The experiment therefore tests D³f at the observable level only near t = 0.4; the
  identity itself is verified by AD (§3). Figure: `G09P_figures/g09p_fig_nonlinear.png`.

## 7. Monte Carlo uncertainty and variance (deliverable 7)

- P5a: Z = 4e^{-1/2} − 1 and the low-X mass agree with quadrature to 2×10⁻¹⁶; sampled E_φ[p₀g], g ∈ {1, n₁, n₂, n₁²,
  n₁n₂}, N = 10⁶, both samplers: max \|z\| = 1.01. PASS.
- P5b: MC vs deterministic best estimates at t = 0.4, 1.6 (A: G09-O MCs/MCo; B: 10 batches × 400 per sampler), all 11
  entries, PBME and CCT: max \|z\| = 2.53. PASS.
- P5c: cumulative-s.e. slopes (B) span [−0.80, +0.23]; outside [−0.65, −0.35] are the ψ₄P² probe (all four
  sampler/time cases) and σ_zR, ψ_IR at t = 1.6 with the standard sampler (−0.34, −0.31) — identical for PBME and CCT,
  i.e. tails of the (4n₁ − 1) × polynomial weights, not of the correction. Formal FAIL.
- P5d: the paired correction ⟨ΔO⟩ is resolved (≥ 3 s.e.) for all 11 entries at t = 0.4 in all four sets; at t = 1.6 for
  8/11 (A standard), 9/11 (A sign-optimal), 10/11 (B standard), 11/11 (B sign-optimal); the trace entry has ΔO ≡ 0.
- P5e: s.e.(CCT)/s.e.(PBME) over the nine physical observables (min/median/max). A: 1.00/1.03/1.2 (t = 0.8),
  0.95/1.12/1.4 (1.6), 0.97/2.16/8.0 (π), 37/369/771 (2π) — reproducing G09-O. B: 1.00/1.03/1.1, 0.97/1.08/1.2,
  1.00/1.62/3.3, 11/69/126. Useful-variance region (ratio ≤ 2 for all nine): t ≤ 1.6 in both partitions. B reduces the
  long-time growth about fivefold but does not remove it; a smaller deterministic bias is no evidence of long-time
  usefulness. Figure: `G09P_figures/g09p_fig_variance.png`.

## 8. Novelty assessment (deliverable 8)

Sources (exact bibliographic data; equation numbers as read in the arXiv versions):
- **KNK 2008** — H. Kim, A. Nassimi, R. Kapral, *Quantum-classical Liouville dynamics in the mapping basis*, J. Chem.
  Phys. **129**, 084102 (2008), doi:10.1063/1.2971041, arXiv:0903.0847. Mapping form of the QCLE: Poisson-bracket part
  plus a term with second mapping-variable and first bath-momentum derivatives; spin-boson simulated with the
  Poisson-bracket approximation. Equation numbers not checked in KNK itself (UNRESOLVED at equation level); the operator
  is checked through NBK Eq. (10).
- **NBK 2010** — A. Nassimi, S. Bonella, R. Kapral, *Analysis of the quantum-classical Liouville equation in the mapping
  basis*, J. Chem. Phys. **133**, 134115 (2010), doi:10.1063/1.3480018, arXiv:1006.2075. Eq. (10): excess term
  $-(\hbar/8)\,\partial_Rh^{\lambda\lambda'}(\partial^2_{r_\lambda r_{\lambda'}}+\partial^2_{p_\lambda p_{\lambda'}})\partial_P$ = our C.
  Eqs. (26), (29), (32): back-transformation to $\tfrac14\mathrm{Tr}'(\partial_R\hat V_c\,\partial_P\hat\rho_W)$, cancelling part
  of the back-transformed Poisson bracket (= P1b). Eqs. (36)–(38): effect on expectation values; Eq. (38) writes the
  higher-order correction as a time convolution, called difficult and not evaluated. Eqs. (40), (48): bath-momentum
  observables are affected directly (the structure of our Eq. (35)); populations and coherences only at higher order.
- **KvZSK 2012** — A. Kelly, R. van Zon, J. Schofield, R. Kapral, *Mapping quantum-classical Liouville equation:
  Projectors and trajectories*, J. Chem. Phys. **136**, 084101 (2012), doi:10.1063/1.3685420, arXiv:1201.1042. The full
  MQCL operator commutes with the physical-space projector, the Poisson-bracket operator does not; exact solution by
  entangled trajectories (Sec. III). Algorithm-level support from the abstract and introduction; equation numbers
  UNRESOLVED.
- **Polkovnikov 2003** — A. Polkovnikov, *Quantum corrections to the dynamics of interacting bosons: Beyond the truncated
  Wigner approximation*, Phys. Rev. A **68**, 053604 (2003), doi:10.1103/PhysRevA.68.053604, arXiv:cond-mat/0303628.
  Corrections beyond TWA as quantum scattering events: the nonlinear response of an observable to infinitesimal
  displacements along the classical evolution — the CCT evaluation principle.
- **Polkovnikov 2010** — A. Polkovnikov, *Phase space representation of quantum dynamics*, Ann. Phys. **325**, 1790
  (2010), doi:10.1016/j.aop.2010.02.006, arXiv:0905.3384 (DOI verified; volume and page from memory). Systematic
  corrections as stochastic quantum jumps along classical trajectories, or nonlinear responses to them.
- **Forward–backward and jump methods** — C.-Y. Hsieh, R. Kapral, J. Chem. Phys. **137**, 22A507 (2012),
  doi:10.1063/1.4736841 (forward/backward coherent-state mapping trajectories, bath on a mean potential); C.-Y. Hsieh,
  R. Kapral, *Analysis of the forward-backward trajectory solution for the mixed quantum-classical Liouville equation*
  (2013; title verified, J. Chem. Phys. **138**, 134110 from memory: UNRESOLVED); R. Kapral, G. Ciccotti, J. Chem. Phys.
  **110**, 8919 (1999) and D. MacKernan, G. Ciccotti, R. Kapral, J. Phys. Chem. B **112**, 424 (2008) (stochastic
  surface-hopping / Trotter solutions, non-perturbative in the coupling).

**A — established machinery:** Duhamel expansion in a third-order phase-space operator, evaluated by the nonlinear
response of classical trajectories (Polkovnikov 2003, 2010); Heisenberg propagation along characteristics.
**B — established MQCLE physics:** the excess operator, its sign and normalisation (KNK 2008; NBK Eq. (10)); its
back-reaction meaning (NBK Eqs. (26)–(32)); its direct first-order effect on bath-momentum observables (NBK Eqs.
(36)–(48)); Poisson-bracket dynamics leaving the physical space (KvZSK 2012); exact, non-perturbative trajectory
solutions (entangled trajectories, FBTS, jump methods).
**C — possible contributions** (not found in the sources above; not found ≠ never published): (i) a deterministic,
verified evaluation of the first-order correction that NBK Eq. (38) wrote but did not evaluate, with third-order jets
including D³f; (ii) the grade-raising selection rule giving E_CCT = O(t³) with non-zero cubic term, and the class bounds
of §2 (σ_y corrected); (iii) the exact partition dependence (a₁, a₂): the traceless partition removes PBME's O(t)
scalar-force error for ψ_I observables.

**Decisive question — is CCT an original numerical algorithm?** No. Item (i) combines B's equation with A's evaluation
technique; as an algorithm it is a first-order perturbative correction costing ≈ 850 × PBME (G09-O), with variance growth
beyond t ≈ π. The defensible originality is analytical (ii, iii) plus the verification. No stronger claim is supported.

## 9. Errors and corrections found (deliverable 9)

1. G09-O study notes, Proposition 3(c): wrong for σ_y (length-7 two-C chains survive; bound O(t⁷), not O(t⁸)).
2. G09-O t = 1.6 σ_z cos P reversal: confirmed with converged data for A; it is partition-specific (absent in B).
3. Our P1g rule: 10⁻³ threshold inconsistent with the 10 U resolution rule, and Taylor truncation at order 5 too low
   for σ_y at t = 0.0125 — formal failures in P1 and P4.
4. Our P4c order predictions ignored tr h′ = 0 in the traceless NL model (ψ_I observables).
5. Our P5c test: cumulative-s.e. slopes are sensitive to weight tails that PBME and CCT share.
6. Harness and analysis errors, all preserved and rerun under new ids: P1a v1 (undeclared real functions; trivially zero
   pairing), P1g_A (JSON), P1i (unvectorised, timeout), P5a and TABLES v1 (MC weights carry no 1/N; Amendment 7).
7. The QCLE grid A ≡ B equality holds by construction; independence comes from the quantum reference.

## 10. Provenance

Runs `runs/S20261115-04_G09P_*` (host `claude`): P0, P1a(_r2), P1g_{A,A_r2,B,NL}, P1h, P1i(_r2), P1w_* (5), P2a,
REF_{A,B,NL_n128,NL_n160}, P3a_{A,B,NL}, P3b_{A,B}, CS_F2 (24), CS_F1_B (6), CL_F2 (20), CL_F1L2 (36), CN_F2 (16), CN_F1
(8), D3probe, P5a(_r2), MCB_s/o (20), LB (20), TABLES(_r2), FIGS(_r2). Code: `08_CODE/hgcp/g09p_cct.py`, `g09p_ref.py`;
scripts `08_CODE/scripts/g09p_*.py`; hashes in `S20261115-04_code_manifest.sha256` and `S20261115-04_docs_manifest.sha256`.
Generated tables: `runs/S20261115-04_G09P_TABLES_r2/g09p_tables.{json,md}` (sha256 59e39504…, b1390e7f…).

# Appendix — generated tables (verbatim from TABLES_r2)

E = reference − method; U = Δ_q + Δ_t + Δ_x (+ reference); '*' = unresolved (|E| < 10U).

## T1. Partitions A/B: errors at T8 (value ± U)

| obs | t | PBME A | PBME B | CCT A | CCT B |
|---|---|---|---|---|---|
| Sz*1 | 0.003125 | -9.992e-16 ± 2.9e-15* | -7.772e-16 ± 2.5e-15* | -9.992e-16 ± 2.9e-15* | -7.772e-16 ± 2.5e-15* |
| Sz*1 | 0.0125 | +8.549e-15 ± 2.8e-14* | +8.438e-15 ± 2.9e-14* | -1.221e-15 ± 2.8e-14* | -1.110e-15 ± 2.9e-14* |
| Sz*1 | 0.05 | +4.000e-11 ± 4.3e-12* | +4.001e-11 ± 4.2e-12* | -3.640e-13 ± 4.3e-12* | -3.639e-13 ± 4.2e-12* |
| Sz*1 | 0.1 | +2.592e-09 ± 1.2e-11 | +2.595e-09 ± 1.1e-11 | -2.699e-12 ± 1.2e-11* | -2.699e-12 ± 1.1e-11* |
| Sz*1 | 0.2 | +1.652e-07 ± 5.9e-11 | +1.661e-07 ± 3.9e-11 | -2.350e-11 ± 5.9e-11* | -2.350e-11 ± 3.9e-11* |
| Sz*1 | 0.4 | +9.950e-06 ± 1.4e-10 | +1.014e-05 ± 3.8e-11 | +6.090e-12 ± 1.4e-10* | -1.861e-11 ± 3.3e-11* |
| Sz*1 | 0.8 | +4.682e-04 ± 4.2e-09 | +5.048e-04 ± 4.0e-09 | +3.113e-07 ± 4.8e-09 | +2.770e-07 ± 4.5e-09 |
| Sz*1 | 1.6 | +5.616e-03 ± 1.4e-08 | +1.106e-02 ± 8.4e-09 | -4.306e-05 ± 1.8e-08 | +2.700e-04 ± 9.9e-09 |
| Sx*1 | 0.003125 | +2.288e-12 ± 2.8e-15 | +2.288e-12 ± 2.8e-15 | -7.147e-16 ± 2.8e-15* | -7.274e-16 ± 2.8e-15* |
| Sx*1 | 0.0125 | +5.859e-10 ± 8.6e-14 | +5.859e-10 ± 7.5e-14 | +9.302e-15 ± 8.5e-14* | +9.293e-15 ± 7.5e-14* |
| Sx*1 | 0.05 | +1.498e-07 ± 1.4e-11 | +1.498e-07 ± 1.2e-11 | +2.050e-12 ± 1.4e-11* | +2.050e-12 ± 1.2e-11* |
| Sx*1 | 0.1 | +2.385e-06 ± 3.9e-11 | +2.385e-06 ± 3.0e-11 | +1.100e-11 ± 3.8e-11* | +1.100e-11 ± 2.9e-11* |
| Sx*1 | 0.2 | +3.746e-05 ± 1.7e-10 | +3.746e-05 ± 1.0e-10 | +8.911e-11 ± 1.7e-10* | +8.619e-11 ± 9.9e-11* |
| Sx*1 | 0.4 | +5.595e-04 ± 3.5e-10 | +5.576e-04 ± 5.4e-11 | +1.178e-08 ± 3.1e-10 | +8.997e-09 ± 1.1e-11 |
| Sx*1 | 0.8 | +7.598e-03 ± 1.7e-08 | +7.262e-03 ± 1.4e-08 | +9.227e-06 ± 2.0e-08 | +6.292e-06 ± 1.7e-08 |
| Sx*1 | 1.6 | +1.147e-01 ± 1.9e-07 | +9.903e-02 ± 3.5e-07 | +7.284e-03 ± 1.9e-07 | +4.036e-03 ± 3.7e-07 |
| Sy*1 | 0.003125 | +5.112e-15 ± 2.8e-15* | +5.096e-15 ± 2.6e-15* | -6.232e-16 ± 2.7e-15* | -6.384e-16 ± 2.5e-15* |
| Sy*1 | 0.0125 | +5.818e-12 ± 8.4e-14 | +5.818e-12 ± 2.6e-14 | -5.936e-14 ± 8.4e-14* | -5.938e-14 ± 2.6e-14* |
| Sy*1 | 0.05 | +6.053e-09 ± 1.3e-11 | +6.055e-09 ± 5.2e-12 | -7.850e-12 ± 1.3e-11* | -7.850e-12 ± 5.2e-12* |
| Sy*1 | 0.1 | +1.947e-07 ± 4.0e-11 | +1.950e-07 ± 1.9e-11 | -2.761e-11 ± 4.0e-11* | -2.761e-11 ± 1.9e-11* |
| Sy*1 | 0.2 | +6.170e-06 ± 2.2e-10 | +6.210e-06 ± 1.2e-10 | -1.009e-10 ± 2.2e-10* | -1.015e-10 ± 1.3e-10* |
| Sy*1 | 0.4 | +1.807e-04 ± 6.2e-10 | +1.853e-04 ± 4.9e-10 | +4.352e-09 ± 6.2e-10* | +3.470e-09 ± 4.9e-10* |
| Sy*1 | 0.8 | +3.774e-03 ± 9.5e-09 | +4.195e-03 ± 9.4e-09 | +5.292e-06 ± 7.1e-09 | +4.858e-06 ± 7.2e-09 |
| Sy*1 | 1.6 | -8.109e-03 ± 2.0e-07 | +2.203e-02 ± 1.1e-07 | -1.825e-03 ± 2.5e-07 | +1.556e-03 ± 1.7e-07 |
| psi0*1 | 0.003125 | +0.000e+00 ± 3.3e-15* | +0.000e+00 ± 3.6e-15* | +0.000e+00 ± 3.3e-15* | +0.000e+00 ± 3.6e-15* |
| psi0*1 | 0.0125 | +0.000e+00 ± 3.3e-15* | +0.000e+00 ± 3.6e-15* | +0.000e+00 ± 3.3e-15* | +0.000e+00 ± 3.6e-15* |
| psi0*1 | 0.05 | +2.220e-16 ± 3.3e-15* | +2.220e-16 ± 3.6e-15* | +2.220e-16 ± 3.3e-15* | +2.220e-16 ± 3.6e-15* |
| psi0*1 | 0.1 | +0.000e+00 ± 3.3e-15* | +0.000e+00 ± 3.6e-15* | +0.000e+00 ± 3.3e-15* | +0.000e+00 ± 3.6e-15* |
| psi0*1 | 0.2 | +0.000e+00 ± 3.3e-15* | +0.000e+00 ± 3.6e-15* | +0.000e+00 ± 3.3e-15* | +0.000e+00 ± 3.6e-15* |
| psi0*1 | 0.4 | +2.220e-16 ± 3.3e-15* | +2.220e-16 ± 3.6e-15* | +2.220e-16 ± 3.3e-15* | +2.220e-16 ± 3.6e-15* |
| psi0*1 | 0.8 | -2.220e-16 ± 2.4e-15* | -2.220e-16 ± 2.4e-15* | -2.220e-16 ± 2.4e-15* | -2.220e-16 ± 2.4e-15* |
| psi0*1 | 1.6 | -8.882e-16 ± 2.4e-15* | -8.882e-16 ± 2.4e-15* | -8.882e-16 ± 2.4e-15* | -8.882e-16 ± 2.4e-15* |
| Sz*R | 0.003125 | +1.465e-06 ± 2.9e-15 | +1.465e-06 ± 2.6e-15 | -4.441e-16 ± 2.9e-15* | -4.441e-16 ± 2.9e-15* |
| Sz*R | 0.0125 | +2.344e-05 ± 5.1e-14 | +2.344e-05 ± 5.2e-14 | +0.000e+00 ± 5.1e-14* | +0.000e+00 ± 5.2e-14* |
| Sz*R | 0.05 | +3.748e-04 ± 8.2e-12 | +3.748e-04 ± 8.0e-12 | -4.738e-13 ± 8.2e-12* | -4.741e-13 ± 8.0e-12* |
| Sz*R | 0.1 | +1.496e-03 ± 2.4e-11 | +1.496e-03 ± 2.1e-11 | -4.541e-12 ± 2.4e-11* | -4.539e-12 ± 2.1e-11* |
| Sz*R | 0.2 | +5.942e-03 ± 1.1e-10 | +5.942e-03 ± 7.6e-11 | -5.395e-11 ± 1.1e-10* | -5.156e-11 ± 7.6e-11* |
| Sz*R | 0.4 | +2.311e-02 ± 2.6e-10 | +2.311e-02 ± 6.1e-11 | -9.864e-09 ± 2.5e-10 | -7.582e-09 ± 5.2e-11 |
| Sz*R | 0.8 | +8.288e-02 ± 8.7e-09 | +8.315e-02 ± 7.6e-09 | -7.898e-06 ± 9.9e-09 | -5.513e-06 ± 8.6e-09 |
| Sz*R | 1.6 | +1.859e-01 ± 9.6e-08 | +1.970e-01 ± 2.3e-07 | -5.989e-03 ± 6.8e-08 | -3.535e-03 ± 2.4e-07 |
| psi0*R | 0.003125 | +7.324e-07 ± 3.6e-15 | +0.000e+00 ± 3.1e-15* | +2.220e-16 ± 4.0e-15* | +0.000e+00 ± 3.1e-15* |
| psi0*R | 0.0125 | +1.172e-05 ± 1.3e-14 | +1.554e-15 ± 1.1e-14* | +1.554e-15 ± 1.2e-14* | +1.554e-15 ± 1.1e-14* |
| psi0*R | 0.05 | +1.875e-04 ± 1.2e-12 | +1.563e-13 ± 1.0e-12* | +1.588e-13 ± 1.2e-12* | +1.597e-13 ± 1.0e-12* |
| psi0*R | 0.1 | +7.494e-04 ± 2.8e-12 | -5.875e-13 ± 2.4e-12* | +2.378e-13 ± 2.8e-12* | +2.456e-13 ± 2.4e-12* |
| psi0*R | 0.2 | +2.990e-03 ± 1.1e-11 | -2.159e-10 ± 7.3e-12 | -1.870e-12 ± 1.0e-11* | -1.725e-12 ± 7.3e-12* |
| psi0*R | 0.4 | +1.184e-02 ± 3.1e-11 | -5.376e-08 ± 1.5e-12 | -9.561e-11 ± 2.8e-11* | -1.955e-11 ± 1.4e-12 |
| psi0*R | 0.8 | +4.548e-02 ± 6.9e-10 | -1.198e-05 ± 1.5e-09 | -7.379e-08 ± 8.6e-10 | -5.168e-09 ± 1.5e-09* |
| psi0*R | 1.6 | +1.519e-01 ± 4.0e-09 | -1.687e-03 ± 6.1e-09 | -8.446e-05 ± 4.2e-09 | -2.255e-05 ± 6.1e-09 |
| Sz*cosP | 0.003125 | -3.435e-04 ± 3.6e-10 | -3.450e-04 ± 3.6e-10 | -5.448e-10 ± 3.6e-10* | -3.983e-10 ± 3.6e-10* |
| Sz*cosP | 0.0125 | -1.295e-03 ± 3.6e-10 | -1.319e-03 ± 3.6e-10 | -3.263e-08 ± 3.6e-10 | -2.468e-08 ± 3.6e-10 |
| Sz*cosP | 0.05 | -3.864e-03 ± 3.7e-10 | -4.269e-03 ± 3.7e-10 | -1.394e-06 ± 3.7e-10 | -1.267e-06 ± 3.7e-10 |
| Sz*cosP | 0.1 | -4.044e-03 ± 3.7e-10 | -5.721e-03 ± 3.7e-10 | -3.365e-06 ± 3.6e-10 | -6.629e-06 ± 3.7e-10 |
| Sz*cosP | 0.2 | +6.964e-03 ± 7.3e-10 | +1.949e-04 ± 3.6e-10 | +9.678e-05 ± 7.7e-10 | +4.037e-06 ± 3.6e-10 |
| Sz*cosP | 0.4 | +6.407e-02 ± 1.2e-07 | +4.195e-02 ± 1.4e-09 | +2.160e-03 ± 1.3e-07 | +7.751e-04 ± 1.5e-09 |
| Sz*cosP | 0.8 | +1.583e-01 ± 3.0e-07 | +1.395e-01 ± 5.9e-07 | +1.248e-02 ± 5.3e-07 | +7.613e-03 ± 7.3e-07 |
| Sz*cosP | 1.6 | +7.371e-03 ± 1.1e-05 | +6.773e-02 ± 4.0e-05 | -1.809e-02 ± 1.1e-05 | -1.082e-03 ± 6.5e-05 |
| Sz*sinP | 0.003125 | +6.443e-04 ± 1.9e-10 | +6.435e-04 ± 1.9e-10 | +1.043e-09 ± 1.9e-10* | +7.573e-10 ± 1.9e-10* |
| Sz*sinP | 0.0125 | +2.618e-03 ± 1.9e-10 | +2.605e-03 ± 1.9e-10 | +6.786e-08 ± 1.9e-10 | +4.887e-08 ± 1.9e-10 |
| Sz*sinP | 0.05 | +1.103e-02 ± 1.5e-10 | +1.086e-02 ± 1.5e-10 | +4.618e-06 ± 1.6e-10 | +3.260e-06 ± 1.6e-10 |
| Sz*sinP | 0.1 | +2.303e-02 ± 1.0e-10 | +2.257e-02 ± 1.1e-10 | +3.856e-05 ± 1.1e-10 | +2.699e-05 ± 1.2e-10 |
| Sz*sinP | 0.2 | +4.627e-02 ± 2.2e-10 | +4.609e-02 ± 3.8e-11 | +2.970e-04 ± 2.5e-10 | +2.166e-04 ± 5.5e-11 |
| Sz*sinP | 0.4 | +6.701e-02 ± 1.6e-07 | +7.751e-02 ± 3.9e-09 | +1.242e-03 ± 1.8e-07 | +1.347e-03 ± 4.2e-09 |
| Sz*sinP | 0.8 | -3.539e-02 ± 8.0e-07 | +2.973e-02 ± 4.4e-07 | -9.300e-03 ± 1.1e-06 | +1.242e-03 ± 5.6e-07 |
| Sz*sinP | 1.6 | -1.489e-01 ± 1.9e-05 | -8.745e-02 ± 6.3e-06 | -2.006e-02 ± 3.4e-05 | -6.814e-03 ± 9.0e-07 |
| psi0*cosP | 0.003125 | -1.702e-04 ± 3.6e-10 | +1.808e-06 ± 3.6e-10 | -3.426e-10 ± 3.6e-10* | +8.001e-12 ± 3.6e-10* |
| psi0*cosP | 0.0125 | -6.231e-04 ± 3.6e-10 | +2.921e-05 ± 3.6e-10 | -2.026e-08 ± 3.6e-10 | +5.539e-10 ± 3.6e-10* |
| psi0*cosP | 0.05 | -1.528e-03 ± 3.7e-10 | +4.833e-04 ± 3.7e-10 | -7.532e-07 ± 3.7e-10 | +1.451e-07 ± 3.7e-10 |
| psi0*cosP | 0.1 | -3.479e-04 ± 3.6e-10 | +1.997e-03 ± 3.6e-10 | +7.538e-08 ± 3.6e-10 | +2.393e-06 ± 3.6e-10 |
| psi0*cosP | 0.2 | +1.036e-02 ± 7.8e-10 | +8.192e-03 ± 2.6e-10 | +9.740e-05 ± 8.1e-10 | +3.864e-05 ± 2.7e-10 |
| psi0*cosP | 0.4 | +5.667e-02 ± 1.3e-07 | +2.952e-02 ± 6.3e-09 | +1.837e-03 ± 1.5e-07 | +5.180e-04 ± 6.6e-09 |
| psi0*cosP | 0.8 | +1.191e-01 ± 5.4e-07 | +4.980e-02 ± 8.7e-08 | +9.497e-03 ± 8.1e-07 | +2.502e-03 ± 1.1e-07 |
| psi0*cosP | 1.6 | -1.874e-02 ± 7.7e-06 | -4.244e-02 ± 1.0e-06 | -1.454e-02 ± 1.2e-05 | -5.457e-03 ± 3.5e-07 |
| psi0*sinP | 0.003125 | +3.229e-04 ± 1.9e-10 | +9.734e-07 ± 1.9e-10 | +6.658e-10 ± 1.9e-10* | +4.308e-12 ± 1.9e-10* |
| psi0*sinP | 0.0125 | +1.321e-03 ± 1.9e-10 | +1.504e-05 ± 1.9e-10 | +4.344e-08 ± 1.9e-10 | +2.842e-10 ± 1.9e-10* |
| psi0*sinP | 0.05 | +5.681e-03 ± 1.5e-10 | +2.050e-04 ± 1.6e-10 | +2.991e-06 ± 1.6e-10 | +6.067e-08 ± 1.6e-10 |
| psi0*sinP | 0.1 | +1.201e-02 ± 1.1e-10 | +6.206e-04 ± 1.2e-10 | +2.510e-05 ± 1.1e-10 | +7.166e-07 ± 1.2e-10 |
| psi0*sinP | 0.2 | +2.362e-02 ± 2.5e-10 | +8.225e-04 ± 5.8e-11 | +1.888e-04 ± 2.7e-10 | +3.091e-06 ± 5.8e-11 |
| psi0*sinP | 0.4 | +2.451e-02 ± 1.7e-07 | -9.123e-03 ± 4.2e-09 | +5.431e-04 ± 1.9e-07 | -1.820e-04 ± 4.5e-09 |
| psi0*sinP | 0.8 | -9.256e-02 ± 1.9e-07 | -8.240e-02 ± 1.2e-07 | -1.138e-02 ± 2.6e-07 | -4.821e-03 ± 1.5e-07 |
| psi0*sinP | 1.6 | -2.106e-01 ± 2.0e-06 | -1.404e-01 ± 1.3e-05 | -3.038e-02 ± 1.1e-05 | -1.085e-02 ± 2.3e-05 |
| psi4*P2 | 0.003125 | +4.431e-02 ± 1.1e-14 | +2.957e-02 ± 1.1e-14 | +3.164e-05 ± 1.1e-14 | +1.406e-05 ± 1.4e-14 |
| psi4*P2 | 0.0125 | +1.689e-01 ± 4.4e-13 | +1.132e-01 ± 3.5e-13 | +5.062e-04 ± 4.5e-13 | +2.250e-04 ± 3.5e-13 |
| psi4*P2 | 0.05 | +5.413e-01 ± 5.8e-11 | +3.698e-01 ± 5.1e-11 | +8.090e-03 ± 6.0e-11 | +3.595e-03 ± 4.9e-11 |
| psi4*P2 | 0.1 | +7.218e-01 ± 1.2e-10 | +5.168e-01 ± 1.2e-10 | +3.225e-02 ± 1.3e-10 | +1.432e-02 ± 1.1e-10 |
| psi4*P2 | 0.2 | +2.710e-03 ± 6.1e-10 | +1.421e-01 ± 3.5e-10 | +1.272e-01 ± 2.3e-10 | +5.636e-02 ± 2.5e-10 |
| psi4*P2 | 0.4 | -5.423e+00 ± 2.2e-09 | -3.076e+00 ± 1.1e-10 | +4.805e-01 ± 1.4e-09 | +2.112e-01 ± 3.1e-10 |
| psi4*P2 | 0.8 | -2.608e+01 ± 7.9e-08 | -1.550e+01 ± 1.3e-07 | +1.503e+00 ± 1.2e-07 | +6.378e-01 ± 1.5e-07 |
| psi4*P2 | 1.6 | -4.788e+01 ± 7.2e-04 | -2.744e+01 ± 1.3e-03 | +3.546e+00 ± 1.3e-03 | +1.076e+00 ± 1.9e-03 |

## T2. Resolved comparisons over the nine physical observables (improvement/reversal/unresolved)

| pair | 0.003125 | 0.0125 | 0.05 | 0.1 | 0.2 | 0.4 | 0.8 | 1.6 |
|---|---|---|---|---|---|---|---|---|
| CCT_A_vs_PBME_A | 7/0/2 | 8/0/1 | 8/0/1 | 9/0/0 | 9/0/0 | 9/0/0 | 9/0/0 | 8/1/0 |
| CCT_B_vs_PBME_B | 6/0/3 | 7/0/2 | 7/0/2 | 8/0/1 | 9/0/0 | 9/0/0 | 9/0/0 | 9/0/0 |
| CCT_A_vs_PBME_B | 6/0/3 | 7/0/2 | 7/0/2 | 8/0/1 | 9/0/0 | 9/0/0 | 9/0/0 | 9/0/0 |
| PBME_B_vs_PBME_A | 4/1/4 | 4/1/4 | 4/1/4 | 3/2/4 | 6/2/1 | 5/4/0 | 6/3/0 | 4/5/0 |
| CCT_B_vs_CCT_A | 0/0/9 | 4/0/5 | 4/0/5 | 2/2/5 | 4/0/5 | 3/1/5 | 8/0/1 | 8/1/0 |

## T3. Short-time orders: first three consecutive resolved times (slope) vs leading Taylor order (P1g)

| model | method | obs | slope | from t | Taylor |
|---|---|---|---|---|---|
| A | PBME | Sz*1 | 5.95 | 0.10 | — |
| A | PBME | Sx*1 | 4.00 | 0.00 | 4 |
| A | PBME | Sy*1 | 5.01 | 0.01 | 5 |
| A | PBME | psi0*1 | — | — | — |
| A | PBME | Sz*R | 2.00 | 0.00 | 2 |
| A | PBME | psi0*R | 2.00 | 0.00 | 2 |
| A | PBME | Sz*cosP | 0.87 | 0.00 | 1 |
| A | PBME | Sz*sinP | 1.02 | 0.00 | 1 |
| A | PBME | psi0*cosP | 0.79 | 0.00 | 1 |
| A | PBME | psi0*sinP | 1.03 | 0.00 | 1 |
| A | PBME | psi4*P2 | 0.90 | 0.00 | 1 |
| A | CCT | Sz*1 | — | — | — |
| A | CCT | Sx*1 | 9.62 | 0.40 | — |
| A | CCT | Sy*1 | — | — | — |
| A | CCT | psi0*1 | — | — | — |
| A | CCT | Sz*R | 9.61 | 0.40 | — |
| A | CCT | psi0*R | — | — | — |
| A | CCT | Sz*cosP | 2.30 | 0.01 | 3 |
| A | CCT | Sz*sinP | 3.05 | 0.01 | 3 |
| A | CCT | psi0*cosP | 0.91 | 0.01 | 3 |
| A | CCT | psi0*sinP | 3.06 | 0.01 | 3 |
| A | CCT | psi4*P2 | 2.00 | 0.00 | 2 |
| B | PBME | Sz*1 | 5.97 | 0.10 | — |
| B | PBME | Sx*1 | 4.00 | 0.00 | 4 |
| B | PBME | Sy*1 | 5.01 | 0.01 | 5 |
| B | PBME | psi0*1 | — | — | — |
| B | PBME | Sz*R | 2.00 | 0.00 | 2 |
| B | PBME | psi0*R | 7.88 | 0.20 | — |
| B | PBME | Sz*cosP | 0.91 | 0.00 | 1 |
| B | PBME | Sz*sinP | 1.02 | 0.00 | 1 |
| B | PBME | psi0*cosP | 2.02 | 0.00 | 2 |
| B | PBME | psi0*sinP | 1.93 | 0.00 | 2 |
| B | PBME | psi4*P2 | 0.91 | 0.00 | 1 |
| B | CCT | Sz*1 | — | — | — |
| B | CCT | Sx*1 | 9.39 | 0.40 | — |
| B | CCT | Sy*1 | — | — | — |
| B | CCT | psi0*1 | — | — | — |
| B | CCT | Sz*R | 9.42 | 0.40 | — |
| B | CCT | psi0*R | — | — | — |
| B | CCT | Sz*cosP | 2.71 | 0.01 | 3 |
| B | CCT | Sz*sinP | 3.04 | 0.01 | 3 |
| B | CCT | psi0*cosP | 4.03 | 0.05 | 4 |
| B | CCT | psi0*sinP | 2.84 | 0.05 | 4 |
| B | CCT | psi4*P2 | 2.00 | 0.00 | 2 |

## T4. Nonlinear model: errors against the converged subsystem-QCLE reference

| obs | t | PBME | CCT | CCT vs PBME |
|---|---|---|---|---|
| Sz*1 | 0.003125 | -1.332e-15 ± 1.5e-15* | -1.332e-15 ± 1.5e-15* | unresolved |
| Sz*1 | 0.00625 | -1.110e-15 ± 3.7e-15* | -1.221e-15 ± 3.4e-15* | unresolved |
| Sz*1 | 0.0125 | +1.454e-14 ± 9.0e-15* | -1.887e-15 ± 9.0e-15* | unresolved |
| Sz*1 | 0.025 | +1.044e-12 ± 1.3e-13* | -8.993e-15 ± 1.3e-13* | unresolved |
| Sz*1 | 0.05 | +6.744e-11 ± 3.9e-12 | -2.909e-13 ± 3.9e-12* | unresolved |
| Sz*1 | 0.1 | +4.356e-09 ± 1.5e-11 | -3.738e-12 ± 1.5e-11* | improvement |
| Sz*1 | 0.2 | +2.776e-07 ± 5.5e-11 | -3.757e-11 ± 5.5e-11* | improvement |
| Sz*1 | 0.4 | +1.656e-05 ± 1.3e-11 | -1.524e-09 ± 2.1e-12 | improvement |
| Sx*1 | 0.003125 | +3.148e-12 ± 5.9e-16 | +5.814e-17 ± 5.8e-16* | improvement |
| Sx*1 | 0.00625 | +5.037e-11 ± 1.4e-15 | +3.242e-18 ± 1.3e-15* | improvement |
| Sx*1 | 0.0125 | +8.062e-10 ± 1.1e-14 | +1.213e-15 ± 1.1e-14* | improvement |
| Sx*1 | 0.025 | +1.291e-08 ± 4.2e-13 | +5.475e-14 ± 4.2e-13* | improvement |
| Sx*1 | 0.05 | +2.064e-07 ± 1.4e-11 | +1.732e-12 ± 1.3e-11* | improvement |
| Sx*1 | 0.1 | +3.289e-06 ± 5.1e-11 | +1.719e-11 ± 5.0e-11* | improvement |
| Sx*1 | 0.2 | +5.135e-05 ± 1.8e-10 | +1.537e-10 ± 1.7e-10* | improvement |
| Sx*1 | 0.4 | +7.397e-04 ± 9.8e-11 | +3.895e-08 ± 1.9e-10 | improvement |
| Sy*1 | 0.003125 | +9.114e-15 ± 1.6e-16 | -4.718e-16 ± 1.9e-16* | improvement |
| Sy*1 | 0.00625 | +3.063e-13 ± 3.4e-16 | -9.732e-16 ± 5.0e-16* | improvement |
| Sy*1 | 0.0125 | +9.842e-12 ± 3.3e-15 | -9.111e-15 ± 2.9e-15* | improvement |
| Sy*1 | 0.025 | +3.160e-10 ± 1.4e-13 | -2.714e-13 ± 1.4e-13* | improvement |
| Sy*1 | 0.05 | +1.017e-08 ± 5.6e-12 | -6.249e-12 ± 5.7e-12* | improvement |
| Sy*1 | 0.1 | +3.272e-07 ± 3.3e-11 | -3.894e-11 ± 3.3e-11* | improvement |
| Sy*1 | 0.2 | +1.036e-05 ± 2.6e-10 | -2.655e-10 ± 2.6e-10* | improvement |
| Sy*1 | 0.4 | +2.993e-04 ± 9.4e-10 | -3.860e-08 ± 9.3e-10 | improvement |
| psi0*1 | 0.003125 | +0.000e+00 ± 3.0e-15* | +0.000e+00 ± 3.0e-15* | unresolved |
| psi0*1 | 0.00625 | -5.551e-16 ± 4.0e-15* | -5.551e-16 ± 4.0e-15* | unresolved |
| psi0*1 | 0.0125 | -1.110e-15 ± 5.9e-15* | -1.110e-15 ± 5.9e-15* | unresolved |
| psi0*1 | 0.025 | -1.443e-15 ± 1.2e-14* | -1.443e-15 ± 1.2e-14* | unresolved |
| psi0*1 | 0.05 | -3.442e-15 ± 2.2e-14* | -3.442e-15 ± 2.2e-14* | unresolved |
| psi0*1 | 0.1 | -5.995e-15 ± 4.5e-14* | -5.995e-15 ± 4.5e-14* | unresolved |
| psi0*1 | 0.2 | -1.432e-14 ± 8.6e-14* | -1.432e-14 ± 8.6e-14* | unresolved |
| psi0*1 | 0.4 | -2.920e-14 ± 1.7e-13* | -2.920e-14 ± 1.7e-13* | unresolved |
| Sz*R | 0.003125 | +1.709e-06 ± 2.1e-15 | +6.661e-16 ± 2.3e-15* | improvement |
| Sz*R | 0.00625 | +6.837e-06 ± 3.9e-15 | +2.220e-15 ± 4.2e-15* | improvement |
| Sz*R | 0.0125 | +2.735e-05 ± 1.2e-14 | +5.995e-15 ± 1.2e-14* | improvement |
| Sz*R | 0.025 | +1.094e-04 ± 2.5e-13 | +8.438e-15 ± 2.5e-13* | improvement |
| Sz*R | 0.05 | +4.377e-04 ± 7.9e-12 | -4.787e-13 ± 7.9e-12* | improvement |
| Sz*R | 0.1 | +1.749e-03 ± 3.0e-11 | -1.564e-11 ± 3.0e-11* | improvement |
| Sz*R | 0.2 | +6.948e-03 ± 1.1e-10 | -6.185e-10 ± 1.1e-10* | improvement |
| Sz*R | 0.4 | +2.696e-02 ± 7.2e-12 | -4.157e-08 ± 2.7e-11 | improvement |
| psi0*R | 0.003125 | -4.157e-13 ± 2.4e-15 | +1.554e-15 ± 2.9e-15* | improvement |
| psi0*R | 0.00625 | -6.673e-12 ± 3.6e-15 | +3.109e-15 ± 3.8e-15* | improvement |
| psi0*R | 0.0125 | -1.068e-10 ± 6.1e-15 | +6.439e-15 ± 6.6e-15* | improvement |
| psi0*R | 0.025 | -1.709e-09 ± 4.0e-14 | +2.154e-14 ± 3.8e-14* | improvement |
| psi0*R | 0.05 | -2.734e-08 ± 9.3e-13 | +1.885e-13 ± 9.4e-13* | improvement |
| psi0*R | 0.1 | -4.366e-07 ± 3.3e-12 | +6.397e-13 ± 3.3e-12* | improvement |
| psi0*R | 0.2 | -6.919e-06 ± 1.2e-11 | -1.491e-12 ± 1.2e-11* | improvement |
| psi0*R | 0.4 | -1.063e-04 ± 6.2e-12 | -2.632e-10 ± 6.8e-12 | improvement |
| Sz*cosP | 0.003125 | -4.024e-04 ± 3.6e-10 | -6.544e-10 ± 3.6e-10* | improvement |
| Sz*cosP | 0.00625 | -7.928e-04 ± 3.6e-10 | -5.188e-09 ± 3.6e-10 | improvement |
| Sz*cosP | 0.0125 | -1.537e-03 ± 3.6e-10 | -4.010e-08 ± 3.6e-10 | improvement |
| Sz*cosP | 0.025 | -2.878e-03 ± 3.7e-10 | -2.973e-07 ± 3.6e-10 | improvement |
| Sz*cosP | 0.05 | -4.944e-03 ± 3.7e-10 | -1.988e-06 ± 3.7e-10 | improvement |
| Sz*cosP | 0.1 | -6.496e-03 ± 3.7e-10 | -9.344e-06 ± 3.7e-10 | improvement |
| Sz*cosP | 0.2 | +9.662e-04 ± 6.9e-10 | +3.069e-05 ± 7.3e-10 | improvement |
| Sz*cosP | 0.4 | +4.924e-02 ± 9.4e-09 | +1.445e-03 ± 1.2e-08 | improvement |
| Sz*sinP | 0.003125 | +7.509e-04 ± 1.9e-10 | +1.238e-09 ± 1.9e-10* | improvement |
| Sz*sinP | 0.00625 | +1.508e-03 ± 1.9e-10 | +9.936e-09 ± 1.9e-10 | improvement |
| Sz*sinP | 0.0125 | +3.042e-03 ± 1.9e-10 | +8.025e-08 ± 1.9e-10 | improvement |
| Sz*sinP | 0.025 | +6.181e-03 ± 1.7e-10 | +6.537e-07 ± 1.8e-10 | improvement |
| Sz*sinP | 0.05 | +1.270e-02 ± 1.5e-10 | +5.389e-06 ± 1.6e-10 | improvement |
| Sz*sinP | 0.1 | +2.640e-02 ± 1.1e-10 | +4.472e-05 ± 1.3e-10 | improvement |
| Sz*sinP | 0.2 | +5.352e-02 ± 1.4e-10 | +3.517e-04 ± 8.6e-11 | improvement |
| Sz*sinP | 0.4 | +8.660e-02 ± 4.8e-09 | +1.924e-03 ± 2.7e-09 | improvement |
| psi0*cosP | 0.003125 | +2.487e-06 ± 3.6e-10 | +1.005e-11 ± 3.6e-10* | improvement |
| psi0*cosP | 0.00625 | +9.984e-06 ± 3.6e-10 | +7.296e-11 ± 3.6e-10* | improvement |
| psi0*cosP | 0.0125 | +4.022e-05 ± 3.6e-10 | +1.088e-09 ± 3.6e-10* | improvement |
| psi0*cosP | 0.025 | +1.630e-04 ± 3.6e-10 | +1.761e-08 ± 3.6e-10 | improvement |
| psi0*cosP | 0.05 | +6.673e-04 ± 3.7e-10 | +2.895e-07 ± 3.7e-10 | improvement |
| psi0*cosP | 0.1 | +2.762e-03 ± 3.6e-10 | +4.798e-06 ± 3.6e-10 | improvement |
| psi0*cosP | 0.2 | +1.127e-02 ± 3.3e-10 | +7.633e-05 ± 3.5e-10 | improvement |
| psi0*cosP | 0.4 | +3.912e-02 ± 1.9e-08 | +9.082e-04 ± 2.0e-08 | improvement |
| psi0*sinP | 0.003125 | +1.338e-06 ± 1.9e-10 | +5.407e-12 ± 1.9e-10* | improvement |
| psi0*sinP | 0.00625 | +5.290e-06 ± 1.9e-10 | +3.842e-11 ± 1.9e-10* | improvement |
| psi0*sinP | 0.0125 | +2.066e-05 ± 1.9e-10 | +5.511e-10 ± 1.9e-10* | improvement |
| psi0*sinP | 0.025 | +7.851e-05 ± 1.8e-10 | +8.229e-09 ± 1.8e-10 | improvement |
| psi0*sinP | 0.05 | +2.801e-04 ± 1.6e-10 | +1.136e-07 ± 1.6e-10 | improvement |
| psi0*sinP | 0.1 | +8.352e-04 ± 1.3e-10 | +1.210e-06 ± 1.3e-10 | improvement |
| psi0*sinP | 0.2 | +9.601e-04 ± 9.3e-11 | -5.040e-07 ± 9.4e-11 | improvement |
| psi0*sinP | 0.4 | -1.311e-02 ± 2.3e-08 | -4.900e-04 ± 2.5e-08 | improvement |
| psi4*P2 | 0.003125 | +3.450e-02 ± 9.5e-15 | +1.934e-05 ± 9.1e-15 | improvement |
| psi4*P2 | 0.00625 | +6.800e-02 ± 1.3e-14 | +7.739e-05 ± 1.2e-14 | improvement |
| psi4*P2 | 0.0125 | +1.320e-01 ± 5.0e-14 | +3.097e-04 ± 4.7e-14 | improvement |
| psi4*P2 | 0.025 | +2.479e-01 ± 1.5e-12 | +1.239e-03 ± 1.5e-12 | improvement |
| psi4*P2 | 0.05 | +4.306e-01 ± 4.7e-11 | +4.956e-03 ± 4.5e-11 | improvement |
| psi4*P2 | 0.1 | +5.978e-01 ± 1.6e-10 | +1.971e-02 ± 1.4e-10 | improvement |
| psi4*P2 | 0.2 | +1.379e-01 ± 5.4e-10 | +7.634e-02 ± 3.3e-10 | improvement |
| psi4*P2 | 0.4 | -3.659e+00 ± 2.5e-10 | +2.636e-01 ± 1.1e-09 | improvement |

| method | obs | slope | from t | Taylor |
|---|---|---|---|---|
| PBME | Sz*1 | 6.00 | 0.05 | — |
| PBME | Sx*1 | 4.00 | 0.00 | 4 |
| PBME | Sy*1 | 5.01 | 0.01 | 5 |
| PBME | psi0*1 | — | — | — |
| PBME | Sz*R | 2.00 | 0.00 | 2 |
| PBME | psi0*R | 4.00 | 0.01 | 4 |
| PBME | Sz*cosP | 0.97 | 0.00 | 1 |
| PBME | Sz*sinP | 1.01 | 0.00 | 1 |
| PBME | psi0*cosP | 2.01 | 0.00 | 2 |
| PBME | psi0*sinP | 1.97 | 0.00 | 2 |
| PBME | psi4*P2 | 0.97 | 0.00 | 1 |
| CCT | Sz*1 | — | — | — |
| CCT | Sx*1 | — | — | — |
| CCT | Sy*1 | — | — | — |
| CCT | psi0*1 | — | — | — |
| CCT | Sz*R | — | — | — |
| CCT | psi0*R | — | — | — |
| CCT | Sz*cosP | 2.92 | 0.01 | 3 |
| CCT | Sz*sinP | 3.02 | 0.01 | 3 |
| CCT | psi0*cosP | 4.04 | 0.03 | 4 |
| CCT | psi0*sinP | 3.60 | 0.03 | 4 |
| CCT | psi4*P2 | 2.00 | 0.00 | 2 |

## T5. Monte Carlo

P5a: {"Z_quad_minus_formula": -2.220446049250313e-16, "max_abs_z": 1.012548170374538, "PASS": true}
P5b max |z| = 2.53; P5c slope range = [-0.801, 0.227]

| set | t | ⟨ΔO⟩ resolved (of 11) | max |⟨ΔO⟩|/s.e. |
|---|---|---|---|
| A_std | 0.4 | 11 | 32.1 |
| A_std | 1.6 | 8 | 32.0 |
| A_opt | 0.4 | 11 | 61.4 |
| A_opt | 1.6 | 9 | 60.7 |
| B_std | 0.4 | 11 | 30.7 |
| B_std | 1.6 | 10 | 26.2 |
| B_opt | 0.4 | 11 | 66.8 |
| B_opt | 1.6 | 11 | 51.1 |

| model | t | s.e.(CCT)/s.e.(PBME): min | median | max (nine physical) |
|---|---|---|---|---|
| A | 0.8 | 1.00 | 1.03 | 1.18 |
| A | 1.6 | 0.95 | 1.12 | 1.38 |
| A | 3.142 | 0.97 | 2.16 | 7.97 |
| A | 6.283 | 37.14 | 369.01 | 771.09 |
| B | 0.8 | 1.00 | 1.03 | 1.11 |
| B | 1.6 | 0.97 | 1.08 | 1.21 |
| B | 3.142 | 1.00 | 1.62 | 3.32 |
| B | 6.283 | 11.12 | 69.33 | 126.14 |

Useful-variance region (s.e. ratio ≤ 2 for all nine): {'A': [0.8, 1.6], 'B': [0.8, 1.6]}
