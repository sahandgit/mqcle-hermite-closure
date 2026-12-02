# G13-DW derivation note — exact quantum remainder of the QCLE for the two-state double well (S20261122-03)

Conventions (submitted package): ħ = 1 in the code, kept symbolic here; ρ_W(R,P) is the 2×2 partial Wigner matrix,
Tr ∫ρ_W dR dP = 1; Moyal product A⋆B = Σ_n (iħ/2)^n/n! Σ_k C(n,k)(−1)^k (∂_R^{n−k}∂_P^k A)(∂_P^{n−k}∂_R^k B) with the matrix order
kept; exact equation ∂_tρ_W = −(i/ħ)(H⋆ρ_W − ρ_W⋆H); QCLE ∂_tρ_W = L_QCLE ρ_W = −(i/ħ)[H,ρ_W] + ½({H,ρ_W} − {ρ_W,H}),
{A,B} = ∂_RA ∂_PB − ∂_PA ∂_RB.

## 1. Theorem T1 (exact remainder)
Let H = (P²/2M + V(R))𝟙 + h(R) with h(R) = h_0 + h_1R (real symmetric h_0, h_1) and V a polynomial of degree ≤ 4.  Then exactly
  ∂_tρ_W = L_QCLE ρ_W − (ħ²/24) V'''(R) ∂_P³ρ_W.
Proof.  Mixed derivatives of H vanish, so H⋆ρ − ρ⋆H = [H,ρ] + Σ_{n≥1} (iħ/2)^n/n! {(∂_R^nH)(∂_P^nρ) − (−1)^n(∂_P^nρ)(∂_R^nH)
+ (−1)^n(∂_P^nH)(∂_R^nρ) − (∂_R^nρ)(∂_P^nH)}.  Scalar parts commute: odd n give 2V^{(n)}∂_P^nρ − 2(∂_P^nK)∂_R^nρ, even n give 0;
K = P²/2M has ∂_P^nK = 0 for n ≥ 3.  The h part has ∂_R^nh = 0 for n ≥ 2 and contributes only {h_1, ∂_Pρ}_+ at n = 1.  With
V^{(5)} = 0 the series ends at n = 3: (iħ/2)³/3!·2V'''∂_P³ρ = −(iħ³/24)V'''∂_P³ρ.  Multiplying by −i/ħ gives the n = 1 terms
−(P/M)∂_Rρ + V'∂_Pρ + ½{h_1,∂_Pρ}_+ (= the Poisson part of L_QCLE), the commutator −(i/ħ)[h,ρ], and −(ħ²/24)V'''∂_P³ρ.  ∎
Corollary (control).  V quadratic ⇒ V''' = 0 ⇒ QCLE is exact (single-mode spin–boson / displaced oscillator).
Converse (necessity of linear h).  If h contains h_2R², the n = 2 term adds +(iħ/4)[h_2, ∂_P²ρ_W] (O(ħ); zero iff h_2 ∝ 𝟙).
DW: V = V‡(R²/a² − 1)², V''' = 24V‡R/a⁴, so the QCLE omits exactly −(ħ²V‡R/a⁴)∂_P³ρ_W, the term that generates tunnelling.

## 2. Lemma T2 (trapping; scalar limit κ = Δ = 0, illustrative)
Then L_QCLE acts on every matrix element as the classical Liouville operator of H_cl = P²/2M + V, so ρ_W(t) = ρ_W(0)∘Φ_{−t}.  The set
A = {R < 0, H_cl < V‡} is invariant (crossing R = 0 needs H_cl ≥ V(0) = V‡), hence ∫_A Tr ρ_W(t) = ∫_A Tr ρ_W(0) for all t: QCLE keeps
the sub-barrier Wigner mass in the left well, while the quantum left-well population of a symmetric double well oscillates (tunnelling).

## 3. T3: PF-PBME and PF-CCT for this model
h = κRσ_z + Δσ_x is traceless (h0 ≡ 0) with b = (Δ, 0, κR), b' = (0, 0, κ), b'' ≡ 0, b2 ≡ 0.  The PF sector argument (G12-E §2) is
model-independent, and the kernel identity C(fG)/G = Cf + q∂_Pf − ½𝒱∂_Pf (G12-E §4) holds for b2 = 0, here with q = κS3 and
𝒱s0 = 2κS3, 𝒱S = 2κ s0 ẑ.  The adjoint sweep needs D³f, i.e. V⁗ (= 24V‡/a⁴ for DW, 0 for HO) and b''' (= 0).

## 4. Initial state and observables
R0: root of V'(R0) + κ = 0 in R < 0 (DW: the root of 4V‡(R0³/a⁴ − R0/a²) + κ = 0 nearest −a; HO: R0 = −κ/(Mω_w²));
ω0 = (V''(R0)/M)^{1/2}; σ_R = (2Mω0)^{−1/2}; P0 = 0; state 1.  For HO this is the exact donor ground state.
Observables: ρ22; ρ12 = ⟨1|ρ|2⟩; upper adiabatic population ½(1 + b̂·u), b̂ = (Δ, 0, κR)/(Δ² + κ²R²)^{1/2} (smooth, Δ > 0);
right-well population ∫_{R>0} Tr ρ_W (grid methods) = ∫_{R>0} |ψ|² (quantum).

## 5. Verification (stage-1 self-tests)
1. sympy: T1 for generic quartic V, generic linear h and a generic 2×2 matrix of functions ρ_ij(R,P); the converse with h_2.
2. t = 0 generator test in the submitted conventions: [ρ_W(ε) − ρ_W(−ε)]/2ε from Schrödinger (wigner_transform_at) against the same
   difference from the Strang propagator plus the analytic remainder on the initial Gaussian, at sample points: the residual must be
   small against the remainder itself (DW) and against the generator (HO).
3. Model cross-check (src interface against trajectory interface) and fourth-order finite-difference derivatives.
