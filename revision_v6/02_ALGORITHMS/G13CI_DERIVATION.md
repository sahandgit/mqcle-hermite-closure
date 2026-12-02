# G13-2D-CI derivation (S20261122-04) — theory, discretisations and their verification

Model: H = [(P_x² + P_y²)/2M + V0(x, y)] I₂ + h(x, y), V0 = β(x² − a²)² + ½Mω_y²y², h = κxσ_z + λyσ_x = b·σ with b = (λy, 0, κx); ħ = 1.

## 1. Theorem T1-2D (exact partial-Wigner generator)
Partial Wigner transform over (x, y): ∂_tρ_W = −i(H ⋆ ρ_W − ρ_W ⋆ H), with the matrix Moyal product
X ⋆ Y = X exp[(i/2)Σ_j(∂⃖_{R_j}∂⃗_{P_j} − ∂⃖_{P_j}∂⃗_{R_j})] Y, the order of the matrices kept.  H is a polynomial of total degree 4, so the
series stops at order 4.  (i) Scalar part (|P|²/2M + V0)I: the odd orders survive in the commutator; order 1 gives the Poisson bracket,
order 3 gives −(1/24)Σ_{jkl}V0_{,jkl}∂³_{P_jP_kP_l}ρ_W; V0 is quartic in x and quadratic in y, so only V0_{,xxx} = 24βx survives.
(ii) Matrix part h, linear in (x, y): h ⋆ ρ = hρ + (i/2)Σ_j ∂_jh ∂_{P_j}ρ and ρ ⋆ h = ρh − (i/2)Σ_j ∂_{P_j}ρ ∂_jh exactly, whatever
[∂_xh, ∂_yh] is, because every second derivative of h vanishes.  Hence
  ∂_tρ_W = L_QCLE ρ_W − ħ²βx ∂³_{P_x}ρ_W,   L_QCLE ρ = −(P/M)·∇_Rρ − i[h, ρ] + ½Σ_j{∂_j(V0 I + h), ∂_{P_j}ρ}.
Consequences: (a) the QCLE error comes only from the double-well anharmonicity; (b) the noncommuting forces (2iκλσ_y) are treated
exactly by the QCLE; (c) with a harmonic x-potential (verification control "HOX") the QCLE is exact; (d) a bilinear coupling Qxy would add
(iħ/4)[Q, ∂_{P_x}∂_{P_y}ρ].  sympy (tests/test_g13ci_symbolic.py): the model, a general quartic V with generic Hermitian A + Bx + Cy, the
harmonic control and the bilinear converse, all residuals 0.

## 2. Symmetry and launch
Π = σ_z ⊗ (y → −y) commutes with H.  A launch in diabat 1 with an even χ(y) stays in Π = +1: ψ₁ even, ψ₂ odd in y, so ρ12 = ∫ψ₁ψ₂* = 0
and ⟨y⟩ = 0 for all t.  The registered launch y0 = 2σ_y breaks Π; ρ12, ⟨y⟩ and ⟨P_y⟩ are nontrivial.

## 3. Design rules and the selected set
ω_x = (8βa²/M)^{1/2} = 0.02, V‡ = βa⁴ = b_w ω_x, κ = τω_x/a (τ = ½), ω_y = ω_x/2, y0 = 2σ_y; λ from exp(−πλ²y0²/(vκ)) = ½ with
v = (2εV‡/M)^{1/2}; P_x0 from ⟨P_x²/2M + V0(x) + κx⟩ = (1 + ε)V‡; T = 2T_cl rounded up to 100 a.u.  Pilot (QM only, registration E with
Amendment A1): set 4, b_w = 2, ε = 0.5: V‡ = 0.04, a = 0.63246, β = 0.25, κ = 0.015811, λ = 0.012491, x0 = −0.65136, σ_x = 0.10939,
P_x0 = 15.4401, σ_y = 0.15811, T_cl = 671.1, T = 1400.

## 4. Discretisations
4.1 QM: Strang T/2 − V − T/2 on a periodic 2-D grid, e^{−iΔt(V0 + b·σ)} = e^{−iΔtV0}[cos(|b|Δt) − i sin(|b|Δt) b̂·σ] (sin(|b|Δt)/|b| → Δt at the
CI).  With λ = 0 the step factorises into the submitted 1-D SplitOperatorPropagator (x) and a scalar y step.
4.2 QCLE (Strang, 4-D): A_adv = −(P_x/M)∂_x − (P_y/M)∂_y, exact phase e^{−i(k_xP_x + k_yP_y)t/M}; A_el ρ = −i[h, ρ] − ½Σ_j(F_j∂_{P_j}ρ + ∂_{P_j}ρF_j),
F_j = −∂_j(V0 I + h).  At (x, y, k_{P_x}, k_{P_y}), A_el ρ̂ = −i(Aρ̂ − ρ̂B), A = h + ½(k_{P_x}F_x + k_{P_y}F_y), B = h − ½(k_{P_x}F_x + k_{P_y}F_y),
real symmetric; exact flow e^{−iAt}ρ̂e^{iBt}.  Both forces enter one matrix k·F, so the noncommuting forces are never split; every factor is
unitary (unconditional stability), the k = 0 mode keeps the trace, U_A(k)† = U_B(−k) keeps Hermiticity.  Nyquist modes zeroed.
4.3 GH (4-D): ρ_W = Σ_m C_m(x, y, P) × (Hermite mode m of the mapping variables), 11 modes (two states, K = 2, even parity).
L_H C = −Σ_j(P_j/M)D_{R_j}C + R(x, y)C + Σ_j G_j(x, y)D_{P_j}C, R = −K_{ij}N^{ij} (K = JH/ħ, H the real form of h),
G_j = ∂_jV_b I + ¼Σ_{ik}∂_jH_{ik}T^{ik}: the submitted rotation_matrix and force_matrix, the latter called once per bath coordinate as
its docstring prescribes.  C0 = B vec ρ_W(0); ρ = B⁺C (weighted pseudoinverse).  RK4 (submitted tableau) with Δt = 0.8 × 2.83/ρ̄,
ρ̄ = Σ_axes max|coefficient| × max|k| (an upper bound of the generator norm).
4.4 Projected PBME: submitted sign-optimal mapping sampler and propagator (nbath = 2 model); the bath point is drawn from the 2-D Wigner
Gaussian (the submitted bath sampler is 1-D); the weights do not depend on the bath point.
4.5 PF-PBME / PF-CCT: characteristics Ṡ = 2b × S, Ṗ_x = −V0_x − κS3, Ṗ_y = −V0_y − λS1.  The excess coupling C = Σ_j C_j,
C_j = ⅛Σ_ab ∂_jh_ab ∂_{P_j}(∂²_{r_ar_b} + ∂²_{p_ap_b}), is linear in the per-coordinate force, so the first-order PF kernel
(κ_lin + q∂_PU − ½Σ_a(Vy_a)∂_a∂_PU, symbolic identity of G12-E per coordinate) sums over j; noncommutativity enters only through the
trajectories and the sensitivities.  Amendment A1: ∂³b̂ ∝ r⁻³ at the CI is not integrable in two dimensions, so PF-CCT reports p2 and
Re/Im ρ12 only; PF-PBME reports p_up.

## 5. Observables and quadrature
p_up = ∫Tr[½(I + b̂·σ)ρ], b̂ = 0 at the CI node (the angular mean of b̂).  "right" = ∫_{x>0}: the x-marginal is integrated through its
trigonometric interpolant (spectrally accurate; a nodal weight at the x = 0 cut is only O(Δx²)).  Grid nodes within 1e-12 L of 0 are set to 0.

## 6. Verification (tests/test_g13ci.py, 12/12, cloud and VM)
λ = 0: QM, Strang and GH reproduce the submitted 1-D solvers (2e-14, 3e-16, 2e-18); t = 0: B⁺L_HC0 = L_QCLEρ0 with λκ ≠ 0 (1e-18:
exact closure with noncommuting forces); GH-RK4 vs Strang-Richardson ≤ 5e-8; harmonic control: QCLE vs QM ≤ 1e-3 (grid-limited), GH vs
QCLE ≤ 1e-6; V2D (QM): |Δy12| = 0.79σ_y by t = 300; PBME and PF structure; PF kernel vs finite differences of the reduced C formula
(d = 2): 2e-5 relative, κ_lin alone fails.
