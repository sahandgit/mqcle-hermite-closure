# PF-CCT: exact-limit-consistent focused representation for CCT (derivation note, S20261119-03)

Conventions: ħ = 1, two mapping modes, z_a = (r_a + i p_a)/√2, n_a = |z_a|², s0 = n1 + n2, S1 = r1r2 + p1p2, S2 = r1p2 − r2p1,
S3 = n1 − n2, ρ12 = ⟨1|ρ|2⟩.  Weyl symbols A_W with Tr[ρ̂Â] = ∫ ρ_W A_W (ρ_W the normalised Wigner function).  The exact MQCLE
is the Wigner–Weyl image of the QCLE on the two-mode Fock space with Ĥ = P²/2M + V_b(R) + Σ_ab h_ab(R) a_a†a_b
(`models.Tully`: traceless convention, V_b scalar, h = b·σ).  Its observable generator is
L†f = {f, H}_full + C f, C = (1/8) Σ_ab h′_ab ∂_P(∂_{r_a}∂_{r_b} + ∂_{p_a}∂_{p_b}); PBME keeps the Poisson part (A).

## 1. Sector structure and why the standard focused density is not exact
Every operator in the generator commutes with N̂ = Σ a_a†a_a, so the dynamics is block diagonal in the left and right
excitation numbers (G09-M: grade and mapping charge).  A physical initial state lives in the N = 1 block.  An unprojected
one-body observable a_a†a_b acts in every block, so ⟨a_a†a_b⟩(t) = Σ_N Tr[ρ̂^(N) (a_a†a_b)(t)^(N)] sees every block of the
initial operator.  A ring density δ(n − n0)/(2π) (uniform phase) is the Wigner function of Σ_k c_k(n0)|k⟩⟨k| with
c_k(n) = 2(−1)^k e^{−2n} L_k(4n) (non-decaying in k).  The standard focused product ring (3/2, 1/2) therefore has weight in
every block, its N = 1 block is 20e^{−4}|1⟩⟨1| + 4e^{−4}|2⟩⟨2|, and its N ≥ 2 blocks evolve under multi-boson QCLE dynamics.
The t = 0 one-body moments agree by a sum rule over blocks that nuclear back-reaction breaks: the exact symbolic test
(`14_AUDIT/CCT_MECHANISM/equivalence_taylor.py`, E1) gives m_k agreement for k ≤ 3 and
m_4^FOC − m_4^QCLE = (2/M)(h′11 − h′22) h12 h′12.  The same test fixes c = 1/8 and reproduces the 2×2 QCLE for the exact density.

## 2. PF(n1*): projected observables on a node ring
Projection removes the non-physical blocks: Π1 commutes with the generator, so ⟨Π1 Ô(t) Π1⟩ = Tr[Π1ρ̂Π1 Ô(t)] depends only on the
N = 1 block of the initial operator.  For the product ring (n1*, n2*) that block is
c1(n1*)c0(n2*)|1⟩⟨1| + c0(n1*)c1(n2*)|2⟩⟨2|, c1(n) = 2e^{−2n}(4n − 1), which is ∝ |1⟩⟨1| iff n2* = 1/4 (the node of W_1).
Hence for every n1* > 1/4: ρ_PF = ring (n1*, 1/4) with observables Π1ÔΠ1 gives the exact QCLE, normalised by the constant
c = Tr[ρ̂_PF Π1] = 16 e^{−2s0*}(s0* − 1/2), s0* = n1* + 1/4.
Projected symbols (direct Wigner–Weyl computation): Weyl(Π1 a_a†a_b Π1) = Weyl(|1_a⟩⟨1_b|) = 16 e^{−2s0}(z_a* z_b − δ_ab/4)
(unprojected: z_a* z_b − δ_ab/2).  Dividing by c gives the registered estimators O = e^{−2(s0−s0*)} ℓ with
p_a → (n_a − 1/4)/(s0* − 1/2), Re ρ12 → S1/(2s0* − 1), Im ρ12 → −S2/(2s0* − 1), trace → (s0 − 1/2)/(s0* − 1/2).
E1 verifies m_k^PF ≡ m_k^QCLE (k ≤ 5 on the VM record, k ≤ 6 in development) for n1* ∈ {5/4, 3/2, 2}; the stage-1 symbolic test
extends this to Re ρ12 and Im ρ12.  The standard ring with projected observables fails at k = 0 (p2(0) = 1/6).

## 3. PBME in PF
The reduced PBME flow conserves s0 exactly (also in the RK4 discretisation, s0′ ≡ 0), so the Gaussian factor equals 1 along
every trajectory and the PBME value is ℓ(Φ_t x0): the Bloch estimator u = S/(s0* − 1/2), p2 = (1 − u3)/2.  The dynamics is the
unchanged PBME characteristic flow (traceless Hamiltonian V_b + b·S); only the initial shell and the read-out differ.

## 4. First-order correction in PF
With G = e^{−2s0} = e^{−Σx²}: ∂_x∂_y(fG) = G[f_xy − 2x f_y − 2y f_x + (4xy − 2δ_xy) f].  Summing over r and p and contracting
with h′_ab gives the exact identity (E4, `pf_cdagger_check.py`, symbolic):
  C(fG)/G = C f + q ∂_P f − ½ V(∂_P f),  q = ½ Σ_ab h′_ab(r_a r_b + p_a p_b) − ½ tr h′,  V = Σ_ab h′_ab(r_a ∂_{r_b} + p_a ∂_{p_b}).
In reduced variables, with h = h0 I + b·σ (b2 ≡ 0): q = h0′(s0 − 1) + b′·S; V s0 = 2(h0′ s0 + b′·S), V S_i = 2(h0′ S_i + b_i′ s0);
V is tangent to |S| = s0.  Because U_PF = G̃·(ℓ∘Φ_{t−s}) with G̃ = e^{−2(s0−s0*)} constant along the flow and G̃ = 1 on the
shell, κ_PF(s) = [C U_lin + q ∂_P U_lin − ½ Σ_a (V y_a) ∂_a ∂_P U_lin](x(s)), U_lin = ℓ∘Φ_{t−s}.  The first term is the G12-D
kernel for the linear observable ℓ; the two new terms use only g_P and H_{aP} of the adjoint sweep.  For the trace,
U_lin = ℓ (s0 conserved), so ∂_P U_lin = 0 and ΔO_trace ≡ 0 (structural check E.1).

## 5. Independent tests (stage 1)
1. Symbolic: E1 (exactness of PF to O(t^5) for p2, Re ρ12, Im ρ12; non-equivalence of the standard ring) and E4 (identity of §4).
2. Finite differences: κ_PF from the adjoint against κ evaluated with the reduced C formula applied to central finite
   differences (δ = 1e−3) of the full function G̃(y)·ℓ(Φ_{t−s}(y)) — no use of the §4 decomposition.
3. Structural: ΔO_trace ≡ 0; PBME trace ≡ 1; p2(0) ≡ 0 per trajectory; `rhs_lean` = `trajectories.rhs` for Tully.
Caveats: the identity of §4 is verified for b2 ≡ 0 only; PF is a different first-order approximation from the exact-density
CCT (same exact limit, different PBME and correction), which is why the registration tests the n1* spread.
