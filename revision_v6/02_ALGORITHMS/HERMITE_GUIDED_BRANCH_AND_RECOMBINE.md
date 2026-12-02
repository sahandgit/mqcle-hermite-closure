# Hermite-guided branch-and-recombine component (translation-mode theory)

This module is an **optional mode of the single HG-CP-ABRT algorithm**, not a separate Algorithm T. It operates only when an exact rank-one force structure is present or when rank reduction has a certified bound small enough for the local error budget.

## Physical spectral channels

For a 1D nuclear coordinate and `h'=f·sigma`, the matrix-force superoperator `J_{h'}(C)=1/2{h',C}` has eigenvalues `+|f|,-|f|,0` acting on physical electronic-matrix components. Let `Q_±` be spectral projectors of `h'`, and define `C_+=Q_+ C Q_+`, `C_-=Q_- C Q_-`, `C_0=Q_+ C Q_- + Q_- C Q_+`. This is the exact frozen force decomposition. In vector momentum, rank-one force produces three translation vectors corresponding to these channels. For degenerate force `|f|=0`, use one common shift; never evaluate singular projector formulas.

## Three-to-two compression: exact low-order moments, NOT exact propagation

Force translations with center `P_c=P-dt Vb'`, endpoint separation `delta=dt |f|` give three terms at `P_c-delta,P_c,P_c+delta`. Replace them by endpoint weights `C_+ + C_0/2` and `C_-+C_0/2`. This exactly conserves the zeroth and first matrix-valued momentum moments. The second-moment defect is `delta² C_0`. In Fourier variables the discrepancy is `exp(-ik P_c)(1-cos(k delta)) C_0`.

**Repeated unconditional use injects artificial momentum diffusion**: for a pure coherence packet under constant `h'=g sigma_z`, the error multiplier after `T/dt` steps is `[cos(k g dt)]^(T/dt)`, giving artificial diffusion coefficient `g² dt/2` at leading order. Never claim second-order global convergence from low-order moment matching alone. Enforce per-step `O(dt³)` error for second-order total accuracy, or retain the exact branch.

## Stable local moment selection via LP

Given a local cluster of Hermitian matrix packets `C_j` at distinct points `X_j`, define a real Pauli vector `u_j` and its direction `e_j=u_j/||u_j||`. For polynomial basis `q_a` of nuclear degree <=m, solve

```
minimize sum(theta_j)
subject to sum_j theta_j q_a(X_j) e_j = sum_j q_a(X_j) u_j  for all a
           theta_j >= 0
```

Original `theta_j=||u_j||` is feasible. A basic optimal solution uses at most `4 * dim(P_m)` original points (for 1 nuclear DOF, `dim(P_m)=(m+1)(m+2)/2`) and does not increase the sum of Pauli-vector norms. All retained matrices are Hermitian and remain in the physical Hermite sector.

**Restrictions**: support cardinality does NOT imply small weak error. The LP must be applied within bounded spatial cells, preserve desired matrix moments, and pass an independently computed residual/regularization certificate. With `m=2`, the bound is 24 retained packets per cell before channel subdivision. The nonnegative LP may produce large rescaling of individual weights; check trace and global cancellation, numerical feasibility, and residuals.

## Scope of variation/convergence arguments

Uniform variation in 1D can be argued under a smooth nondegenerate/smoothly extendable Hermite force spectral frame, bounded momenta, and channel-preserving compression. Noncommuting 2D CI produces wave-type momentum dynamics and violates an unrestricted finite-point variation hypothesis. The general hybrid **uses smooth local wave modes there**, so it does not assume those signed point-packet estimates extend.

## Required computational tests

- Arbitrary Hermitian complex coherences, even at degeneracies.
- Force-only exact channels vs the two-sided Fourier reference.
- Uncompressed short-time splitting convergence before compression.
- Three-to-two local moment identities and explicit artificial-diffusion counterexample.
- LP objective nonincrease, exact moment residual and rank/cell occupancy for deterministic random tests.
- Translation to wave conversion with finite-width packet reconstruction and declared `L²` residual.
- Force rank-one and near-rank-one rank-reduction error vs independent combined joint-force propagator.
