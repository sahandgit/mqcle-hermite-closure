# Global accuracy contract and honest error accounting

## Reference Hilbert space

For a two-state physical QCLE field, use `H=L²(R^(2d);R^4)` with integrated norm `||u||²=int (u0²+ux²+uy²+uz²) dR dP`. Under appropriate boundary conditions and smoothness, drift and exact joint force generators are skew-adjoint and electronic rotation is orthogonal. The physical Hermite coefficient norm induced by source Gaussian-Hermite basis is equivalent to, not generally conserved equal to, this norm.

## Ideal stability

Let `S_dt` be exact-operator Strang splitting, and `P_n` orthogonal projection onto selected adaptive nuclear approximation space. If `tilde S_n` is a norm-one selected exact force-mode operator (e.g. rank-reduced but symmetric force symbol), then `||P_{n+1} tilde S_n u_n|| <= ||u_n||`. In exact Chebyshev implementation `||poly||<=1+delta_m`; budget its cumulative growth or use a norm-controlled polynomial/renormalization designed and proven for the operator. `P` may change nonlinearly with solution and time; pointwise contractivity still holds.

## Error hierarchy

Define for each step:

- `eta_rank,n`: Duhamel bound for discarded singular-force directions.
- `eta_poly,n`: Bessel-tail certified matrix-exponential error.
- `eta_spatial,n`: discretization/aliasing/underresolution residual, certified by method-specific a posteriori bound or demonstrated by convergence (a convergence *study* is not a rigorous upper bound unless additional assumptions are met).
- `eta_proj,n`: local multiresolution wave coefficient projection/compression error.
- `eta_interface,n`: boundary/mortar and basis mode-conversion error.
- `eta_impl,n`: floating-point, truncation, algorithmic application mismatch.
- `eta_time,n`: Strang splitting error; assessed globally with dt scans; not added as a raw per-step without proper estimate.

With stable operators and smooth enough data, for fixed T:

\[
\|u_N-U(T)u_0\|\lesssim C_T dt^2+\sum_{n<N}
(eta_{rank,n}+eta_{poly,n}+eta_{spatial,n}+eta_{proj,n}+eta_{interface,n}+eta_{impl,n}).
\]

This is a conditional theorem for a **fully implemented** solver with actually verified residual bounds. To obtain global `O(dt²)` by simple summation, a sufficient per-step threshold is `O(dt³)` for each newly introduced approximation (with N=T/dt). Total error must also include initial distribution quadrature and quantum-vs-QCLE model discrepancy as **separate** quantities.

## Practical controller

Set global budget `epsilon_target`, allocate `epsilon_time` and `epsilon_non_time`. For `N` planned steps allocate `epsilon_step = epsilon_non_time/(N e^{C T})` or safer dynamic remaining budget; split across rank/poly/proj/interface. `C` for operator stability must be justified, not set zero for an implemented inexact scheme. Reject branch compression or wave coarsening when accepted certificate fails. If no estimate is computable, mark **uncertified** and compare with an explicitly overresolved reference; do not record PASS in certified gate.

## Conserved observables caveat

Projection can destroy the constant integrated trace mode if it drops the corresponding coefficient. Preserve constant/trace basis and compatible numerical fluxes. Any correction must be recorded with its own Hilbert-norm change and error budget. A generic orthogonal projection guarantees stability but not trace conservation. Marginal negativity is physically possible for QCLE; do not clip negative populations in phase-space density.
