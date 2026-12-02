# The local combined-Hermite wave operator — implementation and mathematical certificates

## 0. Problem that this operator solves

For fixed nuclear position `R` during the QCLE force-only substep, propagate a four-component physical vector `u(P)` by

\[\partial_tu=L_F(R)u,\qquad L_F=\sum_{j=1}^d G_j(R)\partial_{P_j},\qquad G_j=G_j^T.\]

This is a **coupled symmetric hyperbolic** system. For noncommuting `G_j`, splitting among independent force-direction projectors would lose the combined wave behavior. We instead discretize the **sum** of all forces and apply its exponential **locally, matrix-free**.

## 1. Energy-compatible semidiscretization

On a uniform momentum patch with central differences `D_j^T=-D_j` and constant symmetric `G_j`, the semidiscrete operator is

\[L_h=\sum_j G_j\otimes D_j,\qquad L_h^T=-L_h.\]

For variable R, the force step remains frozen at each R; do not apply a P-grid stencil across different R values without correct tensor-product interpretation. On adaptive DG/multiwavelet momentum cells, form a positive-definite mass matrix `M_h` and a global face-coupled operator satisfying

\[\boxed{L_h^T M_h+M_hL_h=0.}\]

A candidate DG weak form uses volume `-∫(G_j u_h)·∂_{P_j}v_h` plus central numerical fluxes; on coarse–fine faces use **exactly adjoint** mass-compatible transfer. External periodic/energy-neutral boundaries are allowed; an outgoing boundary requires a separately derived dissipative bound. `L_h^T M_h+M_h L_h=0` is an acceptance test, **not something the current uniform-stencil prototype proves for an adaptive mesh**.

Mass-normalize `L_bar=M_h^{1/2}L_hM_h^{-1/2}`, so `L_bar^T=-L_bar`. Its Hermitian form is `H=-i L_bar` with real spectrum. Choose a proven upper bound `Lambda >= ||H||_2`. Set `Z=H/Lambda`, `z=tau Lambda`.

## 2. Matrix-free Chebyshev–Bessel action

By the Jacobi–Anger identity on Hermitian `Z`,

\[e^{\tau L_{\rm bar}}=e^{izZ}=
J_0(z)I+2\sum_{\ell=1}^{\infty}i^\ell J_\ell(z)T_\ell(Z).\]

Apply the degree-`m` polynomial

\[\boxed{W_{\tau,m}v=J_0(z)v+2\sum_{\ell=1}^m i^\ell J_\ell(z)t_\ell,}\]

with `t_0=v`, `t_1=Zv`, `t_{l+1}=2Z t_l-t_{l-1}`. Each `Zv` requires one **sparse local** application of `L_h`; complex intermediate vectors are computational only. Physical real output must be real within roundoff.

### Rigorous truncation bound

Since `||T_l(Z)||<=1`,

\[\boxed{||e^{\tau L_{\rm bar}}-W_{\tau,m}||_{2\to2}
\le\delta_m(z)=2\sum_{\ell=m+1}^\infty |J_\ell(z)|.}\]

Use the conservative factorial majorant for the far tail `|J_l(z)| <= (|z|/2)^l/l!`, evaluated stably in log-space or by Poisson survival function. Reject `m` when the bound is not within budget. For the polynomial operator `||W_{tau,m}|| <= 1+delta_m` (exact exponential is norm preserving).

### Exact graph locality of the *polynomial*

Let graph vertices be momentum cells, with edges for nonzero discrete couplings. A polynomial of degree `m` in a nearest-neighbor stencil accesses only the `m`-hop graph neighborhood of input support. If all couplings within that halo match the global discretization, computing `W_{tau,m}v` on the halo produces **identical polynomial output** to the global operation. The exact exponential has infinite graph support in general; the lost tail is included in `delta_m`.

Thus `halo=m (in graph edges)` is a **sufficient**, not universal optimal, halo rule. If discretization stencil radius >1, replace with `m * radius`. For a multiwavelet/DG cell graph use the actual adjacency edges, not physical distance alone. If the halo touches physical boundaries, enlarge or apply the correct boundary closure and explicitly estimate boundary effects.

## 3. Error decomposition

For one local force update, keep separate certified or measured bounds:

- `eta_cheb` — certified Bessel-tail times input `M_h` norm.
- `eta_space` — spatial discretization (h, polynomial degree p, aliasing, face quadrature) relative to continuum; measured by refinement or a posteriori residual, not covered by `eta_cheb`.
- `eta_patch` — halo/boundary mismatch; zero for identical polynomial operator with complete graph neighborhood; not zero when approximate interfaces/thresholding involved.
- `eta_proj` — adaptive coefficient truncation/projection; exact energy tail only when the corresponding orthogonal coefficients are actually computed or certified.
- `eta_rank` — discarded Hermite-force singular directions from SVD approximation, using Duhamel bound.
- `eta_interface` — patch stitching, mortar flux and representation transfer; must have separate error estimate.
- `eta_time` — Strang drift/electronic/force splitting error, requires multi-step refinement.

User-facing output must **never** quote `eta_cheb` as total continuum or QCLE error. The recorded prototype at N=128 has `eta_cheb` ~6e-13 and spatial error ~3%; report both.

## 4. Global stability and conditional convergence

For an ideal adaptively selected orthogonal projection `P_{n+1}` in the physical electronic-nuclear Hilbert norm and an exact selected skew-adjoint generator `L_n`,

\[u_{n+1}=P_{n+1}e^{\tau L_n}u_n\]

satisfies `||u_{n+1}||<=||u_n||`. Finite polynomial action adds `delta_m` to the operator norm each step. For an implemented update with local errors `eta_{rank,n}, eta_{poly,n}, eta_{proj,n}, eta_{interface,n}, eta_{impl,n}` and a consistent second-order uncompressed Strang propagator, a telescoping estimate gives

\[||u_N-U(T)u_0||\le C_T\tau^2+e^{C T}\sum_{n<N}\big(\eta_{rank,n}+\eta_{poly,n}+\eta_{proj,n}+\eta_{interface,n}+\eta_{impl,n}\big).\]

This is a **conditional** convergence statement: first establish the norm stability, regularity and residual bounds of the actual adaptive implementation. To retain second-order convergence at fixed T, sufficient total per-step errors are `O(tau^3)`. Inexact norm-preserving projections or boundary operations require an additional stability factor; do not assume it is one.

## 5. Prototype verification facts and reproducibility

Code `08_CODE/verified_prototype/local_wave_prototype.py` uses a **uniform central-difference patch**, not DG. Code and tests are copied unmodified from the verified prior dossier. It treats a constant-coefficient, two-dimensional frozen force:

\[L=\kappa G_z\partial_{p_x}+\lambda G_x\partial_{p_y}.\]

`test_local_wave.py` independently assembles a sparse matrix and compares the Chebyshev implementation with `scipy.sparse.linalg.expm_multiply`, verifying skew-adjointness and real norm. Recorded N=128: patch 47×47 / full 128×128, degree 15; patch/global polynomial relative L² = 0; polynomial/exact semidiscrete Fourier relative L² ≈ 5.92e−13; discrete/continuum Fourier relative L² ≈ 0.0299. Numerical speed timing in metrics is for **this force kernel only** and not a full solver speedup.

To test reproducibility:

```bash
cd 08_CODE/verified_prototype
python test_local_wave.py
python local_wave_prototype.py --N 128 --out ./new_run_N128
```

Do not overwrite prior `prototype_metrics.json` just to get a fresh run; store distinct run IDs and compare inputs/hashes.

## 6. Unresolved engineering to make it a *real* adaptive operator

- Implement adaptive DG/multiwavelets, hierarchical basis indices, and an actual sparse `L_h` (not a dense numpy tensor representing the whole 4D phase space).
- Prove and unit-test `L_h^T M_h+M_hL_h=0` for nonconforming face pairs, various polynomial orders, and variable `R` parameters.
- Implement mass-normalized sparse Chebyshev on active halo, with deterministic enlargement and boundary diagnostics.
- Implement sparse projection/threshold with certified omitted coefficient energy and preservation of total trace or explicit correction.
- Integrate nuclear drift, electronic rotations, source model, error estimator, output format, and checkpointing.
- Benchmark against global Strang QCLE and wave-only / translation-only ablations at **matched physical-observable errors**.
