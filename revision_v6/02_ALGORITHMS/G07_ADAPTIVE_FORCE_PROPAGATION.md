# V6-G07 — Repeated local wave propagation on a dynamically adaptive h/p DG mesh

Session S20261112-02. Scope: the frozen-R force substep only. Out of scope: electronic rotation, drift, translation branching, full QCLE.
All runs were executed in the Cowork **Linux VM** on the user's workstation (hostname `claude`, Linux 6.8, 2 BLAS threads). None ran natively on Windows.
Tables and figures: `runs/S20261112-02_G07_analysis/` (produced by `08_CODE/scripts/g07_analysis.py` from the logged result files).

Status labels used below: **[identity]** exact algebra; **[proved]** proof given here under stated assumptions; **[verified]** numerical evidence, run id given; **[empirical]** measured, not certified; **[open]** unresolved.

## 1. Problem and discretization (unchanged from G06)

On the torus $\Omega=[-6,6)^2$ in nuclear momentum, solve
$$\partial_t u=\sum_{j=1}^2 G_j\,\partial_{P_j}u,\qquad G_j=(\partial_jV_b)I_4+\begin{pmatrix}0&f_j^T\\ f_j&0\end{pmatrix},$$
where $u=(u_0,u_x,u_y,u_z)$ are the Pauli coordinates of $\rho_W=\tfrac12(u_0I+\mathbf u\cdot\boldsymbol\sigma)$. Pauli coordinates are computational only.

- **Main force (CI):** $F=[f_1,f_2]$ with $f_1=(0,0,\kappa)$, $f_2=(\lambda,0,0)$, $\kappa=1$, $\lambda=0.8$, so $[G_1,G_2]\neq0$. Scalar gradient $\nabla V_b=(1.5,-1)$.
- **Generic force (E11):** a random $F$ with all three Pauli rows.
- **Initial data:** a smooth compact bump centred at $(0.75,-0.5)$, with weights $(1,0.4,-0.3,0.2)$, so the coherences are nonzero.
- **Exact reference:** the FFT multiplier $U=e^{i\tau a}[I+iSA+CA^2]$ applied to the trigonometric interpolant ($N=512$). Its projection onto every DG leaf uses spherical Bessel functions, so it has no quadrature error.
- **Discretization:** G06 central-flux DG with orthonormal Legendre bases ($M=I$) and exact mortar segments. $S=\sum_jG_j\otimes S_j$ with $S_j^T=-S_j$.
- **Spectral bound:** the certified $\Lambda\ge\|L\|_2$ from the uniform-mesh symbol.
- **Propagator:** the real trace-exact Chebyshev–Bessel recurrence. No directional splitting.

## 2. New components

| module | content |
|---|---|
| `hgcp/transfer.py` | `common_refinement`; `transfer`, which returns the discarded vector explicitly; `leaf_integrals`; `deactivate`; `refine_coarsen` |
| `hgcp/adaptive.py` | `AdaptivePropagator`: marking, budgeted h-coarsening and p-reduction, budgeted deactivation, operator rebuild with a block cache, halo, Chebyshev, p+2 estimator, reject/retry, closed-box certificate, ledger |
| `hgcp/mesh.py`, `hgcp/dg.py` | exact integer mortar bounds; cached faces and adjacency; `assemble_cached`, a canonical-block cache that is verified against the G06 assembly |
| `hgcp/g07_experiment.py`, `hgcp/g07_checks.py`, `tests_g07/test_g07.py` | reference, error splitting, Test E local analysis, Test A checks |
| `scripts/g07_run.py`, `g07_baselines.py`, `g07_compare.py`, `g07_analysis.py` | experiments, uniform-DG and central-difference baselines, common-space comparison, tables and figures |

**Adaptation per step:**
1. Leaf energies $E_K$ define the significant set $\mathcal S=\{E_K\ge 10^{-8}E_{\rm tot}\}$.
2. Leaves within $r_{\rm buf}$ of $\mathcal S$ get $(L_{\max},p_{\rm hi})$. Leaves within $r_{\rm buf2}$ get $(L_{\max}-1,p_{\rm lo})$. Others get $(L_{\min},p_{\rm lo})$.
3. Refinement and p-enrichment are applied unconditionally. They are exact.
4. Coarsening (sibling families) and p-reduction are accepted in increasing order of exact loss until the per-step allowance $\epsilon_{\rm proj}\|u_0\|\tau/T$ is used. The cumulative budget is then $\le\epsilon_{\rm proj}\|u_0\|$, independent of $\tau$. Rejected candidates keep their level and degree.
5. Leaves with $E_K<10^{-22}E_{\rm tot}$ outside $r_{\rm buf2}$ are deactivated under separate norm and integral budgets.
6. The operator is rebuilt on the new mesh. Hanging faces created by the change get exact mortar segments.

## 3. Transfers [identity / verified]

Let $A$ and $B$ be two leaf meshes and $C$ their common refinement: every leaf of $C$ is a leaf of $A$ or $B$ or lies inside one, and $p_C=\max(p_A,p_B)$ leafwise.
- Prolongations $P_A:V_A\to V_C$ and $P_B:V_B\to V_C$ are exact nested injections built from the two-scale matrices. In orthonormal bases $P^TP=I$.
- The transfer is $T=P_B^TP_A$, the $L^2$-orthogonal projection onto $V_B$ restricted to $V_A$.
- With the explicitly computed discarded vector $D=(I-P_BP_B^T)P_Au$:
$$\|Tu\|^2+\|D\|^2=\|u\|^2,\qquad \eta_{\rm proj}:=\|D\|.$$
- Moments up to degree $p_B$ on every $B$-leaf are conserved exactly. Leaf integrals and global integrals are therefore conserved by every merge and p-reduction.
- Deactivation zeroes leaves. It is an orthogonal projection whose norm and integral losses are recorded exactly.

**Test A** (`S20261112-02_G07_testA_pytest` 3/3; evidence `S20261112-02_G07_testA_evidence`):
- 18 random refine/coarsen sequences, worst residuals:
  - $\|P^TP-I\|$ 2.2e-15
  - Pythagoras 5.9e-16 (relative)
  - leaf integrals 4.4e-15
  - degree-2 moments 1.6e-14
  - quadratic reproduction 5.8e-15
- Eight random adapted meshes (25–70 leaves, levels 0–2, $p\in\{2,4\}$):
  - skewness ≤ 9.0e-16
  - cached vs independent assembly ≤ 4.6e-15
  - Galerkin consistency $S_A=P^TS_CP$ ≤ 1.1e-15
  - $\Lambda_{\rm cert}\ge\|L\|_2$ in every case (ratio 1.4–2.8)
- Wrapped periodic patch: patch = global (0.0).

## 4. Norm stability under repeated projection and polynomial action [proved; verified]

Write $v_n=A_nu_n$, with $A_n$ = deactivation ∘ transfer, and $u_{n+1}=W_nv_n$, where $W_n$ is the degree-$m_n$ trace-exact Chebyshev polynomial of $\tau L_n$.

**Assumptions:** $L_n^T=-L_n$ (G06), $\Lambda_n\ge\|L_n\|_2$, and $\|W_n-e^{\tau L_n}\|_2\le\delta_n':=2\,\delta_{m_n}(\tau\Lambda_n)$.

1. **[identity]** $\|v_n\|^2=\|u_n\|^2-\eta_{{\rm proj},n}^2-\eta_{{\rm deact},n}^2$, because both maps are orthogonal projections in the $M$-norm.
2. **[proved]** $e^{\tau L_n}$ is orthogonal. Hence $\big|\|u_{n+1}\|-\|v_n\|\big|\le\eta_{{\rm cheb},n}:=\delta_n'\|v_n\|$.
3. **[proved]** Combining 1 and 2: $\|u_N\|\le\|u_0\|+\sum_n\eta_{{\rm cheb},n}$ for every mesh sequence, step size and interleaving of refinement and coarsening. This is unconditional stability.
4. **[proved]** Let $z$ be the ideal adaptive scheme: the same meshes and transfers, but exact exponentials. Then $\|u_{n+1}-z_{n+1}\|\le\delta_n'\|v_n\|+\|u_n-z_n\|$, so $\|u_N-z_N\|\le\sum_n\eta_{{\rm cheb},n}$.
5. **[proved]** Against the continuum solution: since $\|W_nA_n\|\le1+\delta_n'$,
$$\|u_N-u(T)\|\le e^{\sum\delta'}\Big(\|u_0-u(0)\|+\sum_n\|(W_nA_n-E(\tau))u(t_n)\|\Big).$$
The local defects contain a projection-type component that does not accumulate in time, so this bound is valid but loose (§6).

**[verified] in all 24 adaptive runs:**
- norm identity residual ≤ 1.6e-15 (relative)
- $\max_n(|\|u_{n+1}\|-\|v_n\||-\eta_{{\rm cheb},n})<0$
- $\sum\eta_{\rm cheb}\le 8.7\times10^{-11}$
- $\sum\eta_{\rm proj}\le 8.2\times10^{-6}$, below the budget $\epsilon_{\rm proj}\|u_0\|=1.11\times10^{-5}$
- $\sum\eta_{\rm deact}\le 7\times10^{-10}$
- integral drift ≤ 1.4e-11 on the torus, bounded by the recorded deactivation integral losses. The closed-box run E8 lost 4.3e-8 through the boundary in its single step (§8).

## 5. Error ledger: certified and empirical summaries

| quantity | status | how obtained |
|---|---|---|
| $\Lambda_n$, $\delta_m$, $\eta_{\rm cheb}$ | certified | symbol bound and Bessel tail with majorant |
| $\eta_{\rm proj}$, $\eta_{\rm deact}$, integral losses | exact (computed vectors) | transfer and deactivation |
| locality | exact | graph distance; patch = global checked bitwise |
| norm identity, sector invariance | algebraic (roundoff) | recorded every step |
| spatial error vs continuum | **empirical** | trajectory companion runs (§6) |
| edge-layer energy (periodization indicator) | empirical | final checkpoint |

For E1 (50 steps), the two summaries are:
- **Certified:** $\|u_N-z_N\|\le\sum\eta_{\rm cheb}=6.8\times10^{-11}$. Exact losses: $\sum\eta_{\rm proj}=3.7\times10^{-6}$ and $\sum\eta_{\rm deact}=2.9\times10^{-10}$ (absolute, $\|u_0\|=1.114$).
- **Empirical continuum estimate:** the p-enrichment companion gives $2.64\times10^{-4}$ (relative) against the true $2.66\times10^{-4}$.
- The certified part is about $10^{-7}$ of the total error. The error is spatial.

## 6. Estimators (Test E)

**One-step p+2 estimator vs the one-step $(h/2,p+2)$ reference** (`E5_testE_L1`, `E5_testE_L2`; five analysis steps each):

| | effectivity |
|---|---|
| global, $L_{\max}=1$ | 1.03–1.09 |
| global, $L_{\max}=2$ | 0.94–1.006 |
| moving front | 0.90–1.09 |
| coarse–fine interface | 0.96–1.17 |
| bulk | 0.95–1.10 |
| newly activated | 1.75–3.1 (conservative; early steps only) |

At most one leaf per class and step is underestimated by more than 2×, out of 41–229 leaves. On the projection of the exact solution, the estimates exceed the actual local defect by 1–15%.

**Failure mode [verified]:** summing the one-step estimates over the run overestimates the global error by **18.3× ($L_{\max}=1$) and 14.8× ($L_{\max}=2$)**.
- The dominant one-step defect is a projection-type component that does not accumulate.
- Evidence: the global error is independent of $\tau$. Five steps and 100 steps give the same error within 0.5%.
- The looseness grows with the number of steps.

**Trajectory (companion-run) estimators** $\|u_A-u_B\|$, compared in the common refinement:

| estimator | effectivity | range implied by $e_B/e_A$ |
|---|---|---|
| p-enrichment $\{2,4\}\to\{4,6\}$, $L_{\max}=1$ | 1.002 | [0.94, 1.06] |
| p-enrichment, $L_{\max}=2$ | 0.995 | [0.65, 1.35] |
| h: $L_{\max}$ 1→2 | 1.001 | [0.98, 1.02] |
| h: $L_{\max}$ 2→3 | 1.017 | [0.81, 1.19] |
| fixed uniform L2 p4 vs 50-step $L_{\max}=1$ (E13) | 1.000 | [0.98, 1.02] |
| fixed uniform L2 p6 vs 50-step E1 | 1.002 | [0.65, 1.35] |

These estimates are **empirical**. They rest on saturation ($e_B\ll e_A$), which is checked here only because the exact solution is known.

**Reject/retry [verified]** (`E7a`/`E7b`):
- Setup: weak marking ($\mathcal S$ threshold $10^{-4}$, $r_{\rm buf}=0.2/0.4$, $L_{\max}=3$) and a per-step allowance $2\times10^{-4}\|u_0\|$ with Dörfler-50% refinement and redo (≤2 retries).
- Result: the error at $T=0.4$ falls from $1.05\times10^{-3}$ to $1.65\times10^{-4}$ (6.4×).
- Cost: 12 retries in 10 steps; peak unknowns 12.2k→14.1k; solver time 22→50 s.
- Every accepted step met the allowance. The case "unrefinable" never occurred.

## 7. Convergence (Tests B, D)

All errors are relative $L^2$ errors at $T=1$ against the exact Fourier solution. Defaults: $p\in\{2,4\}$, $\tau=0.04$, unless stated.

| study | runs | error at $T=1$ |
|---|---|---|
| h | $L_{\max}$=1, 2, 3 | 1.228e-2, 2.657e-4, 5.047e-5 (9.4k, 11.1k, 34.2k unknowns/component) |
| p ($L_{\max}=2$) | {2}, {2,4}, {4,6} | 9.57e-3, 2.66e-4, 9.25e-5 |
| τ ($L_{\max}=2$) | 0.2, 0.1, 0.05, 0.04, 0.02, 0.01 | 2.651e-4, 2.650e-4, 2.647e-4, 2.657e-4, 2.658e-4, 2.659e-4 |
| τ=0.2 with $r_{\rm buf}=0.4$ | front moves up to 0.62 per step | 2.682e-4 (+1.2%, buffer too small) |
| generic $F$ | E11 | 3.105e-4 |

**Time-step behaviour.** Time integration is exact to $10^{-12}$ per step on each mesh. $\tau$ therefore enters only through the buffer and the $\tau$-scaled budget. The $\tau\to0$ limit is reached by $\tau=0.2$ (spread ≤0.5%), and the cumulative coarsening loss stays below the $\tau$-independent budget.

**Test B (E1, 50 steps):**
- The mesh changes in 50/50 steps: 81 h-refinements, 56 coarsened families, 117 p-reductions, 156 p-enrichments, 769 deactivations, and 898 budget-rejected coarsening candidates.
- Unknowns per component grow from 5.0k to 11.1k as the packet splits.

**Test D:**
- Against the exact solution: E1 (50 steps) 2.658e-4; E13 ($L_{\max}=1$, 50 steps) 1.235e-2.
- Against an overresolved fixed mesh: E13 vs uniform L2 p4, which is 50× more accurate, gives effectivity 1.000. E1 vs uniform L2 p6 is only 2.9× more accurate (1.73 GB, 82 s). A ≥10×-overresolved fixed mesh for the $L_{\max}=2$ runs exceeds the 2 GB / 120 s ceilings.

**Test C (sector):** the 11-mode lift was propagated alongside the 4-component state.
- E1 (CI): sector residual ≤ 7.3e-16, readout vs 4-component ≤ 1.8e-15.
- E11 (generic $F$): ≤ 8.5e-16 and ≤ 1.9e-15.

## 8. Halo and boundary

**Halo:**
- Deterministic m-hop halos from the leaf graph; $m$ = Chebyshev degree, 17–153.
- Patch = global bitwise (0.0), and the global result outside the halo is exactly 0.0, at every verification step (E1, E2, E3, E10, E11).
- **[verified limitation]** The halo covered **100% of the leaves at every step of every run**. This includes the 24×24-root torus (E10), where only 29% of leaves were active.
- Reason: every Chebyshev term advances one hop, and far-field leaves are coarse.
- Consequence: locality is correct but brings no saving in this regime. All savings come from fewer unknowns.

**Boundary:**
- The torus has no physical boundary. The reference is exactly periodic.
- Edge-layer energy fraction: $2.2\times10^{-10}$ (adaptive $L_{\max}=2$); $3.1\times10^{-9}$ (uniform L2 p4); $2.3\times10^{-5}$ (both $L_{\max}=1$ and uniform L1 p4, from dispersive far-field error).
- Closed box $[-3,3]^2$ with zero exterior (E8): the hop certificate $z\,\delta_{d_b-1}(z)$ was infinite at step 1, because the trigonometric-interpolant initial data has ~1e-8-level coefficients in every leaf, so $d_b=0$.
- The measured trace change was $-4.3\times10^{-8}$. The run **stopped** as specified. Trace conservation is never assumed.
- **[verified limitation]** On graded meshes the graph certificate is too pessimistic to be used.

## 9. Performance (Test G; measured, force-only, VM, 2 threads)

| error at $T=1$ | method | solver s | wall s | peak RSS MB | unknowns/comp |
|---|---|---|---|---|---|
| 9.21e-5 | adaptive $L_{\max}=2$, $p\{4,6\}$, $\tau=0.2$ | 15.8 | 22.0 | 491 | 26.9k |
| 9.31e-5 | uniform DG L2 p6 | 72.6 | 81.2 | 1735 | 112.9k |
| 2.65e-4 | adaptive $L_{\max}=2$, $p\{2,4\}$, $\tau=0.2$ | 3.8 | 8.6 | 226 | 13.5k |
| 2.44e-4 | uniform DG L2 p4 | 14.2 | 21.5 | 542 | 57.6k |
| 1.23e-2 | adaptive $L_{\max}=1$, $p\{2,4\}$ | 7.7 | 10.5 | 222 | 9.4k |
| 1.24e-2 | uniform DG L1 p4 | 1.7 | 3.4 | 235 | 14.4k |
| 9.6e-3 | uniform DG L2 p2 | 0.9 | 4.4 | 230 | 20.7k |
| 2.37e-3 | central differences N=1024 (discrete $l^2$) | 74.3 | 74.9 | 431 | 1.05M |

- **At matched error ≈9.2e-5 (within 1%):** the adaptive solver is 4.6× faster (solver) and 3.7× faster (wall) than uniform DG, with 3.5× less memory.
- **At ≈2.5e-4:** the adaptive error is 9% higher than uniform L2 p4, at 3.8× less solver time.
- **At ≈1e-2:** adaptation overhead makes the adaptive solver slower than uniform DG.
- **Central differences:** second-order (ratio 3.96, 3.98). Matching 2.65e-4 needs $N\approx3100$, extrapolated to ~2000 s and ~4 GB. This exceeds the ceilings and was not run.

## 10. Failures, limitations, open questions

1. **Halo:** covers the whole mesh (§8), so there is no locality saving.
2. **Closed-box certificate:** unusable on graded meshes (§8). The torus is used instead.
3. **Per-step estimator:** summed over steps it is 15–18× pessimistic. Sharp estimates need a companion run, which costs one extra run of 1–2× the cost.
4. **Adaptivity at low accuracy:** it does not pay below ~1e-3 accuracy here.
5. **Unmatched comparisons:** the ≥10×-overresolved fixed mesh at $L_{\max}=2$ and matched-error central differences exceed the resource ceilings.
6. **[open]** $L_{\max}$ 2→3 reduces the error only 5.3×, against 46× for 1→2. The roles of the $p_{\rm lo}$ band, the hanging interfaces and the initial-data regularity have not been separated.
7. **Far-field noise:** central-flux DG is non-dissipative, so far-field noise is regenerated each step and repeatedly deactivated (E10: 13,587 deactivations in 30 steps). The losses are recorded and tiny.
8. **Scope:** force-only, frozen $R$, one smooth initial state, one CI force plus one generic force, a 2D torus. Nothing here measures QCLE accuracy or cost.

## 11. Resource compliance

- Every experiment stayed within 2 CPU threads, 2 GB peak RSS and 120 s. The largest were the Test E $L_{\max}=2$ run (99 s, 1.41 GB) and uniform L2 p6 (82 s, 1.73 GB).
- Code hashes were verified (`sha256sum -c` against `S20261112-02_code_manifest.sha256`) before every batch.
- Staged results were verified against device-side hashes before analysis.
- The failed run `S20261112-01_G06_figure` (stale bridge transfer) remains in the audit trail.
