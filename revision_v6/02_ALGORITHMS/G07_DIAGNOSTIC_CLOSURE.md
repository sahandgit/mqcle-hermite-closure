# G07 diagnostic closure (session S20261112-03)

**Status:** G07 provisionally accepted by the researcher (2026-11-12) for frozen-R, force-only, dynamically adaptive propagation on the periodic 2D momentum domain.
- Two sub-items are **DEFERRED (resource limits)**: a ≥10×-overresolved fixed reference at $L_{\max}=2$, and central differences at matched error 2.7e-4.
- Supporting evidence for both: the exact Fourier comparison and the uniform-DG comparison.
- Limits unchanged: 2 cores, 2 GB, 120 s.
- All runs ran in the Cowork Linux VM. G06/G07 code is unchanged (`S20261112-02_code_manifest.sha256` re-verified). Regressions: G06 12/12 (`S20261112-03_g06_regression_pytest`), G07 3/3 (`S20261112-03_g07_regression_pytest`).

## A. Spatial convergence: why $L_{\max}$ 2→3 gains only 5.3×

**One factor changed per pair.** Bump data, $p\in\{2,4\}$, $\tau=0.04$, $T=1$, error vs exact Fourier. Runs `S20261112-03_G07D_*`; baselines from S20261112-02.

| factor changed | $L_{\max}=2$ | $L_{\max}=3$ | observed order 2→3 |
|---|---|---|---|
| baseline | 2.657e-4 | 5.047e-5 | 2.40 |
| no low-order cells ($p_{\rm lo}=p_{\rm hi}=4$) | 2.672e-4 | 5.025e-5 | 2.41 |
| wider marking (significance $10^{-12}$ instead of $10^{-8}$) | 2.454e-4 | 5.726e-5 | 2.10 |
| analytic data (Gaussian, σ=0.3) | 2.985e-4 | **1.291e-6** | **7.85** |

For 1→2 the order is 5.53 (bump) and 5.33 (Gaussian).

**Per-leaf error distribution at $T$** (`S20261112-03_G07D_local_*`):
- The fraction of $e_{\rm dyn}^2$ by class was measured in every leaf.
- $e_{\rm proj}$ is a lower bound from nested projections.

| state | L_max p4 core cells | L_max−1 p2 cells | leaves at h-hanging faces | outside the marked core | energy outside core |
|---|---|---|---|---|---|
| bump $L_{\max}=2$ | 0.85 | 0.10 | 0.19 | 0.24 | 1.6e-8 |
| bump $L_{\max}=3$ | 0.70 | 0.23 | 0.33 | 0.46 | 1.2e-9 |
| Gaussian $L_{\max}=3$ | 0.97 | 0.004 | 0.04 | 0.02 | 4.3e-14 |

**Initial spectral tail** (energy fraction with $|k|>k_c$):

| $k_c$ | 16 | 32 | 64 |
|---|---|---|---|
| bump | 2.2e-6 | 2.2e-8 | 7.6e-11 |
| Gaussian | 9.2e-11 | 6e-32 | 5e-32 |

**Conclusion [verified].** The slowdown comes from the **regularity of the initial data**.
- The bump $e^{-r^2/2\sigma^2}e^{1-1/(1-r^2/R_c^2)}$ is $C^\infty$ but not analytic, with compact support. Its tail amplitude decays only about 10× per doubling of $k$.
- Each refinement level resolves twice the wavenumber. The under-resolved part is dispersed by the non-dissipative central-flux DG.
- At $L_{\max}=3$, 46% of $e_{\rm dyn}^2$ sits **outside** the marked core, in leaves holding only $10^{-9}$ of the energy. This is dispersed high-$k$ content, not a local resolution failure there.
- **Low-order cells are excluded:** $p_{\rm lo}=4$ changes nothing (±0.5%).
- **Marking is excluded:** a 10⁴× lower threshold does not improve the error.
- **Hanging interfaces are excluded as the dominant cause:** the identical adaptive machinery gives 231× for analytic data, with 4% of the error at hanging faces.

**Consequence.** The G07 rates are data-limited. For the manuscript and later gates, convergence claims must state the data class. With a Gaussian, the adaptive scheme shows the expected super-algebraic regime.

## B. Locality: is the full-mesh halo intrinsic? (`S20261112-03_G07D_locality_*`)

Setting: one step, $S=\{\|v_K\|\ge\theta\max\|v_K\|\}$, and the dropped part $\|v-v_S\|$ is exact.

**Certified candidates (all proved):**
- **hop:** the exact support of the degree-$m$ polynomial.
- **Bessel:** the hop truncation bound $z\,\delta_{d-1}(z)$.
- **Majorant:** interaction picture, with $\|(e^{sL}v)_K\|\le(e^{sN}a)_K$ and $N_{KK'}\ge\|L_{KK'}\|_2$ for off-diagonal blocks; truncation error $\le\tau\|N_{\rm out,P}(e^{\tau N}a)_P\|$ (Duhamel).
- **Combes–Thomas:** $\|e^{\phi}e^{sL}e^{-\phi}\|\le e^{s\|B_\phi\|}$, which keeps the skew cancellation.

**Empirical comparison:** the "actual" column is the smallest hop ball that holds all but ε of the propagated core.

| state | z, m | graph eccentricity from core | hop halo | actual halo (ε=1e-12 / 1e-8) | certified: Bessel / majorant / CT (ε=1e-12) |
|---|---|---|---|---|---|
| $[-6,6]^2$, $L_{\max}=2$ | 11.9, 33 | 9 | 1.00 | 0.97 / 0.97 | 1.00 / 1.00 / 1.00 |
| $[-6,6]^2$, $L_{\max}=3$ | 23.8, 50 | 12 | 1.00 | 1.00 / 0.99 | 1.00 / 1.00 / 1.00 |
| $[-12,12]^2$, $\theta=10^{-8}$ (drop 9.4e-9) | 3.0, 17 | 15 | 1.00 | 0.58 / 0.42 | 1.00 / **0.76** / 1.00 (ε=1e-8: majorant **0.56**) |

**Findings.**
- **On the standard domain the full halo is intrinsic.** The graded mesh puts every leaf within 9–12 hops of the packet, against $m=33$–50.
- **The leakage itself also covers the mesh.** Within one step it reaches 97–100% of the leaves at ε≤1e-8, so even an oracle would save ≤3%. It is not merely conservative selection.
- **On large domains the m-hop rule is conservative.** The proved majorant halo certifies 56–76% of the leaves, against 100% for the m-hop rule and 42–58% for the actual leakage.
- **Bessel and Combes–Thomas bounds give no reduction.** The Bessel bound uses the global Λ. The Combes–Thomas bound loses the factorial decay when τ times the coarse-cell coupling is about 1.

**Decision.**
- The exact full-mesh operator is retained.
- The majorant halo is a proved but **unadopted** candidate for large domains. It still needs:
  1. a patch-vs-global verification of the certified halo (not yet run);
  2. a wall-clock comparison that includes the cost of the bound.

## C. Adaptive stability: scope of the theorem, and what state-dependent decisions require

1. **[proved, pathwise]** Let $(A_n)$ be any sequence of admissible maps: each $A_n$ is an orthogonal projection in the $M$-norm (transfer through the common refinement, then deactivation). Let $L_n$ be skew, with certified tails $\delta_n'$. Then
$$\|u_N\|\le\|u_0\|+\sum_n\delta_n'\|v_n\|.$$
This holds whether the $A_n$ were prescribed in advance or chosen from the computed state $u_n$: the inequality is applied along the realized sequence.
2. **[proved, same sequence only]** $\|u_N-z_N\|\le\sum\eta_{\rm cheb}$ compares with the ideal exponential scheme $z$ driven by **the same realized mesh sequence**. If $z$ made its own state-dependent decisions, threshold marking is a discontinuous map of the state, and no such bound follows.
3. **Needed for state-dependent decisions** (not yet established):
   - **(a) A reliable spatial estimate.** Path-wise Lady-Windermere accumulation needs a *guaranteed* bound on the local spatial defect $\|(e^{\tau L_n}A_n-A_nE(\tau))u\|$. One route is a reconstruction-based residual of the continuum equation with unitary $E$. G07's p+2 and companion estimators are empirical.
   - **(b) Robust decisions.** Either the total discarded energy is budgeted (already true: $\sum\eta_{\rm proj}\le\epsilon\|u_0\|$ independent of $\tau$), or hysteresis bounds the number of decision flips. This is needed so that flip-induced losses cannot accumulate without bound.
   - **(c) Stability constants of non-orthogonal transfers.** G08–G10 representation switches (DG ↔ translation channels or Hermite branches) need these. The theorem covers orthogonal projections and isometries only.
   - **(d) Cost and error comparisons across different paths.** These require the decision to be evaluated on the same state (pathwise), as in the G08 trace.

## Unresolved limitations and whether they block G08

- Convergence rates are data-limited (A).
- Locality gives no saving on the standard domain (B).
- No certified spatial estimator exists yet (C3a).
- The two deferred comparisons remain deferred.

None of these blocks G08, which concerns representation decisions for a single force step.

## Reproduce

```
python3 08_CODE/scripts/g07_run.py --out DIR --tag X --tau 0.04 --checkpoints 25 --verify-every 0 --Lmax {2,3} [--plo 4 --phi 4 | --sig 1e-12 | --profile gauss]
python3 08_CODE/scripts/g07_local_error.py --run-json RUN.json --state FINAL.npz --out local_error.json
python3 08_CODE/scripts/g07_locality_diag.py --run-json RUN.json --state FINAL.npz --out locality.json
```
