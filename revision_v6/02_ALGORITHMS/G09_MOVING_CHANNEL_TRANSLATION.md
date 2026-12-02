# V6-G09 — Physical Hermite-guided moving-channel translation mode (session S20261112-04)

- **Scope:** frozen R, constant force of rank ≤ 1, 2D torus, Linux VM, limits 2 cores / 2 GB / 120 s.
- **Not included:** switching (G10) and coupled QCLE.
- **Code:** `08_CODE/hgcp/translation.py` (`570eadc8…`), `08_CODE/scripts/g09_evidence.py` (`9e7ee3e9…`).
- **Runs:** `runs/S20261112-04_G09_part{A,B,C,D_L0,E,F,G}`.
- **Failed run (kept):** `S20261112-04_G09_partD--level`, exit 2 (shell argument error, rerun as `partD_L0`).
- **Regressions after G09:** G06 12/12, G07 3/3, G08 5/5 (`S20261112-04_g0{6,7,8}_regression_after_G09`).
- **Before G09:** no G06–G08 regressions were rerun, because the G06–G08 code was byte-identical to the S20261112-03 regression runs (verified by hash).

## 1. Specification

**Channels.** Take $F=s\,\mathbf e\mathbf w^T$ with $s>0$ and $A=A(\mathbf e)$.
- Projectors and channel velocities:
$$\Pi_\pm=\tfrac12(A^2\pm A),\quad \Pi_0=I-A^2,\qquad \mathbf g_\pm=\mathbf a\pm s\mathbf w,\quad \mathbf g_0=\mathbf a.$$
- Case $F=0$: one channel with $\Pi=I$ and $\mathbf g=\mathbf a$. No singular direction is formed.
- Sign change $(\mathbf e,\mathbf w)\to(-\mathbf e,-\mathbf w)$: the pairs $(\Pi_+,\mathbf g_+)$ and $(\Pi_-,\mathbf g_-)$ swap, so the result is unchanged.

**Channel state** (`Channel`):
- the label and $\Pi_\alpha$;
- $\mathbf g_\alpha$;
- the source DG space (mesh and degrees);
- the coefficients $\Pi_\alpha U_{\rm src}$;
- the displacement $\mathbf d_\alpha$;
- the norm² and the integrals.

**Moving representation** (`MovingField`):
- The field is $f(P)=\sum_\alpha(\Pi_\alpha u_{\rm src})(P+\mathbf d_\alpha)$ on the torus.
- A step updates $\mathbf d_\alpha\mathrel{+}=\tau\mathbf g_\alpha$: $O(1)$ work, no projection.

## 2. Exact evolution and norm (proved)

1. **Exact solution.** Under rank one, $G_j\Pi_\alpha=g_{\alpha,j}\Pi_\alpha$. Hence $\mathbf u(P,t+\tau)=\sum_\alpha\Pi_\alpha\mathbf u(P+\tau\mathbf g_\alpha,t)$ exactly (G08 E3).
2. **Norm.** The $\Pi_\alpha$ are orthogonal projectors that are mutually orthogonal pointwise, and translations are unitary on the torus. Therefore
$$\|f\|^2=\sum_\alpha\|\Pi_\alpha u_{\rm src}\|^2=\|u_{\rm src}\|^2$$
for any number of steps.
3. **Error, constant rank-one force.** $T(t)=E(t)$ (exact flow) and $P_h$ is contractive. Hence
$$\|P_hT(t)P_hu_0-P_hE(t)u_0\|\le\|(I-P_h)u_0\|.$$
This bound is certified, and it does not depend on $t$ or on the number of steps.

## 3. Reconstruction

**Formula.** In tensor form, $c_K=\sum_\alpha\sum_{K'}M^x F_{K'}M^{y\,T}$, with
$$M^x_{ab}=\int\psi^K_a(x)\,\psi^{K'}_b(x+d+o)\,dx$$
taken over the exact overlap interval.
- Periodic images $o$ come from `axis_pieces`: at most 2 per axis.
- Gauss–Legendre with $\lfloor(p_K+p_{K'})/2\rfloor+1$ points is exact for these integrands.
- Candidate source leaves come from a bucket index at the finest source level. No dense matrices are formed.

**Properties.** The bases are orthonormal, so $c=P_hf$ is the $L^2$-orthogonal projection. Consequences:
- Pythagoras: $\|f\|^2=\|P_hf\|^2+\|(I-P_h)f\|^2$, which gives the loss exactly.
- Idempotence.
- Trace preservation, since constants lie in every target space.

## 4. Validation (device numbers)

| part | result |
|---|---|
| A identities (50 random F) | idempotence 8.9e-16; orthogonality 4.4e-16; completeness 1.1e-16; $G_j\Pi_\alpha=g_{\alpha j}\Pi_\alpha$ 1.5e-15; **Hermite lift** $G_{H,j}B_u\Pi_\alpha=g_{\alpha j}B_u\Pi_\alpha$ 1.5e-15 (submitted code); sign flip 4.6e-15; F=0 and F=1e-16 give 1 channel |
| B exact propagation, uniform L2 p4, T=±1 | Gaussian $e_{\rm dyn}$ 1.61e-5 ≤ $e_0$ 3.01e-5; bump 3.85e-5 ≤ 6.95e-5; ± symmetric; loss 1.8e-9 / 5.6e-9; norm equal to the initial norm |
| C reconstruction | zero-shift identity 4.5e-15; exact shift onto a refinement: loss −1.6e-15, pointwise 2.2e-15; adaptive mixed-p targets with 4:1 hanging faces and seam crossing: idempotence ≤1.4e-15, trace ≤1.1e-15, Pythagoras gap vs a richer space ≥0 (3.9e-5, 5.5e-5) |
| D, 50 steps (uniform L0 p4, VM) | moving: $e$ 8.25e-3, 1.1 ms of updates + 0.63 s for one reconstruction. Reconstruct every step: $e$ 2.86e-2 (3.5× worse), 30.6 s, cumulative loss 5.7e-3. Container, L1 p4: 4.58e-4 vs 1.21e-3, 0.74 s vs 48.7 s |
| E nearly rank one (Gaussian, L2 p4) | representation error 1.3–1.6e-5, independent of ε. Rank error 2.0e-7 to 2.6e-1 dominates for ε ≥ 1e-3; total ≤ rank + representation. **The G08 bound is not end-to-end:** ε=1e-6, τ=0.04 gives total 1.32e-5 > τQ = 1.06e-5 |
| F efficiency (measured) | L2 p4, same mesh: translation 1.61e-5 / 3.85e-5 in 6.8 / 7.9 s; wave 1.67e-4 / 2.11e-4 in 14.2 / 13.5 s. L1 p4: translation 4.6–4.8e-4 in 1.7–2.2 s; wave 1.1e-2 in 1.5–2.3 s. Overlap cost 3.8e-4 s. Channel storage 3×4×ndof×8 B (5.5 MB at L2 p4); peak RSS 235–644 MB, dominated by the reference arrays |
| G failure cases | s = 1.2e-13: 3 channels, error 9.8e-13. T = 100 (~20 wraps): 2.9e-13 with aligned shifts; trace 6e-14. Alternating directions every step forces a reconstruct on each change: 20 steps, 5.5e-4, loss 3.0e-5, 61.6 s. Random DG input: projection loss 26% |

## 5. Error ledger for a translation step

1. **Rank error** $\|(E_F-E_{F_1})u\|$: empirical here (Fourier). The continuum bound $\tau\||(F-F_1)k|\hat u\|$ needs $H^1$ data and is not available for discontinuous DG input.
2. **Translation error:** zero for exact rank one (identity).
3. **Reconstruction loss:** exact.
4. **DG-semigroup vs translation discrepancy:** not bounded. Both approximate $E_{F_1}$. Translation is 4–10× closer on the same mesh, but no computable bound on their difference exists. This is an **open requirement for G10**.
5. **Quadrature and roundoff:** exact quadrature; residuals ≤ 1e-14.

## 6. Measured-cost controller

`calibrated_cost_model` replaces the G08 model. The cost per step is $t_{\rm move}+t_{\rm recon}/k$, where $k$ is the number of steps between reconstructions.
- Measured on the VM: $t_{\rm unit}=1.26\times10^{-9}$ s; translation factor 14–707 (the G08 model assumed 2).
- Decisions (rank-one F, τ = 0.04, L2 p4): **wave for $k\le5$, translation for $k\ge10$**.
- The timing break-even is $k^*=t_{\rm recon}/t_{\rm wave\,step}=14.7$.
- The always-wave fallback is preserved.

## 7. Recommendation: INCOMPLETE

The core is verified: exact channels, the moving representation, the conservative orthogonal reconstruction, and a non-accumulating error for constant rank-one forces. Translation is faster and more accurate whenever reconstructions are infrequent.

Missing items:
- (a) Matched-error comparison against the **adaptive** G07 wave with adaptive reconstruction targets. Only uniform meshes were compared.
- (b) A certified end-to-end bound for nearly-rank-one forces with discontinuous DG input.
- (c) The DG-semigroup vs translation discrepancy.
- (d) Python per-overlap overhead dominates reconstruction cost. Vectorizing it would move the break-even point.

## Reproduce

```
python3 08_CODE/scripts/g09_evidence.py --out DIR --part {A,B,C,E,F,G}
python3 08_CODE/scripts/g09_evidence.py --out DIR --part D --level 0
```
