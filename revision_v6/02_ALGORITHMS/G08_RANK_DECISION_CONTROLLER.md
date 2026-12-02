# V6-G08 — Hermite rank-based representation decision (session S20261112-03; IN PROGRESS)

**Scope.** A decision mechanism only.
- Translation-mode propagation is G09 and is **not** implemented.
- When a trajectory needs a reduced step, the step is *emulated* by the G06 Chebyshev propagator with the reduced generator $L_{F_r}$, on the same DG space.
- There is no representation transfer and no coupled QCLE.

**Code:**
- `08_CODE/hgcp/rank_controller.py` (SHA-256 `5057079d…`)
- `08_CODE/hgcp/g08_checks.py` (`61a630c6…`)
- `08_CODE/tests_g08/test_g08.py` (`b49f1f59…`)
- `08_CODE/scripts/g08_evidence.py` (`def3a5f6…`)

**Runs:** `S20261112-03_G08_pytest` (5/5) and `S20261112-03_G08_evidence` (all pass; `g08_evidence.json` `42d710b4…`). Linux VM, 2 threads.

## Exact structure [identity; verified to ≤1e-14]

Notation: Pauli coordinates, $A(q)=\begin{pmatrix}0&q^T\\q&0\end{pmatrix}$, $G_j=a_jI+A(f_j)$, $F=[f_1,\dots,f_d]\in\mathbb R^{3\times d}$ with SVD $F=\sum_i s_iu_iw_i^T$.

- (E1) $A(q)^3=|q|^2A(q)$, $\operatorname{spec}A(q)=\{\pm|q|,0,0\}$, $\|A(q)\|_2=|q|$. Worst residuals: 6.0e-16 and 3.8e-16.
- (E2) $[G_i,G_j]=\begin{pmatrix}0&0\\0&f_if_j^T-f_jf_i^T\end{pmatrix}$ and $\|[G_i,G_j]\|_2=|f_i\times f_j|$, which equals $s_1s_2$ for $d=2$ (2.2e-16, 3.1e-18). Hence the generators commute ⇔ rank $F\le1$. Verified in all 10 named cases.
- (E3) Rank one, $F=s\,uw^T$. With $P_\pm=\tfrac12(A(u)^2\pm A(u))$ and $P_0=I-A(u)^2$:
$$e^{t\sum_jG_j\partial_j}=\sum_{l\in\{+,-,0\}}P_l\otimes e^{t\,g_l\cdot\nabla},\qquad g_l=a+l\,s\,w,$$
  i.e. three exact translation channels. Rank zero gives one channel.
  - Symbol check: 9.4e-15. Projector checks: 1.1e-16.
  - The projectors are spectral projectors, so the degenerate eigenvalue 0 and a vanishing $s$ need no eigenvector choice.
- **Hermite lift** (submitted `src/mqcle`): $[G_{H,1},G_{H,2}]B_u=B_u[G_1,G_2]$ (≤5.6e-17).
  - For rank-one $F$ the full 11-mode commutator vanishes (≤4.1e-16).
  - For rank two it is 1.13 (CI) and 1.04 (generic).
  - So the commuting-channel criterion is a property of the physical Hermite generators, not only of the Pauli block.

## Error bounds

**(E4) Continuum** [proved, Duhamel with unitary factors]:
$$\big\|e^{i\tau\mathcal A(F,k)}-e^{i\tau\mathcal A(F_r,k)}\big\|_2\le\tau\,|(F-F_r)k|.$$
- 4440 cases (ranks 0–2, near-rank-1, degenerate, vanishing; $|k|$ up to ~150; τ ≤ 2): 0 violations.
- The maximum ratio is 1+1.3e-9 (closed-form roundoff).
- The bound is first-order sharp: ratio ≥ 0.9999 when $\tau|q|<0.05$.

**(E5) DG** [proved]. $L_F$ and $L_{F_r}$ are skew in the same mass norm ($M=I$), so
$$\|e^{\tau L_F}-e^{\tau L_{F_r}}\|_2\le\tau\|L_F-L_{F_r}\|_2\le\tau\,Q(F-F_r),$$
with
$$Q(D)=\Big(\sum_r\gamma_r\big(\textstyle\sum_j|w_{rj}|\sigma_j\big)^2\Big)^{1/2},\qquad D^TD=\sum_r\gamma_rw_rw_r^T,\qquad \sigma_j=2\rho(p_{\max})/h_j^{\min}.$$
- This is the certified G06 symbol bound applied to $\Delta F$.
- Dense test: 30 cases (3 tiny h/p meshes, periodic and closed, × 5 forces × r ∈ {0,1}).
  - skew ≤ 4.6e-16
  - $\|e^{\tau L_F}-e^{\tau L_{F_r}}\|/(\tau\|\Delta L\|)\in[0.42,0.995]$
  - $\|\Delta L\|/Q\in[0.57,0.94]$
- Exact rank one with $r=1$: the difference is ≤1.1e-15.

**(E6) State-dependent** [proved]:
$$\|(e^{\tau L_F}-e^{\tau L_{F_r}})v\|\le\tau\|\Delta Lv\|+\tfrac{\tau^2}{2}\,Q\,\|L_{F_r}v\|.$$
- Proof: Duhamel, then $\|e^{sL_r}v-v\|\le s\|L_rv\|$.
- Actual/bound: 0.11–0.31 for random states and 0.18–0.38 for smooth states.
- For smooth states it is about 6× tighter than the operator bound (median ratio 0.17).
- The first term alone, $\tau\|\Delta Lv\|$, is used only as an **uncertified predictor**.

## Decision logic (`decide`)

Candidates are `wave`, `translate_r0` and `translate_r1`.

**Admissibility:**
- `certify` mode: admissible iff the certified error $\min(\eta_{\rm op},\eta_{\rm state})\le$ budget.
- `wave` is always admissible, with error $2\delta_m\|v\|$.

**Selection:**
- Choose the cheapest admissible candidate, not the lowest rank.
- Wave cost: $(m+1)\times$ nonzeros $\times$ components $\times\,t_{\rm unit}$, with $m$ the certified Chebyshev degree and $t_{\rm unit}$ measured on the VM (1.1e-9 s).
- Translation and switching costs are **models**: $2\cdot4\sum_K(p_K+1)^4\,t_{\rm unit}$ per step and per switch. **G09 must calibrate them.**
- A switch is charged when moving between the wave and channel families.

**Rollback (`predict` mode):**
1. Accept on the predictor.
2. Evaluate the certified bound.
3. On failure, record the rejection and roll back to wave.

| test (`controller_cases`, uniform periodic DG, 576 dof/comp) | result |
|---|---|
| rank 0 (F=0), vanishing (1e-16) | translate_r0 |
| exact rank 1 | translate_r1 (bound 3e-19) |
| CI rank 2 with coherences | wave; emulated r1 error 4.3e-2 ≤ bound 7.6e-2 |
| degenerate $s_1=s_2$ | wave; degeneracy flagged |
| near-rank-1 ($s_2\sim10^{-6}$), budget 1e-5 | translate_r1 |
| near-rank-1 ($s_2\sim10^{-3}$), budget 1e-7 | wave |
| admissible but not advantageous (exact rank 1, τ=1e-3) | wave: cost 6.2e5 vs 1.08e6 |
| switching cost dominates / no switch needed | wave / translate_r1 |
| rollback | predictor 1.05e-4 ≤ budget < certified 2.67e-4: rejected, wave |
| certified bounds vs emulated one-step errors | all hold, e.g. near-rank-1 r1: 1.05e-4 ≤ 2.67e-4 |

**Trace.** Uniform L1 p4 torus, 14.4k dof/comp, bump with coherences, τ = 0.04, budget $10^{-5}\|v_0\|\tau$ per step. The force path has 26 steps: zero, rank 1, near-rank-1 at $10^{-9}$, $10^{-6}$ and $10^{-3}$, CI, and degenerate.
- `certify` mode: 4×r0, 9×r1, 13×wave, 0 rejections.
- `predict` mode: the same choices, plus 4 rejections with rollback (the $10^{-6}$ segment).
- Deviation from the always-wave trajectory: 3.06e-10 ≤ Σ certified 1.12e-9 (pathwise).
- Decision overhead: 0.64 s against 5.0 s of propagation (13%). Two extra operator applications per decision are used for E6.

## Not established / gaps
- **No speedup claim.** Translation-channel cost is modelled, not measured (G09). The switching cost has no implementation (G10).
- **Single-step bounds only.** Over a trajectory the bounds add pathwise. A posteriori control beyond E6 is not implemented.
- **$d=2$ only.** The $d\ge3$ cases (rank up to 3) are untested.
- **Frozen R.** $F(R)$ along a real nuclear trajectory, with its Hermite-sector spread, is not yet coupled (G10–G11).

## Reproduce

```
python3 -m pytest 08_CODE/tests_g08 -q
python3 08_CODE/scripts/g08_evidence.py --out DIR [--source-root <submitted repo root>]
```
