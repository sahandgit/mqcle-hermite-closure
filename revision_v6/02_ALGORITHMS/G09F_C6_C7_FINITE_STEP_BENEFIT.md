# G09-F C6/C7 — finite-step refinement benefit: mechanism, estimators, cost

**Session** S20261113-01. **Host** `claude`, the Cowork Linux VM on the user's workstation (not native Windows): Python 3.10.12, numpy 2.2.6, scipy 1.15.3, 2 cores. **Limits held:** every run ≤ 120 s (max 102.9 s), RSS ≤ 2 GB (max 1087 MB).
**Evidence:** 76 logged runs `runs/S20261113-01_*`, all DONE with exit 0; 466 hashes verified (`S20261113-01_vm_verify.json`). G06–G09 regressions passed before and after (12, 3, 5, 4 tests). No file in the submitted package changed (newest mtime under `../src` unchanged).
**Cloud replica:** `CLOUD_S20261113-01_*` ran in Anthropic's cloud (hostname `vm`). It is not evidence and is archived as `12_ARCHIVE/S20261113-01_cloud_replica_runs.tar.gz`. For reproduction details, see §8.
**Status:** G09-F remains INCOMPLETE. C6 was provisionally accepted by the researcher. C7 is complete, with agent recommendation **NO-GO** (§7). Researcher decision pending; G10 not started; manuscript unchanged.

## 0. Answer

At equal total cost, start-of-step hierarchical-residual estimators lose to conventional Legendre modal-tail adaptation. This holds whether the residual drives the cell flags or the refinement direction, and whatever finite-step correction is used (scalar or vector Simpson, exact $\|\delta_a\|$).

Over 48 out-of-sample decisions, benefit per counted extra cost relative to an indicator-free oracle has these medians:

| pipeline | value |
|---|---|
| tail flags + tail rule | 0.857 |
| first-order residual | 0.206 |
| scalar Simpson | 0.079 |
| exact $\|\delta_a\|$ | 0.036 |
| vector Simpson | 0.018 |

- No residual-flag policy dominates the conventional pipeline in any case.
- At matched refinement size, residual-chosen cells are not better than tail-chosen cells.
- With an optimistic flag reuse over $k$ steps, scalar Simpson reaches the conventional value only at median $k^*=119$, and never in 15/48 cases.

The exact one-step identity and its $(\rho,\kappa)$ factorization explain *why* the start-of-step residual fails at moderate or large $\tau\Lambda$. They are elementary results and are not claimed as novelty.

## 1. Objects and the exact benefit identity (Task 1)

One frozen-$R$ force step $\partial_t u=\sum_j G_j\partial_j u$, $G_j=a_jI+A(f_j)$, central-flux DG. Base space $V_0$ (20×20, $p=4$), candidate spaces $V_a\supset V_0$ (h or p refinement in x or y on the flagged cells), all nested in $V_\star$ (40×40, $p=6$); $J$ is the isometric injection, $P_0$ the $L^2$ projection, $E(\tau)$ the exact (continuum) propagator, and $\langle\cdot,\cdot\rangle$ the real $L^2$ inner product on one common space.

With $v=P_0u_0$, $w_0=e^{\tau L_0}v$, the same coarse state propagated on candidate $a$, $w_a=e^{\tau L_a}Jv$, and $\delta_a=w_a-Jw_0$:

$$e_0=E(\tau)u_0-w_0=e_{\rm dyn}+e_{\rm inh},\quad e_{\rm dyn}=E(\tau)v-w_0,\quad e_{\rm inh}=E(\tau)(I-P_0)u_0,$$

$$B_a=\|e_0\|^2-\|e_0-\delta_a\|^2=2\langle e_{\rm dyn},\delta_a\rangle-\|\delta_a\|^2+2\langle e_{\rm inh},\delta_a\rangle .$$

This is polarization of $\|e_0-\delta_a\|^2$; it is not claimed as a new result. The inherited error is propagated to the final time ($E(\tau)$ acts on $(I-P_0)u_0$). Because $\delta_a\in V_\star$, $\langle e_{\rm inh},\delta_a\rangle=\langle P_\star e_{\rm inh},\delta_a\rangle$, computed with the exact Fourier multiplier of the constant-coefficient force step ($|n|\le K$, $K=512\ldots4096$).

**Same coarse state vs reprojection.** $B_a$ is the benefit of propagating the *same* coarse state $Jv$ on $V_a$; a solver that re-projected $u_0$ onto $V_a$ would also recover part of $(I-P_0)u_0$, which is not available after the first step. All C7 benefits are same-coarse-state benefits.

**Duhamel form.** $\delta_a=\int_0^\tau e^{(\tau-s)L_a}D_a\,e^{sL_0}v\,ds$, $D_a=L_aJ-JL_0$; hence $B_{\rm dyn}=O(\tau^2)$ while $B_{\rm inh}=O(\tau)$ is sign-indefinite and dominates at small $\tau\Lambda$.

## 2. Estimators (Task 2)

| estimator | definition | operator work per candidate (measured counts) |
|---|---|---|
| first-order | $\tau\|D_av\|$ | 1 $L_a$ + 2 injections (+1 $L_0$ shared) |
| end-of-step | $\tau\|D_aw_0\|$ | 1 $L_a$ + 2 injections; needs the coarse step |
| scalar Simpson $\eta^S_a$ | $\tfrac{\tau}{6}(\|D_av\|+4\|D_aw(\tau/2)\|+\|D_aw_0\|)$ | 3 $L_a$ + 6 injections; $w(\tau/2),w_0$ from one Chebyshev recurrence (dense output, 0 extra $L_0$) |
| vector Simpson $\hat\delta^S_a$ | $\|\tfrac{\tau}{6}[e^{\tau L_a}D_av+4e^{\tau L_a/2}D_aw(\tau/2)+D_aw_0]\|$ | scalar Simpson + two candidate exponential actions: $(m_a+1)+(m_{a,1/2}+1)$ $L_a$ applications |
| exact | $\|\delta_a\|$ | full candidate step $(m_a+1)$ $L_a$ |

The vector estimator does **not** cost "two inexpensive matrix–vector products": per candidate it needs two exponential actions on $V_a$, measured at a median of 1.89 candidate propagations (range 1.74–2.29, 192 candidates; scalar Simpson 0.14, first-order 0.048); per decision $\sum_a$ $L_a$ applications = 75–292 versus 12 for the scalar Simpson.

## 3. Mechanism (C6, corrected by the Task 1 audit)

- **Factorization.** Write $B_a=(\tau g_a)^2\rho_a^2(\kappa_{\rm dyn}+\kappa_{\rm inh})$, where $g_a=\|D_av\|$ and $\rho_a=\|\delta_a\|/(\tau g_a)$.
  - $\rho_a$ measures how much the defect seen by the coarse state grows or shrinks during the step.
  - $\kappa$ measures how the defect aligns with the error that is actually present.
- **Earlier proxy.** The earlier "inherited" term was evaluated on $V_\star$ and carried a spurious $2\langle\eta_\star,\delta_a\rangle$, where $\eta_\star=P_\star E(\tau)v-e^{\tau L_\star}Jv$.
  - The continuum (Fourier) split replaces it.
  - $|\kappa_{\rm inh}^{\rm Fourier}-\kappa_{\rm inh}^{\rm proxy}|$ has median 0.071 and max 0.349 over 56 audit candidates.
- **$\tau\Lambda<1$.**
  - The estimators reproduce $\|\delta_a\|$ to within 3% (medians).
  - Yet $B/\|\delta\|^2$ has median 2.16, with IQR 0.80–5.36: the sign-indefinite inherited term $\kappa_{\rm inh}$ (median 1.17, IQR −0.09–4.34) decides the benefit.
  - No defect-magnitude estimator can see this term.
- **$\tau\Lambda>1$.**
  - $\kappa\approx0.79$ is stable, so magnitude ordering would suffice.
  - However, $\rho$ moves the start-of-step magnitude away from $\|\delta_a\|$: first-order $\to$ 0.69 and 0.57 of $\|\delta\|$ for $1\le\tau\Lambda\le6$ and $>6$.
  - Simpson overcorrects, to 1.33 and 2.81.
- **Vector Simpson.** It is accurate to 10% at $1\le\tau\Lambda\le6$. At $\tau\Lambda>6$ the quadrature is unresolved: the vector error is 187% (median).

## 4. Indicator comparison, intervals and harm (Tasks 3–5)

- **Direction choice** (residual-flagged set; optimal = best $B/\Delta C$). Optimal choices:

  | estimator | optimal |
  |---|---|
  | exact $\|\delta\|$ | 40/48 |
  | scalar Simpson | 39/48 |
  | end-of-step | 38/48 |
  | first-order | 36/48 |
  | vector Simpson | 34/48 |
  | symbol-speed tail rule | 33/48 |
  | modal-tail rule | 31/48 |
  | geometry-first | 25/48 |

  Simpson improves ranking by 3 decisions over first-order.
- **Keep-or-refine (λ-sweep, keep allowed).** Simpson's magnitude bias makes it worse than first-order. Mean normalized regret:

  | estimator | regret |
  |---|---|
  | exact | 0.061 |
  | first-order | 0.143 |
  | vector Simpson | 0.256 |
  | scalar Simpson | 0.491 |
  | end-of-step | 0.878 |

- **Harm.** 12/192 candidates make the error worse ($B<0$), in 6/48 cases. Every policy picked a harmful refinement in 1–3 cases.
- **Inherited-error intervals** $[\hat\delta^2-2\eta\hat\delta,\ \hat\delta^2+2\eta\hat\delta]$:
  - With the exact $\eta=\|(I-P_0)u_0\|$, they contain $B$ in 192/192 cases for the exact $\delta$, as Cauchy–Schwarz guarantees.
  - With the scalar-Simpson $\hat\delta$, they contain $B$ in 133/192.
  - With exact $\eta$, half-widths are 2.97 $\|\delta\|^2$ (median).
  - The Legendre reconstruction $\hat\eta$ is empirical, not a certified bound. It overestimates $\eta$ by a median factor of 6.1 and gives half-widths of 16.6 $\|\delta\|^2$.
  - Robust (interval-separated) decisions: **0/48** with either $\eta$.
- **Out-of-sample design.**
  - 48 new cases in 4 sets (seeds 101/202/303/404), independent of the 30 earlier decisions.
  - Forces: anisotropic, swapped, near-degenerate, rotated, rotated near-degenerate and generic near-rank-1.
  - Profiles: Gaussian and compact bump; random centres, widths, coherences and scalar gradients.
  - $\tau\Lambda$ from 0.12 to 11.45 (15 below 1, 23 between 1 and 6, 10 above 6).
  - The Fourier reference enters only $B$, never a flag or a choice.

## 5. Cost and usefulness (Task 6)

**Cost model.** Operator work is counted, not timed. One unit is one stored nonzero touched in a sparse product.
- Propagation on candidate $a$ costs $P(a)=4\,{\rm nnz}(J_a)+(m_a+1)\,{\rm nnz}(L_a)$; keep costs $C_0=(m_0+1)\,{\rm nnz}(L_0)$.
- The $V_\star$ hierarchical residual (flagging) costs $C_{\rm flag}=1.67\times10^7$, i.e. 1.07, 0.52 and 0.32 $C_0$ (medians) for $\tau\Lambda<1$, 1–6 and $>6$.
- Legendre tails are $O(n_{\rm dof})$ arithmetic with no operator application; they are counted as $3n_{\rm dof}$.
  - As implemented (per-cell Python), they take 59–62 ms on the VM, against 20–23 ms for the $V_\star$ residual and 15–104 ms for a coarse step.
  - An optimized tail computation was not measured.
- Assembly is excluded from the count. It is reported in the wall times of the five timed decisions.

**Corrections found in this stage, before the VM replay:**
- The first Task 6 wall totals omitted the coarse step that the scalar Simpson, vector Simpson and exact estimators need.
- The first value analysis charged the residual-flagged tail rule nothing for the residual flags it used.
- Both are fixed in `g09f_C7_costaware.py` v2; v1 is kept in `superseded/`.

**Fully conventional baseline.** Dörfler marking ($\theta=0.9$) on per-cell Legendre tail energy, followed by the modal-tail direction rule.
- It flags fewer cells: mean 10.5 against 18.6 for the residual.
- Jaccard overlap with the residual set: median 0.43.

**Matched size.** To separate selection quality from refinement size, both selectors were evaluated at the same number of cells.
- Best-direction $B$, residual over tail: median 0.91 at the tail-set size and 1.00 at the residual-set size.
- The residual is better in 15/47 and 20/48 cases respectively.
- The residual's $C_{\rm flag}$ therefore buys no better cells.

**Optimistic amortization.** Assume flags and direction stay valid for $k$ steps with unchanged per-step benefit. The value of the residual policies rises toward the indicator-free limit, but break-even with the conventional pipeline requires a median $k^*$ of:

| policy | median $k^*$ | never break even |
|---|---|---|
| first-order | 75 | 19/48 |
| scalar Simpson | 119 | 15/48 |
| exact | 272 | 15/48 |

At $\tau\Lambda>6$, $k^*$ is 23 (first-order) and 87 (scalar Simpson). Moving features change the flags long before such reuse.

**Five timed decisions** (table below).
- The residual estimators are on the empirical error–cost Pareto front once (scalar Simpson, B07). The conventional pipeline is on it 5/5 times.
- In the four decisions with $\tau\Lambda\ge3.7$, uniform $p+2$ (no indicator) at 3.6–3.9 $C_0$ gives lower error than scalar-Simpson adaptation at 2.9–3.6 $C_0$: error/keep 0.400 vs 0.431, 0.612 vs 0.828, 0.290 vs 0.682 and 0.491 vs 0.722.
- The vector estimator applies $L_a$ 75–292 times per decision, against 12 for the scalar Simpson; its total cost is 11.9–13.7 $C_0$.

**Timing provenance.**
- Wall medians come from sequential timing blocks on the VM and include candidate assembly.
- An interleaved micro-benchmark on the VM gives 1.19–1.23 ns per stored nonzero for $L_0$ and all four $L_a$. Wall differences of a few tens of percent between blocks are therefore not resolvable.
- The counted model is primary.

![error vs counted cost](../runs/S20261113-01_G09F_C7_tables/g09f_C7_pareto.png)
![benefit per extra cost, 48 cases](../runs/S20261113-01_G09F_C7_tables/g09f_C7_value.png)

## 6. Registered statements (Task 7)

1. *At moderate or large τΛ, the start-of-step hierarchical residual is not a reliable proxy for finite-step refinement benefit, because coarse-state evolution can substantially change both the defect magnitude and its phase alignment.*
   - Supported for magnitude: first-order captures 0.69 and 0.57 of $\|\delta\|$; Simpson gives 1.33 and 2.81.
   - At $\tau\Lambda<1$ the failure has a different cause. The inherited term $\kappa_{\rm inh}$, not the dynamics, decides $B$.
2. *Retain force-symbol geometry as a possible candidate-ordering mechanism, not as a justification for discarding directions without checking the state-dependent evidence.*
   - In C7, geometry-first discarding was optimal in 25/48 decisions, the worst of all rules, and was dominated by the conventional pipeline in 14/48.

## 7. Verdict: NO-GO

This is a NO-GO for start-of-step residual / finite-step benefit estimators as the HSG-ADG refinement criterion:
- The scalar Simpson, the vector Simpson, the exact-$\delta$ selection and the inherited-error intervals all lose at equal total cost to conventional modal-tail adaptation, which is the baseline to beat.
- The extra cost buys no better cells at matched size.
- It buys at most 3–9/48 better direction choices.
- It needs implausibly long flag reuse to amortize.

What remains usable:
- The exact benefit identity and the $(\rho,\kappa_{\rm dyn},\kappa_{\rm inh})$ factorization, as a diagnostic of why refinement helps or hurts in a given step.
- The counted-cost evaluation protocol.
- The force-symbol ordering heuristic, in the registered sense above.

None of this is a JCP-level contribution by itself. The identity is polarization, and the quadrature is Simpson's rule.

## 8. Reproduction and provenance

**Plan.** The VM replay followed `S20261113-01_replay_plan.json`, which is generated from the cloud manifests.
- 46 replays (including the diagnostic `C7_diag_clean`), plus 8 regressions.
- Superseded and duplicate cloud runs were not replayed; they are listed in the plan.
- Six C7 audits, the four case sets and `useful` were split into parts to respect the 120 s limit, each with a merge run that keeps the original ID. The first audit took 100.6 s on the VM against 43.7 s in the cloud; θ-halves took 96–103 s because the Fourier reference is not shared between parts.
- `g09f_C7.py` v5 adds only the two optional filters.

**VM against cloud** (`S20261113-01_vm_vs_cloud.json`, comparison v2):
- **Decisions:** 0 headline-decision mismatches. These cover flagged sets, every policy choice, the true best, sign(B), Chebyshev degrees, the conventional and matched-size choices, and every count in the analysis and cost aggregates.
- **Physics:** $|\Delta B|\le1.8\times10^{-15}$ (B spans $10^{-12}$–$10^{-5}$); all 23,421 physics leaves agree to $\le10^{-3}$ relative, 88% to $\le10^{-9}$.
- **Classified differences:** 146 timing; 2,573 entry counts of h-refined candidate operators and costs derived from them; 40 tie orders; 256 keys added by a newer script version; 1 λ-sweep near-tie flip (A11 end-of-step at $\lambda_{\rm ref}$: utility gap 0.02%, $\Delta C$ differs by 0.55%).
- **Unexplained differences:** 0.

**Entry counts.** The h-candidate operators store roundoff residues of structural zeros ($|a|<10^{-14}\max|L|$) that are not routed through `_clean`.
- For A00 hx this is 21,790 entries in the cloud and 19,460 on the VM.
- The counts above the threshold are identical: 1,692,060.
- These residues inflate h-candidate nnz by 1.1–1.8% on both hosts and make the counted cost host-dependent by at most 0.24%. No conclusion is affected.
- Pruning them in `assemble` is a one-line fix, deferred because it would change recorded nnz.

**Scripts.**
- Code: `08_CODE/hgcp/g09f_aniso.py`, `g09f_finite.py`.
- Experiments: `08_CODE/scripts/g09f_C5r_struct.py`, `g09f_C6r*.py`, `g09f_discrepancy.py`, `g09f_C7*.py`.
- Hashes: `06_LOCAL_EXECUTION/session_records/S20261113-01_{code,docs}_manifest.sha256`.
- Superseded versions are in `session_records/superseded/`.

---

# Generated tables (VM run `S20261113-01_G09F_C7_tables`, copied verbatim)

### Task 1 — benefit identity audit (56 candidates: 7 forces × θ∈{0.5, 0.9} × 4)

| quantity | value |
|---|---|
| max abs residual B − B_dyn − B_inh (any K) | 1.86e-15 |
| max relative residual (÷|B|) | 9.57e-07 |
| |B| range | 2.20e-10 … 4.60e-07 |
| max cancellation ‖e₀‖²/|B| | 1.34e+03 |
| Cauchy–Schwarz |B − B_dyn| ≤ 2η‖δ‖ holds | 56/56 |
| B_inh change K 2048→4096 (rel.), median / max | 6.2e-04 / 1.1e-02 |
| κ_inh(Fourier) − κ_inh(old V* proxy), median / max | 0.071 / 0.349 |

### Task 3 — estimator magnitude ratio est/‖δ‖ and benefit factor (48 out-of-sample cases, 192 candidates)

| τΛ bin | n | first | end | scalar Simpson | vector Simpson | ‖δ̂ᵥ−δ‖/‖δ‖ | κ = B/‖δ‖² | κ_dyn | κ_inh |
|---|---|---|---|---|---|---|---|---|---|
| τΛ<1 | 60 | 0.988 [0.977, 0.999] | 1.03 [1.01, 1.12] | 1.01 [1, 1.01] | 1 [1, 1] | 6.96e-06 [1.03e-06, 3.64e-05] | 2.16 [0.795, 5.36] | 0.967 [0.946, 1.01] | 1.17 [-0.0901, 4.34] |
| 1≤τΛ≤6 | 92 | 0.687 [0.397, 0.976] | 2.07 [1.73, 2.47] | 1.33 [1.13, 1.67] | 1.01 [1, 1.08] | 0.101 [0.0201, 0.311] | 0.797 [0.714, 1.15] | 0.726 [0.664, 0.806] | 0.0872 [0.022, 0.359] |
| τΛ>6 | 40 | 0.571 [0.4, 1.14] | 3.19 [2.64, 3.89] | 2.81 [2.51, 3.21] | 2.12 [1.75, 2.43] | 1.87 [1.47, 2.46] | 0.794 [0.746, 0.857] | 0.779 [0.656, 0.875] | 0.0196 [-0.00822, 0.099] |

median [q25, q75]. B = (τg)²ρ²(κ_dyn + κ_inh) with ρ = ‖δ‖/(τg).

### Task 3 — direction choice on the residual-flagged set (optimal by B/ΔC_prop) and λ-sweep regret (keep allowed)

| policy | opt τΛ<1 | opt 1≤τΛ≤6 | opt τΛ>6 | opt all | chose harmful | λ-regret τΛ<1 | λ-regret 1≤τΛ≤6 | λ-regret τΛ>6 | λ-regret all |
|---|---|---|---|---|---|---|---|---|---|
| first | 10/15 | 19/23 | 7/10 | 36/48 | 2 | 0.170 | 0.121 | 0.150 | 0.143 |
| end | 9/15 | 21/23 | 8/10 | 38/48 | 2 | 0.142 | 0.796 | 2.169 | 0.878 |
| sS | 10/15 | 21/23 | 8/10 | 39/48 | 2 | 0.153 | 0.313 | 1.406 | 0.491 |
| vS | 10/15 | 20/23 | 4/10 | 34/48 | 2 | 0.154 | 0.077 | 0.821 | 0.256 |
| exact | 10/15 | 21/23 | 9/10 | 40/48 | 2 | 0.154 | 0.023 | 0.010 | 0.061 |
| conv_speed | 9/15 | 19/23 | 5/10 | 33/48 | 2 | 1.720 | 1.153 | 2.413 | 1.593 |
| conv_tail | 9/15 | 18/23 | 4/10 | 31/48 | 1 | – | – | – | – |
| geometry_first | 7/15 | 13/23 | 5/10 | 25/48 | 3 | – | – | – | – |
| ‖δ̂‖² robust lower end (exact η) | – | – | – | – | – | 0.397 | 0.352 | 0.927 | 0.486 |
| ‖δ̂‖² robust lower end (Legendre η̂) | – | – | – | – | – | 0.397 | 0.445 | 0.354 | 0.411 |

λ-regret: mean over a 31-point λ grid of (max_a U_a − U_choice)/scale, U_a = B_a − λΔC_a, U_keep = 0; predicted B = est².

Harmful refinements (B < 0): 12/192 candidates in 6/48 cases.

### Task 4 — inherited-error intervals B ∈ [‖δ̂‖² − 2η‖δ̂‖, ‖δ̂‖² + 2η‖δ̂‖]

| η | B in interval (δ̂ = scalar Simpson) | B in interval (δ̂ = exact δ) | robust decisions | half-width/‖δ‖² median [q25, q75] |
|---|---|---|---|---|
| exact ‖(I−P₀)u₀‖ (reference) | 133/192 | 192/192 | 0/48 | 2.97 [1.34, 22.8] |
| Legendre reconstruction η̂ (empirical) | 188/192 | 192/192 | 0/48 | 16.6 [5.07, 94.8] |

η̂/η: 6.08 [2.03, 8.5]; η/‖δ‖: 1.48 [0.669, 11.4].

### Task 6 — benefit per counted extra cost, relative to an oracle that pays no indicator cost (48 cases)

Cflag = 1.668e+07 nnz-work (V* residual; median Cflag/C0 = 1.07, 0.52, 0.32 for τΛ<1, 1–6, >6). Tail and residual Dörfler sets: median Jaccard 0.43.

| policy | value τΛ<1 | value 1≤τΛ≤6 | value τΛ>6 | value all | extra/C0 (all) | B/B_oracle (all) | B<0 | dominated by conv_full | rate > conv_full |
|---|---|---|---|---|---|---|---|---|---|
| first | 0.074 [0.062, 0.090] | 0.214 [0.151, 0.252] | 0.312 [0.286, 0.337] | 0.206 [0.083, 0.262] | 1.06 | 1.000 | 2 | 9 | 4 |
| end | 0.049 [0.040, 0.057] | 0.110 [0.085, 0.124] | 0.142 [0.130, 0.146] | 0.101 [0.052, 0.130] | 2.06 | 1.000 | 2 | 5 | 3 |
| sS | 0.035 [0.028, 0.039] | 0.087 [0.065, 0.098] | 0.114 [0.107, 0.120] | 0.079 [0.037, 0.107] | 2.64 | 1.000 | 2 | 5 | 3 |
| vS | 0.011 [0.009, 0.013] | 0.019 [0.014, 0.024] | 0.021 [0.020, 0.022] | 0.018 [0.011, 0.022] | 11.56 | 1.000 | 2 | 5 | 2 |
| exact | 0.024 [0.020, 0.028] | 0.039 [0.029, 0.049] | 0.043 [0.039, 0.044] | 0.036 [0.024, 0.043] | 5.58 | 1.000 | 2 | 5 | 2 |
| geometry_first | 0.078 [0.059, 0.099] | 0.238 [0.126, 0.285] | 0.304 [0.228, 0.372] | 0.190 [0.084, 0.278] | 0.96 | 1.000 | 3 | 14 | 6 |
| conv_speed | 0.111 [0.091, 0.126] | 0.314 [0.233, 0.346] | 0.390 [0.288, 0.445] | 0.256 [0.117, 0.344] | 0.80 | 1.000 | 2 | 9 | 7 |
| conv_tail | 0.105 [0.062, 0.120] | 0.285 [0.171, 0.343] | 0.380 [0.274, 0.440] | 0.200 [0.109, 0.339] | 0.78 | 1.000 | 1 | 8 | 4 |
| conv_full | 0.595 [0.244, 0.894] | 0.891 [0.751, 0.960] | 0.894 [0.584, 0.974] | 0.857 [0.565, 0.945] | 0.16 | 0.859 | 2 | – | – |

No residual-flag policy dominates conv_full (higher B at no higher cost) in any of the 48 cases.

### Amortized indicator (optimistic: flags and direction reused for k steps with unchanged per-step benefit)

value(k) = [B / (indicator/k + P(choice) − C0)] / oracle rate; k* = reuse interval at which a policy reaches conv_full's value in that case.

| policy | bin | k=1 | k=2 | k=5 | k=10 | k=20 | k=50 | k=∞ | k* median | never reaches |
|---|---|---|---|---|---|---|---|---|---|---|
| first | all | 0.206 | 0.317 | 0.493 | 0.627 | 0.747 | 0.871 | 0.988 | 75 | 19/48 |
| first | τΛ>6 | 0.312 | 0.469 | 0.672 | 0.795 | 0.874 | 0.929 | 0.962 | 23 | 3/10 |
| sS | all | 0.079 | 0.146 | 0.296 | 0.455 | 0.617 | 0.786 | 1.000 | 119 | 15/48 |
| sS | τΛ>6 | 0.114 | 0.205 | 0.392 | 0.563 | 0.721 | 0.866 | 0.988 | 87 | 2/10 |
| exact | all | 0.036 | 0.069 | 0.151 | 0.263 | 0.416 | 0.637 | 1.000 | 272 | 15/48 |
| exact | τΛ>6 | 0.043 | 0.081 | 0.181 | 0.305 | 0.465 | 0.685 | 0.998 | 201 | 2/10 |
| conv_tail | all | 0.200 | 0.312 | 0.500 | 0.631 | 0.757 | 0.868 | 0.972 | 83 | 18/48 |
| conv_tail | τΛ>6 | 0.380 | 0.539 | 0.703 | 0.765 | 0.798 | 0.820 | 0.834 | 159 | 4/10 |
| conv_full | all | 0.857 | 0.863 | 0.893 | 0.893 | 0.894 | 0.894 | 0.894 | – | – |
| conv_full | τΛ>6 | 0.894 | 0.898 | 0.900 | 0.901 | 0.901 | 0.901 | 0.901 | – | – |

### Task 6 — five decisions: counted cost, corrected wall time, choices, memory

**D02_swapped**, τΛ = 0.13, C0 = 1.190e+07, Cflag/C0 = 1.40, oracle (residual flags) px; uniform p+2: nnz 4.099e+06.

| policy | choice | correct | err/err_keep | B | total/C0 (counted) | wall s corrected (v1) | m | extra dof | apps L0/ΣLa/V* | model MB |
|---|---|---|---|---|---|---|---|---|---|---|
| keep | keep | – | 1.000 | +0.00e+00 | 1.00 | 0.015 (0.015) | 7 | 0 | 0/0/0 | 19 |
| first | py | no | 1.003 | -1.48e-10 | 3.22 | 0.159 (0.159) | 8 | 400 | 1/4/1 | 80 |
| sS | py | no | 1.003 | -1.48e-10 | 5.56 | 0.196 (0.181) | 8 | 400 | 11/12/1 | 80 |
| vS | py | no | 1.003 | -1.48e-10 | 13.72 | 0.317 (0.303) | 8 | 400 | 11/75/1 | 82 |
| exact | py | no | 1.003 | -1.48e-10 | 6.83 | 0.211 (0.196) | 8 | 400 | 8/34/1 | 80 |
| conv_tail | px | yes | 0.997 | +1.31e-10 | 2.43 | 0.120 (0.100) | 7 | 400 | 0/0/1 | 80 |
| conv_full | px | – | 0.998 | +1.16e-10 | 1.03 | – | 7 | 480 | 0/0/0 | 38 |
| uniform_p | uniform p+2 | – | 1.000 | -4.05e-12 | 3.10 | 0.044 (0.044) | 8 | 38400 | 0/0/0 | 51 |

**C02_swapped**, τΛ = 3.70, C0 = 2.976e+07, Cflag/C0 = 0.56, oracle (residual flags) py; uniform p+2: nnz 4.099e+06.

| policy | choice | correct | err/err_keep | B | total/C0 (counted) | wall s corrected (v1) | m | extra dof | apps L0/ΣLa/V* | model MB |
|---|---|---|---|---|---|---|---|---|---|---|
| keep | keep | – | 1.000 | +0.00e+00 | 1.00 | 0.038 (0.038) | 19 | 0 | 0/0/0 | 19 |
| first | py | yes | 0.431 | +1.27e-06 | 2.06 | 0.192 (0.192) | 23 | 520 | 1/4/1 | 80 |
| sS | py | yes | 0.431 | +1.27e-06 | 3.60 | 0.254 (0.216) | 23 | 520 | 23/12/1 | 80 |
| vS | py | yes | 0.431 | +1.27e-06 | 12.11 | 0.582 (0.542) | 23 | 520 | 23/175/1 | 83 |
| exact | py | yes | 0.431 | +1.27e-06 | 6.43 | 0.355 (0.318) | 23 | 520 | 20/93/1 | 80 |
| conv_tail | py | yes | 0.431 | +1.27e-06 | 1.79 | 0.155 (0.133) | 23 | 520 | 0/0/1 | 80 |
| conv_full | py | – | 0.545 | +1.10e-06 | 1.22 | – | 23 | 280 | 0/0/0 | 39 |
| uniform_p | uniform p+2 | – | 0.400 | +1.31e-06 | 3.58 | 0.130 (0.130) | 25 | 38400 | 0/0/0 | 51 |

**A11_near_rank1_generic**, τΛ = 5.18, C0 = 5.704e+07, Cflag/C0 = 0.29, oracle (residual flags) py; uniform p+2: nnz 6.832e+06.

| policy | choice | correct | err/err_keep | B | total/C0 (counted) | wall s corrected (v1) | m | extra dof | apps L0/ΣLa/V* | model MB |
|---|---|---|---|---|---|---|---|---|---|---|
| keep | keep | – | 1.000 | +0.00e+00 | 1.00 | 0.069 (0.069) | 22 | 0 | 0/0/0 | 30 |
| first | px | no | 0.841 | +8.61e-06 | 1.75 | 0.239 (0.239) | 26 | 1000 | 1/4/1 | 106 |
| sS | py | yes | 0.828 | +9.27e-06 | 3.19 | 0.336 (0.267) | 25 | 1000 | 26/12/1 | 106 |
| vS | py | yes | 0.828 | +9.27e-06 | 12.08 | 0.953 (0.885) | 25 | 1000 | 26/199/1 | 108 |
| exact | py | yes | 0.828 | +9.27e-06 | 6.44 | 0.564 (0.495) | 25 | 1000 | 23/108/1 | 106 |
| conv_tail | py | yes | 0.828 | +9.27e-06 | 1.47 | 0.188 (0.165) | 25 | 1000 | 0/0/1 | 106 |
| conv_full | py | – | 0.878 | +6.74e-06 | 1.15 | – | 25 | 480 | 0/0/0 | 64 |
| uniform_p | uniform p+2 | – | 0.612 | +1.84e-05 | 3.59 | 0.241 (0.241) | 29 | 38400 | 0/0/0 | 82 |

**B07_rotated**, τΛ = 8.87, C0 = 7.192e+07, Cflag/C0 = 0.23, oracle (residual flags) py; uniform p+2: nnz 6.832e+06.

| policy | choice | correct | err/err_keep | B | total/C0 (counted) | wall s corrected (v1) | m | extra dof | apps L0/ΣLa/V* | model MB |
|---|---|---|---|---|---|---|---|---|---|---|
| keep | keep | – | 1.000 | +0.00e+00 | 1.00 | 0.090 (0.090) | 28 | 0 | 0/0/0 | 30 |
| first | px | no | 0.793 | +2.65e-06 | 1.68 | 0.261 (0.261) | 35 | 560 | 1/4/1 | 104 |
| sS | py | yes | 0.682 | +3.81e-06 | 3.02 | 0.383 (0.293) | 34 | 560 | 32/12/1 | 104 |
| vS | py | yes | 0.682 | +3.81e-06 | 11.89 | 1.159 (1.069) | 34 | 560 | 32/257/1 | 106 |
| exact | py | yes | 0.682 | +3.81e-06 | 6.45 | 0.687 (0.597) | 34 | 560 | 29/144/1 | 104 |
| conv_tail | px | no | 0.793 | +2.65e-06 | 1.50 | 0.220 (0.199) | 35 | 560 | 0/0/1 | 104 |
| conv_full | py | – | 0.730 | +3.32e-06 | 1.22 | – | 34 | 160 | 0/0/0 | 62 |
| uniform_p | uniform p+2 | – | 0.290 | +6.52e-06 | 3.90 | 0.337 (0.337) | 40 | 38400 | 0/0/0 | 82 |

**C11_near_rank1_generic**, τΛ = 11.45, C0 = 8.432e+07, Cflag/C0 = 0.20, oracle (residual flags) py; uniform p+2: nnz 6.832e+06.

| policy | choice | correct | err/err_keep | B | total/C0 (counted) | wall s corrected (v1) | m | extra dof | apps L0/ΣLa/V* | model MB |
|---|---|---|---|---|---|---|---|---|---|---|
| keep | keep | – | 1.000 | +0.00e+00 | 1.00 | 0.104 (0.104) | 33 | 0 | 0/0/0 | 30 |
| first | py | yes | 0.722 | +3.38e-06 | 1.59 | 0.282 (0.282) | 39 | 1240 | 1/4/1 | 107 |
| sS | py | yes | 0.722 | +3.38e-06 | 2.92 | 0.424 (0.321) | 39 | 1240 | 37/12/1 | 107 |
| vS | py | yes | 0.722 | +3.38e-06 | 12.10 | 1.414 (1.310) | 39 | 1240 | 37/292/1 | 109 |
| exact | py | yes | 0.722 | +3.38e-06 | 6.64 | 0.801 (0.698) | 39 | 1240 | 34/166/1 | 107 |
| conv_tail | py | yes | 0.722 | +3.38e-06 | 1.43 | 0.235 (0.213) | 39 | 1240 | 0/0/1 | 107 |
| conv_full | py | – | 0.764 | +2.93e-06 | 1.20 | – | 39 | 600 | 0/0/0 | 65 |
| uniform_p | uniform p+2 | – | 0.491 | +5.35e-06 | 3.89 | 0.392 (0.392) | 47 | 38400 | 0/0/0 | 82 |

Empirical Pareto front (no other listed policy has lower counted cost and lower-or-equal error):

- D02: keep, conv_full, conv_tail; uniform p+2 vs scalar Simpson: cost 3.10 vs 5.56 C0, error/keep 1.000 vs 1.003
- C02: keep, conv_full, conv_tail, uniform_p; uniform p+2 vs scalar Simpson: cost 3.58 vs 3.60 C0, error/keep 0.400 vs 0.431
- A11: keep, conv_full, conv_tail, uniform_p; uniform p+2 vs scalar Simpson: cost 3.59 vs 3.19 C0, error/keep 0.612 vs 0.828
- B07: keep, conv_full, sS, uniform_p; uniform p+2 vs scalar Simpson: cost 3.90 vs 3.02 C0, error/keep 0.290 vs 0.682
- C11: keep, conv_full, conv_tail, uniform_p; uniform p+2 vs scalar Simpson: cost 3.89 vs 2.92 C0, error/keep 0.491 vs 0.722

counted cost excludes assembly; wall includes assembly of every candidate the policy builds (uniform p+2: amortized, not charged). Wall medians come from sequential timing blocks (drift up to 1.4×; interleaved benchmark: L0 and L_a at 1.28–1.34 ns/nnz). v1 wall omitted the coarse step required by sS, vS and exact. Process peak RSS (cumulative high-water mark): 437, 550, 716, 589, 795 MB.

### Matched refinement size: residual (V*) versus Legendre-tail cell selection (best of four directions)

| τΛ bin | n | k_t = |tail set|: median max B_res/max B_tail [q25, q75] | res better | k_r = |residual set|: median ratio [q25, q75] | res better |
|---|---|---|---|---|---|
| τΛ<1 | 15 | 0.82 [0.79, 1.05] | 4/14 | 0.99 [0.94, 1.02] | 5/15 |
| 1≤τΛ≤6 | 23 | 0.98 [0.87, 1.03] | 9/23 | 1.00 [0.98, 1.04] | 12/23 |
| τΛ>6 | 10 | 0.80 [0.76, 0.95] | 2/10 | 1.00 [0.97, 1.00] | 3/10 |
| all | 48 | 0.91 [0.79, 1.03] | 15/47 | 1.00 [0.95, 1.02] | 20/48 |

Excluded (best tail-set B ≤ 0): D04_near_degenerate. Mean k_t = 10.5, mean k_r = 18.6 cells (of 400).

