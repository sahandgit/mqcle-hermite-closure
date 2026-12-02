# G09-O — CCT moving-nucleus experiment and originality assessment

Session S20261115-03. Instruction: `S20261115-03_G09O_SPEC.md` (verbatim). Derivation, written before any code:
`02_ALGORITHMS/G09O_CCT_DERIVATION.md` v2. v1 is archived byte-exact; v2 differs by one sign erratum (Amendment 1).
Runbook: `S20261115-03_RUNBOOK.md`. Gates were registered before code. Amendments:
- A1–A2 precede every VM run of G09-O code.
- A3 adds the table script.
- A4 is a post-hoc correction of the table script. Both readings are reported, and the first table run is preserved.
- A5 is a post-hoc diagnostic, written before the run it governs.

FRH is archived unmodified (161 files, `12_ARCHIVE/S20261115-03_G09N_FRH_ARCHIVE.sha256`).

**Provenance.** Every number below comes from the VM `claude`. There were 49 logged runs, all DONE/0 (≤ 97.5 s, ≤ 596 MB):
- 45 experiment and reference runs;
- `…_tables` (preserved) and `…_tables2`;
- `…_L2C` and `…_floor16` (A5).

No run failed and none was relaunched. Container development runs are disclosed in A1–A2; their numbers are not used.

Tables and figures are in `02_ALGORITHMS/G09O_figures/`, identical to run `…_tables2` (hash-checked). The manuscript, SI and submitted code are unchanged.

## 1. Model, references, implementation
**Model.** Linear vibronic model of G09-G/H:
$$H=\tfrac12P^2+\tfrac12R^2+c_1R+(gR+\epsilon)\sigma_z+\Delta\sigma_x,$$
with $c_1=0.3$, $g=0.6$, $\epsilon=0.2$, $\Delta=0.4$, $M=\omega=\hbar=1$. The initial state is a coherent state $(R_0,P_0)=(1,0.5)$ on diabat 1.

It satisfies the three requirements:
- the nucleus moves;
- there is electronic coupling $\Delta$;
- there is nuclear backreaction: state-dependent forces $\mp g$, entering the PBME force as $-\mu\cdot S$.

**References.**
- Full quantum dynamics in a harmonic-oscillator basis: 80 vs 120 states differ by $1.1\times10^{-14}$.
- An independent four-field QCLE grid solver (Strang/Fourier, Richardson). It agrees with the quantum result to $\le1.3\times10^{-11}$ for populations, coherences, position and momentum observables on $t\in[0.1,6.2]$.
- For this model QCLE = exact dynamics, so a single reference serves for QCLE and for full quantum dynamics.

**CCT implementation.**
- Reduced two-level PBME flow.
- Forward sensitivity jets along Gauss–Legendre $s$-nodes (derivation §6): 19 six-vectors per node per trajectory.
- Exact signed sampling weights.
- Two samplers: deterministic product quadrature L1 = (5, 8, 7) with 9800 trajectories, or Monte Carlo (standard or sign-optimal).

## 2. Gates (all PASS as registered)
| gate | result |
|---|---|
| O0 derivation | Reduced $C^\dagger$ = $z$-space $C^\dagger$ to $4.2\times10^{-16}$. Jets agree with finite differences to $6.5\times10^{-6}$, limited by FD round-off (A2). Trace correction is exactly 0. |
| O1 references | Basis difference $1.1\times10^{-14}$; QCLE − quantum ≤ $1.27\times10^{-11}$. |
| O2 orders | Every predicted order is confirmed (table below). |
| O3 statistics | 88 z-scores (11 observables × {PBME, CCT} × 2 samplers × $t\in\{0.4,1.6\}$), max \|z\| = 2.53. s.e. ratio CCT/PBME for the physical observables: 1.00–1.06 at $t=0.4$, 0.97–1.36 at $t=1.6$ (both samplers). |
| O4 accuracy | CCT error < PBME error in all 36 comparisons: 9 physical observables × $t\in\{0.1,0.2,0.4,0.8\}$. |
| O5 conservation / audit | Trace correction 0.0 and drift $1.1\times10^{-15}$. Halving $dt$ and going from 8 to 12 nodes per panel changes the weighted sums by $2.8\times10^{-12}$ ($t\le0.4$). Halving $dt$ in the Monte Carlo run at $t=1.6$ changes the means by $7.5\times10^{-8}$. Code audit below. |

**Code audit (O5).** The CCT path (`g09o_cct.py`, `g09o_run.py`) imports only numpy.

It contains no FFT, interpolation, histogram, kernel or density estimate. The only `meshgrid` builds the initial-condition product quadrature (`det_nodes`).

Outputs are pointwise trajectory functionals $O(\Phi_tx_0)+\int_0^t\kappa_t(s;x_0)\,ds$, summed with the sampling weights. The FFT grid code lives only in the reference module `g09o_ref.py`, which the CCT runs do not import.

**Short-time orders.** Least-squares slope of $\log E$ against $\log t$ over the three smallest times whose error is ≥ 100 × that time's floor. Times are $t\in\{0.003125,\dots,0.8\}$, with floor $=\max(10^{-12},10|{\rm PBME(L1)}-{\rm PBME(L2)}|)$.

| class | observables | PBME (predicted) | CCT (predicted) |
|---|---|---|---|
| momentum-resolved | $\sigma_z\cos P$, $\sigma_z\sin P$, $\cos P$, $\sin P$ | 0.957, 1.01, 0.936, 1.02 (1) | **3.06, 3.06, 3.72, 3.07** (≥ 3) |
| position-resolved | $\sigma_zR$, $R$ | 2.00, 2.00 (2) | Error ≤ $1.1\times10^{-15}$ for $t\le0.05$. At $t=0.4$: $9.7\times10^{-9}$ and $7.8\times10^{-11}$ (≥ 4). |
| momentum-integrated | $\sigma_z,\sigma_x,\sigma_y$ | 5.95, 4.00, 5.01 (≥ 3) | Error ≤ $8.9\times10^{-16}$ for $t\le0.05$. At $t=0.4$: $1.1\times10^{-10}$ to $1.2\times10^{-8}$ (≥ 5). |
| grade-4 density probe | $\psi_4P^2$ (exact 0) | 0.965 (1) | **2.00** (2) |

The CCT slopes of ≈ 10 that the table script reports for position and integrated observables use only the two points $t=0.4,0.8$. They are pre-asymptotic local slopes, not orders; the gates are lower bounds.

Amendment 4: the first table run used the maximum floor over all times. That excluded every small-$t$ momentum error, so the momentum CCT orders read "below floor". It is preserved.

## 3. Accuracy outside the asymptotic regime
**$t=0.8$** (deterministic; quadrature floors ≤ $1.5\times10^{-4}$):

| class | PBME error | CCT error |
|---|---|---|
| momentum-resolved | $3.5\times10^{-2}$ – $1.6\times10^{-1}$ | $9.3\times10^{-3}$ – $1.25\times10^{-2}$ |
| position-resolved | $4.6\times10^{-2}$ – $8.3\times10^{-2}$ | $7.2\times10^{-8}$ – $7.9\times10^{-6}$ |
| integrated | $4.7\times10^{-4}$ – $7.6\times10^{-3}$ | $3.2\times10^{-7}$ – $9.2\times10^{-6}$ |

**$t=1.6$** (deterministic L1; floor from run `…_L2C`, A5). Every error exceeds its floor.

| observable | floor | PBME error | CCT error |
|---|---|---|---|
| $\sigma_z$ | $3.7\times10^{-6}$ | $5.62\times10^{-3}$ | $4.35\times10^{-5}$ |
| $\sigma_x$ | $9.9\times10^{-6}$ | $1.15\times10^{-1}$ | $7.28\times10^{-3}$ |
| $\sigma_y$ | $6.4\times10^{-5}$ | $8.12\times10^{-3}$ | $1.83\times10^{-3}$ |
| $\sigma_zR$ | $5.1\times10^{-6}$ | $1.86\times10^{-1}$ | $5.99\times10^{-3}$ |
| $R$ | $7.4\times10^{-8}$ | $1.52\times10^{-1}$ | $8.45\times10^{-5}$ |
| $\sigma_z\cos P$ | $3.4\times10^{-3}$ | $7.72\times10^{-3}$ | **$1.73\times10^{-2}$ (worse)** |
| $\sigma_z\sin P$ | $3.0\times10^{-4}$ | $1.49\times10^{-1}$ | $2.04\times10^{-2}$ |
| $\cos P$ | $1.3\times10^{-3}$ | $1.86\times10^{-2}$ | $1.42\times10^{-2}$ |
| $\sin P$ | $7.1\times10^{-4}$ | $2.11\times10^{-1}$ | $3.04\times10^{-2}$ |
| $\psi_4P^2$ (exact 0) | $4.0\times10^{-2}$ | 47.9 | 3.55 |

CCT is better for 8 of 9 physical observables and worse for $\sigma_z\cos P$, by a factor of 2.2. The floor is a PBME proxy; the quadrature error of the correction itself is not measured at $t=1.6$.

**Long times** (Monte Carlo, $N=2400$). Ratio of standard errors, CCT/PBME, over the physical observables:

| $t$ | s.e. ratio CCT/PBME |
|---|---|
| 0.8 | 1.00–1.18 |
| 1.6 | 0.95–1.38 |
| $\pi$ | 0.97–7.97 |
| $2\pi$ | 37–771 |

At this $N$ the Monte Carlo resolves (> 2 s.e.) the CCT error for 1/9 observables at $t=0.8$ and 0/9 at $t\ge1.6$. For PBME it resolves 3–5/9. Point estimates past $t=1.6$ are therefore uninformative. The decisive fact is the variance growth: at $t=2\pi$, equal statistical error needs $1.4\times10^3$–$5.9\times10^5$ times more CCT samples than PBME samples.

Figure `fig2_long.png` shows the blow-up. The $2\pi$ CCT error bars set the axis scale, so the points at $t\le\pi$ are not resolved at that scale; use the tables for them. CCT is not a long-time method.

**Cost.**
- Per trajectory, to $t=0.8$ (32 nodes): CCT $4.8\times10^{-2}$ s (runs B) against PBME $5.7\times10^{-5}$ s (run L2B, same time grid), a ratio of ≈ 850.
- To $t=2\pi$ (120 nodes): CCT 0.31 s per trajectory.
- The cost grows like (active nodes) × (steps), i.e. ∝ $t^2$.
- CCT is not faster than PBME; speed was not required.

## 4. What is established
1. **The closure selection rules hold quantitatively.**
   - Momentum-resolved observables go from $O(t)$ to $O(t^3)$.
   - Position-resolved and integrated observables are corrected to round-off at short times.
   - The unphysical grade-4 density moment goes from $O(t)$ to exactly $O(t^2)$. CCT corrects observables, not the density (Prop. 3).
   - The trace is conserved exactly.
2. **The numerical construction is distinct.**
   - It uses independent PBME trajectories with forward sensitivity jets.
   - There is no branching, resampling, grid, kernel or density reconstruction (audit).
   - The Monte Carlo agrees with deterministic quadrature (O3), and results are converged in $dt$ and nodes (O5).
3. **Physical applicability is limited to short times**, here about a quarter vibrational period, with real backreaction.
   - CCT improves 36/36 comparisons at $t\le0.8$ and 8/9 at $t=1.6$.
   - Beyond that the variance of the correction grows by orders of magnitude.

## 5. Originality assessment (literature re-checked 2026-11-15; requires independent validation)
**Established, not claimed:**
- The Dyson expansion and its first-order truncation along trajectories (sequential short-time propagation with momentum jumps).
- The excess-coupling term of the mapping QCLE. Kim–Nassimi–Kapral 2008; Nassimi–Bonella–Kapral, JCP 133, 134115 (2010) identify it as a fraction of the back reaction, note that mapping-QCLE simulations had neglected it, and analyse the effect of neglecting it (PBME).
- The entangled-trajectory solution of the full mapping QCLE (Kelly, van Zon, Schofield, Kapral 2012).
- Jump schemes (JFBTS, jump/spin-PLDM, MASH).
- Tangent and forward sensitivity propagation.

**Closest precedent.** Quantum corrections to the truncated Wigner approximation: Polkovnikov, PRA 68, 053604 (2003), and Ann. Phys. 325, 1790 (2010). There, the corrections dropped with the third-order terms appear as the nonlinear response of an observable to an infinitesimal displacement along its classical trajectory, or equivalently as stochastic jumps with non-positive weight. **The pathwise operation of CCT is this device, applied to the third-order excess-coupling operator of the mapping QCLE.**

**Earlier G09-H work.**
- M5 (observable-directed series) was evaluated only deterministically on a frozen fibre.
- M3 branched events and used finite-difference dipoles.
- ZPC projected and resampled.

CCT is none of these.

**Precise candidate novelty.**
- **N1.** A branch-free, density-free trajectory estimator of the first-order excess-coupling correction of the mapping QCLE, with exact signed weights and exact sensitivity transport. This is new to the QCLE literature as far as searched, but methodologically TWA-type.
- **N2 (strongest).** The closure selection-rule theorems (derivation Thm 1, Props 2–4): $C$ raises the Hermite grade by exactly 2, and the physical readouts are grade ≤ 2. This predicts the class-dependent order gains and the $O(t^2)$ residual density error, all confirmed in §2.
- **N3.** The reduced two-level form $C^\dagger U=\tfrac14\partial_P[\tfrac14\sum Q_{ab}U_{ab}+\tfrac12\sum\tau_aU_a]$. It reduces the third derivative to 4 eigen-directions of $Q(y_s)$ plus one $\tau$-direction (implementation level).

**Verdict.**
- Correctness and short-time physical applicability: established.
- Construction: distinct from QCLE grid, entangled-trajectory, jump and projection methods; **not** distinct from TWA response corrections.

## 6. Recommendation and the required independent validation
The moving-nucleus experiment **passes** (O0–O5). Its limits are the $t=1.6$ reversal for $\sigma_z\cos P$ and the long-time variance growth.

Per the instruction, neither the conical-intersection benchmark nor manuscript text should start before an independent validation. That validation should:
1. re-derive Thm 1 and Props 2–4 (the grade argument);
2. re-check the prior-art comparison (TWA corrections; QCLE excess-term literature);
3. recompute O2, O4 and the $t=1.6$ floor from the run manifests;
4. assess whether "the mapping-QCLE analogue of TWA response corrections, with closure-predicted order gains" is a sufficient contribution for the reviewers' request.

A defensible manuscript statement, if validated: *a closure-derived first-order excess-coupling correction to PBME, evaluated along independent trajectories, with proven class-dependent error orders ($O(t)\to O(t^3)$ for momentum-resolved observables, round-off-level corrections for position-resolved and integrated ones at short times), validated against exact dynamics, and limited to short times by variance growth.*
