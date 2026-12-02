# One algorithm: HG-CP-ABRT adaptive physical Hermite representation tree

## Intended contribution and status

**Research proposal, not finished numerical solver.** The key contribution under test is a representation decision determined by the **physical-sector Hermite force generator**, with (a) finite matrix-force translation channels in nearly commuting/rank-one regions, (b) a **combined** local wave propagator for noncommuting directions, and (c) a mathematically accountable transfer/error budget. The physical closure is a source theorem, not a new solver on its own. Neither adaptive branching nor spectral matrix exponentials alone are newly invented.

## State representations

The source density is always `rho_W(R,P,t)`; `u=(Tr rho_W, Tr sigma_x rho_W, Tr sigma_y rho_W, Tr sigma_z rho_W)` is only a four-real-component internal vector. Coefficient lift `c=B u` enforces the physical Hermite subspace, not 11 unconstrained variables. Do not introduce any renamed density objects.

Every active nuclear leaf `Q` has fields:

```
node_id; parent/children; bounding box in (R,P)
mode ∈ {TRANSLATION, WAVE}
physical coefficients: [4-vector per nuclear basis coefficient]
R-grid/basis definition; P-grid/basis definition
local F(R), singular spectrum, force-rank residual
local accepted errors (rank, projection, operator, interface, time)
work/bytes estimate; refinement level; source/version/hash
```

For wave mode, the basis is an *orthonormal* (or mass-orthogonal) localized basis of nuclear functions. For translation mode, prefer finite-width compact functions aligned with physical force channels; Dirac packets permitted only in separately justified weak-form tests. Do not add measures and smooth `L²` functions without an explicit regularization/map and norm proof.

## Hermite-guided decision, mathematically

At each local nuclear position compute `F=[partial_Rj b]` (3×d). Its singular values and discarded force-space `F-F_r` are the basic **structural** diagnostic. The exact (frozen-R) Fourier force symbol depends on `q=F k`, and the full two-state matrix exponential is a polynomial in `A=[[0,q^T],[q,0]]`, `A^3=|q|² A`. Therefore:

- If `rank(F)=0`: perform scalar nuclear momentum translation.
- If rank=1 or a rank-one approximation satisfies a **certified** force approximation tolerance: use three Hermite physical-sector channels (`+,-,perp`) and propagate localized nuclear packets.
- If rank>=2 and the neglected directions fail tolerance: use **combined wave mode**. Never compose incompatible exact directional force eigenbases as if they commuted.
- For near-degeneracy do not divide by tiny singular values; evaluate analytic limits. A rank test must use a physical scale and error bound, not a blind numerical `np.linalg.matrix_rank` cutoff.

For local wavevector band `K_Q` and time `tau`, sufficient force-rank error bound:

```
eta_rank,Q <= tau sup_(R in Q, k in K_Q) ||(F(R)-F_r(R)) k|| * ||u_Q||_2
```

When Fourier spectrum is known with control, use the weighted integral bound instead. Rank choice is only permitted when the error is charged to the budget. `F` changes across R and nuclear drift creates additional model/coordinate error, so freeze R only inside the force substep.

## Representation controller: optimization, not a trained classifier

For each leaf and candidate mode `a`, estimate *real work*, including conversion, halo, FFT-free stencil actions, local projection, and error certification. Choose least cost among feasible candidates:

\[
\min_{a\in\{\mathrm{trans},\mathrm{wave}\}} C_{Q,a}
\quad\mathrm{s.t.}\quad
\eta_{\mathrm{rank}}+\eta_{\mathrm{poly}}+\eta_{\mathrm{space}}+\eta_{\mathrm{transfer}}+\eta_{\mathrm{interface}}\le\epsilon_Q.
\]

Maintain hysteresis on decisions to prevent rapid switching; hysteresis must **not** override error acceptance. If no inexpensive candidate passes, refine or retain the more resolved representation; a failed step must be rolled back.

### Key warning about orthogonal projections

`u_next=P_adapt S u` is stable if `P_adapt` is genuinely orthogonal in the full nuclear–electronic Hilbert norm and `S` unitary. A projected local discretization is **not** automatically mass- or trace-preserving; `Tr rho_W` integrated over phase space must be tested and constrained when required. Orthonormal nuclear basis changes are safe, while arbitrary Gaussian least-squares merges may fail conditioning.

## Tree and graph are distinct

1. **Physical Hermite coupling graph** — fixed 11-mode representation with rank-four physical invariant sector and the exact generator. Admissible branches correspond to spectral subspaces of its physical restriction, not to separately deletable Hermite polynomials.
2. **Adaptive nuclear cell tree** — dynamic spatial refinement; each leaf has a representation/basis and a computational cost.
3. **Sparse wave-operator dependency graph** — connects cells through face/nearest-neighbor numerical couplings. A degree-m polynomial requires an m-hop halo.
4. **Optional ancestry DAG** — records branch history and exact coalescence; not necessary when wave mode dominates.

Never identify the maximum Hermite order with a bound on the number of nuclear leaves or trajectories.

## Interface between modes

- Evaluate both modes through a **common physical four-component density representation** on an intermediate oversampled local quadrature/basis; no independent per-Hermite-mode pruning.
- Compute transfer residual in a declared global norm, and trace/moment residuals separately.
- Use a conservative orthogonal projection where possible; a constrained correction may be needed to enforce prescribed nuclear moments. Show a separate norm bound for that correction.
- At a translation→wave transfer, reconstruct smooth finite-width packet fields; point deltas require smoothing and a regularization error certificate.
- At wave→translation transfer, use a conditioned packet fit with residual in `L²` or weak norm, not just matching moments. Reject if oscillatory residual cannot be represented within tolerance.
- For overlapping neighboring local wave patches, combine them through a partition of unity or compatible flux/mortar assembly and demonstrate no double counting.

## Why it could be genuinely useful

A fully dense 2D nuclear QCLE grid scales as the fourth power of per-axis grid resolution (two positions + two momenta). Local combined-wave operations can be sparse in occupied phase-space regions; translation mode can be very cheap in rank-one regions. The accuracy–cost advantage is an **empirical question**. Benchmark versus a converged global Fourier–Strang solver and versus fixed-wave and fixed-translation ablations, including all setup and transfer costs.

## Work ordering

1. Verify core `B,D,G_j,A` identities and force propagator.
2. Complete adaptive DG/multiwavelet *pure wave* operator with coarse–fine face tests.
3. Verify energy, leakage, compression error, and halo formulas.
4. Implement conditional translation mode and exact 1D physical channel rules.
5. Implement conversion/rollback and controller; only then call result 'adaptive tree'.
6. Run controlled, matched-error performance comparisons.
