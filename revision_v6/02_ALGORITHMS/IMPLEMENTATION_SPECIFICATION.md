# HG-CP-ABRT: working implementation contract, not aspirational pseudocode

## Core modules to implement

```
models.py                 # immutable shared h, dh, Vb, dVb, mass, units
hermite_physical.py       # B,D, Pauli readout and invariance tests
force_symbol.py           # joint force symbol, exact reference action, SVD residuals
translation_mode.py       # exact spectral branches and (optional) certified LP merges
wave_cells.py             # multiwavelet/DG leaf and mass-matrix representation
wave_flux.py              # symmetric central face flux and adjoint coarse/fine mortars
wave_operator.py          # sparse combined L_h applied to active cells
chebyshev_action.py       # Bessel-tail bound, local m-hop polynomial action
basis_transfer.py         # conservative projection or certified regularization
adapt_controller.py       # rank/projection/halo/work error budget + hysteresis
splitting.py              # symmetric drift/electronic/force composition
observables.py            # populations, coherences, nuclear marginals, trace, negativity
reference.py              # existing converged Fourier–Strang QCLE, read-only baseline
checkpoint.py             # atomic state+hash+evidence write
```

## Data contract and type rules

- `u` is **real four-component** Pauli coordinates for a Hermitian two-state `rho_W`; no arbitrary complex four-component mapping density. The Fourier-transformed `hat u` can be complex with conjugate `k↔-k` symmetry.
- Matrix-valued packet weights can be indefinite; do not clip eigenvalues or force positivity. Hermiticity enforced algebraically, not by discarding imaginary coherence.
- All nuclear units and quadrature weights must be explicit; `R=(R_x,R_y)`, `P=(P_x,P_y)` for the CI; **never** confuse source MMST mapping coordinates `x=(r1,r2,p1,p2)` with nuclear `R_x`.
- Every active leaf knows its nuclear region, approximation basis, mass inner product, active DOF, neighbor graph, and certified error budget.
- The adaptive solver outputs both `rho_W` observables and the exact corresponding Hermite coefficients via `B`; it does not independently propagate 11 unphysical coefficients.

## One full time step (intended order)

```
Input: physical adaptive state u_n, time dt, global error budget
1: Reject if physical-sector/readout/trace conditions of accepted state fail.
2: Half nuclear drift; transfer/refine basis conservatively; record residual.
3: Half electronic rotation by exp(-i dt h/(2 hbar)); record precision.
4: For each active nuclear region Q:
     a. build F(R), its rank/singular spectrum and force symbol A(R,k).
     b. estimate cost and total error for translation and wave candidates.
     c. choose cheapest certified candidate (otherwise refine/retain wave).
     d. Translation mode: apply exact physical spectral force channels;
        optionally same-channel LP moment recombination after error check.
     e. Wave mode: assemble combined sparse skew L_h with compatible mortars;
        bound Lambda; compute certified Chebyshev degree m;
        allocate m-hop halo; apply polynomial; project with measured residual.
     f. unify overlapping leaves and verify interfaces; no double counting.
5: Finish half electronic rotation and nuclear drift.
6: Reject/rollback if trace, Hermiticity, sector, interface or budget fail.
7: Record actual work, memory peak, runtime, errors; atomic checkpoint.
```

## Acceptance invariants

1. Physical Hermite residual `||(I-BD)c||` below roundoff for exact kernels and declared tolerance for numerics.
2. Hermiticity of `rho_W` and real `u` after inverse transforms; exact conjugate Fourier symmetry in the reference.
3. For periodic or closed nuclear domain with no boundary flux, total trace conserved within the separately declared trace tolerance (orthogonal projection alone does not imply this).
4. Exact force symbol matrix symmetry and joint noncommuting propagation; no accidental right-side conjugation in force exponential.
5. On every assembled *adaptive* DG mesh, `||L^T M + ML||` must pass a scale-aware test, including irregular coarse–fine faces.
6. Chebyshev operator norm and certified tail verified against independent sparse `expm_multiply` on tiny meshes.
7. Patch locality verified as equality to the **same polynomial globally applied**, and continuum error separately measured by refinement.
8. Step acceptance subject to sum of **rank, projection, spatial, interface, polynomial, and time** error estimates.
9. Accumulated errors and full numerical data retained; an implementation cannot be marked complete from a nonzero test count alone.

## Resource and scientific decision gates

Local workstation only; before large memory use, preflight tensor dimensions and peak scratch arrays. `n` points per each of four nuclear coordinates for 2D QCLE gives a base complex128 four-field dense storage scaling `64 n^4` bytes, excluding scratch. Prototype `4×N×N` momentum-only force is **not** the full 2D nuclear phase-space problem.

Minimum go/no-go for full solver: verified operator assembly on nested patches, global QCLE reference for 1D and tiny 2D, measured adaptive vs fixed-wave equivalence, trace/invariant checks, time/refinement studies. Scale to anharmonic CI only after resource and correctness gates.

## Completion definition

The package's current code is a **verified isolated-force uniform-stencil proof of concept** and old 1D/anharmonic model kernels. It is NOT a production implementation of the modular interface above. Mark module status `NOT_STARTED/TESTING/VERIFIED` in the experiment register; do not report a full algorithm until all coupling, interface and global QCLE validations are passed.
