# V6 code scope — verified partial kernels, not the complete algorithm

`src/hermite_force_symbol.py` tests the exact combined Pauli/Hermite force symbol, closed-form matrix exponential, and rank approximation bound for 2-state QCLE. `src/anharmonic_ci_model.py` and `src/force_kernels.py` are carried forward from V5 as source model/algebra controls, not full solvers. `verified_prototype/local_wave_prototype.py` is an isolated constant-force, uniform central-difference local polynomial propagator; `verified_prototype/test_local_wave.py` compares it with an independently assembled sparse exponential. `tests` contains associated deterministic algebra controls.

Run `python -m pytest 08_CODE/tests -q` and `python 08_CODE/verified_prototype/test_local_wave.py` from package root. A verified `pytest` suite does not imply full QCLE adaptive algorithm implementation. The next new code target is the coarse–fine energy-compatible sparse DG/multiwavelet operator; no such module is present now. When building it use `02_ALGORITHMS/IMPLEMENTATION_SPECIFICATION.md` and write tests for nonconforming face mass-skewness, exact sparse exponential comparisons and moment/trace conservation.


## G06 code (added 2026-11-12)

`hgcp/` is the adaptive DG combined-force operator and its certificates (see `02_ALGORITHMS/G06_ADAPTIVE_DG_FORCE_OPERATOR.md`); `tests_g06/` its acceptance tests (`python -m pytest 08_CODE/tests_g06 -q`; set `G06_SOURCE_ROOT` to the submitted repository root, default two levels above the package); `scripts/g06_evidence.py`, `g06_convergence.py`, `g06_plot.py` produce the recorded evidence. Still a force-step kernel: no drift, rotation, switching or QCLE solver.

G07 (session S20261112-02): `hgcp/transfer.py` and `hgcp/adaptive.py` implement exact h/p transfers and the adaptive repeated force propagator; `tests_g07/` (`python -m pytest 08_CODE/tests_g07 -q`), `scripts/g07_run.py`, `g07_baselines.py`, `g07_compare.py`, `g07_analysis.py`. Still force-only: no drift, rotation, switching or QCLE.
