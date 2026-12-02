"""Fast regression tests for hgcp/g09f_aniso.py (locally refined anisotropic DG with exact mortars)."""
import pathlib
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hgcp.dg import pauli_force_matrices  # noqa: E402
from hgcp.g09f_aniso import AMesh, Prop, assemble, force_op, injection, lam_cert, sigma_cert  # noqa: E402
from hgcp.g09f_tensor import TSpace  # noqa: E402

A = np.array([0.3, 0.2])


def _mesh():
    m = AMesh.uniform(4.0, 2, 2, 2, 1, 4, 4).refine({0: (4, 1, 0, 1), 2: (1, 4, 1, 0), 3: (2, 1, 1, 1)})
    return m.refine({1: (1, 2, 0, 0)})


def test_partition_and_mortar_coverage():
    m = _mesh()
    assert (m.owner() >= 0).all()
    for ax in (0, 1):
        assert len(m.segments(ax)) > 0          # coverage is asserted inside segments()


def test_galerkin_injection_skew_trace():
    m = _mesh()
    fine = AMesh.uniform(m.L, m.NX, m.NY, int(m.px.max()), int(m.py.max()), 1, 1)
    S, Sf = assemble(m), assemble(fine)
    J = injection(m, fine)
    assert abs((J.T @ J - sp.eye(m.ndof)).toarray()).max() < 1e-13
    tw = m.trace_weights()
    for a in (0, 1):
        Sd = S[a].toarray()
        sc = abs(Sd).max()
        assert abs((J.T @ Sf[a] @ J).toarray() - Sd).max() < 1e-13 * sc
        assert abs(Sd + Sd.T).max() < 1e-13 * sc
        assert abs(tw @ Sd).max() < 1e-13 * sc * tw.max()
    neg = assemble(m, nq_delta=-1)
    assert max(abs((J.T @ Sf[a] @ J - neg[a]).toarray()).max() for a in (0, 1)) > 1e-6   # negative control


def test_tensor_equivalence():
    m, t = AMesh.uniform(4.0, 3, 2, 2, 3, 2, 2), TSpace(4.0, 3, 2, 2, 3)
    perm = np.empty(m.ndof, dtype=np.int64)
    for k in range(m.ncell):
        i, j = int(m.ix0[k]) // 2, int(m.iy0[k]) // 2
        for a in range(3):
            for b in range(4):
                perm[m.offsets[k] + a * 4 + b] = (i * 3 + a) * 8 + j * 4 + b
    S = assemble(m)
    for a in (0, 1):
        assert abs(S[a].toarray() - t.S[a].toarray()[np.ix_(perm, perm)]).max() < 1e-14 * abs(S[a]).max()
        T = t.S[a].copy()
        T.eliminate_zeros()                      # TSpace keeps explicit zeros where both periodic neighbours coincide
        assert S[a].nnz == T.nnz


def test_certified_lambda_and_chebyshev():
    m = _mesh()
    S = assemble(m)
    for F in ([[1, 0], [0, 0], [0, .1]], [[1, 1e-3], [0, 0], [0, 1]], [[1, 1], [0, 0], [0, 1e-3]]):
        L = force_op(S, pauli_force_matrices(np.array(F, float), A))
        nrm = np.linalg.norm(L.toarray(), 2)
        bf, g06 = lam_cert(sigma_cert(m), F, A)
        assert nrm <= bf * (1 + 1e-12) and bf <= g06 * (1 + 1e-14)
        v = np.random.default_rng(0).normal(size=L.shape[0])
        from scipy.linalg import expm
        assert np.linalg.norm(Prop(L, bf, 0.05, 1e-13)(v) - expm(0.05 * L.toarray()) @ v) < 1e-11 * np.linalg.norm(v)
