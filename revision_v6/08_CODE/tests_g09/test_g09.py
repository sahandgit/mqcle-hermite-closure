"""G09 regression suite: channel algebra, reconstruction identities, periodic wrap, merging, factorization."""
import os, pathlib, sys
import numpy as np
from scipy.linalg import expm
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "scripts"))
from hgcp.translation import MovingField, Channel, reconstruct, channels_for  # noqa: E402
from hgcp.dg import DGSpace  # noqa: E402
from hgcp.mesh import QuadMesh  # noqa: E402
from hgcp.rank_controller import symbol_propagator  # noqa: E402
import g09_evidence as E  # noqa: E402
from g09c_merge import Omega, fourier_batch  # noqa: E402
from g09d_factorized import mats, fields, mats_fft  # noqa: E402
ROOT = os.environ.get("G06_SOURCE_ROOT", str(pathlib.Path(__file__).resolve().parents[3]))


def sp(level, p):
    return DGSpace(QuadMesh.uniform(E.BOX, (12, 12), level, p=p, periodic=(True, True)))


def u0(space):
    return np.stack([space.project(lambda X, Y: np.exp(-((X - .7) ** 2 + (Y + .4) ** 2) / .6) * c) for c in E.WTS])


def test_channel_algebra():
    assert E.part_A(ROOT)["pass"]


def test_reconstruction_identities_and_wrap():
    s0, s1 = sp(0, 2), sp(1, 2)
    U = u0(s0)
    mf = MovingField.create(s0, U, np.zeros((3, 2)), np.zeros(2))
    assert np.abs(reconstruct(mf, s0) - U).max() < 1e-13                       # identity
    ex = MovingField.create(s0, U, np.zeros((3, 2)), np.array([1.5, -2.5])); ex.step(1.0)
    Ue = reconstruct(ex, s1)
    assert abs(ex.norm2() - np.sum(Ue ** 2)) < 1e-12 * ex.norm2()             # aligned shift onto refinement: lossless
    L = 12.0
    d = np.array([37 * L + 0.1234567, -52 * L + 0.4567891])                  # non-aligned, many periods
    a = MovingField.create(s0, U, np.zeros((3, 2)), d); a.step(1.0)
    b = MovingField.create(s0, U, np.zeros((3, 2)), np.mod(d + 6, L) - 6); b.step(1.0)
    Ua, Ub = reconstruct(a, s1), reconstruct(b, s1)
    assert np.abs(Ua - Ub).max() < 1e-10 * np.abs(Ua).max()
    tw = s1.trace_weights()
    assert np.abs(Ua @ tw - a.integral()).max() < 1e-12
    rich = DGSpace(s1.mesh.with_degrees(lambda lf, b_: lf.p + 4))
    Ur = reconstruct(a, rich)
    n2, nc, nr = a.norm2(), np.sum(Ua ** 2), np.sum(Ur ** 2)
    assert nc <= nr + 1e-13 * n2 <= n2 * (1 + 1e-12)                         # P_h <= P_rich <= I (Pythagoras ordering)


def test_merge_factorization_paraunitary():
    s0 = sp(0, 2); U = u0(s0)
    ch = {lab: Pi for Pi, g, lab in channels_for(E.F1, E.A_GRAD)}
    perp = np.cross(E.E1, [1.0, 0, 0]); perp /= np.linalg.norm(perp)
    for b, populated in ((2 * E.E1, 3), (2 * perp, 21)):
        n = 10; R = expm(0.05 * Omega(b))
        M, C = mats(R, ch, n), fields(R, ch, n, U)
        assert max(np.abs(C[j] - M[j] @ U).max() for j in M) < 1e-13
        Mf, _ = mats_fft(R, ch, n)
        assert max(np.abs(Mf[j] - M[j]).max() for j in M) < 1e-13
        J = sorted(M); Ms = np.stack([M[j] for j in J])
        for r in range(-len(J) + 1, len(J)):
            S = sum(Ms[i].T @ Ms[i + r] for i in range(max(0, -r), len(J) - max(0, r)))
            assert np.abs(S - (np.eye(4) if r == 0 else 0)).max() < 1e-13
        assert sum(np.abs(M[j]).max() > 1e-12 for j in J) == populated


def test_merged_readout_matches_strang_symbol():
    s0 = sp(0, 2); U = u0(s0)
    ch = {lab: Pi for Pi, g, lab in channels_for(E.F1, E.A_GRAD)}
    sw = channels_for(E.F1, E.A_GRAD)[0][1] - E.A_GRAD
    perp = np.cross(E.E1, [1.0, 0, 0]); perp /= np.linalg.norm(perp)
    n, tau = 8, 0.1; R = expm(0.5 * tau * Omega(2 * perp)); M = mats(R, ch, n)
    V0, k = fourier_batch(s0, U[None], 3)
    for ix in range(k.size):
        for iy in range(k.size):
            kk = np.array([k[ix], k[iy]])
            S = np.linalg.matrix_power(R @ symbol_propagator(E.F1, E.A_GRAD, kk, tau) @ R, n)
            z = np.exp(1j * tau * sw @ kk)
            fac = np.exp(1j * n * tau * E.A_GRAD @ kk) * sum(M[j] * z ** j for j in M)
            assert np.abs((S - fac) @ V0[0, :, ix, iy]).max() < 1e-12
