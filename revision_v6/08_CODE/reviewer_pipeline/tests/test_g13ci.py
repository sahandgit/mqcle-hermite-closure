"""G13-2D-CI self-tests (registration 02_ALGORITHMS/G13CI_REGISTRATION.md, C1 and V2D; derivation G13CI_DERIVATION.md).  Cheap:
small grids, short times.  Each test returns measured quantities and raises AssertionError on failure."""
import numpy as np
from reviewer_pipeline.g13ci_model import CIParams, Src2D, Traj2D, rhs_lean      # first: puts ../src on sys.path
from mqcle import models as SM
from reviewer_pipeline import pf, trajectories
from reviewer_pipeline.g13ci_qm import Grid2D, QM2D, gaussian2d, run_qm
from reviewer_pipeline.g13ci_qcle import Grid4D, Strang4D, initial_field, observables as qobs, run_qcle, wigner_gaussian, _nyq0
from reviewer_pipeline.g13ci_gh import GH4D
from reviewer_pipeline.g13ci_drivers import run_pb, run_pf_forward, run_pf_orbit, ring2
from reviewer_pipeline.sensitivities import kappa
from reviewer_pipeline.trajectories import forward
from reviewer_pipeline.cct import uniform_grid

P_SET = dict(bw=2.0, eps=0.5)                    # the pilot-selected set (Amendment L)
BOX = ((-1.6, 1.6), (-1.2, 1.2), (-40.0, 40.0), (-24.0, 24.0))


def _one_d(p):
    """Submitted-interface 1-D models of the lambda = 0 limit: X1 (h = kappa x sz, V_b = Vx) and Y1 (h = 0, V_b = Vy)."""
    class X1(SM.TwoStateModel):
        nbath = 1
        def __init__(s): s.mass = p.M; s.name = "g13ci_x1"
        def _r(s, R): return SM._atleast_bath(np.asarray(R, float))[..., 0]
        def h(s, R): r = s._r(R); o = np.zeros(r.shape + (2, 2)); o[..., 0, 0] = p.kappa * r; o[..., 1, 1] = -p.kappa * r; return o
        def dh_dR(s, R): r = s._r(R); o = np.zeros(r.shape + (1, 2, 2)); o[..., 0, 0, 0] = p.kappa; o[..., 0, 1, 1] = -p.kappa; return o
        def bath_potential(s, R): return p.Vx(s._r(R))
        def dbath_dR(s, R): R = SM._atleast_bath(np.asarray(R, float)); o = np.zeros_like(R); o[..., 0] = p.Vx(R[..., 0], 1); return o
    class Y1(X1):
        def h(s, R): return np.zeros(s._r(R).shape + (2, 2))
        def dh_dR(s, R): return np.zeros(s._r(R).shape + (1, 2, 2))
        def bath_potential(s, R): return p.Vy(s._r(R))
        def dbath_dR(s, R): R = SM._atleast_bath(np.asarray(R, float)); o = np.zeros_like(R); o[..., 0] = p.Vy(R[..., 0], 1); return o
    return X1(), Y1()


def test_model_interfaces():
    p = CIParams(**P_SET); s, t = Src2D(p), Traj2D(p); rng = np.random.default_rng(2); R = rng.normal(size=(7, 2)) * 0.5
    h = s.h(R); D = t.derivs(R.T); bx, by, bz = D["b"][0]
    assert np.allclose(h[:, 0, 0], bz) and np.allclose(h[:, 0, 1], bx) and np.allclose(by, 0)
    dh = s.dh_dR(R); assert np.allclose(dh[:, 0], p.kappa * np.diag([1, -1])) and np.allclose(dh[:, 1], p.lam * np.array([[0, 1], [1, 0]]))
    comm = dh[0, 0] @ dh[0, 1] - dh[0, 1] @ dh[0, 0]; assert np.allclose(comm, 2j * p.kappa * p.lam * np.array([[0, -1j], [1j, 0]]))
    e = 1e-5; fd = lambda f, x, n: (f(x + e, n - 1) - f(x - e, n - 1)) / (2 * e)
    err = max(float(np.max(np.abs(fd(p.Vx, R[:, 0], n) - p.Vx(R[:, 0], n)))) for n in (1, 2, 3, 4))
    assert err < 1e-6, err
    assert np.allclose(D["V"][0][0], p.Vx(R[:, 0], 1)) and np.allclose(D["V"][0][1], p.Vy(R[:, 1], 1)) and np.allclose(D["V"][2][0, 0, 0], p.Vx(R[:, 0], 3))
    assert np.allclose(s.dbath_dR(R)[:, 0], p.Vx(R[:, 0], 1))
    return {"commutator": "2 i kappa lambda sigma_y", "fd_err_Vx": err, "kappa": p.kappa, "lam": p.lam}


def test_rhs_lean():
    p = CIParams(**P_SET); m = Traj2D(p); x = np.random.default_rng(1).normal(size=(8, 64)) * np.array([1, 1, 1, 1, .5, .3, 10, 5])[:, None]
    d = float(np.max(np.abs(rhs_lean(m, x) - trajectories.rhs(m, x)))); assert d < 1e-14, d
    return {"max_diff": d}


def test_qm_lambda0_factorises_into_submitted_1d():
    from mqcle.schrodinger import build_schrodinger_grid, gaussian_wavepacket, SplitOperatorPropagator
    p = CIParams(**P_SET, lam=0.0); X1, Y1 = _one_d(p); (xb, yb), n, dt = BOX[:2], (64, 32), 0.5
    g = Grid2D(xb, n[0], yb, n[1]); q = QM2D(p, g, dt); psi = gaussian2d(g, p)
    gx, gy = build_schrodinger_grid(*xb, n[0]), build_schrodinger_grid(*yb, n[1])
    px = gaussian_wavepacket(gx, p.x0, p.Px0, p.sig_x, 0, 2, 1.0); py = gaussian_wavepacket(gy, p.y0, 0.0, p.sig_y, 0, 2, 1.0)
    Ux, Uy = SplitOperatorPropagator(gx, X1, dt, hbar=1.0), SplitOperatorPropagator(gy, Y1, dt, hbar=1.0)
    for _ in range(200): psi = q.step(psi); px = Ux.step(px); py = Uy.step(py)
    ref = np.stack([px[:, 0][:, None] * py[:, 0][None, :], px[:, 1][:, None] * py[:, 0][None, :]]); d = float(np.max(np.abs(psi - ref)))
    assert d < 1e-12 * float(np.max(np.abs(ref))) * 100, d
    return {"max_diff": d, "scale": float(np.max(np.abs(ref)))}


def test_qcle_lambda0_factorises_into_submitted_1d():
    from mqcle.coefficient_operator import build_grid
    from mqcle.propagation import StrangPropagator, initial_coefficient_field
    p = CIParams(**P_SET, lam=0.0); X1, Y1 = _one_d(p); n, dt = (24, 12, 24, 12), 2.0
    g = Grid4D(BOX[0], n[0], BOX[1], n[1], BOX[2], n[2], BOX[3], n[3]); r4 = Strang4D(p, g, dt).advance(initial_field(g, p), 60)
    gx, gy = build_grid(*BOX[0], n[0], *BOX[2], n[2]), build_grid(*BOX[1], n[1], *BOX[3], n[3])
    rx = StrangPropagator(gx, X1, dt, hbar=1.0).advance(initial_coefficient_field(gx, p.x0, p.Px0, p.sig_x, 0, 2, 1.0), 60)
    ry = StrangPropagator(gy, Y1, dt, hbar=1.0).advance(initial_coefficient_field(gy, p.y0, 0.0, p.sig_y, 0, 2, 1.0), 60)
    ref = np.stack([rx[:, None, :, None, a, b] * ry[None, :, None, :, 0, 0] for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))])
    d = float(np.max(np.abs(r4 - ref))); assert d < 1e-13, d
    return {"max_diff": d, "scale": float(np.max(np.abs(ref)))}


def _spec_d(a, ax, k):
    f = np.fft.fft(a, axis=ax); s = [1] * a.ndim; s[ax] = -1; return np.fft.ifft(f * (1j * _nyq0(k)).reshape(s), axis=ax)


def test_gh_lambda0_rhs_matches_submitted_1d_generator():
    from mqcle.coefficient_operator import build_grid
    from mqcle.propagation import initial_coefficient_field
    from mqcle.hermite.propagator import HermiteGenerator
    from mqcle.hermite.frame import rho_to_hermite
    p = CIParams(**P_SET, lam=0.0); X1, _ = _one_d(p); n = (24, 12, 24, 12)
    g = Grid4D(BOX[0], n[0], BOX[1], n[1], BOX[2], n[2], BOX[3], n[3]); G = GH4D(p, g); gx = build_grid(*BOX[0], n[0], *BOX[2], n[2])
    gen = HermiteGenerator.from_model(X1, gx, K=2, parity="even")
    Cx = gen.to_state(rho_to_hermite(initial_coefficient_field(gx, p.x0, p.Px0, p.sig_x, 0, 2, 1.0), G.B)); rx = gen.rhs(Cx)
    Wy = wigner_gaussian(g.y[:, None], g.Py[None, :], p.y0, 0.0, p.sig_y)
    LyW = np.real(-(g.Py[None, :] / p.M) * _spec_d(Wy, 0, g.ky) + p.Vy(g.y[:, None], 1) * _spec_d(Wy, 1, g.kPy))
    C4 = np.real(Cx)[:, :, None, :, None] * Wy[None, None, :, None, :]
    ref = np.real(rx)[:, :, None, :, None] * Wy[None, None, :, None, :] + np.real(Cx)[:, :, None, :, None] * LyW[None, None, :, None, :]
    d = float(np.max(np.abs(G.apply(C4) - ref))); sc = float(np.max(np.abs(ref))); assert d < 1e-12 * sc, (d, sc)
    return {"max_diff": d, "scale": sc, "modes": G.M, "imag_Cx": float(np.max(np.abs(np.imag(Cx))))}


def qcle_rhs(p, g, rho):
    """Direct QCLE right-hand side on the 4-D grid (spectral derivatives): -(P/M).grad rho - i[h, rho] - 1/2 sum_j {F_j, d_Pj rho}."""
    R = rho.reshape((2, 2) + g.shape); X, Y = g.bcast(0, g.x), g.bcast(1, g.y); bx, bz = p.bvec(X, Y); h = [[bz, bx], [bx, -bz]]
    Fx = [[-(p.Vx(X, 1) + p.kappa), 0 * X], [0 * X, -(p.Vx(X, 1) - p.kappa)]]; Fy = [[-p.Vy(Y, 1), -p.lam + 0 * Y], [-p.lam + 0 * Y, -p.Vy(Y, 1)]]
    dPx = [[_spec_d(R[a, b], 2, g.kPx) for b in range(2)] for a in range(2)]; dPy = [[_spec_d(R[a, b], 3, g.kPy) for b in range(2)] for a in range(2)]
    out = np.zeros_like(R)
    for a in range(2):
        for b in range(2):
            o = -(g.bcast(2, g.Px) / p.M) * _spec_d(R[a, b], 0, g.kx) - (g.bcast(3, g.Py) / p.M) * _spec_d(R[a, b], 1, g.ky)
            o = o - 1j * sum(h[a][c] * R[c, b] - R[a, c] * h[c][b] for c in range(2))
            out[a, b] = o - 0.5 * sum(Fx[a][c] * dPx[c][b] + dPx[a][c] * Fx[c][b] + Fy[a][c] * dPy[c][b] + dPy[a][c] * Fy[c][b] for c in range(2))
    return out.reshape((4,) + g.shape)


def test_gh_t0_generator_equals_qcle():
    """Exact closure with noncommuting forces: the physical read-out of L_H C0 equals L_QCLE rho0 (lambda != 0, kappa != 0)."""
    p = CIParams(**P_SET); n = (24, 12, 24, 12); g = Grid4D(BOX[0], n[0], BOX[1], n[1], BOX[2], n[2], BOX[3], n[3]); G = GH4D(p, g)
    L = qcle_rhs(p, g, initial_field(g, p)); Lgh = np.tensordot(G.Bp, G.apply(G.initial()), axes=(1, 0))
    d = float(np.max(np.abs(Lgh - L))); sc = float(np.max(np.abs(L))); assert d < 1e-12 * sc, (d, sc)
    return {"max_diff": d, "scale": sc}


def test_harmonic_control_qcle_and_gh_match_qm():
    """Theorem T1-2D control (kind HOX, verification only): QCLE is exact, so 4-D Strang and 4-D GH reproduce 2-D QM within grid error."""
    p = CIParams("HOX", **P_SET); T = 60.0; n = (32, 16, 32, 16)
    q = run_qm(p, BOX[0], 128, BOX[1], 64, 0.25, T, 4)
    c = run_qcle(p, BOX[0], n[0], BOX[1], n[1], BOX[2], n[2], BOX[3], n[3], 0.5, T, 4)
    g = Grid4D(BOX[0], n[0], BOX[1], n[1], BOX[2], n[2], BOX[3], n[3]); G = GH4D(p, g); C = G.initial(); dt = T / np.ceil(T / (0.8 * 2.83 / G.spectral_radius_bound()))
    og = G.observables(G.rk4(C, dt, int(round(T / dt))))
    keys = ("p2", "re", "im", "up", "right", "y", "Ey"); dq = {k: float(abs(c[k][-1] - q[k][-1])) for k in keys}; dg = {k: float(abs(og[k] - c[k][-1])) for k in keys}
    assert max(dq[k] for k in ("p2", "re", "im", "y")) < 5e-3, dq
    assert max(dg.values()) < 1e-4, dg                 # GH and Strang (dt 0.5) on the same grid
    return {"QCLE_minus_QM": dq, "GH_minus_QCLE": dg}


def test_gh_rk4_matches_strang_richardson():
    p = CIParams(**P_SET); T = 50.0; n = (24, 12, 24, 12); g = Grid4D(BOX[0], n[0], BOX[1], n[1], BOX[2], n[2], BOX[3], n[3]); G = GH4D(p, g)
    dt = T / np.ceil(T / (0.8 * 2.83 / G.spectral_radius_bound())); og = G.observables(G.rk4(G.initial(), dt, int(round(T / dt))))
    o1, o2 = (qobs(p, g, Strang4D(p, g, h).advance(initial_field(g, p), int(round(T / h)))) for h in (0.5, 0.25))
    d = {k: float(abs(og[k] - (4 * o2[k] - o1[k]) / 3)) for k in ("p2", "re", "im", "up", "right", "y", "Ey")}
    assert max(d.values()) < 1e-6, d
    return {"GH_minus_Richardson": d, "dt_GH": dt}


def test_two_dimensional_participation_qm():
    """V2D on the benchmark set (short run): the branching is y-selective and y exchanges energy; |Delta y12| >= 0.5 sigma_y."""
    p = CIParams(**P_SET); r = run_qm(p, (-3 * p.a, 3 * p.a), 128, (-10 * p.sig_y, 10 * p.sig_y), 64, 0.25, 300.0, 60)
    ok = np.minimum(r["p1"], r["p2"]) >= 0.05; dy = np.where(ok, r["y2"] / np.maximum(r["p2"], 1e-300) - r["y1"] / np.maximum(r["p1"], 1e-300), 0)
    m = float(np.max(np.abs(dy))) / p.sig_y; dE = float(np.max(np.abs(r["Ey"] - r["Ey"][0]))) / p.wy
    assert m >= 0.5 and np.max(np.abs(r["y"] - r["y"][0])) > p.sig_y, (m, dE)
    return {"max_dy12_over_sigma_y": m, "max_dEy_over_wy": dE}


def test_pbme_2d_structure():
    p = CIParams(**P_SET); r = run_pb(p, 20000, 0.5, 40.0, 4, 4, np.random.default_rng(11), 11); br = r["block_rho_re"].sum(1)
    assert r["block_rho_re"].shape == (5, 4, 2, 2) and abs(br[0, 0, 0] - 1) < 0.05 and abs(br[0, 1, 1]) < 0.05 and r["energy_drift"] < 1e-3
    return {"rho00_t0": float(br[0, 0, 0]), "rho11_t0": float(br[0, 1, 1]), "energy_drift": float(r["energy_drift"])}


def test_pf_structure_2d():
    p = CIParams(**P_SET); T = [20.0, 40.0]
    f = run_pf_forward(p, 40, T, np.random.default_rng(5)); q = run_pf_orbit(p, 40, T, np.random.default_rng(5), 1.0)
    d = float(np.max(np.abs(f["obs"][:, 0:3, :] - q["O"][:, :, 0:40]))); assert d < 1e-12 and f["s0_drift"] < 1e-12, d
    x0 = ring2(1.5, np.zeros((2, 3)), np.zeros((2, 3)), np.zeros(3)); assert x0.shape == (8, 3)
    return {"forward_vs_cct_forward": d, "s0_drift": float(f["s0_drift"])}


def _fd_kappa2(m, ys, tau, h, s0s, delta=2e-3):
    """kappa from the reduced C formula on central differences of F(y) = exp(-2(y0 - s0*)) l_raw(Phi_tau y), for both momenta P_x, P_y."""
    n, B = ys.shape; d = m.d; pts, book = [], {}
    def ix(c, dv):
        key = (c, tuple(sorted(dv.items())))
        if key not in book:
            y = ys[:, c].copy()
            for i, v in dv.items(): y[i] += v
            book[key] = len(pts); pts.append(y)
        return book[key]
    reqH, reqT = {}, {}
    for c in range(B):
        for P in range(4 + d, 4 + 2 * d):
            for a in range(4):
                reqH[c, P, a] = [(sp * sa, ix(c, {P: sp * delta, a: sa * delta})) for sp in (1, -1) for sa in (1, -1)]
                for b in range(a, 4):
                    if a != b: reqT[c, P, a, b] = [(sp * sa * sb, ix(c, {P: sp * delta, a: sa * delta, b: sb * delta})) for sp in (1, -1) for sa in (1, -1) for sb in (1, -1)]
                    else: reqT[c, P, a, a] = [(sp * cf, ix(c, {P: sp * delta, a: off})) for sp in (1, -1) for cf, off in ((1, delta), (-2, 0.0), (1, -delta))]
    Y0 = np.stack(pts, 1); X, _ = forward(m, Y0, np.arange(int(round(tau / h)) + 1) * h); obs = pf.observables_raw()
    s0p = np.empty(len(pts))
    for (c, _), i in book.items(): s0p[i] = s0s[c]
    F = np.stack([o.value(X[-1], d) for o in obs]) * np.exp(-2 * (Y0[0] - s0p))[None, :]; K = F.shape[0]
    G = np.zeros((K, B, n)); H = np.zeros((K, B, n, n)); T = np.zeros((K, B, n, n, n))
    for (c, P, a), L in reqH.items(): H[:, c, P, a] = H[:, c, a, P] = sum(s * F[:, i] for s, i in L) / (4 * delta ** 2)
    for (c, P, a, b), L in reqT.items():
        v = sum(s * F[:, i] for s, i in L) / ((8 if a != b else 2) * delta ** 3); T[:, c, P, a, b] = T[:, c, P, b, a] = v
    return kappa(m, ys, (G, H, T))


def test_pf_kernel_finite_differences_2d():
    """kappa_PF (adjoint, G12-D kernel + PF extra terms, summed over both bath coordinates) against the reduced C formula on finite
    differences, d = 2 with noncommuting forces; kappa_lin alone must fail (power check)."""
    p = CIParams(**P_SET); m = Traj2D(p); t, h = 40.0, 0.1; res = {}
    R = np.array([[p.x0, -0.2], [p.y0, -0.1]]); P = np.array([[p.Px0, 12.0], [2.0, -3.0]]); th = np.array([0.3, 2.0])
    for n1 in (1.5,):
        x0 = ring2(n1, R, P, th); grid, ks = uniform_grid([t], h); X, Xm = forward(m, x0, grid); k = ks[0]
        D = [o.derivs(X[k], 2) for o in pf.observables_raw()]; y = tuple(np.stack([Di[q] for Di in D]) for q in range(3))
        kp = pf.backward_pf(m, X, Xm, grid, k, y, extra=True); kl = pf.backward_pf(m, X, Xm, grid, k, y, extra=False)
        for si in (0, k // 2):
            kf = _fd_kappa2(m, X[si], t - grid[si], h, np.full(2, pf.shell(n1)))
            sc = float(np.max(np.abs(kf))); e_pf = float(np.max(np.abs(kp[si] - kf))); e_lin = float(np.max(np.abs(kl[si] - kf)))
            res[f"s={grid[si]:g}"] = {"scale": sc, "err_pf": e_pf, "err_lin_only": e_lin}
            assert e_pf <= 1e-4 * sc + 1e-12, (si, e_pf, sc); assert e_lin > 100 * e_pf, (si, e_lin, e_pf)
    return res


ALL = [test_model_interfaces, test_rhs_lean, test_qm_lambda0_factorises_into_submitted_1d, test_qcle_lambda0_factorises_into_submitted_1d,
       test_gh_lambda0_rhs_matches_submitted_1d_generator, test_gh_t0_generator_equals_qcle, test_gh_rk4_matches_strang_richardson,
       test_harmonic_control_qcle_and_gh_match_qm, test_two_dimensional_participation_qm, test_pbme_2d_structure, test_pf_structure_2d,
       test_pf_kernel_finite_differences_2d]

if __name__ == "__main__":
    import time
    for f in ALL:
        t0 = time.time(); print(f.__name__, f(), f"{time.time() - t0:.1f} s", flush=True)
