"""G12-E self-tests (registration 02_ALGORITHMS/G12E_REGISTRATION.md, derivation section 5).  Each test returns a dict of
measured quantities and raises AssertionError on failure; run by `python -m reviewer_pipeline.g12e_cli run --stages 1`."""
import numpy as np
from reviewer_pipeline import pf
from reviewer_pipeline.models import Tully
from reviewer_pipeline.trajectories import forward, rhs
from reviewer_pipeline.sensitivities import kappa
from reviewer_pipeline.cct import run_batch, uniform_grid
from reviewer_pipeline.mapping import sample, tully_observables
from reviewer_pipeline.g12a import rhs_lean
SHELLS = (1.25, 1.5, 2.0)


def test_rhs_lean_equals_rhs():
    m = Tully(); g = np.random.default_rng(1); R, P, th = pf.draw(g, 64, 10.0); R = g.uniform(-8, 8, 64)
    x = np.concatenate([pf.ring(n, R, P, th) for n in SHELLS] + [sample(64, g, "signopt", 0.0, 10.0, 3.0, 0.5)[0]], 1)
    a, b = rhs_lean(m, x), rhs(m, x); err = float(np.max(np.abs(a - b) / (1 + np.abs(b))))
    assert err < 1e-14, err
    return {"max_rel_diff": err}


def test_pf_initial_state_and_estimators():
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False); R = np.full(64, -15.0); P = np.full(64, 10.0); out = {}
    for n in SHELLS:
        x = pf.ring(n, R, P, th); s0, S = x[0], x[1:4]
        assert np.allclose(s0, n + 0.25) and np.allclose(S[2], n - 0.25) and np.allclose((S ** 2).sum(0), s0 ** 2, atol=1e-13)
        v = np.stack([o.value(x, 1) for o in pf.observables_raw()]) / pf.norm(n)
        p1, p2, re, im, tr = v
        assert np.allclose(p2, 0, atol=1e-15) and np.allclose(p1, 1, atol=1e-14) and np.allclose(tr, 1, atol=1e-14)
        assert abs(re.mean()) < 1e-14 and abs(im.mean()) < 1e-14
        out[str(n)] = {"p1": float(p1.mean()), "p2_max_abs": float(np.abs(p2).max())}
    return out


def test_extra_false_reproduces_g12d_kernel():
    m = Tully(); g = np.random.default_rng(2); x0, w = sample(6, g, "signopt", -2.0, 10.0, 1.0, 0.5); OBS = tully_observables()
    a = run_batch(m, OBS, x0, [20.0, 40.0], 1.0); b = pf.run_batch_pf(m, x0, [20.0, 40.0], 1.0, extra=False, obs=OBS)
    d = max(float(np.max(np.abs(a[t][k] - b[t][k]))) for t in (20.0, 40.0) for k in (0, 1))
    assert d == 0.0, d
    return {"max_abs_diff": d}


def test_trace_correction_and_s0_exact():
    m = Tully(); g = np.random.default_rng(3); R, P, th = pf.draw(g, 8, 10.0); R = R + 13.0
    x0 = np.concatenate([pf.ring(n, R, P, th) for n in SHELLS], 1); nc = np.repeat([pf.norm(n) for n in SHELLS], 8)
    r = pf.run_batch_pf(m, x0, [30.0, 60.0], 1.0); grid, _ = uniform_grid([60.0], 1.0); X, _ = forward(m, x0, grid)
    assert np.array_equal(X[:, 0], np.broadcast_to(x0[0], X[:, 0].shape)), "s0 not exactly conserved"
    for t in (30.0, 60.0):
        O, dO = r[t]; tr, dtr = O[4] / nc, dO[4] / nc
        assert np.all(dtr == 0.0), float(np.max(np.abs(dtr))); assert np.max(np.abs(tr - 1)) <= 1e-12
        assert np.max(np.abs((O[0] + O[1]) / nc - 1)) <= 1e-12
    return {"dO_trace": 0.0, "pbme_trace_dev": float(np.max(np.abs(r[60.0][0][4] / nc - 1)))}


def _fd_kappa(m, ys, tau, h, s0s, delta=1e-3):
    """kappa from the reduced C formula applied to central differences of F(y) = exp(-2 (y0 - s0*)) l_raw(Phi_tau(y)):
    the PF kernel decomposition (kappa_lin + extra terms) is not used."""
    n, B = ys.shape; P = 5; pts = []; book = {}
    def ix(col, dv):
        key = (col, tuple(sorted(dv.items())))
        if key not in book:
            y = ys[:, col].copy()
            for i, v in dv.items(): y[i] += v
            book[key] = len(pts); pts.append(y)
        return book[key]
    reqH, reqT = {}, {}
    for c in range(B):
        for a in range(4):
            reqH[c, a] = [(sP * sa, ix(c, {P: sP * delta, a: sa * delta})) for sP in (1, -1) for sa in (1, -1)]
            for b in range(a, 4):
                if a != b: reqT[c, a, b] = [(sP * sa * sb, ix(c, {P: sP * delta, a: sa * delta, b: sb * delta})) for sP in (1, -1) for sa in (1, -1) for sb in (1, -1)]
                else: reqT[c, a, a] = [(sP * cf, ix(c, {P: sP * delta, a: off})) for sP in (1, -1) for cf, off in ((1, delta), (-2, 0.0), (1, -delta))]
    Y0 = np.stack(pts, 1); grid = np.arange(int(round(tau / h)) + 1) * h; X, _ = forward(m, Y0, grid); obs = pf.observables_raw()
    cols = np.array([k[0] for k in book]); s0s_pt = np.empty(len(pts))
    for (c, _), i in book.items(): s0s_pt[i] = s0s[c]
    F = np.stack([o.value(X[-1], 1) for o in obs]) * np.exp(-2 * (Y0[0] - s0s_pt))[None, :]
    K = F.shape[0]; H = np.zeros((K, B, n, n)); T = np.zeros((K, B, n, n, n)); G = np.zeros((K, B, n))
    for (c, a), L in reqH.items(): H[:, c, P, a] = H[:, c, a, P] = sum(s * F[:, i] for s, i in L) / (4 * delta ** 2)
    for (c, a, b), L in reqT.items():
        v = sum(s * F[:, i] for s, i in L) / ((8 if a != b else 2) * delta ** 3); T[:, c, P, a, b] = T[:, c, P, b, a] = v
    return kappa(m, ys, (G, H, T))


def test_pf_kernel_finite_differences():
    """kappa_PF from the adjoint (G12-D kernel + extra terms) against the reduced C formula on finite differences of the full
    Gaussian-weighted observable; kappa_lin alone must fail the same comparison (power check)."""
    m = Tully(); t, h = 40.0, 0.1; R = np.array([-2.0, -0.5]); P = np.array([10.0, 15.0]); th = np.array([0.3, 2.0]); res = {}
    for n in (1.25, 2.0):
        x0 = pf.ring(n, R, P, th); grid, ks = uniform_grid([t], h); X, Xm = forward(m, x0, grid); k = ks[0]
        D = [o.derivs(X[k], 1) for o in pf.observables_raw()]; y = tuple(np.stack([Di[q] for Di in D]) for q in range(3))
        kp = pf.backward_pf(m, X, Xm, grid, k, y, extra=True); kl = pf.backward_pf(m, X, Xm, grid, k, y, extra=False)
        for si in (0, k // 2):
            kf = _fd_kappa(m, X[si], t - grid[si], h, np.full(2, pf.shell(n)), delta=2e-3)
            sc = float(np.max(np.abs(kf))); e_pf = float(np.max(np.abs(kp[si] - kf))); e_lin = float(np.max(np.abs(kl[si] - kf)))
            res[f"n1*={n}, s={grid[si]:g}"] = {"scale": sc, "err_pf": e_pf, "err_lin_only": e_lin}
            assert e_pf <= 1e-4 * sc + 1e-12, (n, si, e_pf, sc); assert e_lin > 100 * e_pf, (n, si, e_lin, e_pf)
    return res


def test_integrator_order():
    """Observed RK4 order of the PF forward map (grid steps 1, 1/2, 1/4, 1/8; two half steps per interval)."""
    m = Tully(); g = np.random.default_rng(4); R, P, th = pf.draw(g, 16, 20.0); R = R + 13.0; x0 = pf.ring(1.5, R, P, th); out = {}
    fin = {}
    for hh in (1.0, 0.5, 0.25, 0.125):
        grid = np.arange(int(round(200 / hh)) + 1) * hh; X, _ = forward(m, x0, grid); fin[hh] = X[-1]
    e1, e2, e3 = (float(np.max(np.abs(fin[a] - fin[b]))) for a, b in ((1.0, 0.5), (0.5, 0.25), (0.25, 0.125)))
    o1, o2 = np.log2(e1 / e2), np.log2(e2 / e3)
    assert 3.5 < o1 < 4.5 and 3.5 < o2 < 4.5, (o1, o2)
    return {"diffs": [e1, e2, e3], "orders": [float(o1), float(o2)]}
