"""G13-DW stage-1 self-tests (registration C; derivation section 5).  Each test returns a details dict and raises on failure."""
import numpy as np
from reviewer_pipeline.g13dw_model import Params, SrcDW, TrajDW, rhs_lean, register_src, bhat
from reviewer_pipeline import g13dw_drivers as D, trajectories, seeds
P_TEST = dict(beta=0.9, tau=0.4, delta=0.2)


def _p(kind): return Params(kind, **P_TEST)


def test_model_crosscheck():
    out = {}
    for kind in ("DW", "HO"):
        p = _p(kind); s, t = SrcDW(p), TrajDW(p); R = np.linspace(-2.5 * p.a, 2.5 * p.a, 41); d = t.derivs(R[None, :]); e = 1e-4
        h = s.h(R[:, None]); bx, by, bz = d["b"][0]
        assert np.allclose(h[:, 0, 0], bz) and np.allclose(h[:, 1, 1], -bz) and np.allclose(h[:, 0, 1], bx) and np.all(by == 0)
        dh = s.dh_dR(R[:, None])[:, 0]; db = d["b"][1][:, 0]
        assert np.allclose(dh[:, 0, 0], db[2]) and np.allclose(dh[:, 0, 1], db[0]) and np.allclose(s.dbath_dR(R[:, None])[:, 0], d["V"][0][0])
        assert all(np.all(d["b"][n] == 0) for n in (2, 3, 4)) and np.all(d["h0"][0] == 0)
        err = 0.0
        for n in range(1, 5):                                       # central differences of V^(n-1) against V^(n)
            fd = (p.V(R + e, n - 1) - p.V(R - e, n - 1)) / (2 * e); err = max(err, float(np.max(np.abs(fd - p.V(R, n)) / (1 + np.abs(p.V(R, n))))))
            if n >= 2: assert np.allclose(d["V"][n - 1].ravel(), p.V(R, n))
        assert err < 1e-6, err
        R0 = p.R0(); assert abs(p.V(R0, 1) + p.kappa) < 1e-12 and p.V(R0, 2) > 0 and R0 < 0
        if kind == "HO": assert abs(R0 + p.kappa / (p.M * p.w ** 2)) < 1e-15 and abs(p.w0() - p.w) < 1e-15
        bxa, bza = bhat(p, R); assert np.allclose(bxa, p.Delta / np.hypot(p.Delta, p.kappa * R)) and np.allclose(bza, p.kappa * R / np.hypot(p.Delta, p.kappa * R))
        dbx = (bhat(p, R + e)[0] - bhat(p, R - e)[0]) / (2 * e); assert np.allclose(dbx, bhat(p, R, 1)[0], atol=1e-6)
        m = register_src(p); from mqcle.models import build_model; assert build_model({"name": m.name}).name == m.name
        out[kind] = {"fd_rel_err_V": err, "R0": R0, "sigma_R": p.sigma_R()}
    return out


def test_rhs_lean():
    out = {}
    for kind in ("DW", "HO"):
        p = _p(kind); m = TrajDW(p); g = np.random.default_rng(1); x = np.vstack([1.75 + 0 * g.random(64), g.normal(size=(3, 64)), p.a * g.normal(size=64), 5 * g.normal(size=64)])
        d = float(np.max(np.abs(rhs_lean(m, x) - trajectories.rhs(m, x)))); assert d < 1e-13, d; out[kind] = d
    return out


def test_generator_t0():
    """Theorem T1 in the submitted Fourier conventions: central differences (+-eps) of the exact (Schroedinger, wigner_transform_at) and
    the QCLE (StrangPropagator) evolution of the initial Gaussian; their difference must equal -(1/24) V''' d_P^3 rho_W(0)."""
    from mqcle.schrodinger import build_schrodinger_grid, gaussian_wavepacket, SplitOperatorPropagator, wigner_transform_at
    from mqcle.coefficient_operator import build_grid
    from mqcle.propagation import StrangPropagator, initial_coefficient_field
    out = {}
    for kind in ("DW", "HO"):
        p = _p(kind); m = SrcDW(p); L = 2.5 * p.a; nR = 256; eps = 0.05; sg = build_schrodinger_grid(-L, L, nR); psi0 = gaussian_wavepacket(sg, p.R0(), 0.0, p.sigma_R())
        Rn = np.asarray(sg.R); sel = np.argsort(np.abs(Rn - p.R0()))[:9]; Ro = np.sort(Rn[sel])
        g = build_grid(-L, L, nR, -45.0, 45.0, 512); Pg = np.asarray(g.P)
        iP = sorted({int(np.argmin(np.abs(Pg - v * p.sigma_P()))) for v in np.linspace(-2.5, 2.5, 11)}); Po = Pg[iP]     # nodes: no interpolation
        Wq = [wigner_transform_at(SplitOperatorPropagator(sg, m, s * eps).step(psi0.copy()), sg, Ro, Po) for s in (1, -1)]
        dq = (Wq[0] - Wq[1]) / (2 * eps)
        rho0 = initial_coefficient_field(g, p.R0(), 0.0, p.sigma_R(), 0, 2, 1.0)
        iR = [int(np.argmin(np.abs(np.asarray(g.R) - r))) for r in Ro]; assert np.allclose(np.asarray(g.R)[iR], Ro, atol=1e-12)
        Rs = [StrangPropagator(g, m, s * eps, hbar=1.0).advance(rho0.copy(), 1) for s in (1, -1)]
        dc = ((Rs[0] - Rs[1]) / (2 * eps))[np.ix_(iR, iP)]
        sP = p.sigma_P(); RR, PP = np.meshgrid(Ro, Po, indexing="ij")
        W0 = np.exp(-(RR - p.R0()) ** 2 / (2 * p.sigma_R() ** 2) - PP ** 2 / (2 * sP ** 2)) / np.pi; d3 = (-PP ** 3 / sP ** 6 + 3 * PP / sP ** 4) * W0
        rem = -p.V(RR, 3) / 24.0 * d3
        R4 = np.zeros(dq.shape, complex); R4[..., 0, 0] = rem                     # the remainder acts on every element; rho_W(0) = W0 |1><1|
        scale = float(np.max(np.abs(dq))); res = float(np.max(np.abs(dq - dc - R4))); size = float(np.max(np.abs(rem)))
        out[kind] = {"max_abs_remainder": size, "max_residual": res, "max_generator": scale}
        if kind == "DW": assert size > 0.02 * scale and res < 0.02 * size, out[kind]
        else: assert size == 0 and res < 1e-5 * scale, out[kind]
    return out


def test_control_and_failure_short():
    out = {}
    for kind in ("HO", "DW"):
        p = _p(kind); L = 2.5 * p.a; q = D.run_qm(p, (-L, L), 256, 0.5, 120.0, 4); s = D.run_qs(p, (-L, L), 128, (-40.0, 40.0), 128, 0.5, 120.0, 4)
        dmax = max(float(np.max(np.abs(q[k] - s[k]))) for k in ("p2", "re", "im", "up")); out[kind] = dmax
        if kind == "HO": assert dmax < 1e-10, dmax
        else: assert dmax > 1e-4, dmax
    return out


def test_gh_closure_short():
    p = _p("DW"); L = 2.5 * p.a; g = D.run_gh(p, (-L, L), 48, (-40.0, 40.0), 48, 40.0, 2)
    a = D.run_qs(p, (-L, L), 48, (-40.0, 40.0), 48, 0.5, 40.0, 2); b = D.run_qs(p, (-L, L), 48, (-40.0, 40.0), 48, 0.25, 40.0, 2)
    rich = {k: (4 * b[k] - a[k]) / 3 for k in ("p2", "re", "im", "up", "right")}; d = max(float(np.max(np.abs(g[k] - rich[k]))) for k in rich)
    assert float(np.max(g["resid"])) < 1e-10 and d < 1e-8 and np.all(g["max_order"] <= 2), (d, g["resid"])
    return {"max_abs_GH_minus_Richardson_Strang": d, "max_frame_residual": float(np.max(g["resid"]))}


def test_pf_structural():
    out = {}
    for kind in ("DW", "HO"):
        p = _p(kind); g = seeds.generator((3, 9, 9, 0, 0), 20261122)
        r = D.run_pf_orbit(p, 6, [20.0, 40.0], g, 1.0, refine=True); f = D.run_pf_forward(p, 400, [20.0, 40.0], seeds.generator((3, 9, 8, 0, 0), 20261122))
        assert np.allclose(r["O_h"][:, 5], 1.0, atol=1e-12) and np.all(r["dO_h"][:, 5] == 0) and f["s0_drift"] < 1e-12
        x = D.draw(p, seeds.generator((3, 9, 7, 0, 0), 20261122), 10); x0 = __import__("reviewer_pipeline.pf", fromlist=["ring"]).ring(1.5, *x)
        assert np.allclose(((x0[0] - x0[3]) / 2 - 0.25), 0.0)
        tk = [10.0 * k for k in range(1, 5)]; f2 = D.run_pf_forward(p, 8, tk, seeds.generator((3, 9, 6, 0, 0), 20261122))   # same draws, two integrators
        Rr, Pp, th = D.draw(p, seeds.generator((3, 9, 6, 0, 0), 20261122), 8); pfm = __import__("reviewer_pipeline.pf", fromlist=["ring"])
        rr = pfm.run_batch_pf(TrajDW(p), pfm.ring(1.5, Rr, Pp, th), tk, 1.0, obs=D.q_observables(p)); O = np.stack([rr[t][0] / pfm.norm(1.5) for t in tk])
        same = max(float(np.max(np.abs(f2["obs"][:, i] - X))) for i, X in enumerate((O[:, 0], O[:, 1], O[:, 2], 0.5 + O[:, 3] + O[:, 4])))
        assert same < 1e-12, same
        out[kind] = {"h_vs_h2_corr": float(np.max(np.abs(r["dO_h"] - r["dO_h2"]))), "h_vs_h2_pbme": float(np.max(np.abs(r["O_h"] - r["O_h2"]))),
                     "forward_only_vs_cct_forward_same_draws": same}
        assert out[kind]["h_vs_h2_corr"] < 1e-6 and out[kind]["h_vs_h2_pbme"] < 1e-6
    return out
