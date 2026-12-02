"""REV2 self-tests (registration 02_ALGORITHMS/REV2_REGISTRATION.md; stage 1).  Plain functions returning a JSON-able record; ALL lists them.
Environment (set by rev2_cli.stage1): REV2_ROOT (revision folder), G13X_G13_UNITS, G13X_G13_CONFIG, REV2_A5_UNITS."""
import json, os
from pathlib import Path
import numpy as np
import yaml
from reviewer_pipeline import rev2, rev2_lean as RL, rev2_pos as RP

ROOT = Path(os.environ.get("REV2_ROOT", Path(__file__).resolve().parents[3]))
GOLDEN = Path(__file__).with_name("rev2_golden.json")


def _g13cfg(): return yaml.safe_load(Path(os.environ.get("G13X_G13_CONFIG", ROOT / "configs" / "g13ci_v1.yaml")).read_text())
def _units(): return Path(os.environ.get("G13X_G13_UNITS", ROOT / "13_PIPELINE_RESULTS" / "G13_2DCI_v1" / "units"))
def _p():
    from reviewer_pipeline.g13ci_model import params_from
    return params_from(_g13cfg()["model"])


# ------------------------------------------------------------------------------------------------------------------- 1
def test_constants_and_registry():
    """The lean literals are the G13 x-parameters; the production configuration carries the registered units; snapshot times are saves."""
    p = _p(); rel = lambda a, b: abs(a - b) / abs(b)
    d = {"X0": rel(RL.X0, p.x0), "SX": rel(RL.SX, p.sig_x), "P0": rel(RL.P0, p.Px0), "M": rel(RL.M, p.M), "BETA": rel(RL.BETA, p.beta), "A2": rel(RL.A2, p.a ** 2),
         "VB": rel(RL.VB, p.Vb), "LAMB": rel(RL.LAMB, float(np.sqrt(4 * p.beta * p.a ** 2 / p.M))), "SP": rel(RL.SP, p.sig_Px)}
    assert max(d.values()) <= 1e-12, d
    cfg = yaml.safe_load((ROOT / "configs" / "rev2.yaml").read_text())
    assert [dict(u) for u in cfg["units"]] == rev2.REGISTERED_UNITS, "configs/rev2.yaml units differ from rev2.REGISTERED_UNITS"
    assert all(abs(t / 11.0 - round(t / 11.0)) < 1e-12 and t <= 880.0 for t in RP.SNAP_T)
    return {"max_rel_diff": max(d.values()), "lambda_b": RL.LAMB, "n_units": len(rev2.REGISTERED_UNITS)}


# ------------------------------------------------------------------------------------------------------------------- 2
def golden_compute():
    """Small cases of every H port (the stored values were computed by the same calls in the development check of S20261130-01, where
    the full-size ports reproduced the development outputs)."""
    out = {}; rng = np.random.default_rng(3); z0 = RL.sample_rho0(rng, 5); c = RL.corrections(z0, [55.0, 110.0], 1.0)
    out["corr"] = {str(t): {k: c[t][k].tolist() for k in ("O", "f1", "f3")} for t in (55.0, 110.0)}
    a, m = RL.run_lex(6, 10, 6, 0.5, T=(55.0, 110.0), log=lambda s: None); out["lex"] = {k: a[k].tolist() for k in ("Ef1", "Ef3", "EO", "E_abs_f3")}
    a, m = RL.run_lfe(N=500, T=(55, 110)); out["lfe"] = a["dmean"].tolist()
    a, m = RL.run_lmc(N=400, T=(55.0, 110.0)); out["lmc"] = {k: a[k].tolist() for k in ("f1_mean", "f3_mean", "f1_neff", "f3_neff")}
    a, m = RL.run_hsens(_p(), m_sobol=6, T=(110, 220)); out["hsens"] = {k: a[k].tolist() for k in ("median_J", "EJ3", "passages")}
    a, m = RL.run_llc(T=(110.,), levels_nv_nf=((10, 8),)); out["llc"] = a["F"].tolist()
    return out


def test_lean_ports_golden():
    """The H ports reproduce the stored small-case values (platform consistency; rtol 1e-8, atol 1e-12)."""
    g = json.loads(GOLDEN.read_text()); c = golden_compute(); worst = [0.0, ""]
    def cmp(a, b, path):
        if isinstance(b, dict):
            for k in b: cmp(a[k], b[k], f"{path}.{k}")
        else:
            a_, b_ = np.asarray(a, float), np.asarray(b, float); assert a_.shape == b_.shape, (path, a_.shape, b_.shape)
            d = float(np.max(np.abs(a_ - b_) / (1e-12 + np.abs(b_)))) if a_.size else 0.0
            if d > worst[0]: worst[0], worst[1] = d, path
            assert np.allclose(a_, b_, rtol=1e-8, atol=1e-12), (path, a_.tolist()[:4], b_.tolist()[:4])
    cmp(c, g, "golden"); return {"max_rel_diff": worst[0], "at": worst[1]}


def test_lean_qm_and_adjoint():
    """LQM conserves the norm; the adjoint corrections agree with finite differences (k = 1: < 1e-6; k = 3: < 2e-2, stencil error)."""
    a, m = RL.run_lqm(); assert m["norm_drift"] < 1e-10 and m["edge_max"] < 1e-20, m
    b, n = RL.run_ladj(); assert n["k1_max_rel_diff"] < 1e-6 and n["k3_max_rel_diff"] < 2e-2, n
    return {"norm_drift": m["norm_drift"], "k1": n["k1_max_rel_diff"], "k3": n["k3_max_rel_diff"]}


# ------------------------------------------------------------------------------------------------------------------- 3
def test_pqx_reproduces_run_qx_and_resumes():
    """PQX on a small grid: the 17 scalars equal g13x.run_qx at every save (<= 1e-13); marginals integrate to the populations and give
    'right'; an interrupted run resumes from its checkpoint (state and arrays) with identical results; snapshots at 121 a.u."""
    import tempfile
    from reviewer_pipeline import g13x
    from reviewer_pipeline.g13ci_qm import right_spectral
    g13 = _g13cfg(); grid = [12, 4, 10, 4]; key = "test"
    with tempfile.TemporaryDirectory() as d:
        X, _ = g13x.run_qx(g13, {"uid": "QXt", "grid": grid, "dt": 1.0}, d, key, 1, 2 ** 20, 1e9)
        u = {"uid": "PQt", "grid": grid, "dt": 1.0, "t_end": 1100.0}
        A, m = RP.run_pqx(g13, u, d, key, 1, 2 ** 20, 1e9, ref=X, log=lambda s: None)
        diff = max(float(np.max(np.abs(A[k] - X[k]))) for k in RP.QX_SCALARS); assert diff <= 1e-13, diff
        assert m["reproduction_max_abs_diff"] <= 1e-13
        g = RP.qcle_grid(g13, grid); pops = max(float(np.max(np.abs(A[f"pop{a}_Px"] - A[f"p{a}"]))) for a in (1, 2))
        pops = max(pops, max(float(np.max(np.abs(A[f"pop{a}_x"] - A[f"p{a}"]))) for a in (1, 2))); assert pops <= 1e-12, pops
        rr = max(abs(right_spectral(A["rho1_x"][s] + A["rho2_x"][s], g.x, g.dx) - A["right"][s]) for s in range(len(A["t"]))); assert rr <= 1e-12, rr
        assert all(f"snap_{int(t)}_W2_xPx" in A for t in RP.SNAP_T) and A["snap_121_W12_xPx"].shape == (grid[0], grid[2])
        # interrupted run: checkpoint at every save up to 132, then a second call resumes and continues to 143
        u2 = {"uid": "PQr", "grid": grid, "dt": 1.0, "t_end": 132.0}; RP.run_pqx(g13, u2, d, key, 1, 2 ** 20, 0.0, ref=X, log=lambda s: None)
        u3 = dict(u2, t_end=143.0); logs = []; B, m3 = RP.run_pqx(g13, dict(u3, uid="PQr"), d, key, 1, 2 ** 20, 0.0, ref=X, log=logs.append)
        assert m3["resumed_from_save"] == 11, (m3["resumed_from_save"], logs[:2])
        n = len(B["t"]); same = max(float(np.max(np.abs(B[k] - A[k][:n]))) for k in RP.QX_SCALARS + ("N2_Px", "N1_4d"))
        same = max(same, float(np.max(np.abs(B["n2_Px"] - A["n2_Px"][:n]))), float(np.max(np.abs(B["snap_121_W2_xPx"] - A["snap_121_W2_xPx"]))))
        assert same <= 1e-13, same
    return {"max_diff_vs_run_qx": diff, "pop_from_marginals": pops, "right_from_marginals": rr, "resume_max_diff": same}


def test_pqm_reproduces_run_qm_and_wigner():
    """PQM on a small grid: the scalars equal g13ci_qm.run_qm at every save (<= 1e-13); the reduced Wigner functions integrate to the
    populations; the interpolated position marginal at the QM nodes equals |psi|^2; n(Px) at the QCLE nodes integrates to the population."""
    from reviewer_pipeline.g13ci_qm import run_qm, Grid2D, gaussian2d
    from reviewer_pipeline.g13ci import _boxes
    g13 = _g13cfg(); p = _p(); bx, by = g13["qm"]["box_x"], g13["qm"]["box_y"]; nx, ny = 128, 32; B = _boxes(g13)
    ref = run_qm(p, (-bx, bx), nx, (-by, by), ny, 0.25, float(g13["T"]), int(g13["n_out"]), workers=int(g13["resources"]["fft_workers"]),
                 boxes=(B[0], B[2][1], B[1][1], B[3][1]))
    gq = RP.qcle_grid(g13, [256, 32, 192, 32]); A, m = RP.run_pqm(g13, {"uid": "PQMt", "variant": "base", "nx": nx, "ny": ny}, {"256": gq.x}, {"256": gq.Px}, ref=ref)
    diff = max(float(np.max(np.abs(A[k] - ref[k]))) for k in RP.QM_SCALARS); assert diff <= 1e-13, diff
    wn = max(float(np.max(np.abs(A[f"pop{a}_Wx"] - A[f"p{a}"]))) for a in (1, 2)); wn = max(wn, max(float(np.max(np.abs(A[f"pop{a}_Wy"] - A[f"p{a}"]))) for a in (1, 2)))
    assert wn <= 1e-12, wn
    g = Grid2D((-bx, bx), nx, (-by, by), ny); psi = gaussian2d(g, p); sc, ar, sn = RP.qm_diag(g, psi, {"own": g.x}, {"own": g.kx}, False)
    own = float(np.max(np.abs(ar["rho1_x_at_qcleown"] - np.sum(np.abs(psi[0]) ** 2, axis=1) * g.dy))); assert own <= 1e-12, own
    assert sc["N1_xPx"] <= 1e-10, sc["N1_xPx"]                                                   # Wigner function of a Gaussian: positive
    dP = float(gq.dPx); pn = max(float(np.max(np.abs(A[f"n{a}_Px_at_qcle256"].sum(1) * dP - A[f"p{a}"]))) for a in (1, 2)); assert pn <= 1e-6, pn
    return {"max_diff_vs_run_qm": diff, "wigner_norm": wn, "interp_at_own_nodes": own, "N1_xPx_gaussian": sc["N1_xPx"], "n_Px_norm": pn}


# ------------------------------------------------------------------------------------------------------------------- 4
def test_closure_rule_and_cicb():
    """b2 vanishes for harmonics |m| <= 1 and recovers an m = 2 term; g12g.closure classes; CICB on the verified PQ units (100 resamples)."""
    from reviewer_pipeline import g12g
    rng = np.random.default_rng(5); N = 4000; th0 = rng.uniform(0, 2 * np.pi, N); th = th0[None] + np.arange(4)[:, None] * np.pi / 2
    a, b, c, dd = rng.normal(size=(4, N)); f1 = a + b * np.cos(th) + c * np.sin(th); f2 = f1 + dd * np.cos(2 * th)
    z = float(np.max(np.abs(g12g.b2(f1)))); rec = float(np.max(np.abs(g12g.b2(f2) - dd * np.cos(2 * th0)))); assert z <= 1e-14 and rec <= 1e-14, (z, rec)
    boot = np.random.default_rng(6).integers(0, N, (200, N)); r = g12g.closure(f2, f1 + 0.1 * (f2 - f1), boot); assert r["class"] == "reduced", r
    A, m = rev2.run_cicb(_units(), nboot=100)
    assert A["beta_pbme"].shape == (3, 37) and np.all(np.isfinite(A["beta_pbme"])) and m["N_draws"] == 1000
    return {"b2_harmonic_le1": z, "b2_m2_recovered": rec, "synthetic_class": r["class"], "cicb_classes_t11": [x["class"] for x in m["rows"][:3]]}


def test_symbolic_ci_harmonic_selection(K=3):
    """Harmonic selection on the PF ring (n1 = 3/2, n2 = 1/4) for the exact 2-D CI generator (c = 1/8; V0 = beta (x^2 - a^2)^2 + M wy^2 y^2/2,
    h11 = -h22 = kappa x, h12 = lambda y; symbolic parameters) and p2, Re rho12, Im rho12 to Taylor order K: |m| >= 2 coefficients vanish and
    m = 0, +-1 equal (Y_k)_11, kappa (Y_k)_12, kappa (Y_k)_21; for PF-PBME (c = 0) the m = 2 coefficient of p2 is zero for k <= 2 and not at k = 3."""
    import sympy as sp
    r1, r2, p1, p2 = sp.symbols("r1 r2 p1 p2", real=True); x, y, Px, Py = sp.symbols("x y P_x P_y", real=True)
    M, beta, a, wy, kp, lm, c = sp.symbols("M beta a omega_y kappa lambda c", positive=True)
    R, P, Xm, Pm = (x, y), (Px, Py), (r1, r2), (p1, p2); half = sp.Rational(1, 2)
    V0 = beta * (x ** 2 - a ** 2) ** 2 + M * wy ** 2 * y ** 2 / 2; h = [[kp * x, lm * y], [lm * y, -kp * x]]
    H = (Px ** 2 + Py ** 2) / (2 * M) + V0 + half * sum(h[i][j] * (Xm[i] * Xm[j] + Pm[i] * Pm[j]) for i in range(2) for j in range(2)) - (h[0][0] + h[1][1]) / 2
    dHdR = [sp.diff(H, q) for q in R]; dHx = [sp.diff(H, q) for q in Xm]; dHp = [sp.diff(H, q) for q in Pm]
    hp = [[[sp.diff(h[i][j], q) for j in range(2)] for i in range(2)] for q in R]
    def d2g(f, u, v):
        return sp.diff(sp.diff(f, u), v) - 2 * u * sp.diff(f, v) - 2 * v * sp.diff(f, u) + 4 * u * v * f - (2 * f if u == v else 0)
    def L(f):
        out = sum(sp.diff(f, R[d]) * P[d] / M - sp.diff(f, P[d]) * dHdR[d] for d in range(2)) + sum(sp.diff(f, Xm[i]) * dHp[i] - sp.diff(f, Pm[i]) * dHx[i] for i in range(2))
        for d in range(2):
            fP = sp.diff(f, P[d])
            if fP != 0: out += c * sum(hp[d][i][j] * (d2g(fP, Xm[i], Xm[j]) + d2g(fP, Pm[i], Pm[j])) for i in range(2) for j in range(2))
        return sp.expand(out)
    hm = sp.Matrix(h); F = [sp.diff(V0, q) * sp.eye(2) + hm.diff(q) for q in R]
    def Lop(Y):
        out = sp.I * (hm * Y - Y * hm)
        for d in range(2):
            YP = Y.diff(P[d]); out = out + (P[d] / M) * Y.diff(R[d]) - (F[d] * YP + YP * F[d]) / 2
        return out.applyfunc(sp.expand)
    S1, S2 = r1 * r2 + p1 * p2, r1 * p2 - r2 * p1
    obs = {"p2": (4 * (2 * (r2 ** 2 + p2 ** 2) - 1), sp.Matrix([[0, 0], [0, 1]])), "re_c12": (8 * S1, sp.Matrix([[0, half], [half, 0]])),
           "im_c12": (-8 * S2, sp.Matrix([[0, sp.I / 2], [-sp.I / 2, 0]]))}
    n1 = sp.Rational(3, 2); w = sp.symbols("w"); kap = sp.sqrt(n1) / 2 / (n1 - sp.Rational(1, 4)); nrm = 16 * (n1 - sp.Rational(1, 4))
    ring = {r1: sp.sqrt(2 * n1), p1: 0, r2: (w + 1 / w) / (2 * sp.sqrt(2)), p2: (w - 1 / w) / (2 * sp.I * sp.sqrt(2))}
    exact, pbme_m2 = {}, {}
    for name, (fp, Xop) in obs.items():
        Y, f = Xop, fp
        for k in range(K + 1):
            for cv, tag in ((sp.Rational(1, 8), "exact"), (0, "pbme")):
                D = 2 * K + 6; u = sp.expand(f.subs(c, cv).subs(ring) * w ** D / nrm); coef = {}
                for mon, v in sp.collect(u, w, evaluate=False).items():
                    m = int(sp.degree(mon, w)) - D; coef[m] = sp.expand(coef.get(m, 0) + v)
                if tag == "exact":
                    ok = all(sp.simplify(v) == 0 for m, v in coef.items() if abs(m) >= 2)
                    ok &= sp.simplify(coef.get(0, 0) - Y[0, 0]) == 0 and sp.simplify(coef.get(1, 0) - kap * Y[0, 1]) == 0 and sp.simplify(coef.get(-1, 0) - kap * Y[1, 0]) == 0
                    exact[f"{name}|k={k}"] = bool(ok)
                elif name == "p2":
                    pbme_m2[k] = sp.simplify(coef.get(2, 0)) != 0
            if k < K: Y, f = Lop(Y), L(f)
    assert all(exact.values()), {k: v for k, v in exact.items() if not v}
    assert [pbme_m2[k] for k in range(3)] == [False, False, False] and pbme_m2[3], pbme_m2
    return {"K": K, "exact_selection_and_coefficients": exact, "pbme_p2_m2_nonzero_by_k": {str(k): bool(v) for k, v in pbme_m2.items()}}


# ------------------------------------------------------------------------------------------------------------------- 5
def test_cidg_reproduces_development():
    """CIDG on the verified G13 units reproduces the development diag1_tails.json (<= 1e-12 relative) and regenerates the PQ draws (th0)."""
    A, m = rev2.run_cidg(_g13cfg(), _units()); dev = json.loads((ROOT / rev2.DEV_FILES["CIDG"][0]).read_text()); d = {(r["obs"], r["t"]): r for r in dev}; mx = 0.0
    for r in m["tails"]:
        q = d[(r["obs"], r["t"])]; mx = max(mx, max(abs(r[k] - q[k]) / max(abs(q[k]), 1e-300) for k in ("neff", "hill30", "hill100", "top1", "mean", "se", "med", "max")))
    assert m["draws_regenerated_equal_th0"] and mx <= 1e-12, mx
    return {"max_rel_diff": mx, "corr_440": m["extreme_orbits"]["440"]["corr_log_abs_c_Ex"], "Ex_over_Vb_top8_440": m["extreme_orbits"]["440"]["Ex_over_Vb"][:3]}


def test_analysis_synthetic():
    """Stage A on synthetic unit records: section 3 formulas (ratio, u_quad, growth rate, z, resolved rule, distances) on known numbers."""
    t = np.array([110., 220., 330., 440., 550., 660.]); ea = np.exp(0.03 * t); A = lambda e3, e1=None: ({}, {"t": t, "Ef3": np.asarray(e3, float), "Ef1": np.full(6, 2.0) if e1 is None else e1,
                                                                                                           "EO": np.full(6, 0.5), "E_abs_f3": ea})
    U = {"LEX_b": A(np.full(6, 0.010)), "LEX_bh": A(np.full(6, 0.012)), "LEX_d": A(np.full(6, 0.019)), "LEX_e": A(np.full(6, 0.020)),
         "LQM": ({}, {"t": np.arange(0., 1101., 110.), "O": np.full(11, 0.54)}),
         "LFE": ({}, {"t": t, "eps": np.array([0.01]), "dmean": np.full((1, 6), 0.021), "dse": np.full((1, 6), 1e-4)}),
         "LLV": ({"R": 2, "NL": 2}, {"t": np.array([330.]), "F": np.array([[0.02, 0.022, 0.018, 0.02]])})}
    h, tabs = rev2.analysis_h(U, 0.015)
    r = h["lean"]["rows"][2]; assert abs(r["ratio"] - 0.5) < 1e-12 and abs(r["u_quad"] - 0.003) < 1e-12 and abs(h["lean"]["growth_rate_E_abs_f3_330_660"] - 0.03) < 1e-12, r
    assert abs(h["k1_control"]["rows"][0]["rel_diff"] - (0.02 - 0.021) / 0.021) < 1e-12 and abs(h["line_validation"]["rows"][0]["pooled_mean"] - 0.02) < 1e-12
    ts = np.arange(0., 34., 11.); z = np.zeros(4)
    def qx(scale):
        d = {"t": ts, "p1": np.full(4, 0.6), "p2": np.full(4, 0.4), "grid_x": np.linspace(-1, 1, 5)[:4], "grid_Px": np.linspace(-2, 2, 5)[:4]}
        for a in (1, 2):
            for k in RP.NEG: d[f"N{a}_{k}"] = scale * np.array([0, 1e-5, 1e-3, 2e-3]); d[f"rmin{a}_{k}"] = -scale * np.ones(4)
            d[f"n{a}_Px"] = np.full((4, 4), 0.1 * a); d[f"rho{a}_x"] = np.full((4, 4), 0.2 * a)
        return d
    def qm(scale):
        d = {"t": ts, "p1": np.full(4, 0.6), "p2": np.full(4, 0.4)}
        for a in (1, 2):
            d[f"N{a}_xPx"] = scale * np.full(4, 1e-3); d[f"N{a}_yPy"] = z; d[f"min{a}_xy"] = z; d[f"min{a}_PxPy"] = z
            for nm in ("a", "b"): d[f"n{a}_Px_at_qcle{nm}"] = np.full((4, 4), 0.1 * a); d[f"rho{a}_x_at_qcle{nm}"] = np.full((4, 4), 0.2 * a + 0.01)
        return d
    U2 = {"PQX_a": ({"reproduction_max_abs_diff": 0.0}, qx(0.9)), "PQX_b": ({"reproduction_max_abs_diff": 0.0}, qx(1.0)), "PQM_base": ({}, qm(1.0)), "PQM_grid2": ({}, qm(1.0))}
    cfgu = [{"uid": "PQX_a", "kind": "PQX"}, {"uid": "PQX_b", "kind": "PQX"}, {"uid": "PQM_base", "kind": "PQM"}, {"uid": "PQM_grid2", "kind": "PQM"}]
    p, tab = rev2.analysis_p(U2, cfgu); q = p["qcle"]["N2_Px"]
    assert abs(q["max"] - 2e-3) < 1e-15 and abs(q["u_at_max"] - 2e-4) < 1e-15 and q["resolved_at_max"] and q["first_resolved_t"] == 22.0, q
    assert abs(p["distances"]["D1_x"]["max"] - 0.01 * 4 * 0.5 / 0.6) < 1e-12 and p["distances"]["D1_Px"]["max"] == 0.0, p["distances"]
    return {"ratio": r["ratio"], "u_quad": r["u_quad"], "N2_Px": q, "D1_x": p["distances"]["D1_x"]["max"]}


ALL = [test_constants_and_registry, test_lean_ports_golden, test_lean_qm_and_adjoint, test_pqx_reproduces_run_qx_and_resumes,
       test_pqm_reproduces_run_qm_and_wigner, test_closure_rule_and_cicb, test_symbolic_ci_harmonic_selection, test_cidg_reproduces_development,
       test_analysis_synthetic]
