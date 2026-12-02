#!/usr/bin/env python3
"""G09-I-D/E: noncommuting conical-intersection force benchmarks and narrow-width / signed-oscillation stress tests.

Frozen R at the conical intersection of h(x, y) = kappa x sz + lambda y sx (b = 0, no electronic rotation):
f_1 = (0, 0, kappa), f_2 = (lambda, 0, 0), Gamma = diag(kappa^2, lambda^2); rotated nuclear frames F R(phi) give
non-diagonal Gamma; 'generic' is a random rank-two F with a scalar force.
Parts (OUTDIR/g09i_DE_<part>.json):
  D        --family lvc|rot|generic --fi i --T T (one run per force and time): (kappa, lambda) in {(1,1), (1,0.5),
           (1,0.1)}; data families gauss, bump (CI families), mixed (two populations + coherence), signed (oscillatory
           population); T = 1, 3.  CDAWP (geometric, ladder) at 300
           active points and along the grid row through the (moving-frame) source centre vs the Fourier reference: max
           relative error, cost per point, coherence errors; exact momentum-resolved metrics (L1, negative mass, TV).
  Dfull    full-field CDAWP for two showcase cases (CI (1,0.5) Gaussian T = 3; rotated (1,0.1) mixed T = 1):
           relative L2, absolute L1 error, negative mass, TV, coherence, trace, norm, cost.
  pbme     PBME (closed-form frozen-R fiber propagator of G09-H, Weyl-symbol readout; submitted generator imported
           read-only) vs exact at the CI, (1,0.5), Gaussian, T = 1, 3: momentum-resolved relative L2 of rho11, rho22,
           coherence; population errors.
  Ewidth   --eps E: narrow Gaussian sigma = 0.3 eps (eps = 1, 1/2, 1/4, 1/8, 1/16), CI (1,0.5), T = 2: exact L1, negative
           mass, TV of u0 and populations; CDAWP geometric vs uniform cost and accuracy at active points and along a cut.
  Eosc     signed oscillatory input Gaussian x cos(k0.x), |k0| = 4, 8, 16, 32: cost and accuracy, geometric vs uniform.
  etastress premature acceptance of eta_Q at coarse orders: ladder from order 8 vs from order 16 (generic_b, mixed, T = 3).
All ladders in this script start at order 16 (levels LEVELS[2:]), the mitigation established by etastress.
Usage: g09i_DE.py OUTDIR PART [--family F --fi I --T T] [--eps E] [--src SUBMITTED_ROOT]
"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
from hgcp.g09i_wave import LEVELS, BumpTerm, Field, ForceGeom, GaussTerm, cdawp_points, symbol_U  # noqa: E402
from hgcp.g09i_bench import box_for, fourier_ref, metrics, relL2, sample_active  # noqa: E402

SEED = 20261114
LV = LEVELS[2:]                      # minimum order 16: first eta_Q comparison 16 vs 24 (see part etastress)
P0 = (0.5, -0.3)
UPURE = [1.0, 0.6, 0.0, 0.8]           # pure electronic state with a coherence: |u| = u0


def rot(phi):
    return np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])


def lvc_F(kap, lam):
    return np.array([[0.0, lam], [0.0, 0.0], [kap, 0.0]])


def forces(family):
    out = {}
    for kap, lam in ((1.0, 1.0), (1.0, 0.5), (1.0, 0.1)):
        if family == "lvc":
            out[f"ci_{kap:g}_{lam:g}"] = ForceGeom(lvc_F(kap, lam), (0.0, 0.0))
        elif family == "rot":
            out[f"ci_{kap:g}_{lam:g}_rot36"] = ForceGeom(lvc_F(kap, lam) @ rot(np.pi / 5), (0.0, 0.0))
    if family == "generic":
        rng = np.random.default_rng(SEED + 7)
        out["generic_a"] = ForceGeom(rng.normal(size=(3, 2)) * 0.7, (0.35, -0.2))
        out["generic_b"] = ForceGeom(rng.normal(size=(3, 2)) * 0.7, (-0.2, 0.15))
    return out


def data(kind):
    if kind == "gauss":
        return Field([GaussTerm(P0, np.eye(2) * 0.09)], [UPURE])
    if kind == "bump":
        return Field([BumpTerm(P0, 0.35, 1.0)], [UPURE])
    if kind == "mixed":
        return Field([GaussTerm((0.6, -0.4), np.diag([0.09, 0.05])),
                      GaussTerm((-0.2, 0.3), np.array([[0.06, 0.01], [0.01, 0.08]])),
                      GaussTerm((0.2, 0.0), np.eye(2) * 0.07, k0=(3.0, -2.0), phase=0.3)],
                     [[0.7, 0.0, 0.0, 0.7], [0.3, 0.0, 0.0, -0.3], [0.0, 0.5, -0.3, 0.0]])
    if kind == "signed":
        return Field([GaussTerm(P0, np.eye(2) * 0.09, k0=(6.0, 4.0))], [[1.0, 0.0, 0.0, 1.0]])
    raise ValueError(kind)


def nice_N(n):
    """Smallest 2^a or 3 * 2^a that is >= n."""
    a = int(np.ceil(np.log2(max(n, 2))))
    return int(min(2 ** a, 3 * 2 ** max(a - 2, 0) if 3 * 2 ** max(a - 2, 0) >= n else 2 ** a))


def grid_cut(X, Y, ur, centre, geom, t):
    """Grid row through the moving-frame source centre, |x - x_c| <= 1.3 max(s1 t, 0.5): exact reference values, no
    interpolation."""
    xc, yc = np.asarray(centre, float) - t * geom.a
    j0 = int(np.argmin(np.abs(Y[0, :] - yc)))
    half = 1.3 * max(float(geom.s[0]) * t, 0.5)
    i = np.nonzero(np.abs(X[:, j0] - xc) <= half)[0]
    return np.stack([X[i, j0], Y[i, j0]], 1), ur[:, i, j0]


def part_D(family, fidx, T):
    rows = []
    rng = np.random.default_rng(SEED + {"lvc": 1, "rot": 2, "generic": 3}[family] + 10 * fidx + int(10 * T))
    gname, geom = list(forces(family).items())[fidx]
    kinds = ("gauss", "bump", "mixed", "signed") if family != "generic" else ("gauss", "mixed", "signed")
    for kind in kinds:
        field = data(kind)
        L, N = box_for(field, geom, T, ppw=5.0, Nmax=1024)
        if kind == "bump":
            L, N = max(L, 6.0), 1024
        X, Y, ur, im, dx = fourier_ref(field, geom, T, L, N)
        sc = np.abs(ur).max()
        idx, P = sample_active(ur, X, Y, 200, rng)
        tol = (1e-6 if kind == "bump" else 1e-10) * sc
        t0 = time.perf_counter()
        u, info = cdawp_points(field, geom, T, P, rule="geometric", tol=tol, levels=LV)
        sec = time.perf_counter() - t0
        R = ur.reshape(4, -1)[:, idx]
        Pc, Rc = grid_cut(X, Y, ur, field.terms[0].c, geom, T)
        stride = max(1, Pc.shape[0] // 150)
        Pc, Rc = Pc[::stride], Rc[:, ::stride]
        uc, infoc = cdawp_points(field, geom, T, Pc, rule="geometric", tol=tol, levels=LV)
        m = metrics(ur, dx)
        rows.append({"force": gname, "data": kind, "T": T, "ref_N": N, "ref_L": L,
                     "s": geom.s.tolist(), "Gamma": geom.Gam.tolist(),
                     "maxrel_points": float(np.abs(u - R).max() / sc),
                     "maxrel_coherence": float(np.abs(u[1:3] - R[1:3]).max() / sc),
                     "maxrel_cut": float(np.abs(uc - Rc).max() / sc), "cut_points": int(Pc.shape[0]),
                     "cut_negative_fraction_u0": float(np.mean(Rc[0] < -1e-6 * sc)),
                     "evals_per_pt": info["evals"] / P.shape[0], "nonconverged": info["nonconverged"] +
                     infoc["nonconverged"], "sec_points": sec, "ref_metrics": m})
    tol_ok = all(r["maxrel_points"] < (1e-5 if r["data"] == "bump" else 1e-8) and
                 r["maxrel_cut"] < (1e-5 if r["data"] == "bump" else 1e-8) for r in rows)
    return {"rows": rows, "family": family, "force_index": fidx, "T": T, "PASS": bool(tol_ok)}


def part_Dfull():
    cases = [("ci_1_0.5", ForceGeom(lvc_F(1.0, 0.5), (0.0, 0.0)), "gauss", 3.0),
             ("ci_1_0.1_rot36", ForceGeom(lvc_F(1.0, 0.1) @ rot(np.pi / 5), (0.0, 0.0)), "mixed", 1.0)]
    rows = []
    for gname, geom, kind, T in cases:
        field = data(kind)
        L, N = box_for(field, geom, T)
        X, Y, ur, im, dx = fourier_ref(field, geom, T, L, N)
        s = max(1, int(round(0.12 / dx)))
        Xs, Ys, Us = X[::s, ::s], Y[::s, ::s], ur[:, ::s, ::s]
        hs = dx * s
        A = np.abs(Us).max(axis=0)
        act = A > 1e-10 * A.max()
        P = np.stack([Xs[act], Ys[act]], 1)
        t0 = time.perf_counter()
        u, info = cdawp_points(field, geom, T, P, rule="geometric", tol=1e-9 * np.abs(ur).max(), levels=LV)
        sec = time.perf_counter() - t0
        full = np.zeros_like(Us)
        full[:, act] = u
        mc, mr, m0 = metrics(full, hs), metrics(Us, hs), metrics(field.value(Xs, Ys), hs)
        rows.append({"force": gname, "data": kind, "T": T, "points": int(act.sum()), "h": hs, "sec": sec,
                     "evals_per_pt": info["evals"] / max(1, act.sum()), "relL2": relL2(full, Us),
                     "absL1_err_u0": float(np.abs(full[0] - Us[0]).sum() * hs * hs),
                     "absL1_err_all": float(np.abs(full - Us).sum() * hs * hs),
                     "relL2_coh": relL2(full[1:3], Us[1:3]), "metrics_cdawp": mc, "metrics_ref": mr,
                     "metrics_initial": m0})
    ok = all(r["relL2"] < 1e-8 and abs(r["metrics_cdawp"]["neg_u0"] - r["metrics_ref"]["neg_u0"]) < 1e-8 for r in rows)
    return {"rows": rows, "PASS": bool(ok)}


def part_pbme(src_root):
    from hgcp.g09h_fiber import Fiber, drift_K, fft_grid, real_form_vec, to_P
    fib = Fiber(src_root)
    geom = ForceGeom(lvc_F(1.0, 0.5), (0.0, 0.0))
    field = data("gauss")
    term = field.terms[0]
    L, N = 7.0, 192
    Pg, k, dP = fft_grid(N, L)
    K1, K2 = np.meshgrid(k, k, indexing="ij")
    kv = np.stack([K1.ravel(), K2.ravel()], 1)
    uh0 = np.multiply.outer(np.asarray(UPURE), term.fourier(K1, K2)).reshape(4, -1).T      # (nk, 4)
    Kd = drift_K(np.zeros(3))
    D = [real_form_vec(geom.F[:, 0]), real_form_vec(geom.F[:, 1])]
    rows = []
    for T in (1.0, 3.0):
        Uex = symbol_U(kv, T, geom.F, geom.a)
        uex = np.einsum("kab,kb->ka", Uex, uh0)
        c0 = uh0 @ fib.Bu.T
        cp = np.empty_like(c0)
        for c in range(0, kv.shape[0], 8192):
            M = fib.wick_M(kv[c:c + 8192], T, Kd, D, [0.0, 0.0])
            cp[c:c + 8192] = np.einsum("kab,kb->ka", M, c0[c:c + 8192])
        upb = fib.read_sym(cp)
        f_ex = np.array([to_P(uex[:, i].reshape(N, N), k, k, L, dP).real for i in range(4)])
        f_pb = np.array([to_P(upb[:, i].reshape(N, N), k, k, L, dP).real for i in range(4)])
        r = lambda u: (0.5 * (u[0] + u[3]), 0.5 * (u[0] - u[3]), u[1:3])  # noqa: E731
        e11, e22, ec = (relL2(a, b) for a, b in zip(r(f_pb), r(f_ex)))
        pops_ex = [float(0.5 * (f_ex[0] + s_ * f_ex[3]).sum() * dP * dP) for s_ in (1, -1)]
        pops_pb = [float(0.5 * (f_pb[0] + s_ * f_pb[3]).sum() * dP * dP) for s_ in (1, -1)]
        rng = np.random.default_rng(SEED + 21)
        A = np.abs(f_ex).max(axis=0)
        act = np.nonzero(A.ravel() > 1e-3 * A.max())[0]
        sel = rng.choice(act, 50, replace=False)
        Pm = np.stack([np.repeat(Pg, N)[sel], np.tile(Pg, N)[sel]], 1)
        ucd, _ = cdawp_points(field, geom, T, Pm, rule="geometric", tol=1e-12, levels=LV)
        x_check = float(np.abs(ucd - f_ex.reshape(4, -1)[:, sel]).max() / np.abs(f_ex).max())
        rows.append({"T": T, "exact_vs_cdawp_check": x_check, "relL2_rho11": e11, "relL2_rho22": e22, "relL2_coherence": ec,
                     "pop_exact": pops_ex, "pop_pbme": pops_pb,
                     "neg_u0_exact": metrics(f_ex, dP)["neg_u0"], "neg_u0_pbme": metrics(f_pb, dP)["neg_u0"]})
    return {"rows": rows, "N": N, "L": L, "readout": "Weyl symbol (S_sym)",
            "PASS": bool(all(r["exact_vs_cdawp_check"] < 1e-8 for r in rows))}


def part_Ewidth(eps):
    geom = ForceGeom(lvc_F(1.0, 0.5), (0.0, 0.0))
    sig = 0.3 * eps
    field = Field([GaussTerm((0.0, 0.0), np.eye(2) * sig * sig)], [UPURE])
    T = 2.0
    L = 9.5 * sig + T * geom.s[0] + 1.0
    N = nice_N(int(np.ceil(2 * L / (sig / 4.5))))
    X, Y, ur, im, dx = fourier_ref(field, geom, T, L, N)
    sc = np.abs(ur).max()
    m = metrics(ur, dx)
    rng = np.random.default_rng(SEED + 11)
    idx, P = sample_active(ur, X, Y, 100, rng)
    R = ur.reshape(4, -1)[:, idx]
    Pc, Rc = grid_cut(X, Y, ur, (0.0, 0.0), geom, T)
    out = {"eps": eps, "sigma": sig, "T": T, "ref_N": N, "ref_L": L, "dx": dx, "sigma_over_dx": sig / dx,
           "ref_metrics": m, "ref_max_abs_u0": float(np.abs(ur[0]).max()), "rules": {}}
    for rule, lv in (("geometric", LV), ("uniform", (16, 24, 32, 48, 64, 96, 128, 192, 256))):
        kw = {"levels": lv}
        t0 = time.perf_counter()
        u, info = cdawp_points(field, geom, T, P, rule=rule, tol=1e-10 * sc, **kw)
        sec = time.perf_counter() - t0
        uc, infoc = cdawp_points(field, geom, T, Pc, rule=rule, tol=1e-10 * sc, **kw)
        out["rules"][rule] = {"maxrel_points": float(np.abs(u - R).max() / sc), "maxrel_cut": float(np.abs(uc - Rc).max() / sc),
                              "evals_per_pt": info["evals"] / P.shape[0], "nonconverged": info["nonconverged"],
                              "nonconverged_cut": infoc["nonconverged"], "sec_points": sec}
    # resolution needed for a full field: points per sigma ~ 2.5 over the active disc of radius s1 T + 9.5 sigma
    area = np.pi * (geom.s[0] * T + 9.5 * sig) * (geom.s[1] * T + 9.5 * sig)
    out["fullfield_points_estimate"] = float(area / (sig / 2.5) ** 2)
    out["fullfield_evals_estimate_geometric"] = out["fullfield_points_estimate"] * out["rules"]["geometric"]["evals_per_pt"]
    out["PASS"] = bool(out["rules"]["geometric"]["maxrel_points"] < 1e-8 and out["rules"]["geometric"]["maxrel_cut"] < 1e-8)
    return out


def part_Eosc():
    geom = ForceGeom(lvc_F(1.0, 0.5), (0.0, 0.0))
    rows = []
    rng = np.random.default_rng(SEED + 12)
    d = np.array([1.0, 0.6]) / np.linalg.norm([1.0, 0.6])
    for kabs in (4.0, 8.0, 16.0, 32.0):
        field = Field([GaussTerm(P0, np.eye(2) * 0.09, k0=tuple(kabs * d))], [UPURE])
        T = 2.0
        L, N = box_for(field, geom, T, Nmax=2048)
        X, Y, ur, im, dx = fourier_ref(field, geom, T, L, N)
        sc = np.abs(ur).max()
        idx, P = sample_active(ur, X, Y, 100, rng)
        R = ur.reshape(4, -1)[:, idx]
        row = {"k0": kabs, "ref_N": N, "ref_metrics": metrics(ur, dx)}
        for rule in ("geometric", "uniform"):
            t0 = time.perf_counter()
            u, info = cdawp_points(field, geom, T, P, rule=rule, tol=1e-10 * sc, levels=LV)
            row[rule] = {"maxrel": float(np.abs(u - R).max() / sc), "evals_per_pt": info["evals"] / P.shape[0],
                         "nonconverged": info["nonconverged"], "sec": time.perf_counter() - t0}
        rows.append(row)
    return {"rows": rows, "PASS": bool(all(r["geometric"]["maxrel"] < 1e-8 for r in rows))}


def part_etastress():
    """Premature acceptance of the level-difference indicator at coarse orders (found in development on generic_b, mixed,
    T = 3, along the grid cut): ladder starting at order 8 (first comparison 8 vs 12) vs starting at 16 (16 vs 24)."""
    gname, geom = list(forces("generic").items())[1]
    field = data("mixed")
    T = 3.0
    L, N = box_for(field, geom, T, ppw=5.0, Nmax=1024)
    X, Y, ur, im, dx = fourier_ref(field, geom, T, L, N)
    sc = np.abs(ur).max()
    Pc, Rc = grid_cut(X, Y, ur, field.terms[0].c, geom, T)
    stride = max(1, Pc.shape[0] // 150)
    Pc, Rc = Pc[::stride], Rc[:, ::stride]
    out = {"force": gname, "data": "mixed", "T": T, "points": int(Pc.shape[0]), "tol_rel": 1e-10}
    for name, lv in (("start8", LEVELS), ("start16", LV)):
        u, info = cdawp_points(field, geom, T, Pc, rule="geometric", tol=1e-10 * sc, levels=lv)
        e = np.abs(u - Rc).max(axis=0) / sc
        eta = info["eta"] / sc
        out[name] = {"max_err": float(e.max()), "n_err_gt_tol": int(np.sum(e > 1e-10)), "evals_per_pt": info["evals"] / Pc.shape[0],
                     "worst_eta": float(eta[np.argmax(e)]), "worst_order": int(info["order"][np.argmax(e)]),
                     "max_err_over_eta_where_err_gt_1e-13": float(np.max((e / np.maximum(eta, 1e-300))[e > 1e-13]))
                     if np.any(e > 1e-13) else None}
    out["PASS"] = bool(out["start16"]["max_err"] < 1e-9)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("part", choices=["D", "Dfull", "pbme", "Ewidth", "Eosc", "etastress"])
    ap.add_argument("--family", default="lvc", choices=["lvc", "rot", "generic"])
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--fi", type=int, default=0, help="D: force index within the family")
    ap.add_argument("--T", type=float, default=1.0, help="D: final time")
    ap.add_argument("--src", default=str(ROOT.parent))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if a.part == "D":
        res, tag = part_D(a.family, a.fi, a.T), f"D_{a.family}{a.fi}_T{a.T:g}"
    elif a.part == "Dfull":
        res, tag = part_Dfull(), "Dfull"
    elif a.part == "pbme":
        res, tag = part_pbme(a.src), "pbme"
    elif a.part == "Ewidth":
        res, tag = part_Ewidth(a.eps), f"Ewidth_{a.eps:g}"
    elif a.part == "etastress":
        res, tag = part_etastress(), "etastress"
    else:
        res, tag = part_Eosc(), "Eosc"
    res["part"] = tag
    res["runtime_s"] = time.perf_counter() - t0
    res["maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    (out / f"g09i_DE_{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print(tag, "PASS", res["PASS"], f"{res['runtime_s']:.1f}s", f"{res['maxrss_MB']:.0f}MB")
    return 0 if res["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
