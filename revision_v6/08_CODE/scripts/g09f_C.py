#!/usr/bin/env python3
"""G09-F Tasks C2-C6: structural checks, residual decomposition, candidate rankings vs exact Fourier."""
import json, pathlib, sys, time
import numpy as np
from scipy.linalg import expm
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hgcp.g09f_tensor import TSpace, force_G  # noqa: E402
from hgcp.chebyshev import choose_degree, cheb_expm_skew  # noqa: E402
from hgcp.g07_experiment import Reference, gaussian  # noqa: E402
A = np.array([0.3, 0.2]); W = (1.0, 0.4, -0.3, 0.2); res = {}
def prop(S, Lop, lam, v, tau):
    z = tau * lam; m, tail = choose_degree(z, 1e-12)
    return cheb_expm_skew(lambda V: Lop @ V / lam, v, z, m), m, 2 * tail
# C5 structural checks on tiny spaces (dense independent cross-check)
s0, ss = TSpace(4.0, 2, 2, 1, 1), TSpace(4.0, 4, 4, 3, 3)
F = np.array([[1, 0], [0, 0], [0, .3]]); G = force_G(F, A)
L0, Ls = s0.op(G).toarray(), ss.op(G).toarray(); J = s0.inj_to(ss).toarray()
tw = np.zeros(ss.n); tw[np.add.outer(np.arange(ss.Nx) * (ss.px + 1) * ss.ny, np.arange(ss.Ny) * (ss.py + 1)).ravel()] = np.sqrt(ss.hx * ss.hy)
T = np.kron(np.eye(4), tw)
v = np.random.default_rng(1).normal(size=4 * s0.n); w_c, m, tail = prop(None, ss.op(G), ss.lam(F, A), J @ v, 0.1)
res["C5"] = {"JtJ_minus_I": float(np.abs(J.T @ J - np.eye(J.shape[1])).max()), "galerkin": float(np.abs(J.T @ Ls @ J - L0).max() / np.abs(L0).max()),
             "skew": float(np.abs(Ls + Ls.T).max() / np.abs(Ls).max()), "trace_rows": float(np.abs(T @ Ls).max()),
             "lam_cert_over_norm": float(ss.lam(F, A) / np.linalg.norm(Ls, 2)), "cheb_vs_expm": float(np.linalg.norm(w_c - expm(0.1 * Ls) @ (J @ v)) / np.linalg.norm(v)), "cheb_tail": tail}
# C2-C4, C6
tau, Lb = 0.05, 8.0
cands = {"keep": (8, 8, 2, 2), "hx": (16, 8, 2, 2), "hy": (8, 16, 2, 2), "px": (8, 8, 4, 2), "py": (8, 8, 2, 4)}
star = TSpace(Lb, 16, 16, 4, 4)
for fname, F in (("anisotropic", np.array([[1, 0], [0, 0], [0, .1]])), ("near_isotropic", np.array([[1, 0], [0, 0], [0, .8]]))):
    G = force_G(F, A); ref = Reference((-4, 4, -4, 4), 128, gaussian, (0.3, -0.2), W, F, A)
    sp = {k: TSpace(Lb, *c) for k, c in cands.items()}; Jm = {k: s.inj_to(star) for k, s in sp.items()}
    Ls = star.op(G); v = sp["keep"].project_trig(ref.U0, 128, -4.0)
    r = Ls @ (Jm["keep"] @ v); r = r - Jm["keep"] @ (Jm["keep"].T @ r)
    Ue = star.project_trig(ref.at(tau), 128, -4.0)
    Gam = F.T @ F; vH = {"x": abs(A[0]) + np.sqrt(Gam[0, 0]), "y": abs(A[1]) + np.sqrt(Gam[1, 1])}
    rows = {}
    for k, s in sp.items():
        g = float(np.linalg.norm(Jm[k].T @ r)); ra = float(np.linalg.norm(r - Jm[k] @ (Jm[k].T @ r)))
        La, lam = s.op(G), s.lam(F, A); va = s.project_trig(ref.U0, 128, -4.0)
        t0 = time.perf_counter(); [prop(None, La, lam, va, tau) for _ in range(3)]; tmeas = (time.perf_counter() - t0) / 3
        w, m, tl = prop(None, La, lam, va, tau)
        rows[k] = {"g": g, "pyth_gap": abs(np.linalg.norm(r) ** 2 - g * g - ra * ra) / np.linalg.norm(r) ** 2, "Delta": tau * g,
                   "lam": lam, "m": m, "C_pred": (m + 1) * La.nnz, "t_meas": tmeas, "err_vs_exact": float(np.linalg.norm(Ue - Jm[k] @ w) / np.linalg.norm(Ue))}
    C0, e0, t0k = rows["keep"]["C_pred"], rows["keep"]["err_vs_exact"], rows["keep"]["t_meas"]
    for k, x in rows.items():
        dC = x["C_pred"] - C0
        x["score"] = None if k == "keep" else (x["Delta"] ** 2 / dC if dC > 0 else "nonpositive_cost")
        x["benefit_per_s"] = None if k == "keep" else (e0 - x["err_vs_exact"]) / max(x["t_meas"] - t0k, 1e-6)
    ex = [k for k in rows if k != "keep"]
    best_score = max(ex, key=lambda k: rows[k]["score"] if isinstance(rows[k]["score"], float) else np.inf)
    best_emp = max(ex, key=lambda k: rows[k]["benefit_per_s"]); best_cap = max(ex, key=lambda k: rows[k]["g"])
    top_dir = max(vH, key=vH.get); screened = [f"h{top_dir}", f"p{top_dir}"]
    res[fname] = {"rows": rows, "vH": vH, "best_by_score": best_score, "best_by_capture": best_cap, "best_empirical_per_s": best_emp,
                  "geometry_screen": screened, "screen_misses_exhaustive_best": best_score not in screened}
    print(fname, "best score", best_score, "capture", best_cap, "empirical", best_emp, "screen", screened,
          {k: "g %.2e err %.2e t %.3f m %d" % (x["g"], x["err_vs_exact"], x["t_meas"], x["m"]) for k, x in rows.items()}, flush=True)
res["max_pyth_gap"] = max(x["pyth_gap"] for f in ("anisotropic", "near_isotropic") for x in res[f]["rows"].values())
pathlib.Path(sys.argv[1], "g09f_C.json").write_text(json.dumps(res, indent=1, default=float))
print("C5", {k: "%.1e" % v for k, v in res["C5"].items()}, "pyth max %.1e" % res["max_pyth_gap"])
