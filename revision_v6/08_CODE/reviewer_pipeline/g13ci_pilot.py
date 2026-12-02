"""G13-2D-CI pilot (registration E + Amendment A1; cloud development run, disclosed, not evidence): QM only on six sets
(b_w, eps) in {1, 2} x {0.25, 0.5, 1.0}; criteria P1 (nonadiabatic windows), P2 (state-resolved transverse separation), P3 (4-D box);
selection: most P1 windows, then larger max|E_y - E_y(0)|, then smaller T.  Usage: python -B -m reviewer_pipeline.g13ci_pilot OUT.json"""
import json, math, sys, time
import numpy as np
from .g13ci_model import CIParams
from .g13ci_qm import run_qm

SETS = [(bw, eps) for bw in (1.0, 2.0) for eps in (0.25, 0.5, 1.0)]


def box(p):
    """Planned 4-D box (Amendment A1): |x| <= max(|x_-|, x_+) + 5 sx; |Px| <= sqrt(2M(E - min min(V0 +- kappa x))) + 5 sPx;
    |y| <= y0 + 5 sy; |Py| <= M wy y0 + 5 sPy."""
    from scipy.optimize import brentq
    V1 = lambda x: float(p.Vx(x) + p.kappa * x) - p.E
    xm = brentq(V1, p.x0 - 20 * p.a, p.x0); xp = brentq(V1, 0.0, 20 * p.a)
    X = max(abs(xm), xp) + 5 * p.sig_x; xs = np.linspace(-X, X, 4001)
    Vmin = float(np.min(np.minimum(p.Vx(xs) + p.kappa * xs, p.Vx(xs) - p.kappa * xs)))
    return {"x": X, "Px": math.sqrt(2 * p.M * (p.E - Vmin)) + 5 * p.sig_Px, "y": p.y0 + 5 * p.sig_y, "Py": p.M * p.wy * p.y0 + 5 * p.sig_Py,
            "turning": [xm, xp]}


def criteria(p, r, orb, T):
    t, up = r["t"], r["up"]; Tq = orb["T_cl"] / 4; win = []
    for tj in orb["passages"]:
        a, b = max(0.0, tj - Tq), tj + Tq
        if b <= T + 1e-9: win.append({"t_j": tj, "dp_up": float(abs(np.interp(b, t, up) - np.interp(a, t, up)))})
    n1 = sum(w["dp_up"] >= 0.1 for w in win)
    ok = np.minimum(r["p1"], r["p2"]) >= 0.05
    dy = np.where(ok, r["y2"] / np.maximum(r["p2"], 1e-300) - r["y1"] / np.maximum(r["p1"], 1e-300), 0.0)
    dy_max = float(np.max(np.abs(dy))) / p.sig_y; dEy = float(np.max(np.abs(r["Ey"] - r["Ey"][0]))) / p.wy
    out_max = {k: float(np.max(r[k])) for k in ("out_x", "out_Px", "out_y", "out_Py")}
    P1, P2, P3 = n1 >= 3, dy_max >= 0.5, max(out_max.values()) <= 1e-4
    return {"windows": win, "n_P1": int(n1), "P1": bool(P1), "dy12_max_over_sigy": dy_max, "P2": bool(P2), "dEy_max_over_wy": dEy,
            "out_max": out_max, "P3": bool(P3), "admissible": bool(P1 and P2 and P3), "norm_drift": float(np.max(np.abs(r["norm"] - r["norm"][0]))),
            "bmass_max": float(np.max(r["bmass"]))}


def main(out):
    res = []
    for i, (bw, eps) in enumerate(SETS):
        t0 = time.time(); p = CIParams("DW", bw=bw, eps=eps); orb = p.orbit(); T = p.run_length(); bx = box(p)
        boxes = ((-bx["x"], bx["x"]), bx["Px"], bx["y"], bx["Py"])
        r = run_qm(p, (-3 * p.a, 3 * p.a), 256, (-10 * p.sig_y, 10 * p.sig_y), 128, 0.25, T, int(T / 5), workers=2, boxes=boxes)
        c = criteria(p, r, orb, T)
        rec = {"set": i, "bw": bw, "eps": eps, "params": p.as_dict(), "T_cl": orb["T_cl"], "T": T, "passages": orb["passages"], "box": bx,
               "criteria": c, "series": {k: r[k].tolist() for k in r}, "wall_s": time.time() - t0}
        res.append(rec)
        print(f"set {i} bw {bw} eps {eps}: T {T:.0f} P1 {c['n_P1']} ({[round(w['dp_up'], 3) for w in c['windows']]}) P2 {c['dy12_max_over_sigy']:.2f} "
              f"dEy {c['dEy_max_over_wy']:.2f} P3 {max(c['out_max'].values()):.1e} adm {c['admissible']} norm {c['norm_drift']:.1e} "
              f"bmass {c['bmass_max']:.1e} ({rec['wall_s']:.0f} s)", flush=True)
    adm = [r for r in res if r["criteria"]["admissible"]]
    pick = min(adm, key=lambda r: (-r["criteria"]["n_P1"], -r["criteria"]["dEy_max_over_wy"], r["T"]))["set"] if adm else None
    json.dump({"registration": "02_ALGORITHMS/G13CI_REGISTRATION.md (A1)", "sets": res, "selected": pick}, open(out, "w"))
    print("selected set:", pick)


if __name__ == "__main__":
    main(sys.argv[1])
