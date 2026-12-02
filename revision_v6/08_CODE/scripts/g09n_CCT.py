#!/usr/bin/env python3
"""G09-N track N2 (CCT) on the frozen-R toy: analytic PBME / CCT errors, orders, checks (--part analytic) or Monte Carlo
trajectory estimator at b = 0 (--part mc --t T).  Usage: g09n_CCT.py RUN_DIR --part analytic|mc [--t T]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from hgcp.g09n_cct import D, Rot, exact, kgrid, mc_b0, pbme_cct, rel  # noqa: E402

POINTS = {"b0": (0.0, 0.0, 0.0), "brot": (0.3, 0.0, 0.4)}
TIMES = (0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def analytic(point):
    k = kgrid(8.0, 0.2)
    out = {"k_points": len(k), "point": point}
    for name, b in [(point, POINTS[point])]:
        r = {}
        ex0 = exact(k, 0.0, b)
        pb0, cc0 = pbme_cct(k, 0.0, b)
        r["t0_readout"] = max(rel(pb0, ex0), rel(cc0, ex0))
        rot = Rot(b)
        xg, wg = np.polynomial.legendre.leggauss(40)
        Dq = np.zeros((2, 4, 4))
        for xi, wi in zip(xg, wg):
            E = rot.expB(0.65 * (xi + 1)).real
            Dq += 0.65 * wi * np.array([E.T @ Dj @ E for Dj in D])
        r["Dbar_exact_vs_quadrature"] = float(np.abs(rot.Dbar(1.3) - Dq).max())
        e_pb, e_cc = {}, {}
        for t in TIMES:
            ex = exact(k, t, b)
            pb, cc = pbme_cct(k, t, b, ns=16)
            e_pb[t], e_cc[t] = rel(pb, ex), rel(cc, ex)
        r["e_pbme"], r["e_cct"] = e_pb, e_cc
        _, c16 = pbme_cct(k, 1.0, b, ns=16)
        _, c32 = pbme_cct(k, 1.0, b, ns=32)
        r["s_quadrature_change_t1"] = rel(c16, c32)
        sl = lambda e: float(np.log(e[0.1] / e[0.025]) / np.log(4.0))
        r["order_pbme"], r["order_cct"] = sl(e_pb), sl(e_cc)
        r["ratio_cct_over_pbme"] = {t: e_cc[t] / e_pb[t] for t in TIMES}
        out[name] = r
    n = point
    g = {"C0": out[n]["t0_readout"] <= 1e-13 and out[n]["s_quadrature_change_t1"] <= 1e-10
               and out[n]["Dbar_exact_vs_quadrature"] <= 1e-12,
         "C1_pbme": 1.8 <= out[n]["order_pbme"] <= 2.2, "C1_cct": 2.7 <= out[n]["order_cct"] <= 3.3,
         "C2": all(out[n]["e_cct"][t] < out[n]["e_pbme"][t] for t in TIMES if t <= 1.0)
               and all(out[n]["ratio_cct_over_pbme"][t] <= 0.3 for t in TIMES if t <= 0.5)}
    out["gates"] = g
    return out


def mc(t, Ns):
    k = kgrid(6.0, 0.4)
    b = POINTS["b0"]
    ex = exact(k, t, b)
    pb_a, cc_a = pbme_cct(k, t, b)
    out = {"t": t, "k_points": len(k), "e_pbme_analytic": rel(pb_a, ex), "e_cct_analytic": rel(cc_a, ex), "runs": {}}
    norm = float(np.sqrt(np.sum(np.abs(ex) ** 2)))
    for N in Ns:
        i = {25000: 0, 100000: 1, 400000: 2}.get(N, 3)   # seed index fixed per N (runs may be split per N)
        t0 = time.time()
        r = mc_b0(k, t, N, seed=20261115 + 10 * i + int(round(100 * t)))
        row = {"seconds": round(time.time() - t0, 2)}
        for m, an in (("pb", pb_a), ("cc", cc_a)):
            mean, var = r[m]
            se = float(np.sqrt(var.sum()))
            row[m] = {"e_vs_exact": rel(mean, ex), "dev_vs_analytic": float(np.sqrt(np.sum(np.abs(mean - an) ** 2))) / norm,
                      "rel_std_error": se / norm, "z_score": float(np.sqrt(np.sum(np.abs(mean - an) ** 2))) / se}
        out["runs"][N] = row
    Ns = sorted(out["runs"])
    out["slope_dev_cct"] = (float(np.log(out["runs"][Ns[-1]]["cc"]["dev_vs_analytic"] / out["runs"][Ns[0]]["cc"]["dev_vs_analytic"])
                                  / np.log(Ns[-1] / Ns[0])) if len(Ns) > 1 else None)
    out["se_ratio_cct_pbme"] = out["runs"][Ns[-1]]["cc"]["rel_std_error"] / out["runs"][Ns[-1]]["pb"]["rel_std_error"]
    out["gates"] = {"C0_mc_pbme_4sigma": all(out["runs"][N]["pb"]["z_score"] <= 4 for N in Ns),
                    "C3_mc_cct_4sigma": all(out["runs"][N]["cc"]["z_score"] <= 4 for N in Ns),
                    "C3_se_ratio": out["se_ratio_cct_pbme"] <= 3 if t == 1.0 else True,
                    "C3_slope": (-0.6 <= out["slope_dev_cct"] <= -0.4) if len(Ns) > 1 else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--part", choices=["analytic", "mc"], required=True)
    ap.add_argument("--t", type=float, default=1.0)
    ap.add_argument("--point", choices=list(POINTS), default="b0")
    ap.add_argument("--Ns", default="25000,100000,400000")
    a = ap.parse_args()
    t0 = time.time()
    res = analytic(a.point) if a.part == "analytic" else mc(a.t, [int(x) for x in a.Ns.split(",")])
    res.update({"part": a.part, "seconds": round(time.time() - t0, 2), "python": platform.python_version(),
                "numpy": np.__version__})
    name = f"g09n_CCT_analytic_{a.point}.json" if a.part == "analytic" else f"g09n_CCT_mc_t{a.t:g}_N{a.Ns.replace(',', '_')}.json"
    Path(a.run_dir, name).write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"gates": res["gates"], "seconds": res["seconds"]}))


if __name__ == "__main__":
    main()
