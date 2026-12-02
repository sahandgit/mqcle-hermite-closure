#!/usr/bin/env python3
"""Exploratory diagnostic: Duhamel-quadrature captured defect vs the first-order capture (recorded C6r runs).

Exact identity (V0 c Va, D = L_a J - J L_0, J = J_0a):
    e^{tau L_a} J v - J e^{tau L_0} v = int_0^tau e^{(tau-s) L_a} D e^{s L_0} v ds,
so E_2 <= int_0^tau ||D w(s)|| ds with w(s) = e^{s L_0} v (isometric propagator).  The first-order
capture tau g_a = tau ||D w(0)|| is the left endpoint.  Simpson: Delta_S = tau/6 (|Dw0| + 4|Dw_mid| + |Dw_tau|)
needs only the V0 trajectory.  Reads the flagged cells, errors, costs and timings recorded by g09f_C6r.py,
recomputes g_a (must match the record) and ranks candidates by Delta^2 / Delta C for both indicators.
Usage: g09f_C6r_duhamel.py OUTDIR RUN_JSON [--cx 0.3 --cy -0.2]
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import g09f_C6r as C  # noqa: E402
from hgcp.g09f_aniso import AMesh, Prop, assemble, force_op, injection, lam_cert, project_trig, sigma_cert  # noqa: E402
from hgcp.g09f_tensor import force_G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("run_json")
    ap.add_argument("--cx", type=float, default=0.3)
    ap.add_argument("--cy", type=float, default=-0.2)
    a = ap.parse_args()
    R = json.loads(pathlib.Path(a.run_json).read_text())
    C.CENTER = (a.cx, a.cy)
    F = np.asarray(R["F"], float)
    G = force_G(F, C.A)
    tau = R["tau"]
    N0, p0 = R["base"]["N0"], R["base"]["p0"]
    ref = C.reference(F)
    m0 = AMesh.uniform(C.LB, N0, N0, p0, p0, 2, 2)
    L0 = force_op(assemble(m0), G)
    lam0 = lam_cert(sigma_cert(m0), F, C.A)[0]
    v = project_trig(m0, ref.U0, C.NREF, C.X0)[0].ravel()
    traj = {0.0: v, 0.5: Prop(L0, lam0, 0.5 * tau)(v), 1.0: Prop(L0, lam0, tau)(v)}
    L0w = {s: (L0 @ w) for s, w in traj.items()}
    out = {"force": R["force"], "centre": [a.cx, a.cy], "theta": {}}
    for th, tr in R["theta"].items():
        rows = {}
        for act, cand in tr["cands"].items():
            ma = m0.refine({k: C.ACT[act] for k in tr["flagged_cells"]})
            La = force_op(assemble(ma), G)
            J = injection(m0, ma)
            nD = {s: float(np.linalg.norm(La @ C.apply4(J, w.reshape(4, -1)).ravel()
                                          - C.apply4(J, L0w[s].reshape(4, -1)).ravel())) for s, w in traj.items()}
            dS = tau / 6.0 * (nD[0.0] + 4.0 * nD[0.5] + nD[1.0])
            E2 = cand["two_level_E"]
            r = tr["summary"]["rows"][act]
            rows[act] = {"g_recomputed_rel_dev": abs(nD[0.0] - cand["g"]) / cand["g"],
                         "Delta_first": tau * nD[0.0], "Delta_mid": tau * nD[0.5], "Delta_end": tau * nD[1.0],
                         "Delta_simpson": dS, "E2": E2, "E2_over_first": E2 / (tau * nD[0.0]), "E2_over_simpson": E2 / dS,
                         "dC_pred": r["dC_pred"], "dt_meas": r["dt_meas"], "dt_resolved": r["dt_resolved"],
                         "red_own": r["red_own"], "red_inj": r["red_inj"],
                         "score_first": (tau * nD[0.0]) ** 2 / r["dC_pred"], "score_simpson": dS ** 2 / r["dC_pred"],
                         "inj_per_pred_cost": r["red_inj"] / r["dC_pred"], "own_per_pred_cost": r["red_own"] / r["dC_pred"]}
        best = lambda key: max(rows, key=lambda k: rows[k][key])  # noqa: E731
        s = tr["summary"]
        out["theta"][th] = {"rows": rows, "best_score_first": best("score_first"), "best_score_simpson": best("score_simpson"),
                            "best_inj_per_pred_cost": best("inj_per_pred_cost"), "best_own_per_pred_cost": best("own_per_pred_cost"),
                            "best_inj_per_s": s["best_benefit_inj_per_s"], "best_own_per_s": s["best_benefit_own_per_s"],
                            "screen": s["screen"]}
        o = out["theta"][th]
        print(R["force"], th, "first->", o["best_score_first"], "simpson->", o["best_score_simpson"], "| emp inj/C", o["best_inj_per_pred_cost"],
              "own/C", o["best_own_per_pred_cost"], "inj/s", o["best_inj_per_s"], "own/s", o["best_own_per_s"], "| screen", o["screen"],
              {k: "E2/first %.2f E2/S %.2f" % (x["E2_over_first"], x["E2_over_simpson"]) for k, x in rows.items()}, flush=True)
    out["max_g_recomputed_rel_dev"] = max(x["g_recomputed_rel_dev"] for t in out["theta"].values() for x in t["rows"].values())
    pathlib.Path(a.outdir, f"g09f_C6r_duhamel_{R['force']}.json").write_text(json.dumps(out, indent=1, default=float))
    print("g recomputed vs recorded: max rel dev %.1e" % out["max_g_recomputed_rel_dev"])


if __name__ == "__main__":
    main()
