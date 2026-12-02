"""G13-2D-CI re-pilot (registration Amendment A2; cloud development run, disclosed, not evidence).  Six sets b_w = 2,
(omega_y/omega_x, eps) in the registered order; P1-P3 from QM (as g13ci_pilot); P4 (4-D Strang QCLE at Gc = 64x32x48x32 and
Gf = 96x40x64x40 on the A1 box: |O(Gf) - O(Gc)| <= 5e-3 at t_k for p2, Re/Im rho12, p_up, and Gf boundary sentinels <= 1e-4) for the
sets passing P1-P3, in order, stopping at the first pass.  Usage: python -B -m reviewer_pipeline.g13ci_pilot2 OUTDIR"""
import json, sys, time
from pathlib import Path
import numpy as np
from .g13ci_model import CIParams
from .g13ci_qm import run_qm
from .g13ci_qcle import run_qcle
from .g13ci_pilot import box, criteria

SETS = [(0.5, 1.5), (0.5, 2.5), (0.5, 4.0), (1.0, 1.5), (1.0, 2.5), (1.0, 4.0)]
GC, GF = (64, 32, 48, 32), (96, 40, 64, 40)


def p4(p, T, bx, out, tag, workers=2):
    res = {}
    for name, n in (("Gc", GC), ("Gf", GF)):
        t0 = time.time()
        r = run_qcle(p, (-bx["x"], bx["x"]), n[0], (-bx["y"], bx["y"]), n[1], (-bx["Px"], bx["Px"]), n[2], (-bx["Py"], bx["Py"]), n[3], 1.0, T, 100, workers)
        res[name] = {k: v.tolist() for k, v in r.items()}; res[name + "_wall_s"] = time.time() - t0
        json.dump(res, open(out / f"p4_{tag}.json", "w"))
        print(f"    {tag} {name} {n}: {time.time() - t0:.0f} s, sentinels " + " ".join(f"{k} {np.max(r[k]):.1e}" for k in ("bx", "by", "bPx", "bPy")), flush=True)
    t = np.array(res["Gf"]["t"]); ii = [int(np.argmin(np.abs(t - k * T / 10))) for k in range(1, 11)]
    d = {o: float(np.max(np.abs(np.array(res["Gf"][o])[ii] - np.array(res["Gc"][o])[ii]))) for o in ("p2", "re", "im", "up")}
    s = {k: float(np.max(res["Gf"][k])) for k in ("bx", "by", "bPx", "bPy")}
    return {"grid_change": d, "sentinels_Gf": s, "P4a": max(d.values()) <= 5e-3, "P4b": max(s.values()) <= 1e-4,
            "P4": max(d.values()) <= 5e-3 and max(s.values()) <= 1e-4}


def main(outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True); recs = []
    for i, (ry, eps) in enumerate(SETS):
        t0 = time.time(); p = CIParams("DW", bw=2.0, eps=eps, ry=ry); orb = p.orbit(); T = p.run_length(); bx = box(p)
        boxes = ((-bx["x"], bx["x"]), bx["Px"], bx["y"], bx["Py"])
        r = run_qm(p, (-3 * p.a, 3 * p.a), 256, (-10 * p.sig_y, 10 * p.sig_y), 128, 0.25, T, int(T / 5), workers=2, boxes=boxes)
        c = criteria(p, r, orb, T)
        recs.append({"set": i, "ry": ry, "eps": eps, "params": p.as_dict(), "T_cl": orb["T_cl"], "T": T, "box": bx, "criteria": c,
                     "series": {k: r[k].tolist() for k in r}})
        print(f"set {i} ry {ry} eps {eps}: T {T:.0f} P1 {c['n_P1']} ({[round(w['dp_up'], 3) for w in c['windows']]}) P2 {c['dy12_max_over_sigy']:.2f} "
              f"P3 {max(c['out_max'].values()):.1e} -> P1-P3 {c['admissible']}; box x {bx['x']:.3f} Px {bx['Px']:.1f} y {bx['y']:.3f} Py {bx['Py']:.1f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    json.dump({"amendment": "A2", "sets": recs}, open(out / "pilot2_qm.json", "w"))
    pick = None
    for rec in recs:
        if not rec["criteria"]["admissible"]: continue
        p = CIParams("DW", bw=2.0, eps=rec["eps"], ry=rec["ry"]); r4 = p4(p, rec["T"], rec["box"], out, f"set{rec['set']}")
        rec["P4"] = r4; json.dump({"amendment": "A2", "sets": recs}, open(out / "pilot2_qm.json", "w"))
        print(f"set {rec['set']}: P4 grid change {r4['grid_change']} sentinels {r4['sentinels_Gf']} -> P4 {r4['P4']}", flush=True)
        if r4["P4"]: pick = rec["set"]; break
    json.dump({"amendment": "A2", "sets": recs, "selected": pick}, open(out / "pilot2_qm.json", "w"))
    print("selected set:", pick, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
