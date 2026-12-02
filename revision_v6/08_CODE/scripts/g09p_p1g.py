#!/usr/bin/env python3
"""G09-P P1g: exact short-time Taylor coefficients of E_PBME (orders 1-5) and E_CCT (orders 2-5) by word expansion,
<O, w rho0> = <w^dagger O, rho0>, with the reduced operators validated in P1h.  For partition A the Taylor polynomials are
compared with the signed VM errors of G09-O run A.  Usage: g09p_p1g.py RUN_DIR MODEL OBS_INDICES(comma) [TAG]"""
import glob, json, math, sys, time
from pathlib import Path
import mpmath as mp, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from g09p_sym import OBS, Ops, expect, obs
ROOT = Path(__file__).resolve().parents[2]
def coefficients(ops, O, nmax=5):
    c = {n: mp.mpf(0) for n in range(1, nmax + 1)}; d = {n: mp.mpf(0) for n in range(2, nmax + 1)}
    frontier, nchain = [("", O)], 0
    for n in range(1, nmax + 1):
        new = []
        for w, F in frontier:
            for L in "AC":
                G = ops.Ad(F) if L == "A" else ops.Cd(F)
                if G == 0: continue
                ww = w + L; nC = ww.count("C"); new.append((ww, G))
                if nC >= 1:
                    val = mp.re(expect(G)); nchain += 1
                    c[n] += val / math.factorial(n)
                    if nC >= 2: d[n] += val / math.factorial(n)
        frontier = new
    return c, d, nchain
def measured_A():
    q = json.loads((ROOT / "runs/S20261115-03_G09O_O1/g09o_refs.json").read_text()); qt = np.array(q["times"])
    J = [json.loads(Path(glob.glob(str(ROOT / f"runs/S20261115-03_G09O_A_p{i}of7/g09o_run_*.json"))[0]).read_text()) for i in range(7)]
    L2 = json.loads(Path(glob.glob(str(ROOT / "runs/S20261115-03_G09O_L2A/g09o_run_*.json"))[0]).read_text())
    names, out = J[0]["observables"], {}
    for t in ("0.003125", "0.0125"):
        S0 = np.sum([j["sums"][t]["S0"] for j in J], 0); S1 = np.sum([j["sums"][t]["S1"] for j in J], 0)
        for i, k in enumerate(names):
            ex = q["quantum"][k][int(np.argmin(abs(qt - float(t))))]
            out[(k, t)] = (ex - S0[i], ex - S1[i], abs(S0[i] - L2["sums"][t]["S0"][i]))
    return out
def main():
    rd, kind, idx = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]; tag = sys.argv[4] if len(sys.argv) > 4 else ""
    t0 = time.time(); ops = Ops(kind); res = {}; meas = measured_A() if kind == "A" else None
    for i in idx:
        k = OBS[i]; c, d, nch = coefficients(ops, obs(k))
        row = {"pbme": {n: float(v) for n, v in c.items()}, "cct": {n: float(v) for n, v in d.items()}, "chains": nch}
        if meas is not None:
            for t in (0.003125, 0.0125):
                tp = sum(float(c[n]) * t**n for n in c); tc = sum(float(d[n]) * t**n for n in d)
                mp_, mc, U1 = meas[(k, str(t))]; dm, dt_ = mp_ - mc, tp - tc
                rd_ = lambda a, b, ok: abs(a - b) / abs(a) if ok else None
                row[f"t{t}"] = {"pbme_meas": mp_, "pbme_taylor": tp, "cct_meas": mc, "cct_taylor": tc, "U1": U1,
                                "corr_meas": dm, "corr_taylor": dt_, "corr_reldev": rd_(dm, dt_, abs(dm) >= 1e-12),
                                "pbme_reldev_resolved": rd_(mp_, tp, abs(mp_) >= 10 * U1 and abs(mp_) >= 1e-12),
                                "cct_reldev_resolved": rd_(mc, tc, abs(mc) >= 10 * U1 and abs(mc) >= 1e-12),
                                "orig_rule_pbme": rd_(mp_, tp, abs(mp_) >= 1e-12), "orig_rule_cct": rd_(mc, tc, abs(mc) >= 1e-12)}
        res[k] = row
    out = {"model": kind, "obs": res, "seconds": round(time.time() - t0, 1)}
    if meas is not None:
        allv = lambda key: [v[f"t{t}"][key] for v in res.values() for t in (0.003125, 0.0125) if v[f"t{t}"][key] is not None]
        out["amended_rule_max_reldev"] = max(allv("corr_reldev") + allv("pbme_reldev_resolved") + allv("cct_reldev_resolved"))
        out["original_rule_max_reldev"] = max(allv("orig_rule_pbme") + allv("orig_rule_cct"))
        out["P1g_amended_PASS"] = bool(out["amended_rule_max_reldev"] <= 1e-3); out["P1g_original_rule_PASS"] = bool(out["original_rule_max_reldev"] <= 1e-3)
    Path(rd, f"g09p_p1g_{kind}{tag}.json").write_text(json.dumps(out, indent=1) + "\n")
    brief = {k: {"c1": v["pbme"][1], "c2": v["pbme"][2], "d2": v["cct"][2], "d3": v["cct"][3],
                 } for k, v in res.items()}
    print(json.dumps({"model": kind, "seconds": out["seconds"], **{k: out[k] for k in out if k.startswith(("amended", "original", "P1g"))}}))
if __name__ == "__main__": main()
