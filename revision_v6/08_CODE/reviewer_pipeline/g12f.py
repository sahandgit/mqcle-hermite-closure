"""G12-F (registration 02_ALGORITHMS/G12F_REGISTRATION.md): confirmatory resolution run for the unresolved primary PF-CCT
population cells.  CCT = P_ref + mean correction: P_ref from independent forward-only PF-PBME units (kind R), the correction
from PF-CCT units of the primary shell n1* = 3/2 (kind D, groups), h/h2 refinement (kind Dref).  Fresh random streams."""
import collections, hashlib, inspect, json, math, sys, time
from pathlib import Path
import numpy as np
from . import seeds, pf
from .models import Tully
from .g12a import rhs_lean
from .g12e import tail, classify, _q, R95, EPS
from .production import References, A_FWD, B_BWD, NUMERIC as NUMERIC_G12D
from .util import save_unit, load_unit, peak_rss_mb, choose_h
N1S = 1.5; OUT_R, OUT_D = 5, 6; CAL = 2.5; FWD_COST = 1.0e-6; MEM_REF = (0.388, 360 * 6001); RBON5 = math.sqrt(-2 * math.log(0.05 / 5))
def registry(sc):
    ms = int(sc.get("master_seed", 20261116)); U = []; G = sc["D"]["groups"]
    for gi, g in enumerate(G):
        i = seeds.P0_LIST.index(g["P0"]); T = [float(t) for t in g["times"]]; h = choose_h(T, 1.0)
        for b in range(int(g["units"])):
            U.append({"uid": f"D{g['name']}_P{g['P0']}_b{b:03d}", "kind": "D", "group": g["name"], "P0": g["P0"], "times": T, "h": h, "B": int(g["B"]), "batch": b,
                      "master_seed": ms, "spawn_key": list(seeds.key("tully", i, OUT_D, b, gi))})
        U.append({"uid": f"D{g['name']}_P{g['P0']}_refine", "kind": "Dref", "group": g["name"], "P0": g["P0"], "times": T, "h": h, "B": int(sc["D"]["n_ref"]), "batch": 0,
                  "master_seed": ms, "spawn_key": list(seeds.key("tully", i, OUT_D, 0, 100 + gi))})
    for P0 in sc["R"]["P0"]:
        i = seeds.P0_LIST.index(P0); T = sorted({float(t) for g in G if g["P0"] == P0 for t in g["times"]})
        for b in range(int(sc["R"]["units"])):
            U.append({"uid": f"R_P{P0}_b{b:03d}", "kind": "R", "P0": P0, "times": T, "B": int(sc["R"]["N_per_unit"]), "batch": b, "master_seed": ms,
                      "spawn_key": list(seeds.key("tully", i, OUT_R, b, 0))})
    return U
def est_seconds(u):
    if u["kind"] == "R": return FWD_COST * u["B"] * max(u["times"])
    return CAL * (1.0 if u["kind"] == "D" else 3.0) * u["B"] * (A_FWD * max(u["times"]) + B_BWD * sum(u["times"]))
def unit_gb(u):
    """Measured-peak model (G12-E: 388 MB for 360 columns x 6,001 steps) with a 1.3 safety factor."""
    if u["kind"] == "R": return 0.1 + u["B"] * 6 * 8 * 12 / 2 ** 30
    hh = u["h"] / (1.0 if u["kind"] == "D" else 2.0); steps = int(round(max(u["times"]) / hh)) + 1
    return 0.1 + 1.3 * MEM_REF[0] * u["B"] * steps / MEM_REF[1]
def _gen(u): return seeds.generator(u["spawn_key"], u["master_seed"])
def _unit_d(u):
    m = Tully(); B = int(u["B"]); T = [float(t) for t in u["times"]]; R, P, th = pf.draw(_gen(u), B, u["P0"]); x0 = pf.ring(N1S, R, P, th); nc = pf.norm(N1S)
    st = lambda r, k: np.stack([r[t][k] / nc for t in T])
    if u["kind"] == "D":
        r = pf.run_batch_pf(m, x0, T, u["h"]); return {"times": np.array(T), "O": st(r, 0), "dO": st(r, 1)}
    a = pf.run_batch_pf(m, x0, T, u["h"]); b = pf.run_batch_pf(m, x0, T, u["h"] / 2)
    return {"times": np.array(T), "O_h": st(a, 0), "dO_h": st(a, 1), "O_h2": st(b, 0), "dO_h2": st(b, 1)}
def _unit_r(u):
    """Forward-only PF-PBME (rhs_lean = trajectories.rhs for Tully; RK4, two half steps per unit interval, as forward() at h = 1)."""
    m = Tully(); N = int(u["B"]); T = [float(t) for t in u["times"]]; R, P, th = pf.draw(_gen(u), N, u["P0"]); x = pf.ring(N1S, R, P, th)
    def step(y, hh):
        k1 = rhs_lean(m, y); k2 = rhs_lean(m, y + hh / 2 * k1); k3 = rhs_lean(m, y + hh / 2 * k2); k4 = rhs_lean(m, y + hh * k3)
        return y + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    ks = {int(round(t)): j for j, t in enumerate(T)}; p2 = np.empty((len(T), N))
    for s in range(1, max(ks) + 1):
        x = step(step(x, 0.5), 0.5)
        if s in ks: p2[ks[s]] = ((x[0] - x[3]) / 2 - 0.25) / pf.norm(N1S)
    return {"times": np.array(T), "p2": p2}
def run_unit(u, out):
    t0 = time.time(); arr = _unit_r(u) if u["kind"] == "R" else _unit_d(u); fin = bool(all(np.isfinite(v).all() for v in arr.values()))
    meta = dict(u, finite=fin, code_fingerprint=code_fingerprint(), rng=seeds.describe(u["spawn_key"], u["master_seed"]), platform=sys.platform, python=sys.version.split()[0],
                numpy=np.__version__, seconds=round(time.time() - t0, 2), peak_rss_mb=peak_rss_mb(), representation="PF ring n1* = 3/2, n2 = 1/4, projected observables",
                integrator="RK4 (two half steps per interval)" + ("" if u["kind"] == "R" else " + adjoint RK4; composite Simpson"))
    save_unit(out, u["uid"], arr, meta)
    return {"uid": u["uid"], "status": "done" if fin else "nonfinite", "seconds": meta["seconds"], "peak_rss_mb": meta["peak_rss_mb"]}
def code_fingerprint():
    d = Path(__file__).parent; h = hashlib.sha256()
    for f in sorted(set(NUMERIC_G12D) | {"pf.py", "g12a.py"}): h.update(f.encode()); h.update((d / f).read_bytes())
    for fn in (run_unit, _unit_d, _unit_r, registry): h.update(inspect.getsource(fn).encode())
    return h.hexdigest()[:16]
def label(eP, eC, S, uQ, r, Db, sD, tail_ok):
    """Registration D.3: X if the tail certificate fails; I/W/E (G12-E geometry); then N if |mean correction| + r s <= eps; else U."""
    if not tail_ok: return "X"
    lab = classify((eP, eC), S, uQ, r)
    return "N" if lab == "U" and abs(Db) + r * sD <= EPS else lab
def analyze(sc, d, root):
    d = Path(d); U = registry(sc); refs = References((root / sc["paths"]["raw_references"]).resolve())
    got = {u["uid"]: load_unit(d, u["uid"]) for u in U}; done = {k: v for k, v in got.items() if v is not None}
    inf = {"units_complete": len(done), "units_registered": len(U), "missing": [k for k, v in got.items() if v is None],
           "nonfinite": [k for k, v in done.items() if not v[0]["finite"]], "fingerprints": dict(collections.Counter(v[0]["code_fingerprint"] for v in done.values())),
           "platforms": dict(collections.Counter(v[0]["platform"] for v in done.values())), "trace_violations": 0}
    P = {}
    for P0 in sc["R"]["P0"]:
        rs = [done[u["uid"]][1] for u in U if u["kind"] == "R" and u["P0"] == P0 and u["uid"] in done]
        if rs:
            A = np.concatenate([a["p2"] for a in rs], 1)
            for j, t in enumerate(rs[0]["times"]):
                x = A[j]; P[(P0, float(t))] = {"mean": float(x.mean()), "se": float(x.std(ddof=1) / math.sqrt(x.size)), "N": int(x.size), "sd": float(x.std(ddof=1))}
    try: g12e = {(c["P0"], c["t"]): c for c in json.loads((root / sc["paths"]["g12e_results"]).read_text())["E_cells"] if c["primary"] and c["obs"] == "p2"}
    except Exception: g12e = {}
    cells, refine = [], []
    for g in sc["D"]["groups"]:
        ds = [done[u["uid"]][1] for u in U if u["kind"] == "D" and u["group"] == g["name"] and u["uid"] in done]
        if not ds: continue
        O = np.concatenate([a["O"] for a in ds], 2); dO = np.concatenate([a["dO"] for a in ds], 2); inf["trace_violations"] += int(np.sum(dO[:, 4, :] != 0.0))
        for j, t in enumerate(ds[0]["times"]):
            t = float(t); x = dO[j, 1]; N = x.size; Db = float(x.mean()); sD = float(x.std(ddof=1) / math.sqrt(N)); po = O[j, 1]; Q, uQ, how = _q(refs, g["P0"], "p2", t)
            ref = P.get((g["P0"], t)); tl = tail(x); e = g12e.get((g["P0"], t), {})
            row = {"P0": g["P0"], "t": t, "group": g["name"], "N_delta": N, "delta": Db, "delta_se": sD, "delta_sd": float(x.std(ddof=1)), "tail": tl, "qcle": Q, "u_Q": uQ,
                   "pbme_paired": float(po.mean()), "pbme_paired_se": float(po.std(ddof=1) / math.sqrt(N)), "pbme_ref": ref,
                   "g12e": {"label95": e.get("label95"), "eP": e.get("eP"), "eC": e.get("eC"), "cct_se": e.get("cct_se")}}
            if ref and Q is not None and uQ is not None:
                sP = ref["se"]; eP = ref["mean"] - Q; eC = eP + Db; S = [[sP * sP, sP * sP], [sP * sP, sP * sP + sD * sD]]
                row.update(eP=eP, eC=eC, cct=ref["mean"] + Db, cct_se=math.sqrt(sP * sP + sD * sD), label95=label(eP, eC, S, uQ, R95, Db, sD, tl["pass"]),
                           label_bonf=label(eP, eC, S, uQ, RBON5, Db, sD, tl["pass"]), consistency_z=(row["pbme_paired"] - ref["mean"]) / math.sqrt(row["pbme_paired_se"] ** 2 + sP * sP))
            cells.append(row)
        for u in [u for u in U if u["kind"] == "Dref" and u["group"] == g["name"] and u["uid"] in done]:
            A = done[u["uid"]][1]
            for j, t in enumerate(A["times"]):
                md = float(np.mean(A["dO_h"][j, 1] - A["dO_h2"][j, 1])); mo = float(np.mean(A["O_h"][j, 1] - A["O_h2"][j, 1]))
                sD = next((c["delta_se"] for c in cells if c["P0"] == g["P0"] and c["t"] == float(t)), 0.0); thr = max(1e-4, 0.25 * sD)
                refine.append({"P0": g["P0"], "t": float(t), "group": g["name"], "mean_dO_h_minus_h2": md, "mean_O_h_minus_h2": mo, "threshold": thr, "pass": bool(abs(md) <= thr and abs(mo) <= thr)})
    inf["pass"] = bool(not inf["missing"] and not inf["nonfinite"] and len(inf["fingerprints"]) <= 1 and inf["trace_violations"] == 0)
    res = {"mode": sc.get("mode", "production"), "registration": "02_ALGORITHMS/G12F_REGISTRATION.md", "non_inferential": sc.get("mode") == "smoke", "infrastructure": inf,
           "pbme_reference": [{"P0": k[0], "t": k[1], **v} for k, v in P.items()], "cells": cells, "refine": refine}
    lab = [c.get("label95") for c in cells]; cons = all(abs(c.get("consistency_z", 0.0)) <= 3 for c in cells); rp = all(r["pass"] for r in refine)
    res["interpretation"] = {"resolved": sum(l in ("I", "W", "E", "N") for l in lab), "cells": len(cells), "labels": {f"P{c['P0']} t={c['t']:g}": c.get("label95") for c in cells},
                             "consistency_pass": cons, "refine_pass": rp, "note": "registration E: I improves, E within 0.005, N correction negligible, W regression, U unresolved"}
    return res
