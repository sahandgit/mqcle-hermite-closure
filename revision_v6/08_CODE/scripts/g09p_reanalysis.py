#!/usr/bin/env python3
"""Amendment 8 (S20261116-01): post-registered re-analysis of P1 (Taylor test) and P4 (orders).
Usage: g09p_reanalysis.py RUN_DIR [COEF_RUN_ID ...]   (no coefficient runs = stage 1)"""
import glob, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; RUNS = ROOT / "runs"; P = "S20261115-04_G09P_"; O = "S20261115-03_G09O_"
NM = ['Sz*1', 'Sx*1', 'Sy*1', 'psi0*1', 'Sz*R', 'psi0*R', 'Sz*cosP', 'Sz*sinP', 'psi0*cosP', 'psi0*sinP', 'psi4*P2']
TT = (0.003125, 0.0125); T4 = [0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2, 0.4]
jl = lambda p: json.loads(Path(p).read_text())
def coefs(model, extra):
    src = {"A": f"{P}P1g_A_r2/g09p_p1g_A.json", "B": f"{P}P1g_B/g09p_p1g_B.json", "NL": f"{P}P1g_NL/g09p_p1g_NL.json"}[model]
    d = jl(RUNS / src)["obs"]; out = {}
    for k in NM:
        c = {int(n): v for n, v in d[k]["pbme"].items()}; dd = {int(n): v for n, v in d[k]["cct"].items()}
        if (model, k) in extra: c.update(extra[(model, k)]["pbme"]); dd.update(extra[(model, k)]["cct"])
        out[k] = {"PBME": c, "CCT": dd, "corr": {n: c.get(n, 0.0) - dd.get(n, 0.0) for n in set(c) | set(dd)}}
    return out
def t5(co, t): return sum(v * t**n for n, v in co.items() if n <= 5)
def r6(co, t):
    if 6 not in co or 7 not in co: return None
    rho = abs(co[7] / co[6]) if co[6] != 0 else 0.0
    return float("inf") if rho * t >= 1 else abs(co[6]) * t**6 + abs(co[7]) * t**7 / (1 - rho * t)
def datasets():
    T = jl(RUNS / f"{P}TABLES_r2/g09p_tables.json"); E, U = T["E_table"], T["U_table"]; ds = {}
    for m in "AB":
        for t in TT:
            eP, eC, uP, uC = (np.array(X[f"{m}|{q}|{t}"]) for X, q in ((E, "PBME"), (E, "CCT"), (U, "PBME"), (U, "CCT")))
            ds[(f"{m}-F2", t)] = {"PBME": (eP, uP), "CCT": (eC, uC), "corr": (eP - eC, uP + uC)}
    R = jl(RUNS / f"{P}REF_A/g09p_refs_A_n128.json"); S = {}; fs = glob.glob(str(RUNS / f"{O}A_p*of7/g09o_run_*.json"))
    assert len(fs) == 7
    for f in fs:
        for t, v in jl(f)["sums"].items():
            a = S.setdefault(float(t), {k: np.zeros(11) for k in ("S0", "S1")})
            for k in ("S0", "S1"): a[k] += np.array(v[k])
    for t in TT:
        ref = np.array([R["quantum"][k][int(np.argmin(np.abs(np.array(R["times"]) - t)))] for k in NM])
        eP, eC = ref - S[t]["S0"], ref - S[t]["S1"]; (fP, gP), (fC, gC) = ds[("A-F2", t)]["PBME"], ds[("A-F2", t)]["CCT"]
        uP, uC = np.abs(eP - fP) + gP, np.abs(eC - fC) + gC
        ds[("A-L1", t)] = {"PBME": (eP, uP), "CCT": (eC, uC), "corr": (eP - eC, uP + uC)}
    for t in TT:
        eP, eC = np.array(T["P4"]["E"][f"PBME|{t}"]), np.array(T["P4"]["E"][f"CCT|{t}"]); uP, uC = np.array(T["P4"]["U"][f"PBME|{t}"]), np.array(T["P4"]["U"][f"CCT|{t}"])
        ds[("NL-F2", t)] = {"PBME": (eP, uP), "CCT": (eC, uC), "corr": (eP - eC, uP + uC)}
    return ds, T
def main():
    rd, extra = Path(sys.argv[1]), {}
    for r in sys.argv[2:]:
        for f in glob.glob(str(RUNS / r / "g09p_coef67_*.json")):
            d = jl(f); extra[(d["model"], d["obs"])] = {"pbme": {int(n): v for n, v in d["pbme"].items()}, "cct": {int(n): v for n, v in d["cct"].items()}}
    ds, T = datasets(); CO = {m: coefs(m, extra) for m in ("A", "B", "NL")}; rows, flags = [], set()
    for (name, t), d in ds.items():
        m = name.split("-")[0]
        for q in ("PBME", "CCT", "corr"):
            X, U = d[q]
            for i, k in enumerate(NM):
                co = CO[m][k][q]; D = abs(X[i] - t5(co, t)); R = r6(co, t)
                if D > U[i]: flags.add((m, k))
                rows.append({"set": name, "t": t, "obs": k, "q": q, "X": float(X[i]), "T5": t5(co, t), "D": float(D), "U": float(U[i]), "R6": R,
                             "pass": bool(D <= U[i] + (R or 0.0)), "pending": bool(D > U[i] and R is None)})
    P4, orders = T["P4"], {}
    for meth in ("PBME", "CCT"):
        for i, k in enumerate(NM):
            co = CO["NL"][k][meth]; nmax = max(co); ns = sorted(n for n, v in co.items() if abs(v) > 1e-12)
            E = [P4["E"][f"{meth}|{t}"][i] for t in T4]; U = [P4["U"][f"{meth}|{t}"][i] for t in T4]
            res = [abs(e) >= 10 * u and abs(e) >= 1e-12 for e, u in zip(E, U)]
            if ns:
                n0 = ns[0]; hi = [n for n in co if n > n0]
                W = [bool(hi) and t <= 0.1 and sum(abs(co[n]) * t**(n - n0) for n in hi) <= 0.1 * abs(co[n0]) for t in T4]
            else: n0, W = None, [t <= 0.1 for t in T4]
            ok = [W[j] and res[j] for j in range(len(T4))]; j0 = next((j for j in range(len(T4) - 2) if all(ok[j:j + 3])), None)
            sl = None if j0 is None else float(np.polyfit(np.log(T4[j0:j0 + 3]), np.log(np.abs(E[j0:j0 + 3])), 1)[0])
            v = (sl is None or abs(sl - n0) <= 0.15) if n0 is not None else (sl is None or sl >= nmax + 0.85)
            orders[f"{meth}|{k}"] = {"n0": n0 if n0 is not None else f">={nmax + 1}", "W": [t for t, w in zip(T4, W) if w], "slope": sl,
                                     "from_t": None if j0 is None else T4[j0], "pass": bool(v)}
    sets = {s: [r for r in rows if r["set"].startswith(s)] for s in ("A-L1", "A-F2", "B-F2", "NL-F2")}
    out = {"flags": sorted(f"{m}|{k}" for m, k in flags), "rows": rows, "orders": orders,
           "summary": {s: {"n": len(v), "pass": sum(r["pass"] for r in v), "pending": sum(r["pending"] for r in v),
                           "fail": [f"{r['t']}|{r['obs']}|{r['q']}" for r in v if not r["pass"] and not r["pending"]]} for s, v in sets.items()},
           "P1_revised": all(r["pass"] for s in ("A-L1", "A-F2", "B-F2") for r in sets[s]), "P4_revised_taylor": all(r["pass"] for r in sets["NL-F2"]),
           "P4_revised_orders": all(v["pass"] for v in orders.values()), "coef_runs": sys.argv[2:]}
    (rd / "g09p_reanalysis.json").write_text(json.dumps(out, default=float) + "\n")
    print(json.dumps({k: out[k] for k in ("flags", "summary", "P1_revised", "P4_revised_taylor", "P4_revised_orders")}))
if __name__ == "__main__": main()
