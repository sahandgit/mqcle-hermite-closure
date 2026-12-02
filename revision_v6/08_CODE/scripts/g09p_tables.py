#!/usr/bin/env python3
"""G09-P integrated analysis: P2c, P3 (U, resolution, comparisons, orders), supplementary P1g, P4, P5, figures.
Reads only registered run outputs.  Usage: g09p_tables.py RUN_DIR"""
import glob, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from hgcp.g09o_cct import OBS_NAMES
ROOT = Path(__file__).resolve().parents[2]; RUNS = ROOT / "runs"; P = "S20261115-04_G09P_"; O = "S20261115-03_G09O_"
T8 = [0.003125, 0.0125, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]; TS, TL = T8[:6], T8[6:]
T4 = [0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2, 0.4]
NM = list(OBS_NAMES); PHYS = [i for i, k in enumerate(NM) if not k.startswith(("psi0*1", "psi4"))]; NO = len(NM)
MOM = [NM.index(k) for k in ("Sz*cosP", "Sz*sinP", "psi0*cosP", "psi0*sinP")]; POS = [NM.index(k) for k in ("Sz*R", "psi0*R")]
jl = lambda p: json.loads(Path(p).read_text())
def parts(pat, n):
    fs = sorted(glob.glob(str(RUNS / pat)))
    if len(fs) != n: raise SystemExit(f"incomplete {pat}: {len(fs)}/{n}")
    acc = {}
    for f in fs:
        for t, v in jl(f)["sums"].items():
            a = acc.setdefault(float(t), {k: np.zeros(NO) for k in v})
            for k in v: a[k] += np.array(v[k])
    return acc, fs
def cmpr(EX, UX, EY, UY):
    d = abs(EX) - abs(EY)
    return ("improvement" if d > 0 else "reversal") if UX + UY <= 0.1 * abs(d) else "unresolved"
def lead(c, n0):
    for n in sorted(int(k) for k in c):
        if n >= n0 and abs(c[str(n)]) > 1e-12: return n
    return None
def orders(E, U, times):
    ok = [abs(e) >= 10 * u and abs(e) >= 1e-12 for e, u in zip(E, U)]
    for i in range(len(times) - 2):
        if all(ok[i:i + 3]):
            j = i + 3
            while j < len(times) and ok[j] and j < i + 3: j += 1
            return float(np.polyfit(np.log(times[i:i + 3]), np.log(np.abs(E[i:i + 3])), 1)[0]), times[i]
    return None, None
def taylor(co, t, kind):
    return sum(v * t ** int(n) for n, v in co[kind].items())
def fm(x): return "—" if x is None else (f"{x:.2f}" if isinstance(x, float) and abs(x) < 100 else str(x))
def write_md(rd, out):
    L = ["# G09-P generated tables", "", "E = reference − method; U = Δ_q + Δ_t + Δ_x (+ reference); '*' = unresolved (|E| < 10U).", ""]
    L += ["## T1. Partitions A/B: errors at T8 (value ± U)", "", "| obs | t | PBME A | PBME B | CCT A | CCT B |", "|---|---|---|---|---|---|"]
    for i, k in enumerate(NM):
        for t in T8:
            c = []
            for m, meth in (("A", "PBME"), ("B", "PBME"), ("A", "CCT"), ("B", "CCT")):
                e, u = out["E_table"][f"{m}|{meth}|{t}"][i], out["U_table"][f"{m}|{meth}|{t}"][i]
                c.append(f"{e:+.3e} ± {u:.1e}{'' if abs(e) >= 10 * u else '*'}")
            L.append(f"| {k} | {t} | " + " | ".join(c) + " |")
    L += ["", "## T2. Resolved comparisons over the nine physical observables (improvement/reversal/unresolved)", "", "| pair | " + " | ".join(str(t) for t in T8) + " |", "|---" * 9 + "|"]
    for n, d in out["comparisons"].items():
        L.append(f"| {n} | " + " | ".join("{}/{}/{}".format(*[sum(d[str(t)][i] == w for i in PHYS) for w in ("improvement", "reversal", "unresolved")]) for t in T8) + " |")
    L += ["", "## T3. Short-time orders: first three consecutive resolved times (slope) vs leading Taylor order (P1g)", "", "| model | method | obs | slope | from t | Taylor |", "|---|---|---|---|---|---|"]
    for key, v in out["orders"].items():
        m, meth, k = key.split("|"); L.append(f"| {m} | {meth} | {k} | {fm(v['fit'])} | {fm(v['from_t'])} | {fm(v['taylor_lead'])} |")
    if "E" in out.get("P4", {}):
        L += ["", "## T4. Nonlinear model: errors against the converged subsystem-QCLE reference", "", "| obs | t | PBME | CCT | CCT vs PBME |", "|---|---|---|---|---|"]
        for i, k in enumerate(NM):
            for t in T4:
                c = []
                for meth in ("PBME", "CCT"):
                    e, u = out["P4"]["E"][f"{meth}|{t}"][i], out["P4"]["U"][f"{meth}|{t}"][i]; c.append(f"{e:+.3e} ± {u:.1e}{'' if abs(e) >= 10 * u else '*'}")
                L.append(f"| {k} | {t} | {c[0]} | {c[1]} | {out['P4']['improvement'][str(t)][i]} |")
        L += ["", "| method | obs | slope | from t | Taylor |", "|---|---|---|---|---|"]
        for key, v in out["P4"]["orders"].items():
            meth, k = key.split("|"); L.append(f"| {meth} | {k} | {fm(v['fit'])} | {fm(v['from_t'])} | {fm(v['taylor_lead'])} |")
    if "P5c_slopes" in out.get("P5", {}):
        p5 = out["P5"]; L += ["", "## T5. Monte Carlo", "", f"P5a: {json.dumps({k: p5['P5a'][k] for k in ('Z_quad_minus_formula', 'max_abs_z', 'PASS')})}",
                              f"P5b max |z| = {p5['P5b_max_abs_z']:.2f}; P5c slope range = [{p5['P5c_range'][0]:.3f}, {p5['P5c_range'][1]:.3f}]", "",
                              "| set | t | ⟨ΔO⟩ resolved (of 11) | max |⟨ΔO⟩|/s.e. |", "|---|---|---|---|"]
        for key, v in p5["P5d"].items():
            s, t = key.split("|"); L.append(f"| {s} | {t} | {sum(v['resolved'])} | {max(abs(a) / b for a, b in zip(v['corr'], v['se']) if b > 0):.1f} |")
        L += ["", "| model | t | s.e.(CCT)/s.e.(PBME): min | median | max (nine physical) |", "|---|---|---|---|---|"]
        for key, r in p5["P5e_ratio"].items():
            m, t = key.split("|"); rr = np.array(r)[PHYS]; L.append(f"| {m} | {float(t):.4g} | {rr.min():.2f} | {np.median(rr):.2f} | {rr.max():.2f} |")
        L.append(f"\nUseful-variance region (s.e. ratio ≤ 2 for all nine): {p5['useful_region']}")
    (rd / "g09p_tables.md").write_text("\n".join(L) + "\n")
def main():
    rd = Path(sys.argv[1]); out = {}; md = []
    TAY = {m: jl(RUNS / f) ["obs"] for m, f in (("A", f"{P}P1g_A_r2/g09p_p1g_A.json"), ("B", f"{P}P1g_B/g09p_p1g_B.json"), ("NL", f"{P}P1g_NL/g09p_p1g_NL.json"))}
    # ---------- P2c references
    REF = {m: jl(RUNS / f"{P}REF_{m}/g09p_refs_{m}_n128.json") for m in "AB"}; it = lambda r, t: int(np.argmin(np.abs(np.array(r["times"]) - t)))
    ref = {t: np.array([REF["A"]["quantum"][k][it(REF["A"], t)] for k in NM]) for t in T8}
    qAB = max(abs(REF["A"]["qcle"][k][i] - REF["B"]["qcle"][k][i]) for k in NM for i in range(len(T8)))
    out["P2c_ref"] = {"qcle_A_vs_B": qAB, "qcle_vs_quantum": {m: REF[m]["qcle_vs_quantum"] for m in "AB"},
                      "quantum_80_vs_120": {m: REF[m]["quantum_80_vs_120"] for m in "AB"}, "richardson_change": {m: REF[m]["richardson_change"] for m in "AB"},
                      "quantum_A_vs_B": max(abs(REF["A"]["quantum"][k][i] - REF["B"]["quantum"][k][i]) for k in NM for i in range(len(T8)))}
    Uref = max(out["P2c_ref"]["quantum_80_vs_120"].values())
    # ---------- P3: best, second, U
    E, U, V, CMP, files = {}, {}, {}, {}, {}
    for m in "AB":
        cs, f1s = parts(f"{P}CS_F2_{m}_p*of12/g09p_run_*.json", 12); cl, f2s = parts(f"{P}CL_F1L2_{m}_p*of18/g09p_run_*.json", 18)
        c2, f3s = parts(f"{P}CL_F2_{m}_p*of10/g09p_run_*.json", 10)
        if m == "A":
            f1 = {}
            for s in "ABC": f1.update(parts(f"{O}{s}_p*of7/g09o_run_*.json", 7)[0])
        else: f1 = parts(f"{P}CS_F1_B_p*of6/g09p_run_*.json", 6)[0]
        p3a = jl(RUNS / f"{P}P3a_{m}/g09p_p3a_{m}.json")["blocks"]
        for t in T8:
            b, s = (cs[t], f1[t]) if t in TS else (cl[t], c2[t]); blk = p3a["S" if t in TS else "L"]
            for meth, key in (("PBME", "S0"), ("CCT", "S1")):
                dq = np.array(blk["Dq"][str(t)][meth.lower()]); dt = np.array(blk["Dt"][str(t)][meth.lower()]); dx = np.abs(b[key] - s[key])
                V[(m, meth, t)] = b[key]; E[(m, meth, t)] = ref[t] - b[key]; U[(m, meth, t)] = dq + dt + dx + Uref
                out.setdefault("U_parts", {})[f"{m}|{meth}|{t}"] = [float(dq.max()), float(dt.max()), float(dx.max())]
        if m == "A": out["G09O_F1L1_A_blockL"] = {str(t): {meth: (ref[t] - f1[t][k]).tolist() for meth, k in (("PBME", "S0"), ("CCT", "S1"))} for t in TL}
    # P2c: Taylor at 0.003125 (and 0.0125) on best estimates
    sup = []
    for m in "AB":
        for t in (0.003125, 0.0125):
            for i, k in enumerate(NM):
                tp, tc = taylor(TAY[m][k], t, "pbme"), taylor(TAY[m][k], t, "cct")
                for meth, ta in (("PBME", tp), ("CCT", tc)):
                    e, u = E[(m, meth, t)][i], U[(m, meth, t)][i]
                    if abs(e) >= 10 * u and abs(e) >= 1e-12: sup.append([m, t, k, meth, float(e), ta, abs(e - ta) / abs(e)])
                dm = V[(m, "CCT", t)][i] - V[(m, "PBME", t)][i]   # = E_PBME - E_CCT
                if abs(dm) >= 1e-12: sup.append([m, t, k, "corr", float(dm), tp - tc, abs(dm - (tp - tc)) / abs(dm)])
    out["P2c_taylor"] = {"rows": sup, "max_rel_t0.003125": max([r[6] for r in sup if r[1] == 0.003125] or [0]), "max_rel_all": max([r[6] for r in sup] or [0])}
    # comparisons and orders
    pairs = {"CCT_A_vs_PBME_A": (("A", "PBME"), ("A", "CCT")), "CCT_B_vs_PBME_B": (("B", "PBME"), ("B", "CCT")), "CCT_A_vs_PBME_B": (("B", "PBME"), ("A", "CCT")),
             "PBME_B_vs_PBME_A": (("A", "PBME"), ("B", "PBME")), "CCT_B_vs_CCT_A": (("A", "CCT"), ("B", "CCT"))}
    for name, (X, Y) in pairs.items():
        CMP[name] = {t: [cmpr(E[(*X, t)][i], U[(*X, t)][i], E[(*Y, t)][i], U[(*Y, t)][i]) for i in range(NO)] for t in T8}
    out["comparisons"] = {n: {str(t): v for t, v in d.items()} for n, d in CMP.items()}
    res = {f"{m}|{meth}": {str(t): [bool(abs(E[(m, meth, t)][i]) >= 10 * U[(m, meth, t)][i]) for i in range(NO)] for t in T8} for m in "AB" for meth in ("PBME", "CCT")}
    out["resolved"] = res
    ordt = {}
    for m in "AB":
        for meth in ("PBME", "CCT"):
            for i, k in enumerate(NM):
                p, t0 = orders([E[(m, meth, t)][i] for t in T8], [U[(m, meth, t)][i] for t in T8], T8)
                ordt[f"{m}|{meth}|{k}"] = {"fit": p, "from_t": t0, "taylor_lead": lead(TAY[m][k]["pbme" if meth == "PBME" else "cct"], 1 if meth == "PBME" else 2)}
    out["orders"] = ordt
    dec = {}
    for name in ("CCT_B_vs_PBME_B", "CCT_A_vs_PBME_B", "CCT_A_vs_PBME_A"):
        dec[name] = {"improved_of_9": {str(t): sum(CMP[name][t][i] == "improvement" for i in PHYS) for t in (0.1, 0.2, 0.4)},
                     "reversals_t<=0.8": [[t, NM[i]] for t in T8 if t <= 0.8 for i in PHYS if CMP[name][t][i] == "reversal"],
                     "sz_cosP_1.6": CMP[name][1.6][NM.index("Sz*cosP")]}
    out["decision_tallies"] = dec
    out["P3_all_U_finite"] = bool(all(np.all(np.isfinite(u)) for u in U.values()))
    out["P3_momentum_CCT_resolved_0.8_1.6"] = {m: {str(t): [NM[i] for i in MOM if not res[f"{m}|CCT"][str(t)][i]] for t in TL} for m in "AB"}
    # six conclusions helpers
    out["E_table"] = {f"{m}|{meth}|{t}": [float(x) for x in E[(m, meth, t)]] for (m, meth, t) in E}
    out["U_table"] = {f"{m}|{meth}|{t}": [float(x) for x in U[(m, meth, t)]] for (m, meth, t) in U}
    # ---------- P4 (NL)
    try:
        r1, r2 = jl(RUNS / f"{P}REF_NL_n128/g09p_refs_NL_n128.json"), jl(RUNS / f"{P}REF_NL_n160/g09p_refs_NL_n160.json")
        g = {t: np.array([abs(r2["qcle"][k][i] - r1["qcle"][k][i]) for k in NM]) for i, t in enumerate(T4)}
        rf = {t: np.array([r2["qcle"][k][i] for k in NM]) for i, t in enumerate(T4)}
        bN, _ = parts(f"{P}CN_F2_NL_p*of16/g09p_run_*.json", 16); sN, _ = parts(f"{P}CN_F1_NL_p*of8/g09p_run_*.json", 8)
        pa = jl(RUNS / f"{P}P3a_NL/g09p_p3a_NL.json")["blocks"]["S"]; EN, UN = {}, {}
        for t in T4:
            for meth, key in (("PBME", "S0"), ("CCT", "S1")):
                EN[(meth, t)] = rf[t] - bN[t][key]
                UN[(meth, t)] = np.array(pa["Dq"][str(t)][meth.lower()]) + np.array(pa["Dt"][str(t)][meth.lower()]) + np.abs(bN[t][key] - sN[t][key]) + g[t]
        on = {}
        for meth in ("PBME", "CCT"):
            for i, k in enumerate(NM):
                p, t0 = orders([EN[(meth, t)][i] for t in T4], [UN[(meth, t)][i] for t in T4], T4)
                on[f"{meth}|{k}"] = {"fit": p, "from_t": t0, "taylor_lead": lead(TAY["NL"][k]["pbme" if meth == "PBME" else "cct"], 1 if meth == "PBME" else 2)}
        tn = []
        for t in (0.003125, 0.0125):
            for i, k in enumerate(NM):
                tp, tc = taylor(TAY["NL"][k], t, "pbme"), taylor(TAY["NL"][k], t, "cct")
                for meth, ta in (("PBME", tp), ("CCT", tc)):
                    e, u = EN[(meth, t)][i], UN[(meth, t)][i]
                    if abs(e) >= 10 * u and abs(e) >= 1e-12: tn.append([t, k, meth, float(e), ta, abs(e - ta) / abs(e)])
                dm = bN[t]["S1"][i] - bN[t]["S0"][i]   # = E_PBME - E_CCT
                if abs(dm) >= 1e-12: tn.append([t, k, "corr", float(dm), tp - tc, abs(dm - (tp - tc)) / abs(dm)])
        chk = {"grid_max_t<=0.4": float(max(v.max() for v in g.values())), "taylor_max_rel": max([r[5] for r in tn] or [0]),
               "trace_corr_max": float(max(abs(bN[t]["S0"][NM.index("psi0*1")] - bN[t]["S1"][NM.index("psi0*1")]) for t in T4))}
        crit = {}
        for k in ("Sz*cosP", "Sz*sinP", "psi0*cosP", "psi0*sinP"):
            crit[f"PBME|{k}"] = on[f"PBME|{k}"]["fit"] is not None and 0.8 <= on[f"PBME|{k}"]["fit"] <= 1.2
            crit[f"CCT|{k}"] = on[f"CCT|{k}"]["fit"] is None or on[f"CCT|{k}"]["fit"] >= 2.6
        for k in ("Sz*R", "psi0*R"):
            crit[f"PBME|{k}"] = on[f"PBME|{k}"]["fit"] is not None and 1.8 <= on[f"PBME|{k}"]["fit"] <= 2.2
            crit[f"CCT|{k}"] = on[f"CCT|{k}"]["fit"] is None or on[f"CCT|{k}"]["fit"] >= 3.6
        crit["CCT|psi4*P2"] = on["CCT|psi4*P2"]["fit"] is not None and 1.8 <= on["CCT|psi4*P2"]["fit"] <= 2.2
        out["P4"] = {"checks": chk, "orders": on, "criteria": crit, "taylor_rows": tn,
                     "E": {f"{meth}|{t}": EN[(meth, t)].tolist() for (meth, t) in EN}, "U": {f"{meth}|{t}": UN[(meth, t)].tolist() for (meth, t) in UN},
                     "improvement": {str(t): [cmpr(EN[("PBME", t)][i], UN[("PBME", t)][i], EN[("CCT", t)][i], UN[("CCT", t)][i]) for i in range(NO)] for t in T4}}
    except (SystemExit, FileNotFoundError) as e: out["P4"] = {"missing": str(e)}
    # ---------- P5
    def mc(pat, n, N):
        a, _ = parts(pat, n); r = {}
        for t, v in a.items():
            se = lambda S, Q: np.sqrt(np.maximum(Q / N - (S / N)**2, 0) / N)      # mc_nodes weights carry no 1/N
            r[t] = {"S0": v["S0"] / N, "S1": v["S1"] / N, "se0": se(v["S0"], v["Q0"]), "se1": se(v["S1"], v["Q1"]), "d": (v["S1"] - v["S0"]) / N, "sed": se(v["S1"] - v["S0"], v["Qd"])}
        return r
    try:
        p5 = {"P5a": jl(RUNS / f"{P}P5a_r2/g09p_p5a.json")}
        sets = {"A_std": mc(f"{O}MCs_p*of3/g09o_run_mc_*.json", 3, 4000), "A_opt": mc(f"{O}MCo_p*of3/g09o_run_mc_*.json", 3, 4000),
                "B_std": mc(f"{P}MCB_s_p*of10/g09p_run_*.json", 10, 4000), "B_opt": mc(f"{P}MCB_o_p*of10/g09p_run_*.json", 10, 4000)}
        z, pc = {}, {}
        for s, r in sets.items():
            m = s[0]
            for t in (0.4, 1.6):
                for meth, k, kse in (("PBME", "S0", "se0"), ("CCT", "S1", "se1")):
                    z[f"{s}|{meth}|{t}"] = ((r[t][k] - V[(m, meth, t)]) / r[t][kse]).tolist()
                pc[f"{s}|{t}"] = {"corr": r[t]["d"].tolist(), "se": r[t]["sed"].tolist(), "resolved": [bool(abs(a) >= 3 * b) for a, b in zip(r[t]["d"], r[t]["sed"])]}
        p5["P5b_max_abs_z"] = float(max(np.max(np.abs(v)) for v in z.values())); p5["P5b_z"] = z; p5["P5d"] = pc
        slopes = {}
        for s, smp in (("B_std", "MCB_s"), ("B_opt", "MCB_o")):
            fs = sorted(glob.glob(str(RUNS / f"{P}{smp}_p*of10/g09p_run_*.json")), key=lambda f: int(f.split("_p")[-1].split("of")[0]))
            for t in (0.4, 1.6):
                for key, qk in (("S0", "Q0"), ("S1", "Q1")):
                    S = np.cumsum([np.array(jl(f)["sums"][str(t)][key]) for f in fs], 0); Q = np.cumsum([np.array(jl(f)["sums"][str(t)][qk]) for f in fs], 0)
                    Nk = 400 * np.arange(1, 11); mean = S / Nk[:, None]; m2 = Q / Nk[:, None]
                    se = np.sqrt(np.maximum(m2 - mean**2, 0) / Nk[:, None])
                    slopes[f"{s}|{key}|{t}"] = [float(np.polyfit(np.log(Nk), np.log(se[:, i]), 1)[0]) if np.all(se[:, i] > 0) else None for i in range(NO)]
        p5["P5c_slopes"] = slopes; vals = [x for v in slopes.values() for x in v if x is not None]
        p5["P5c_range"] = [min(vals), max(vals)]
        LA, LB = mc(f"{O}L_p*of10/g09o_run_mc_*.json", 10, 2400), mc(f"{P}LB_p*of20/g09p_run_*.json", 20, 2400)
        p5["P5e_ratio"] = {f"{m}|{t}": (L[t]["se1"] / L[t]["se0"]).tolist() for m, L in (("A", LA), ("B", LB)) for t in sorted(L)}
        p5["useful_region"] = {m: [t for t in sorted(L) if all(L[t]["se1"][i] <= 2 * L[t]["se0"][i] for i in PHYS)] for m, L in (("A", LA), ("B", LB))}
        p5["PASS"] = bool(p5["P5a"]["PASS"] and p5["P5b_max_abs_z"] <= 4 and -0.65 <= p5["P5c_range"][0] and p5["P5c_range"][1] <= -0.35)
        out["P5"] = p5
    except (SystemExit, FileNotFoundError) as e: out["P5"] = {"missing": str(e)}
    (rd / "g09p_tables.json").write_text(json.dumps(out, default=float) + "\n"); write_md(rd, out)
    brief = {"P2c_ref": out["P2c_ref"], "P2c_taylor_max_rel": [out["P2c_taylor"]["max_rel_t0.003125"], out["P2c_taylor"]["max_rel_all"]],
             "dec": out["decision_tallies"], "mom_unres": out["P3_momentum_CCT_resolved_0.8_1.6"]}
    if "checks" in out["P4"]: brief["P4"] = {"checks": out["P4"]["checks"], "fail": [k for k, v in out["P4"]["criteria"].items() if not v]}
    if "PASS" in out["P5"]: brief["P5"] = {"z": out["P5"]["P5b_max_abs_z"], "p": out["P5"]["P5c_range"], "useful": out["P5"]["useful_region"], "PASS": out["P5"]["PASS"]}
    print(json.dumps(brief, default=float))
if __name__ == "__main__": main()
