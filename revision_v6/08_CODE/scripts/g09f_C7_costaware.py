#!/usr/bin/env python3
"""C7 cost model v2: counted operator work for every policy, a fully conventional baseline, corrected Task 6 totals.

Supersedes v1 (session_records/superseded/g09f_C7_costaware_v1.py), which (i) charged the residual-flagged modal-tail
rule nothing for the residual flagging it used, (ii) converted the flag cost with a sequentially timed ratio (drift up
to 1.4x between timing blocks), and (iii) ignored the injections.  The Task 6 totals in g09f_C7_useful.json omitted
the coarse step that the sS, vS and exact estimators need (w(tau/2), w(tau)); they are recomputed here from the
stored medians.

Cost unit: one stored nonzero touched in a sparse product ("nnz-work").  Counted, not timed:
  P(a)   = 4 nnz(J_a) + (m_a + 1) nnz(L_a)            propagation of the injected coarse state on candidate a
  C0     = (m0 + 1) nnz(L0)                            keep
  Cflag  = 12 nnz(J0*) + 4 sum_j nnz(S*_j) + 32 n*     V* hierarchical residual (case independent)
  Ctail  = 3 ndof0                                     Legendre modal tails: O(ndof), no operator
  first  = Cflag + nnz0 + sum_a [nnz_a + 8 nnzJ_a]                            + P(choice)
  end    = Cflag + C0 + nnz0 + sum_a [nnz_a + 8 nnzJ_a]                       + P(choice)
  sS     = Cflag + C0 + 3 nnz0 + 3 sum_a [nnz_a + 8 nnzJ_a]                   + P(choice)  (dense output: 0 extra L0)
  vS     = sS indicator + sum_a (m_a + 1 + m_half,a + 1) nnz_a               + P(choice)
  exact  = Cflag + C0 + sum_a [8 nnzJ_a + (m_a + 1) nnz_a]                    (chosen step already computed)
  geometry_first = Cflag + nnz0 + sum_{a in {h_d, p_d}} [nnz_a + 8 nnzJ_a]   + P(choice), d = argmax symbol speed
  conv_tail, conv_speed (residual flags, as run)  = Cflag + Ctail + P(choice)
  conv_full (Legendre-tail flags + tail rule)     = Ctail + P(choice among the tail-flagged candidates)
  uniform p+2 = 4 nnz(J_u) + (m_u + 1) nnz(L_u)
Assembly is excluded from the counted model; it is reported separately (measured wall, Task 6 cases only).
Value = B / (total - C0), normalized by the best B / (P(c) - C0) over all eight candidates (4 residual-flagged +
4 tail-flagged): an oracle that pays no indicator cost.  Memory: CSR 12 bytes per stored nonzero, 8 bytes per dof.
Usage: g09f_C7_costaware.py OUTDIR USEFUL_JSON --cases A.json ... --conv A.json ...
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

POL = ("first", "end", "sS", "vS", "exact", "geometry_first", "conv_speed", "conv_tail", "conv_full")
RESFLAG = ("first", "end", "sS", "vS", "exact", "geometry_first", "conv_speed", "conv_tail")


def counted(r, cv, fp):
    nnz0, C0, m0 = r["nnz0"], r["C0"], r["m0"]
    cd, nJ, ct = r["cands"], cv["nnz_J_resflag"], cv["cands_tailflag"]
    Cflag, Ctail = fp["flag_cost"], 3 * 4 * fp["n0_scalar"]
    P = {a: 4 * nJ[a] + (c["m"] + 1) * c["nnz"] for a, c in cd.items()}
    Pt = {a: 4 * c["nnz_J"] + (c["m"] + 1) * c["nnz"] for a, c in ct.items()}
    sumD = sum(c["nnz"] + 8 * nJ[a] for a, c in cd.items())
    d = int(np.argmax(r["sym_speed"]))
    scr = ["h" + "xy"[d], "p" + "xy"[d]]
    ind = {"first": Cflag + nnz0 + sumD, "end": Cflag + C0 + nnz0 + sumD, "sS": Cflag + C0 + 3 * nnz0 + 3 * sumD,
           "exact": Cflag + C0 + sum(8 * nJ[a] + (c["m"] + 1) * c["nnz"] for a, c in cd.items()),
           "geometry_first": Cflag + nnz0 + sum(cd[a]["nnz"] + 8 * nJ[a] for a in scr),
           "conv_speed": Cflag + Ctail, "conv_tail": Cflag + Ctail, "conv_full": Ctail}
    ind["vS"] = ind["sS"] + sum((c["m"] + 1 + c["m_half"] + 1) * c["nnz"] for c in cd.values())
    # operator applications (L0, sum over candidates of L_a, V* residuals, scalar injections) of the indicator stage
    apps = {"first": (1, 4, 1, 8 * 4), "end": (m0 + 1 + 1, 4, 1, 8 * 4), "sS": (m0 + 1 + 3, 12, 1, 24 * 4),
            "vS": (m0 + 1 + 3, 12 + sum(c["m"] + 1 + c["m_half"] + 1 for c in cd.values()), 1, 24 * 4),
            "exact": (m0 + 1, sum(c["m"] + 1 for c in cd.values()), 1, 8 * 4), "geometry_first": (1, 2, 1, 8 * 2),
            "conv_speed": (0, 0, 1, 0), "conv_tail": (0, 0, 1, 0), "conv_full": (0, 0, 0, 0)}
    ch = dict(r["selection"]["choices"])
    ch["conv_full"] = cv["conv_full_choice"]
    out = {}
    for p in POL:
        c = ch[p]
        tail = p == "conv_full"
        cc = ct[c] if tail else cd[c]
        prop = Pt[c] if tail else (0.0 if p == "exact" else P[c])
        tot = ind[p] + prop
        out[p] = {"choice": c, "B": cc["B"], "rel_err": cc["rel_err"], "indicator": ind[p], "prop": prop, "total": tot,
                  "extra": tot - C0, "m_chosen": cc["m"], "extra_dof": cc["ndof"] - 4 * fp["n0_scalar"],
                  "apps_L0_La_Vstar_inj": apps[p]}
    rates = {f"res:{a}": cd[a]["B"] / (P[a] - C0) for a in cd}
    rates.update({f"tail:{a}": ct[a]["B"] / (Pt[a] - C0) for a in ct})
    assert all(P[a] > C0 for a in cd) and all(Pt[a] > C0 for a in ct)
    best = max(rates, key=rates.get)
    orate = rates[best]
    for p in POL:
        out[p]["rate"] = out[p]["B"] / out[p]["extra"]
        out[p]["rel_value"] = out[p]["rate"] / orate if orate > 0 else None
    return {"C0": C0, "Cflag": Cflag, "oracle": best, "oracle_rate": orate, "oracle_B": (cd if best.startswith("res") else ct)[best.split(":")[1]]["B"],
            "P_res": P, "P_tail": Pt, "pol": out}


def q(xs, f):
    xs = [x for x in xs if x is not None]
    return float(f(xs)) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("useful")
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--conv", nargs="+", required=True)
    a = ap.parse_args()
    recs = {r["case"]["name"]: r for f in a.cases for r in json.loads(pathlib.Path(f).read_text())}
    convs, fps = {}, []
    for f in a.conv:
        d = json.loads(pathlib.Path(f).read_text())
        fps.append(d["flag_parts"])
        convs.update({c["name"]: c for c in d["cases"]})
    assert all(fp == fps[0] for fp in fps) and set(recs) == set(convs)
    fp = fps[0]
    assert max(c["keep_check_vs_stored"] for c in convs.values()) == 0.0
    rows = []
    for nm in sorted(recs):
        r, cv = recs[nm], convs[nm]
        cm = counted(r, cv, fp)
        rows.append({"name": nm, "tauLam": r["tauLam"], "keep_rel_err": r["keep_rel_err"], "jaccard_flags": cv["jaccard"],
                     "n_flags_res": cv["n_res_flags"], "n_flags_tail": cv["n_tail_flags"], **cm})
    bins = {"tauLam<1": lambda z: z < 1, "1<=tauLam<=6": lambda z: 1 <= z <= 6, "tauLam>6": lambda z: z > 6, "all": lambda z: True}
    agg = {}
    for b, f in bins.items():
        sub = [x for x in rows if f(x["tauLam"])]
        agg[b] = {"n": len(sub)}
        for p in POL:
            rv = [x["pol"][p]["rel_value"] for x in sub]
            cf = [x["pol"]["conv_full"] for x in sub]
            mine = [x["pol"][p] for x in sub]
            dom = sum((m["B"] >= c["B"]) and (m["extra"] <= c["extra"]) and (m["B"] > c["B"] or m["extra"] < c["extra"]) for m, c in zip(mine, cf))
            domd = sum((m["B"] <= c["B"]) and (m["extra"] >= c["extra"]) and (m["B"] < c["B"] or m["extra"] > c["extra"]) for m, c in zip(mine, cf))
            agg[b][p] = {"median_rel_value": q(rv, np.median), "q25_rel_value": q(rv, lambda z: np.percentile(z, 25)),
                         "q75_rel_value": q(rv, lambda z: np.percentile(z, 75)),
                         "median_extra_over_C0": q([m["extra"] / x["C0"] for m, x in zip(mine, sub)], np.median),
                         "median_B_over_oracleB": q([m["B"] / x["oracle_B"] for m, x in zip(mine, sub) if x["oracle_B"] > 0], np.median),
                         "negative_B": int(sum(m["B"] < 0 for m in mine)),
                         "higher_rate_than_conv_full": int(sum(m["rate"] > c["rate"] for m, c in zip(mine, cf))) if p != "conv_full" else None,
                         "dominates_conv_full": dom if p != "conv_full" else None, "dominated_by_conv_full": domd if p != "conv_full" else None}
        agg[b]["median_jaccard_flags"] = q([x["jaccard_flags"] for x in sub], np.median)
        agg[b]["median_Cflag_over_C0"] = q([x["Cflag"] / x["C0"] for x in sub], np.median)
    # ---------------------------------------------------------------- Task 6: corrected totals for the timed decisions
    import g09f_C7 as C7  # noqa: E402
    U = json.loads(pathlib.Path(a.useful).read_text())
    t6 = []
    for u in U:
        nm = u["case"]["name"]
        row = next(x for x in rows if x["name"] == nm)
        r = recs[nm]
        T, per = u["timings"], u["per_candidate"]
        med = lambda d: d["median"]  # noqa: E731
        F, aa = np.asarray(u["case"]["F"], float), np.asarray(u["case"]["a"], float)
        mu = C7.AMesh.uniform(C7.LB, 20, 20, 6, 6, 2, 2)
        nnz_u = int(C7.force_op(C7.assemble(mu), C7.force_G(F, aa)).nnz)
        nJ_u = int(C7.injection(C7.meshes(20, 4)["m0"], mu).nnz)
        m_u = u["policies"]["uniform_p"]["m"]
        asm = {c: med(per[c]["assemble"]) for c in per}
        ch = {p: row["pol"][p]["choice"] for p in POL}
        wall = {"keep": med(T["coarse_step"]),
                "first": med(T["flag_residual"]) + sum(asm[c] + med(per[c]["first"]) for c in per) + med(per[ch["first"]]["propagate"]),
                "sS": med(T["coarse_step_dense_output"]) + med(T["flag_residual"]) + sum(asm[c] + med(per[c]["sS"]) for c in per) + med(per[ch["sS"]]["propagate"]),
                "vS": med(T["coarse_step_dense_output"]) + med(T["flag_residual"]) + sum(asm[c] + med(per[c]["sS"]) + med(per[c]["vS"]) for c in per) + med(per[ch["vS"]]["propagate"]),
                "exact": med(T["coarse_step"]) + med(T["flag_residual"]) + sum(asm[c] + med(per[c]["propagate"]) for c in per),
                "conv_tail": med(T["flag_residual"]) + med(T["legendre_tails"]) + asm[ch["conv_tail"]] + med(per[ch["conv_tail"]]["propagate"]),
                "uniform_p": med(T["uniform_p_propagate"])}
        wall_v1 = {p: u["policies"][p]["total_wall_s"] for p in ("first", "sS", "vS", "exact", "conv_tail", "keep", "uniform_p")}
        pol = {p: dict(row["pol"][p]) for p in POL}
        pol["keep"] = {"choice": "keep", "B": 0.0, "rel_err": r["keep_rel_err"], "indicator": 0.0, "prop": row["C0"], "total": row["C0"],
                       "extra": 0.0, "m_chosen": r["m0"], "extra_dof": 0, "apps_L0_La_Vstar_inj": (0, 0, 0, 0)}
        Cu = 4 * nJ_u + (m_u + 1) * nnz_u
        pol["uniform_p"] = {"choice": "uniform p+2", "B": u["policies"]["uniform_p"]["benefit_B"], "rel_err": u["policies"]["uniform_p"]["rel_err_after"],
                            "indicator": 0.0, "prop": Cu, "total": Cu, "extra": Cu - row["C0"], "m_chosen": m_u,
                            "extra_dof": u["policies"]["uniform_p"]["extra_dof"], "apps_L0_La_Vstar_inj": (0, 0, 0, 0)}
        oracle_choice = r["selection"]["best_true"]
        n0 = 4 * fp["n0_scalar"]
        mem_vs = 12 * (sum(fp["nnz_Ss"]) + fp["nnz_J0s"]) + 8 * 4 * fp["n_star_scalar"] * 3
        mem_L0 = 12 * r["nnz0"] + 8 * n0 * 6
        mem_La = max(12 * (c["nnz"] + convs[nm]["nnz_J_resflag"][k]) + 8 * c["ndof"] * 4 for k, c in r["cands"].items())
        mem_vS_extra = max(8 * c["ndof"] * 8 for c in r["cands"].values())
        memMB = {"keep": mem_L0, "first": mem_L0 + mem_vs + mem_La, "end": mem_L0 + mem_vs + mem_La, "sS": mem_L0 + mem_vs + mem_La,
                 "vS": mem_L0 + mem_vs + mem_La + mem_vS_extra, "exact": mem_L0 + mem_vs + mem_La + max(8 * c["ndof"] for c in r["cands"].values()),
                 "geometry_first": mem_L0 + mem_vs + mem_La, "conv_speed": mem_L0 + mem_vs + mem_La, "conv_tail": mem_L0 + mem_vs + mem_La,
                 "conv_full": mem_L0 + mem_La, "uniform_p": 12 * (nnz_u + nJ_u) + 8 * 4 * mu.ndof * 6}
        for p in pol:
            pol[p]["correct"] = (pol[p]["choice"] == oracle_choice) if p not in ("keep", "uniform_p", "conv_full") else None
            pol[p]["total_over_C0"] = pol[p]["total"] / row["C0"]
            pol[p]["wall_s_corrected"] = wall.get(p)
            pol[p]["wall_s_v1"] = wall_v1.get(p)
            pol[p]["model_memory_MB"] = memMB[p] / 2 ** 20
        t6.append({"name": nm, "tauLam": u["tauLam"], "C0": row["C0"], "Cflag": row["Cflag"], "oracle_resflag": oracle_choice,
                   "oracle_all8": row["oracle"], "nnz_u": nnz_u, "nnzJ_u": nJ_u, "process_peak_rss_MB": u["peak_rss_mb"],
                   "assembly_s": asm, "pol": pol})
    res = {"flag_parts": fp, "n": len(rows), "agg": agg, "task6": t6, "rows": rows}
    pathlib.Path(a.outdir, "g09f_C7_costaware.json").write_text(json.dumps(res, indent=1, default=float))
    # ------------------------------------------------------------------------------------------- printed summary
    print("Cflag = %.3e nnz-work (case independent); median Cflag/C0 by bin:" % fp["flag_cost"],
          {b: round(agg[b]["median_Cflag_over_C0"], 2) for b in bins}, "| median Jaccard(res, tail flags):",
          {b: round(agg[b]["median_jaccard_flags"], 2) for b in bins})
    for b in bins:
        print("\n[%s] n=%d   policy: median value (q25-q75) | median extra/C0 | median B/B_oracle | B<0 | rate>conv_full | dominates/dominated by conv_full" % (b, agg[b]["n"]))
        for p in POL:
            g = agg[b][p]
            print("  %-15s %.3f (%.3f-%.3f) | %6.2f | %.3f | %d | %s | %s/%s" % (p, g["median_rel_value"], g["q25_rel_value"], g["q75_rel_value"],
                  g["median_extra_over_C0"], g["median_B_over_oracleB"] if g["median_B_over_oracleB"] is not None else float("nan"), g["negative_B"],
                  g["higher_rate_than_conv_full"], g["dominates_conv_full"], g["dominated_by_conv_full"]))
    for t in t6:
        print("\n%s tauLam %.2f  C0 %.3e  Cflag/C0 %.2f  oracle(res) %s  oracle(all 8) %s" % (t["name"], t["tauLam"], t["C0"], t["Cflag"] / t["C0"], t["oracle_resflag"], t["oracle_all8"]))
        for p, d in t["pol"].items():
            print("  %-15s %-11s err %.3e B %+.2e total/C0 %6.2f wall %s (v1 %s) mem %.0f MB" % (
                p, d["choice"], d["rel_err"], d["B"], d["total_over_C0"],
                "%.3f" % d["wall_s_corrected"] if d["wall_s_corrected"] is not None else "  -  ",
                "%.3f" % d["wall_s_v1"] if d["wall_s_v1"] is not None else "-", d["model_memory_MB"]))


if __name__ == "__main__":
    main()
