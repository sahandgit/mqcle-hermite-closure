#!/usr/bin/env python3
"""Aggregate G09-F-C7 audit and out-of-sample records into tables (reads JSON only; computes ratios/ranks).
Usage: g09f_C7_analyze.py OUTDIR AUDIT_JSONS... -- CASES_JSONS...
"""
import json
import pathlib
import sys

import numpy as np


def stats(x):
    x = np.asarray([y for y in x if y is not None and np.isfinite(y)], float)
    if x.size == 0:
        return None
    return {"n": int(x.size), "min": float(x.min()), "q25": float(np.percentile(x, 25)), "median": float(np.median(x)),
            "q75": float(np.percentile(x, 75)), "max": float(x.max()), "mean": float(x.mean())}


def main():
    out = sys.argv[1]
    k = sys.argv.index("--")
    audits, cases = sys.argv[2:k], sys.argv[k + 1:]
    recs = [r for f in cases for r in json.loads(pathlib.Path(f).read_text())]
    res = {"n_cases": len(recs)}
    bins = {"tauLam<1": lambda z: z < 1.0, "1<=tauLam<=6": lambda z: 1.0 <= z <= 6.0, "tauLam>6": lambda z: z > 6.0}
    res["n_by_bin"] = {b: sum(f(r["tauLam"]) for r in recs) for b, f in bins.items()}
    res["n_bump"] = sum(r["case"]["kind"] == "bump" for r in recs)
    est = ("first", "end", "sS", "vS")
    # magnitude prediction of ||delta||
    mag = {}
    for b, f in bins.items():
        sub = [c for r in recs if f(r["tauLam"]) for c in r["cands"].values()]
        mag[b] = {e: stats([c["est"][e] / c["delta_norm"] for c in sub]) for e in est}
        mag[b]["vS_vector_rel_err"] = stats([c["vS_vector_rel_err"] for c in sub])
        mag[b]["kappa_true_B_over_delta2"] = stats([c["B"] / c["delta_norm"] ** 2 for c in sub])
        cont = [c["continuum"]["1024"] for c in sub if "continuum" in c]
        mag[b]["kappa_dyn"] = stats([x["kappa_dyn"] for x in cont])
        mag[b]["kappa_inh"] = stats([x["kappa_inh"] for x in cont])
        mag[b]["CS_holds"] = f"{sum(x['CS_holds'] for x in cont)}/{len(cont)}"
    res["magnitude"] = mag
    # selection among refinements (conditional on refining) and lambda decisions (keep allowed)
    inds = ("first", "end", "sS", "vS", "exact", "conv_speed", "conv_tail", "geometry_first")
    sel, lamd = {}, {}
    for b, f in list(bins.items()) + [("all", lambda z: True)]:
        sub = [r for r in recs if f(r["tauLam"])]
        sel[b] = {}
        for i in inds:
            eff = [r["selection"]["efficiency"][i] for r in sub if r["selection"]["efficiency"][i] is not None]
            harmful = sum(r["cands"][r["selection"]["choices"][i]]["B"] < 0 for r in sub)
            sel[b][i] = {"optimal": f"{sum(e >= 0.999 for e in eff)}/{len(eff)}", "eff": stats(eff), "chose_harmful": harmful}
        lamd[b] = {i: {"mean_regret": float(np.mean([r["lambda_decisions"][i]["mean_regret"] for r in sub])),
                       "frac_optimal": float(np.mean([r["lambda_decisions"][i]["frac_optimal"] for r in sub]))}
                   for i in ("first", "end", "sS", "vS", "exact", "conv_speed", "robust_sS_exact_eta", "robust_sS_legendre_eta", "truth")}
    res["selection"], res["lambda_decisions"] = sel, lamd
    # sign of the true benefit
    neg = [(r["case"]["name"], c) for r in recs for c, x in r["cands"].items() if x["B"] < 0]
    res["negative_benefit_candidates"] = {"count": len(neg), "of": 4 * len(recs), "list": neg,
                                          "cases_with_any": len({n for n, _ in neg})}
    # inherited-error intervals and robust decisions
    iv = {}
    for nm in ("exact_eta", "legendre_eta"):
        cont_sS = [v for r in recs for v in r["intervals"][nm]["contains_B_sS"].values()]
        cont_ex = [v for r in recs for v in r["intervals"][nm]["contains_B_exact_delta"].values()]
        robust = [r["intervals"][nm]["robust_best"] for r in recs]
        rob_ok = [rb == r["selection"]["best_true"] for r, rb in zip(recs, robust) if rb != "undecided_or_keep"]
        iv[nm] = {"B_in_interval_sS": f"{sum(cont_sS)}/{len(cont_sS)}", "B_in_interval_exact_delta": f"{sum(cont_ex)}/{len(cont_ex)}",
                  "robust_decisions": f"{len(rob_ok)}/{len(recs)}", "robust_correct": f"{sum(rob_ok)}/{len(rob_ok)}",
                  "half_width_over_delta2": stats([2 * r["intervals"][nm]["eta"] / c["delta_norm"] for r in recs for c in r["cands"].values()])}
    iv["eta_legendre_over_exact"] = stats([r["eta_hat_over_exact"] for r in recs])
    iv["eta_exact_over_delta"] = stats([r["eta_inh_exact"] / c["delta_norm"] for r in recs for c in r["cands"].values()])
    res["intervals"] = iv
    # operation counts per estimator (candidate-space applications), relative to one candidate propagation
    ops = {e: stats([c["ops"][e] / c["m"] for r in recs for c in r["cands"].values()]) for e in ("first", "end", "sS", "vS", "exact")}
    res["ops_relative_to_candidate_propagation"] = ops
    res["coarse_dense_output_extra_matvecs"] = 0
    # audit summary
    aud = []
    for f in audits:
        d = json.loads(pathlib.Path(f).read_text())
        for th, rec in d["theta"].items():
            for act, c in rec["cands"].items():
                cc = c["continuum"]
                aud.append({"force": d["force"], "theta": th, "act": act, "B": c["B"], "kappa_inh": cc["4096"]["kappa_inh"],
                            "kappa_inh_proxy": cc["proxy_old"]["kappa_inh_proxy"], "identity_abs": cc["4096"]["identity_abs"],
                            "conv_2048_4096": abs(cc["4096"]["B_inh"] - cc["2048"]["B_inh"]) / max(abs(cc["4096"]["B_inh"]), 1e-300)})
    res["audit"] = {"n": len(aud), "identity_abs_max": max(a["identity_abs"] for a in aud),
                    "B_inh_conv_2048_4096": stats([a["conv_2048_4096"] for a in aud]),
                    "kappa_inh_minus_proxy": stats([a["kappa_inh"] - a["kappa_inh_proxy"] for a in aud])}
    pathlib.Path(out, "g09f_C7_analysis.json").write_text(json.dumps(res, indent=1, default=float))
    # compact print
    print("cases", res["n_cases"], res["n_by_bin"], "bumps", res["n_bump"])
    for b in bins:
        m = res["magnitude"][b]
        print("MAG", b, {e: "%.2f[%.2f,%.2f]" % (m[e]["median"], m[e]["min"], m[e]["max"]) for e in est if m[e]},
              "vSvec %.3f" % m["vS_vector_rel_err"]["median"], "kappa %.2f[%.2f,%.2f]" % (m["kappa_true_B_over_delta2"]["median"], m["kappa_true_B_over_delta2"]["min"], m["kappa_true_B_over_delta2"]["max"]),
              "kdyn %.2f[%.2f,%.2f] kinh %.2f[%.2f,%.2f] CS %s" % (m["kappa_dyn"]["median"], m["kappa_dyn"]["min"], m["kappa_dyn"]["max"], m["kappa_inh"]["median"], m["kappa_inh"]["min"], m["kappa_inh"]["max"], m["CS_holds"]))
    for b in list(bins) + ["all"]:
        print("SEL", b, {i: "%s med %.2f min %.2f harm %d" % (s["optimal"], s["eff"]["median"], s["eff"]["min"], s["chose_harmful"]) for i, s in res["selection"][b].items()})
        print("LAM", b, {i: "%.3f/%.2f" % (x["mean_regret"], x["frac_optimal"]) for i, x in res["lambda_decisions"][b].items()})
    print("NEG", {k: v for k, v in res["negative_benefit_candidates"].items() if k != "list"})
    print("IV", {k: v for k, v in res["intervals"].items()})
    print("OPS", {e: "%.2f" % s["median"] for e, s in ops.items()})
    print("AUDIT", res["audit"])


if __name__ == "__main__":
    main()
