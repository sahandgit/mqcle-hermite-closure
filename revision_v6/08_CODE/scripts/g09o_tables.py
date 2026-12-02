#!/usr/bin/env python3
"""G09-O gates, tables and figures from VM runs (verifies every run manifest it reads).  Usage: g09o_tables.py RUN_DIR"""
from __future__ import annotations

import glob
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
INK, MUTED = "#222222", "#666666"
VER = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(run_id):
    """Result JSON of a run after verifying its manifest (DONE/0, output hashes); relaunch suffixes accepted."""
    for cand in (run_id, run_id + "r", run_id + "rr"):
        d = RUNS / ("S20261115-03_G09O_" + cand)
        js = sorted(d.glob("g09o_*.json"))
        if not js:
            continue
        m = json.loads((d / "manifest.json").read_text())
        assert m["state"] == "DONE" and m["exit_code"] == 0, cand
        for f, h in m["outputs"].items():
            assert sha(d / f) == h, (cand, f)
        VER[d.name] = {"wall": m["wall_seconds"], "rss": m.get("peak_child_rss_mb")}
        return json.loads(js[0].read_text())
    raise FileNotFoundError(run_id)


def agg(ids):
    parts = [load(i) for i in ids]
    names = parts[0]["observables"]
    outs = parts[0]["outputs"]
    tot = {str(t): {k: np.sum([np.array(p["sums"][str(t)][k]) for p in parts], 0) for k in ("S0", "S1", "Q0", "Q1", "Qd")}
           for t in outs}
    n = sum(p["n_traj"] for p in parts)
    dmax = max(float(np.max(p["max_abs_dO"][str(t)][names.index("psi0*1")])) for p in parts for t in outs)
    return {"names": names, "outs": outs, "sums": tot, "n": n, "mode": parts[0]["mode"], "trace_dO_max": dmax,
            "parts": parts}


def mc_stats(a, t):
    s, n = a["sums"][str(t)], a["n"]
    m0, m1 = s["S0"] / n, s["S1"] / n
    return m0, m1, np.sqrt(np.maximum(s["Q0"] / n - m0 ** 2, 0) / n), np.sqrt(np.maximum(s["Q1"] / n - m1 ** 2, 0) / n)


def order(ts, es, floors):
    ok = [(t, e) for t, e, f_ in zip(ts, es, floors) if e >= 100 * f_]
    if len(ok) < 2:
        return None
    x, y = np.log([t for t, _ in ok[:3]]), np.log([e for _, e in ok[:3]])
    return float(np.polyfit(x, y, 1)[0])


def main():
    out = Path(sys.argv[1])
    refs = load("O1")
    o0 = load("O0")
    qt = np.array(refs["times"])
    exact = lambda k, t: float(np.array(refs["quantum"][k])[np.argmin(np.abs(qt - t))])
    A = agg([f"A_p{i}of7" for i in range(7)])
    B = agg([f"B_p{i}of7" for i in range(7)])
    L2A, L2B = agg(["L2A"]), agg(["L2B"])
    C = agg([f"C_p{i}of7" for i in range(7)])
    MCs, MCo = agg([f"MCs_p{i}of3" for i in range(3)]), agg([f"MCo_p{i}of3" for i in range(3)])
    CVb, CVr, CMa, CMb = agg(["CVb"]), agg(["CVr"]), agg(["CMa"]), agg(["CMb"])
    Lg = agg([f"L_p{i}of10" for i in range(10)])
    names = A["names"]
    cls = dict(zip(names, A["parts"][0]["classes"]))
    T = A["outs"] + B["outs"]
    est = {}
    for src, l2 in ((A, L2A), (B, L2B)):
        for t in src["outs"]:
            s, s2 = src["sums"][str(t)], l2["sums"][str(t)]
            for i, k in enumerate(names):
                ex = exact(k, t)
                est[(k, t)] = {"pb": float(s["S0"][i]), "cct": float(s["S1"][i]), "ex": ex,
                               "floor": max(1e-12, 10 * abs(float(s["S0"][i] - s2["S0"][i])))}
    G = {"momentum": ((0.6, 1.4), (2.6, None)), "position": ((1.6, None), (3.6, None)),
         "integrated": ((2.6, None), (4.6, None)), "density": ((0.6, 1.4), (1.6, 2.4))}
    rows, o2 = [], True
    for k in names:
        c = cls[k]
        if c == "trace":
            continue
        fls = [est[(k, t)]["floor"] for t in T]                  # per-time floor (Amendment 4)
        fl = max(fls)
        ep = [abs(est[(k, t)]["pb"] - est[(k, t)]["ex"]) for t in T]
        ec = [abs(est[(k, t)]["cct"] - est[(k, t)]["ex"]) for t in T]
        op, oc = order(T, ep, fls), order(T, ec, fls)
        opm, ocm = order(T, ep, [fl] * len(T)), order(T, ec, [fl] * len(T))
        (plo, phi), (clo, chi) = G[c]
        okp = op is not None and op >= plo and (phi is None or op <= phi)
        okc = (oc is None and chi is None) or (oc is not None and oc >= clo and (chi is None or oc <= chi))
        o2 &= okp and okc
        rows.append({"obs": k, "class": c, "floor": fl, "floors": dict(zip(map(str, T), fls)), "order_pbme": op,
                     "order_cct": oc, "order_pbme_maxfloor": opm, "order_cct_maxfloor": ocm, "pass_pbme": okp,
                     "pass_cct": okc, "err_pbme": dict(zip(map(str, T), ep)), "err_cct": dict(zip(map(str, T), ec))})
    zrows, o3 = [], True
    for t, det in ((0.4, B), (1.6, C)):
        sd = det["sums"][str(t)]
        for lab, mc in (("standard", MCs), ("signopt", MCo)):
            m0, m1, e0, e1 = mc_stats(mc, t)
            for i, k in enumerate(names):
                z0 = (m0[i] - sd["S0"][i]) / e0[i] if e0[i] > 0 else 0.0
                z1 = (m1[i] - sd["S1"][i]) / e1[i] if e1[i] > 0 else 0.0
                o3 &= abs(z0) <= 4 and abs(z1) <= 4
                zrows.append({"t": t, "sampler": lab, "obs": k, "z_pbme": float(z0), "z_cct": float(z1),
                              "se_pbme": float(e0[i]), "se_cct": float(e1[i]), "se_ratio": float(e1[i] / e0[i]) if e0[i] else None})
    o4, acc = True, []
    for t in B["outs"]:
        for k in names:
            if cls[k] in ("trace", "density"):
                continue
            e = est[(k, t)]
            good = abs(e["cct"] - e["ex"]) < abs(e["pb"] - e["ex"])
            o4 &= good
            acc.append({"t": t, "obs": k, "err_pbme": abs(e["pb"] - e["ex"]), "err_cct": abs(e["cct"] - e["ex"])})
    longt = []
    for src, ts in ((C, [1.6]), (Lg, Lg["outs"])):
        for t in ts:
            for i, k in enumerate(names):
                if src["mode"] == "det":
                    pb, cc, sp, sc = src["sums"][str(t)]["S0"][i], src["sums"][str(t)]["S1"][i], 0.0, 0.0
                else:
                    m0, m1, e0, e1 = mc_stats(src, t)
                    pb, cc, sp, sc = m0[i], m1[i], e0[i], e1[i]
                ex = exact(k, t)
                longt.append({"t": t, "src": src["mode"], "obs": k, "exact": ex, "pbme": float(pb), "cct": float(cc),
                              "se_pbme": float(sp), "se_cct": float(sc), "err_pbme": abs(float(pb) - ex),
                              "err_cct": abs(float(cc) - ex)})
    tr = names.index("psi0*1")
    trace_drift = max(abs(float(src["sums"][str(t)][k][tr]) - 1.0) for src in (A, B, C) for t in src["outs"] for k in ("S0", "S1"))
    trace_dO = max(a["trace_dO_max"] for a in (A, B, C, MCs, MCo, Lg, CVb, CVr, CMa, CMb))
    cv = max(abs(float(CVr["sums"][str(t)][k][i] - CVb["sums"][str(t)][k][i])) for t in CVb["outs"] for k in ("S0", "S1")
             for i in range(len(names)) if t <= 0.4)
    cm = max(abs(float(CMb["sums"]["1.6"][k][i] - CMa["sums"]["1.6"][k][i])) / CMa["n"] for k in ("S0", "S1")
             for i in range(len(names)))
    o5 = trace_dO <= 1e-12 and trace_drift <= 1e-12 and cv <= 1e-8 and cm <= 1e-6
    gates = {"O0": o0["gates"], "O1": refs["gates"], "O2": bool(o2), "O3": bool(o3), "O4": bool(o4), "O5": bool(o5)}
    summ = {"gates": gates, "orders": rows, "z": zrows, "accuracy": acc, "long": longt,
            "conservation": {"trace_dO_max": trace_dO, "trace_drift": trace_drift, "dt_nodes_change_t04": cv,
                             "dt_change_t16_mc": cm}, "O0": {k: o0[k] for k in ("a_reduced_vs_z_rel", "b_jets_vs_fd_rel",
                                                                                  "c_trace_max_abs")},
            "O1": {k: refs[k] for k in ("quantum_80_vs_120", "qcle_vs_quantum")}, "verified_runs": VER}
    (out / "g09o_summary.json").write_text(json.dumps(summ, indent=1, default=float) + "\n", encoding="utf-8")
    f = lambda x: "—" if x is None else f"{x:.3g}"
    L = ["# G09-O tables (VM runs, S20261115-03)", "", "## O2 short-time orders (deterministic quadrature L1 vs exact)", "",
         "| observable | class | max floor | order PBME | order CCT | (max-floor rule: PBME / CCT) | E_PBME(0.0125) | E_CCT(0.0125) | E_PBME(0.4) | E_CCT(0.4) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['obs']} | {r['class']} | {r['floor']:.1e} | {f(r['order_pbme'])}{'' if r['pass_pbme'] else ' ✗'} | "
                 f"{f(r['order_cct']) if r['order_cct'] is not None else 'below floor'}{'' if r['pass_cct'] else ' ✗'} | "
                 f"{f(r['order_pbme_maxfloor'])} / {f(r['order_cct_maxfloor'])} | "
                 f"{r['err_pbme']['0.0125']:.2e} | {r['err_cct']['0.0125']:.2e} | {r['err_pbme']['0.4']:.2e} | {r['err_cct']['0.4']:.2e} |")
    L += ["", "## O3 Monte Carlo vs deterministic (max |z| per time and sampler; median s.e. ratio CCT/PBME)", "",
          "| t | sampler | max abs z (PBME) | max abs z (CCT) | median s.e. ratio |", "|---|---|---|---|---|"]
    for t in (0.4, 1.6):
        for lab in ("standard", "signopt"):
            zz = [z for z in zrows if z["t"] == t and z["sampler"] == lab]
            L.append(f"| {t} | {lab} | {max(abs(z['z_pbme']) for z in zz):.2f} | {max(abs(z['z_cct']) for z in zz):.2f} | "
                     f"{np.median([z['se_ratio'] for z in zz if z['se_ratio']]):.2f} |")
    L += ["", "## Errors vs exact at longer times (det. L1 at 1.6; Monte Carlo N = 2400 otherwise; ± s.e.)", "",
          "| t | observable | exact | PBME error | CCT error |", "|---|---|---|---|---|"]
    for r in longt:
        if CLASS_SHOW.get(r["obs"]):
            L.append(f"| {r['t']:.4g} | {r['obs']} | {r['exact']:.4f} | {r['err_pbme']:.2e} ± {r['se_pbme']:.1e} | "
                     f"{r['err_cct']:.2e} ± {r['se_cct']:.1e} |")
    L += ["", f"Conservation: trace correction max |dO| {trace_dO:.1e}; trace drift {trace_drift:.1e}; dt/node change "
          f"(t ≤ 0.4) {cv:.1e}; Monte Carlo dt change at 1.6 {cm:.1e}.", "", "```", json.dumps(gates, indent=1), "```", ""]
    (out / "g09o_tables.md").write_text("\n".join(L), encoding="utf-8")

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for ax, k in zip(axs.ravel(), ["Sz*sinP", "Sz*R", "Sz*1", "psi4*P2"]):
        r = next(x for x in rows if x["obs"] == k)
        ax.loglog(T, [max(v, 1e-16) for v in r["err_pbme"].values()], "--", color=PAL[1], marker="o", ms=3, lw=1.5, label="PBME")
        ax.loglog(T, [max(v, 1e-16) for v in r["err_cct"].values()], "-", color=PAL[0], marker="s", ms=3, lw=1.5, label="CCT")
        ax.loglog(T, [100 * v for v in r["floors"].values()], ":", color=MUTED, lw=0.8)
        ax.set_title(f"{k} ({r['class']}): orders {f(r['order_pbme'])} → {f(r['order_cct'])}", fontsize=8, color=INK)
        ax.set_xlabel("t"), ax.set_ylabel("|error| vs exact"), ax.grid(alpha=0.25, lw=0.5)
    axs[0, 0].legend(frameon=False)
    fig.tight_layout(), fig.savefig(out / "fig1_orders.png", dpi=160), plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    tq = np.array(refs["times"])
    for ax, k in zip(axs, ["Sz*sinP", "psi0*cosP"]):
        ax.plot(tq, refs["quantum"][k], "-", color=INK, lw=1.2, label="exact (quantum = QCLE)")
        pts = [(t, est[(k, t)]["pb"], est[(k, t)]["cct"], 0, 0) for t in B["outs"]] + \
              [(r["t"], r["pbme"], r["cct"], r["se_pbme"], r["se_cct"]) for r in longt if r["obs"] == k and r["src"] == "mc"]
        ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[3] for p in pts], fmt="o", color=PAL[1], ms=3, label="PBME")
        ax.errorbar([p[0] for p in pts], [p[2] for p in pts], yerr=[p[4] for p in pts], fmt="s", color=PAL[0], ms=3, label="CCT")
        ax.set_title(k, fontsize=8, color=INK), ax.set_xlabel("t"), ax.grid(alpha=0.25, lw=0.5)
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(), fig.savefig(out / "fig2_long.png", dpi=160), plt.close(fig)
    print(json.dumps(gates))


CLASS_SHOW = {"Sz*1": 1, "Sz*R": 1, "Sz*sinP": 1, "psi0*cosP": 1, "psi4*P2": 1}

if __name__ == "__main__":
    main()
