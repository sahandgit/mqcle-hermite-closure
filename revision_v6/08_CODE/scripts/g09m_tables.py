#!/usr/bin/env python3
"""G09-M tables, figures and gate evaluation from the VM run outputs (runbook S20261115-01, Amendment 1).

Verifies every input run (DONE, exit 0, output hashes), evaluates the registered criteria and writes g09m_tables.md,
g09m_summary.json, fig1_modes.png, fig2_dt.png into RUN_DIR.  Usage: g09m_tables.py RUN_DIR
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SID = "S20261115-01"
RUNS = {"MA": "g09m_MA.json", "MB": "g09m_MB.json", "MC": "g09m_MC.json", "MD_D1": "g09m_MD_D1.json",
        "MD_D2": "g09m_MD_D2.json", "MD_D345": "g09m_MD_D345.json", "MD_D6": "g09m_MD_D6.json", "ME": "g09m_ME.json"}
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#1f2328", "#57606a", "#d0d7de"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load():
    D, bad = {}, []
    for key, fn in RUNS.items():
        rd = ROOT / "runs" / f"{SID}_G09M_{key}"
        m = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
        if m["state"] != "DONE" or m["exit_code"] != 0:
            bad.append(f"{key}: state {m['state']} exit {m['exit_code']}")
        for f, h in m["outputs"].items():
            if sha(rd / f) != h:
                bad.append(f"{key}: hash mismatch {f}")
        D[key] = json.loads((rd / fn).read_text(encoding="utf-8"))
        D[key]["_run"] = {"wall": m["wall_seconds"], "rss": m["peak_child_rss_mb"]}
    if bad:
        raise SystemExit(f"input verification failed: {bad}")
    return D


def ax_style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def main():
    out = Path(sys.argv[1])
    D = load()
    S = {"runs": {k: v["_run"] for k, v in D.items()}}
    MA, MB, MC, ME = D["MA"], D["MB"], D["MC"], D["ME"]
    D1, D2, D345, D6 = (D[k]["results"] for k in ("MD_D1", "MD_D2", "MD_D345", "MD_D6"))
    S["PROVED_MATHEMATICS"] = "PASS" if MA["M_A_PASS"] and MB["M_B_PASS"] else "FAIL"
    S["TOY_NUMERICAL"] = "PASS" if MC["TOY_NUMERICAL_PASS"] else "FAIL"
    S["MA"] = {"gates": MA["gates"], "trace_convention": MA["trace_convention_of_submitted_force"],
               "rotation": MA["rotation_B_equals"], "spec_form_rel_P2": MA["A3"]["P2"]["G_vs_spec_form_rel"],
               "source_form_rel_max": max(r["G_vs_source_form_rel"] for r in MA["A3"].values()),
               "offgrade_max": max(max(r["offgrade_G_rel"] + [r["offgrade_R_rel"]]) for r in MA["A3"].values())}
    S["MB"] = {"gates": MB["gates"], "sym_vs_expm_max": max(v["sym_vs_expm_rel_max"] for v in MB["B1"].values()),
               "B4": {k: {kk: v[kk] for kk in ("adjoint", "factor", "physical_block_vs_u_expm")} for k, v in MB["B4"].items()}}
    S["MC"] = {"gates": MC["gates"], "R1_R4": MC["R1_R4"], "S7_secondary_pass": MC["S7_secondary_pass"],
               "S7_rel": MC["S7_total_shell_vs_spec_rel"], "C_EQ": MC["C_EQ"]}
    # ---------------------------------------------------------------- M-D criteria per rule
    crit = {}
    allruns = []

    def collect(x):
        if isinstance(x, dict) and "checkpoints" in x:
            allruns.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                collect(v)
    for part in (D1, D2, D345, D6):
        collect(part)
    removal = [x for k3 in D345["D3"].values() for kk, x in k3.items() if kk.startswith("with_removal")]
    norm_drift = max(c["norm_drift"] for x in allruns if not any(x is r for r in removal) for c in x["checkpoints"].values())
    grid = max(c.get("grid_change", 0.0) for x in allruns for c in x["checkpoints"].values())
    ledger = max([r["stats"].get("ledger", 0.0) for r in removal] + [0.0])
    viol = sum(r["a"]["bound_violations"] for K in D2.values() for r in K.values())
    nchk = sum(r["a"]["bound_checks"] for K in D2.values() for r in K.values())
    for rule in ("a", "b"):
        ratios = {}
        for name, part in (("D1", D1), ("D6", D6)):
            for K in ("K2", "K4"):
                ad = part[K]["adaptive"][rule] if name == "D1" else part[K][rule]
                for t in ("0.5", "1.0"):
                    ratios[f"{name}_{K}_T{t}"] = ad["5"]["checkpoints"][t]["err"] / ad["0"]["checkpoints"][t]["err"]
        wins, tot = 0, 0
        for K in ("K2", "K4"):
            st = D1[K]["static"]
            for m, x in D1[K]["adaptive"][rule].items():
                for t, c in x["checkpoints"].items():
                    cand = [s for s in st.values() if s["checkpoints"][t]["dim"] <= c["dim"]]
                    if cand:
                        best = max(cand, key=lambda s: s["checkpoints"][t]["dim"])
                        wins += int(c["err"] <= best["checkpoints"][t]["err"])
                        tot += 1
        crit[rule] = {"a_ratios": ratios, "a": all(v <= 0.1 for v in ratios.values()), "b": norm_drift <= 1e-12,
                      "c": viol == 0, "d_wins": [wins, tot], "d": wins >= 0.5 * tot}
        crit[rule]["pass"] = crit[rule]["a"] and crit[rule]["b"] and crit[rule]["c"] and crit[rule]["d"]
    npass = sum(crit[r]["pass"] for r in ("a", "b"))
    S["MD"] = {"criteria": crit, "norm_drift_max": norm_drift, "grid_change_max": grid, "grid_ok": grid <= 1e-10,
               "removal_ledger_max": ledger, "bound_violations": viol, "bound_checks": nchk,
               "removals": {K: {kk: len(x["removals"]) for kk, x in k3.items()} for K, k3 in D345["D3"].items()}}
    S["DYNAMIC_ADAPTIVITY"] = {2: "PASS", 1: "PARTIAL", 0: "FAIL"}[npass]
    S["ME"] = {k: ME[k] for k in ("E1_rel", "E1_pass", "E1_grade2_row_leakage_max", "E3_charge_sector_dims")}
    fal_i = all(c["same_birth_sequence"] and c["max_lift_deviation"] <= 1e-13 for c in MC["C_EQ"].values())
    fal_ii = S["MA"]["offgrade_max"] <= 1e-13 and MB["gates"]["B2"]
    S["falsifiers_numeric"] = {"i_equivalence_K2": fal_i, "ii_decoupling_exact": fal_ii, "ii_E1_registered": ME["E1_pass"],
                               "iii_literature": "report"}
    # ---------------------------------------------------------------- tables
    L = ["# G09-M tables (VM runs, " + SID + ")", ""]
    L += ["## Table 1. M-A / M-B structure", "", "| check | value | gate |", "|---|---|---|"]
    L += [f"| sympy identities (126 monomials, degree <= 5) | nonzero differences {sum(MA['A1']['nonzero_differences'].values())} | {MA['gates']['A1']} |",
          f"| He(z) -> chi(y) two routes | {MA['A2']['T_routes_maxdiff']:.1e} | {MA['gates']['A2']} |",
          f"| submitted generator: off-grade blocks (rel, max) | {S['MA']['offgrade_max']:.1e} | {MA['gates']['A3']} |",
          f"| force = a + Gamma/2 (source form), rel max | {S['MA']['source_form_rel_max']:.1e} | trace convention: {S['MA']['trace_convention']} |",
          f"| spec form (+ tr H/4), rel at P2 | {S['MA']['spec_form_rel_P2']:.3f} | spec Eq. 2.1 corrected |",
          f"| rotation B (grade-1 block) | {S['MA']['rotation']} | |",
          f"| Sym^K(e^tC) vs expm(t Gamma_K), K <= 4, rel max | {S['MB']['sym_vs_expm_max']:.1e} | {MB['gates']['B1']} |",
          f"| B_2 polys vs submitted frame; Gram - I/2 | {MB['B2']['polys_vs_source_frame']:.1e}; {MB['B2']['gram_minus_half_I']:.1e} | {MB['gates']['B2']} |",
          f"| Liouville factorisation / physical block vs u-space | {max(v['factor'] for v in S['MB']['B4'].values()):.1e} / {max(v['physical_block_vs_u_expm'] for v in S['MB']['B4'].values()):.1e} | {MB['gates']['B4']} |", ""]
    L += ["## Table 2. M-C reproduction (dt 0.05, T 0.2, tol 0.0125)", "", "| case | spec | VM | deviation | births |", "|---|---|---|---|---|"]
    spec = {"K2_unadapted": .066494673, "K2_adaptive": .0076614405, "K4_unadapted": .38169195, "K4_adaptive": .04607286}
    run = {"K2_unadapted": "K2_none", "K2_adaptive": "K2_a", "K4_unadapted": "K4_none", "K4_adaptive": "K4_a"}
    for k, v in spec.items():
        r = MC["runs"][run[k]]
        L.append(f"| {k} (rule a) | {v} | {r['error']:.10f} | {r['error'] - v:+.1e} | {r['n_births']} |")
    L.append(f"| K4_adaptive (rule b) | 0.04607286 | {MC['runs']['K4_b']['error']:.10f} | {MC['runs']['K4_b']['error'] - .04607286:+.1e} | {MC['runs']['K4_b']['n_births']} |")
    s7 = MC["S7"]
    L += ["", f"S7 (total-degree shells): trace drift M=1 {s7['total_M1']['before']['trace_drift_rel']:.8f} (spec -0.00441); "
          f"M=1 error {s7['total_M1']['before']['error']:.8f} -> QLQ {s7['total_M1']['after']['error']:.8f}; "
          f"M=3 {s7['total_M3']['before']['error']:.9f} -> QLQ {s7['total_M3']['after']['error']:.6f}. "
          f"C-EQ: identical birth sequences, lift deviation {max(c['max_lift_deviation'] for c in MC['C_EQ'].values()):.1e}.", ""]
    L += ["## Table 3. M-D D1 tolerance refinement (dt 0.05; error at T = 0.2 / 0.5 / 1; modes at T = 1)", "",
          "| K | rule | tol | e(0.2) | e(0.5) | e(1) | modes |", "|---|---|---|---|---|---|---|"]
    for K in ("K2", "K4"):
        for rule in ("a", "b"):
            for m, x in D1[K]["adaptive"][rule].items():
                c = x["checkpoints"]
                L.append(f"| {K[1]} | {rule} | {0.0125 / 2 ** int(m):.2e} | {c['0.2']['err']:.2e} | {c['0.5']['err']:.2e} | "
                         f"{c['1.0']['err']:.2e} | {c['1.0']['dim']} |")
        for M, x in D1[K]["static"].items():
            c = x["checkpoints"]
            L.append(f"| {K[1]} | static M={M} | - | {c['0.2']['err']:.2e} | {c['0.5']['err']:.2e} | {c['1.0']['err']:.2e} | {c['1.0']['dim']} |")
    L += ["", "## Table 4. M-D D2 time step (T = 1; tol 0.0125 fixed, or rate form 0.25 dt)", "",
          "| K | dt | e (a) | modes | e (c, two-level) | e (a, rate tol) | modes | top-1 agree | dt‖L‖ | bound viol. |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for K, rows in D2.items():
        for dt, r in rows.items():
            a_, c_, ar = r["a"], r["c"], r["a_rate"]
            L.append(f"| {K[1]} | {dt} | {a_['checkpoints']['1.0']['err']:.2e} | {a_['dim_final']} | {c_['checkpoints']['1.0']['err']:.2e} | "
                     f"{ar['checkpoints']['1.0']['err']:.2e} | {ar['dim_final']} | {a_['stats'].get('top1_agree', 0)}/{a_['stats'].get('decisions', 0)} | "
                     f"{a_['dt_normL_final']:.2f} | {a_['bound_violations']}/{a_['bound_checks']} |")
    L += ["", "## Table 5. M-D D3-D6 (rule b unless stated; error at T = 1, modes)", "", "| case | tol | e(1) | modes |", "|---|---|---|---|"]
    for K, k3 in D345["D3"].items():
        for kk, x in k3.items():
            L.append(f"| D3 {K} {kk} (removals {len(x['removals'])}) | 3.13e-03 | {x['checkpoints']['1.0']['err']:.3e} | {x['dim_final']} |")
    for name, rows in list(D345["D4"].items()) + list(D345["D5"].items()):
        for m, x in rows.items():
            L.append(f"| {name} | {0.0125 / 2 ** int(m):.2e} | {x['checkpoints']['1.0']['err']:.2e} | {x['dim_final']} |")
    for K in ("K2", "K4"):
        for rule in ("a", "b"):
            for m in ("0", "5"):
                x = D6[K][rule][m]
                L.append(f"| D6 rotation {K} rule {rule} | {0.0125 / 2 ** int(m):.2e} | {x['checkpoints']['1.0']['err']:.2e} | {x['dim_final']} |")
    L += ["", "## Table 6. Registered criteria", "", "| criterion | rule a | rule b |", "|---|---|---|"]
    for c in ("a", "b", "c", "d"):
        L.append(f"| M-D ({c}) | {crit['a'][c]} | {crit['b'][c]} |")
    L += [f"| M-D ratios max | {max(crit['a']['a_ratios'].values()):.3f} | {max(crit['b']['a_ratios'].values()):.3f} |",
          f"| M-D wins vs static | {crit['a']['d_wins']} | {crit['b']['d_wins']} |", "",
          f"Norm drift max {norm_drift:.1e}; grid change max {grid:.1e}; removal ledger {ledger:.1e}; bound violations {viol}/{nchk}; "
          f"E1 {ME['E1_rel']:.2e} (registered <= 1e-15: {ME['E1_pass']}).", "",
          f"Labels: PROVED MATHEMATICS {S['PROVED_MATHEMATICS']}; TOY NUMERICAL {S['TOY_NUMERICAL']}; DYNAMIC ADAPTIVITY "
          f"{S['DYNAMIC_ADAPTIVITY']}; falsifiers (i) {fal_i}, (ii) {fal_ii}.", ""]
    (out / "g09m_tables.md").write_text("\n".join(L), encoding="utf-8")
    # ---------------------------------------------------------------- figures
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for ax, K in zip(axs, ("K2", "K4")):
        st = D1[K]["static"]
        ax.semilogy([x["checkpoints"]["1.0"]["dim"] for x in st.values()], [x["checkpoints"]["1.0"]["err"] for x in st.values()],
                    "s-", color=INK2, lw=1.4, ms=4, label="static total-degree shells")
        for rule, c, mk in (("a", C2, "o"), ("b", C1, "^")):
            ad = D1[K]["adaptive"][rule]
            ax.semilogy([x["checkpoints"]["1.0"]["dim"] for x in ad.values()], [x["checkpoints"]["1.0"]["err"] for x in ad.values()],
                        mk + "-", color=c, lw=1.6, ms=5, label=f"adaptive rule {rule}")
        ad = D6[K]["b"]
        ax.semilogy([x["checkpoints"]["1.0"]["dim"] for x in ad.values()], [x["checkpoints"]["1.0"]["err"] for x in ad.values()],
                    "d--", color=C3, lw=1.2, ms=4, label="rule b, with rotation (D6)")
        ax.set_xlabel("nuclear Hermite modes at T = 1", fontsize=9, color=INK)
        ax.set_ylabel("relative L2 error at T = 1", fontsize=9, color=INK)
        ax.set_title(f"({'a' if K == 'K2' else 'b'}) grade {K[1]}" + (" (physical)" if K == "K2" else " (non-physical)"),
                     fontsize=9, color=INK)
        ax_style(ax)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig1_modes.png", dpi=150)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for ax, K in zip(axs, ("K2", "K4")):
        dts = [float(x) for x in D2[K]]
        for key, c, mk, lab in (("a", C2, "o", "rule a, tol 0.0125 fixed"), ("c", C4, "s", "rule c (two-level), tol fixed"),
                                ("a_rate", C1, "^", "rule a, tol = 0.25 dt")):
            ax.loglog(dts, [D2[K][str(d)][key]["checkpoints"]["1.0"]["err"] for d in dts], mk + "-", color=c, lw=1.6, ms=5,
                      label=lab)
        ax.set_xlabel("time step dt", fontsize=9, color=INK)
        ax.set_ylabel("relative L2 error at T = 1", fontsize=9, color=INK)
        ax.set_title(f"({'a' if K == 'K2' else 'b'}) grade {K[1]}", fontsize=9, color=INK)
        ax_style(ax)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig2_dt.png", dpi=150)
    plt.close(fig)
    (out / "g09m_summary.json").write_text(json.dumps(S, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: S[k] for k in ("PROVED_MATHEMATICS", "TOY_NUMERICAL", "DYNAMIC_ADAPTIVITY", "falsifiers_numeric")}))


if __name__ == "__main__":
    main()
