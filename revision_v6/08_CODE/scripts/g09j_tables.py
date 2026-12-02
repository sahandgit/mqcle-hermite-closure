r"""G09-J tables, figures and summary from the VM run outputs only (no physics recomputation except Fig. 6 fields).

Inputs: runs S20261114-03_G09J_T2, S20261114-03_G09J_T3_* (listed explicitly; table runs are excluded).
Outputs (run dir): g09j_tables.md, g09j_summary.json, g09j_states.csv, fig1_split.png ... fig6_fields.png.
Usage: g09j_tables.py RUN_DIR
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm  # noqa: E402
from matplotlib.ticker import NullFormatter, ScalarFormatter  # noqa: E402

from hgcp.g09j_rank import family, grid_for, initial_hat, propagate, regime, to_P  # noqa: E402

RUNS = ROOT / "runs"
T3_IDS = ["S20261114-03_G09J_T3_" + s for s in
          ("gauss_coarse", "bump_coarse", "osc_coarse", "narrow_coarse", "gauss_e16", "bump_e16", "osc_e16",
           "narrow_e16_R1a", "narrow_e16_R1r", "narrow_e16_C2", "narrow_e16_NC", "res", "adapted", "comoving")]
T2_ID = "S20261114-03_G09J_T2"
FAMS = ("gauss", "bump", "narrow", "osc")
REGS = ("R1a", "R1r", "C2", "NC")
EPS = (1.0, 0.5, 0.25, 0.125, 0.0625)
TIMES = (0.0, 1.5, 3.0, 4.5, 6.0)
TAUS = ("0.01", "0.001", "0.0001")
COL = {"gauss": "#2a78d6", "bump": "#eb6834", "narrow": "#1baf7a", "osc": "#eda100"}
INK, INK2, GRID = "#1f2328", "#57606a", "#d0d7de"
LS = {"R1a": "-", "R1r": "--", "C2": "-.", "NC": ":"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def plain_log_ticks(ax, xt=None, yt=None):
    for axis, ticks in ((ax.xaxis, xt), (ax.yaxis, yt)):
        if ticks is not None:
            axis.set_ticks(ticks)
            axis.set_major_formatter(ScalarFormatter())
            axis.set_minor_formatter(NullFormatter())


def fmt(x, d=2):
    if x == 0:
        return "0"
    if abs(x) < 0.1 or abs(x) >= 1e4:
        return f"{x:.{d - 1}e}".replace("e-0", "e-").replace("e+0", "e")
    return f"{x:.{d}f}" if abs(x) < 10 else f"{x:.1f}"


def f2(x):
    return f"{x:.2f}".replace("-0.00", "0.00")


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    inputs = {}
    t2p = RUNS / T2_ID / "g09j_T2_all.json"
    inputs[str(t2p.relative_to(ROOT))] = sha(t2p)
    T2 = json.loads(t2p.read_text())
    S, adapted, comov = [], [], None
    for rid in T3_IDS:
        for p in sorted((RUNS / rid).glob("g09j_T3_*.json")):
            inputs[str(p.relative_to(ROOT))] = sha(p)
            d = json.loads(p.read_text())
            assert d["complete"], p
            if rid.endswith("comoving"):
                comov = d
            elif rid.endswith("adapted"):
                adapted = d["states"]
            else:
                for s in d["states"]:
                    s["_run"] = rid
                    S.append(s)

    def get(reg, fam, eps, t, ref=1):
        r = [s for s in S if s["regime"] == reg and s["family"] == fam and s["eps"] == eps and s["t"] == t
             and s["refine"] == ref]
        assert len(r) == 1, (reg, fam, eps, t, ref, len(r))
        return r[0]

    def rmax(s, tau="0.001", kind="rank_hosvd"):
        return max(s[kind]["m1"][tau], s[kind]["m2"][tau])

    def nmax(s, tau="0.001"):
        return max(s["dense_n"][tau])

    main_states = [s for s in S if s["refine"] == 1]
    assert len(main_states) == 400
    L = []                     # markdown lines
    summ = {"inputs_sha256": inputs}

    # ---------------- Task 2 tables ----------------
    g, e, iv, sp, co = T2["gen"], T2["exp"], T2["inv"], T2["split"], T2["cost"]
    L += ["# G09-J tables (generated from VM run outputs)", "",
          f"Task 2 run `{T2_ID}`; Task 3 runs: " + ", ".join(f"`{r}`" for r in T3_IDS) + ".", "",
          "## Table A1. Generator from the submitted operator (200 configurations × 16 k)", "",
          "| check | full | traceless |", "|---|---|---|",
          f"| $\\Vert M_H B_u - B_u M\\Vert_{{\\max}}$ | {fmt(g['full']['intertwining_max'])} | "
          f"{fmt(g['traceless']['intertwining_max'])} |",
          f"| $\\Vert D_W M_H B_u - M\\Vert_{{\\max}}$ | {fmt(g['full']['restriction_max'])} | "
          f"{fmt(g['traceless']['restriction_max'])} |",
          f"| G-skewness of $M_H$ on $V_2$ | {fmt(g['full']['G_skew_max'])} | {fmt(g['traceless']['G_skew_max'])} |",
          "", f"$B_u^T G B_u - I/2$: {fmt(g['BuT_G_Bu_minus_half_I'])}; `u_form` against $M$: "
              f"{fmt(g['u_form_vs_generator_max'])}. PASS = {g['PASS']}.", "",
          "## Table A2. Exponential of $M(k)$ against scipy `expm`", "",
          "| form | max abs. error | max error / $\\epsilon(1+|t|\\rho)$ |".replace("|t|", "\\vert t\\vert"),
          "|---|---|---|"]
    for m, lab in (("two_sided", "two-sided SU(2) × SU(2)"), ("poly", "Newton matrix polynomial"),
                   ("eigh", "Hermitian eigendecomposition")):
        L.append(f"| {lab} | {fmt(e['random'][m]['abs_max'])} | {e['random'][m]['max_over_eps_cond']:.2f} |")
    sp_cases = {}
    for r in e["special"]:
        sp_cases.setdefault(r["case"], 0.0)
        sp_cases[r["case"]] = max(sp_cases[r["case"]], r["two_sided"], r["poly"])
    nd = max(max(r["two_sided"], r["poly"]) for r in e["near_degenerate"])
    L += ["", f"{e['random']['n']} random (configuration, k, t) with $|t|\\le 60$. Frequencies "
              f"$c\\cdot k\\pm|\\beta_+|\\pm|\\beta_-|$ agree with eig$(-iM)$ to {fmt(e['freq'])}.".replace(
                  "|t|", "\\vert t\\vert").replace("|\\beta_+|", "\\vert\\beta_+\\vert").replace(
                  "|\\beta_-|", "\\vert\\beta_-\\vert"), "",
          "| special case (t ∈ {0.3, −2, 25, −60}) | max error, both closed forms |", "|---|---|"]
    for k_, v in sp_cases.items():
        L.append(f"| {k_} | {fmt(v)} |")
    L.append(f"| near-degenerate ladder (gap 1e-1 … 1e-13, t = 0.7, −25) | {fmt(nd)} |")
    L += ["", "## Table A3. Invariants (100 configurations)", "", "| property | max deviation |", "|---|---|"]
    names = {"unitarity": "unitarity $U^\\dagger U=I$", "reality": "reality $U(-k)=\\overline{U(k)}$",
             "k0_block": "$k=0$ block (trace)", "det": "$\\det U=e^{4itc\\cdot k}$", "semigroup": "semigroup",
             "reversibility": "reversibility", "exp_intertwining_full": "$e^{tM_H}B_u=B_uU$ (full)",
             "exp_intertwining_traceless": "$e^{tM_H}B_u=B_uU$ (traceless)",
             "G_norm_drift": "G-norm on $V_2$ (relative)"}
    for k_, lab in names.items():
        L.append(f"| {lab} | {fmt(iv[k_])} |")
    L += ["", "## Table A4. Strang splitting of rotation and force (G09-H CI model, T = 6)", "",
          "| $|k|$ | n = 6 | n = 60 | n = 600 | n = 6000 | order |".replace("$|k|$", "$\\vert k\\vert$"),
          "|---|---|---|---|---|---|"]
    for kn in (1.0, 4.0, 16.0):
        rr = [r for r in sp["rows"] if r["|k|"] == kn]
        L.append(f"| {kn:g} | " + " | ".join(fmt(r["global_err"]) for r in rr) +
                 f" | {sp[f'global_order_k{kn:g}']:.3f} |")
    L += ["", "The unsplit two-sided step is exact in one step (Table A2).", "",
          "## Table A5. Cost on $2^{20}$ k-points (median of 3, two threads)", "",
          "| route | wall s | speed-up vs eigh | max rel. diff. vs eigh |", "|---|---|---|---|",
          f"| two-sided apply | {co['wall_s']['two_sided_apply']:.2f} | {co['speedup_two_sided_vs_eigh']:.2f} | "
          f"{fmt(co['max_rel_diff_two_vs_eigh'])} |",
          f"| Newton polynomial (4×4) | {co['wall_s']['poly_matrix']:.2f} | {co['speedup_poly_vs_eigh']:.2f} | "
          f"{fmt(co['max_rel_diff_poly_vs_eigh'])} |",
          f"| G09-H eigh (`u_propagate`) | {co['wall_s']['eigh_u_propagate']:.2f} | 1.00 | — |", ""]
    summ["task2"] = {"gen_PASS": g["PASS"], "exp_PASS": e["PASS"], "inv_PASS": iv["PASS"],
                     "exp_over_eps_cond": {m: e["random"][m]["max_over_eps_cond"] for m in ("two_sided", "poly", "eigh")},
                     "special_max": e["special_max"], "strang_order": {k: v for k, v in sp.items() if "order" in k},
                     "cost_s": co["wall_s"]}

    # ---------------- Task 3: gate ----------------
    gate_a = {f: get("NC", f, 0.0625, 6.0)["CR"]["0.001"] for f in FAMS}
    cr14 = get("NC", "gauss", 0.25, 6.0)["CR"]["0.001"]
    cr116 = gate_a["gauss"]
    fr14 = get("NC", "gauss", 0.25, 6.0)["rank_fraction"]["0.001"]
    fr116 = get("NC", "gauss", 0.0625, 6.0)["rank_fraction"]["0.001"]
    gate = {"a_CR_eps1/16": gate_a, "a_pass": all(v >= 10 for v in gate_a.values()),
            "b_CR_1/4": cr14, "b_CR_1/16": cr116, "b_pass": cr116 >= cr14}
    gate["G_T3_pass"] = gate["a_pass"] and gate["b_pass"]
    gate["N1"] = {"CR_lt_3": cr116 < 3, "frac_1/4": fr14, "frac_1/16": fr116,
                  "frac_not_below": fr116 >= fr14, "met": (cr116 < 3) and (fr116 >= fr14)}
    summ["gate"] = gate
    L += ["## Table B1. Gate G-T3 (NC, τ = 1e-3, t = T = 6)", "",
          "| family | N | $r^{lb}$ (m1, m2) | $r$ HOSVD (m1, m2) | dense $n$ | CR | rank fraction |", "|---|---|---|---|---|---|---|"]
    for f in FAMS:
        s = get("NC", f, 0.0625, 6.0)
        L.append(f"| {f} | {s['N']} | {s['rank_lb']['m1']['0.001']}, {s['rank_lb']['m2']['0.001']} | "
                 f"{s['rank_hosvd']['m1']['0.001']}, {s['rank_hosvd']['m2']['0.001']} | "
                 f"{s['dense_n']['0.001'][0]} × {s['dense_n']['0.001'][1]} | {s['CR']['0.001']:.3f} | "
                 f"{s['rank_fraction']['0.001']:.3f} |")
    L += ["", f"(a) CR ≥ 10 for every family at ε = 1/16: **{'pass' if gate['a_pass'] else 'fail'}**. "
              f"(b) gauss CR(1/16) = {cr116:.3f} ≥ CR(1/4) = {cr14:.3f}: **{'pass' if gate['b_pass'] else 'fail'}**. "
              f"G-T3: **{'PASS' if gate['G_T3_pass'] else 'FAIL'}**. N1 (CR < 3 and fraction at 1/16 not below 1/4: "
              f"{fr116:.3f} vs {fr14:.3f}): **{'met' if gate['N1']['met'] else 'not met'}**.", ""]

    # ---------------- B2: all regimes x families at (1/16, T) ----------------
    L += ["## Table B2. Common-basis ranks at ε = 1/16, t = T (HOSVD m1/m2 at τ = 1e-2, 1e-3, 1e-4)", "",
          "| regime | family | τ=1e-2 | τ=1e-3 | τ=1e-4 | dense $n$ (1e-3) | CR (1e-3) | fraction |",
          "|---|---|---|---|---|---|---|---|"]
    for reg in REGS:
        for f in FAMS:
            s = get(reg, f, 0.0625, 6.0)
            cells = [f"{s['rank_hosvd']['m1'][t]}/{s['rank_hosvd']['m2'][t]}" for t in TAUS]
            if f == "bump" and reg == "NC":
                cells[2] += "†"
            L.append(f"| {reg} | {f} | " + " | ".join(cells) +
                     f" | {s['dense_n']['0.001'][0]} × {s['dense_n']['0.001'][1]} | {s['CR']['0.001']:.2f} | "
                     f"{s['rank_fraction']['0.001']:.3f} |")
    L += ["", "† resolution-limited at τ = 1e-4 (Table B6).", ""]

    # ---------------- B3: components incl. coherences ----------------
    L += ["## Table B3. Component ranks (own norm, τ = 1e-3), norms and signed structure at ε = 1/16, t = T", "",
          "| regime | family | $u_0$ | $u_x$ | $u_y$ | $u_z$ | $\\Vert u_x\\Vert,\\Vert u_y\\Vert$ / $\\Vert u\\Vert$ | "
          "neg. mass / trace | $L^1$/trace |", "|---|---|---|---|---|---|---|---|---|"]
    for reg in REGS:
        for f in FAMS:
            s = get(reg, f, 0.0625, 6.0)
            rc = [s["rank_comp"][str(c)]["0.001"] for c in range(4)]
            cn = s["comp_norm_rel"]
            L.append(f"| {reg} | {f} | {rc[0]} | {rc[1]} | {rc[2]} | {rc[3]} | {cn[1]:.3f}, {cn[2]:.3f} | "
                     f"{s['neg_mass_over_trace']:.3f} | {s['L1_over_trace']:.3f} |")
    L.append("")

    # ---------------- B4: scaling exponents ----------------
    epsf = (0.25, 0.125, 0.0625)
    tf = (1.5, 3.0, 4.5, 6.0)
    expo = {}
    L += ["## Table B4. Scaling exponents of the common rank $r=\\max_a r_a(10^{-3})$ and of the dense dimension "
          "$n=\\max_a n_a(10^{-3})$", "",
          "$\\alpha_\\varepsilon$: slope against $1/\\varepsilon$ over ε ∈ {1/4, 1/8, 1/16} at t = T; $\\alpha_t$: slope "
          "against t over t ∈ {1.5, 3, 4.5, 6} at ε = 1/16.", "",
          "| regime | family | $\\alpha_\\varepsilon(r)$ | $\\alpha_\\varepsilon(n)$ | $\\alpha_t(r)$ | $\\alpha_t(n)$ | "
          "r at ε = 1/4, 1/8, 1/16 | r at t = 1.5 … 6 |", "|---|---|---|---|---|---|---|---|"]
    for reg in REGS:
        for f in FAMS:
            re_ = [rmax(get(reg, f, e_, 6.0)) for e_ in epsf]
            ne_ = [nmax(get(reg, f, e_, 6.0)) for e_ in epsf]
            rt_ = [rmax(get(reg, f, 0.0625, t_)) for t_ in tf]
            nt_ = [nmax(get(reg, f, 0.0625, t_)) for t_ in tf]
            a = {"alpha_eps_r": slope(1 / np.array(epsf), re_), "alpha_eps_n": slope(1 / np.array(epsf), ne_),
                 "alpha_t_r": slope(np.array(tf), rt_), "alpha_t_n": slope(np.array(tf), nt_),
                 "r_eps": re_, "r_t": rt_}
            expo[f"{reg}_{f}"] = a
            L.append(f"| {reg} | {f} | {f2(a['alpha_eps_r'])} | {f2(a['alpha_eps_n'])} | {f2(a['alpha_t_r'])} | "
                     f"{f2(a['alpha_t_n'])} | {', '.join(map(str, re_))} | {', '.join(map(str, rt_))} |")
    summ["exponents"] = expo
    L.append("")

    # ---------------- B5: NC eps-scan ----------------
    L += ["## Table B5. NC, t = T: width scan (τ = 1e-3)", "",
          "| family | ε | N | r HOSVD (m1, m2) | dense $n$ | CR | fraction |", "|---|---|---|---|---|---|---|"]
    for f in FAMS:
        for e_ in EPS:
            s = get("NC", f, e_, 6.0)
            L.append(f"| {f} | {e_:g} | {s['N']} | {s['rank_hosvd']['m1']['0.001']}, {s['rank_hosvd']['m2']['0.001']} | "
                     f"{s['dense_n']['0.001'][0]} × {s['dense_n']['0.001'][1]} | {s['CR']['0.001']:.2f} | "
                     f"{s['rank_fraction']['0.001']:.3f} |")
    L.append("")

    # ---------------- B6: resolution ----------------
    L += ["## Table B6. Resolution check (NC, ε = 1/16, t = T; h and h/2)", "",
          "| family | N | HOSVD m1 (1e-2, 1e-3, 1e-4) | HOSVD m2 | components at 1e-4 | imag. residual |",
          "|---|---|---|---|---|---|"]
    res = {}
    for f in ("gauss", "bump"):
        rows = []
        for ref in (1, 2):
            s = get("NC", f, 0.0625, 6.0, ref)
            rows.append(s)
            L.append(f"| {f} | {s['N']} | {', '.join(str(s['rank_hosvd']['m1'][t]) for t in TAUS)} | "
                     f"{', '.join(str(s['rank_hosvd']['m2'][t]) for t in TAUS)} | "
                     f"{', '.join(str(s['rank_comp'][str(c)]['0.0001']) for c in range(4))} | {fmt(s['imag_residual'])} |")
        ok = {}
        for t in TAUS:
            vals = [(rows[0]["rank_hosvd"][m][t], rows[1]["rank_hosvd"][m][t]) for m in ("m1", "m2")]
            vals += [(rows[0]["rank_comp"][str(c)][t], rows[1]["rank_comp"][str(c)][t]) for c in range(4)]
            ok[t] = all(abs(a - b) <= max(1, 0.02 * max(a, b)) for a, b in vals)
        res[f] = ok
    summ["resolution_pass"] = res
    L += ["", "Tolerance max(1, 2 %): " + "; ".join(f"{f}: " + ", ".join(f"τ={t} {'pass' if v else 'FAIL'}"
                                                            for t, v in ok.items()) for f, ok in res.items()) + ".", ""]

    # ---------------- B7: adapted ----------------
    L += ["## Table B7. Characteristic-adapted scaled-polar ranks (NC gauss, t = T; HOSVD ρ/φ)", "",
          "Registered diagnostic (lab frame) and the post-hoc co-moving test of Amendment 2 (P1, P2).", "",
          "| ε | Cartesian m1/m2 (1e-3) | polar lab (1e-2, 1e-3, 1e-4) | polar co-moving (1e-2, 1e-3, 1e-4) |",
          "|---|---|---|---|"]
    pol = {(p["eps"], p["frame"]): p for p in comov["polar"]}
    car = {(p["eps"], p["frame"]): p for p in comov["cartesian"]}
    adapt = {}
    for e_ in (0.25, 0.125, 0.0625, 0.03125):
        lab, cm = pol[(e_, "lab")], pol[(e_, "comoving")]
        cs = get("NC", "gauss", e_, 6.0) if e_ in EPS else None
        cc = f"{cs['rank_hosvd']['m1']['0.001']}/{cs['rank_hosvd']['m2']['0.001']}" if cs else "—"
        L.append(f"| {e_:g} | {cc} | " + ", ".join(f"{lab['rank_hosvd']['rho'][t]}/{lab['rank_hosvd']['phi'][t]}" for t in TAUS)
                 + " | " + ", ".join(f"{cm['rank_hosvd']['rho'][t]}/{cm['rank_hosvd']['phi'][t]}" for t in TAUS) + " |")
        adapt[e_] = {"lab": max(lab["rank_hosvd"]["rho"]["0.001"], lab["rank_hosvd"]["phi"]["0.001"]),
                     "comoving": max(cm["rank_hosvd"]["rho"]["0.001"], cm["rank_hosvd"]["phi"]["0.001"]),
                     "cartesian": rmax(cs) if cs else None}
    reg_ad = {p["eps"]: p for p in adapted}
    same = all(reg_ad[e_]["rank_hosvd"] == pol[(e_, "lab")]["rank_hosvd"] for e_ in (0.25, 0.125, 0.0625))
    cm_vals = [adapt[e_]["comoving"] for e_ in (0.25, 0.125, 0.0625, 0.03125)]
    p1 = (max(cm_vals) - min(cm_vals)) / np.mean(cm_vals) <= 0.4 and all(
        abs(v - np.mean(cm_vals)) / np.mean(cm_vals) <= 0.2 for v in cm_vals)
    p2 = all(car[(e_, "lab")]["rank_hosvd"] == car[(e_, "comoving")]["rank_hosvd"] for e_ in (0.25, 0.0625))
    summ["adapted"] = {"max_rank_1e-3": {str(k): v for k, v in adapt.items()}, "P1": bool(p1), "P2": bool(p2),
                       "registered_run_reproduced": bool(same)}
    L += ["", f"P1 (co-moving polar ranks ε-independent within ±20 %): **{'confirmed' if p1 else 'refuted'}** "
              f"(max rank at 1e-3: {', '.join(map(str, cm_vals))}). P2 (Cartesian ranks identical in both frames): "
              f"**{'confirmed' if p2 else 'refuted'}**. Lab-frame polar ranks reproduce the registered run: {same}.", ""]

    # ---------------- CSV of all states ----------------
    with open(out / "g09j_states.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        hdr = ["regime", "family", "eps", "sigma", "t", "N", "L", "refine"]
        for t in TAUS:
            hdr += [f"hosvd_m1_{t}", f"hosvd_m2_{t}", f"lb_m1_{t}", f"lb_m2_{t}"] + \
                   [f"comp{c}_{t}" for c in range(4)] + [f"n1_{t}", f"n2_{t}", f"CR_{t}", f"frac_{t}"]
        hdr += ["normrel_u0", "normrel_ux", "normrel_uy", "normrel_uz", "neg_mass_over_trace", "L1_over_trace",
                "imag_residual", "run"]
        w.writerow(hdr)
        for s in sorted(S, key=lambda s: (s["refine"], REGS.index(s["regime"]), FAMS.index(s["family"]),
                                          -s["eps"], s["t"])):
            row = [s["regime"], s["family"], s["eps"], s["sigma"], s["t"], s["N"], s["L"], s["refine"]]
            for t in TAUS:
                row += [s["rank_hosvd"]["m1"][t], s["rank_hosvd"]["m2"][t], s["rank_lb"]["m1"][t], s["rank_lb"]["m2"][t]]
                row += [s["rank_comp"][str(c)][t] for c in range(4)]
                row += [s["dense_n"][t][0], s["dense_n"][t][1], f"{s['CR'][t]:.4f}", f"{s['rank_fraction'][t]:.4f}"]
            row += [f"{x:.5f}" for x in s["comp_norm_rel"]]
            row += [f"{s['neg_mass_over_trace']:.5f}", f"{s['L1_over_trace']:.5f}", f"{s['imag_residual']:.2e}", s["_run"]]
            w.writerow(row)

    # ---------------- figures ----------------
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                         "font.family": "DejaVu Sans"})
    # Fig 1: splitting
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for kn, ls in ((1.0, "-"), (4.0, "--"), (16.0, ":")):
        rr = [r for r in sp["rows"] if r["|k|"] == kn]
        ax.loglog([r["n"] for r in rr], [r["global_err"] for r in rr], ls=ls, color=INK, lw=1.6, marker="o", ms=4)
        ax.annotate(f"|k| = {kn:g}", (rr[-1]["n"], rr[-1]["global_err"]), textcoords="offset points", xytext=(6, 0),
                    va="center", fontsize=8, color=INK)
    ax.axhline(e["random"]["two_sided"]["abs_max"], color=COL["gauss"], lw=1.6)
    ax.text(7, e["random"]["two_sided"]["abs_max"] * 2.2,
            f"unsplit two-sided step, one step: max error {fmt(e['random']['two_sided']['abs_max'])} (Table A2)",
            color=INK, fontsize=8)
    ax.set_xlabel("Strang steps n over T = 6")
    ax.set_ylabel("max |U_n − exp(T M)|")
    ax.set_title("Strang splitting of rotation and force vs the coupled step")
    ax.set_xlim(4, 6e4)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig1_split.png", dpi=170)
    plt.close(fig)

    # Fig 2: spectra
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.7))
    ax = axs[0]
    for f in FAMS:
        s = get("NC", f, 0.0625, 6.0)
        y = 10 ** np.array(s["spectra_log10"]["m1"])
        ax.semilogy(np.arange(1, len(y) + 1), y, color=COL[f], lw=1.6, label=f"{f} (n₁ = {s['dense_n']['0.001'][0]})")
    ax.axhline(1e-3, color=INK2, lw=0.8, ls="--")
    ax.set_title("NC, ε = 1/16, t = T: mode-1 spectra")
    ax.set_xlabel("index i")
    ax.set_ylabel("σᵢ / ‖u‖_F")
    ax.set_xlim(0, 320)
    ax.set_ylim(1e-7, 1.5)
    ax.legend(frameon=False, loc="upper right")
    style(ax)
    ax = axs[1]
    for reg in REGS:
        s = get(reg, "gauss", 0.0625, 6.0)
        y = 10 ** np.array(s["spectra_log10"]["m1"])
        ax.semilogy(np.arange(1, len(y) + 1), y, color=COL["gauss"], ls=LS[reg], lw=1.6,
                    label={"R1a": "R1a rank-one aligned", "R1r": "R1r rank-one rotated 36°", "C2": "C2 commuting",
                           "NC": "NC noncommuting"}[reg])
    ax.axhline(1e-3, color=INK2, lw=0.8, ls="--")
    ax.set_title("gauss, ε = 1/16, t = T: force regimes")
    ax.set_xlabel("index i")
    ax.set_xlim(0, 160)
    ax.legend(frameon=False, loc="upper right")
    s1 = {reg: 10 ** get(reg, "gauss", 0.0625, 6.0)["spectra_log10"]["m1"][0] for reg in REGS}
    ax.text(106, 4e-4, "σ₁/‖u‖_F:\n" + f"R1a {s1['R1a']:.3f}, R1r {s1['R1r']:.3f}\n"
            f"C2 {s1['C2']:.3f}, NC {s1['NC']:.3f}\nR1r, C2: one packet\n(rank 1) + a faint\noblique transfer line",
            fontsize=7, color=INK2, va="top")
    ax.set_ylim(1e-7, 1.5)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig2_spectra.png", dpi=170)
    plt.close(fig)

    # Fig 3: scaling
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.7))
    ax = axs[0]
    for f in FAMS:
        r = [rmax(get("NC", f, e_, 6.0)) for e_ in EPS]
        n = [nmax(get("NC", f, e_, 6.0)) for e_ in EPS]
        ax.loglog([1 / x for x in EPS], r, color=COL[f], lw=1.6, marker="o", ms=4, label=f"{f}: rank")
        ax.loglog([1 / x for x in EPS], n, color=COL[f], lw=1.0, ls="--", marker="s", ms=3)
    ax.plot([], [], color=INK2, lw=1.0, ls="--", marker="s", ms=3, label="dense dimension n (dashed)")
    ax.set_xlabel("1/ε")
    ax.set_ylabel("max_a r_a(1e-3), max_a n_a(1e-3)")
    ax.set_title("NC, t = T: rank tracks the dense dimension")
    ax.legend(frameon=False, loc="upper left")
    plain_log_ticks(ax, xt=[1, 2, 4, 8, 16], yt=[10, 20, 50, 100, 200])
    style(ax)
    ax = axs[1]
    for f in FAMS:
        r = [rmax(get("NC", f, 0.0625, t_)) for t_ in tf]
        ax.loglog(tf, r, color=COL[f], lw=1.6, marker="o", ms=4, label=f)
    ax.set_xlabel("t")
    ax.set_ylabel("max_a r_a(1e-3)")
    ax.set_title("NC, ε = 1/16: growth in time")
    ax.legend(frameon=False, loc="lower right")
    plain_log_ticks(ax, xt=[1.5, 3, 4.5, 6], yt=[20, 30, 50, 100])
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig3_scaling.png", dpi=170)
    plt.close(fig)

    # Fig 4: compression ratio by regime and family
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    wbar = 0.19
    for j, f in enumerate(FAMS):
        vals = [get(reg, f, 0.0625, 6.0)["CR"]["0.001"] for reg in REGS]
        xs = np.arange(len(REGS)) + (j - 1.5) * (wbar + 0.012)
        ax.bar(xs, vals, width=wbar, color=COL[f], label=f, edgecolor="white", linewidth=0.8)
    ax.axhline(10, color=INK, lw=1.0, ls="--")
    ax.text(-0.45, 10.25, "gate (a): CR ≥ 10", ha="left", fontsize=8, color=INK)
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xticks(range(len(REGS)))
    ax.set_xticklabels(["R1a\nrank-one aligned", "R1r\nrank-one rotated 36°", "C2\ncommuting", "NC\nnoncommuting CI"])
    ax.set_ylabel("CR(1e-3) = dense / Tucker-2 storage")
    ax.set_title("ε = 1/16, t = T: only the axis-aligned geometry compresses")
    ax.legend(frameon=False, ncol=4, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    ax.set_ylim(0, 12)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig4_cr.png", dpi=170)
    plt.close(fig)

    # Fig 5: adapted coordinates
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    ee = (0.25, 0.125, 0.0625, 0.03125)
    ax.loglog([1 / x for x in ee[:3]], [adapt[x]["cartesian"] for x in ee[:3]], color=INK, lw=1.6, marker="o", ms=4)
    ax.loglog([1 / x for x in ee], [adapt[x]["lab"] for x in ee], color=COL["gauss"], lw=1.6, ls="--", marker="s", ms=4)
    ax.loglog([1 / x for x in ee], [adapt[x]["comoving"] for x in ee], color=COL["gauss"], lw=1.6, marker="D", ms=4)
    ax.annotate("Cartesian (P₁, P₂)", (16, adapt[0.0625]["cartesian"]), textcoords="offset points", xytext=(-110, 6),
                fontsize=8, color=INK)
    ax.annotate("scaled polar, lab frame", (32, adapt[0.03125]["lab"]), textcoords="offset points", xytext=(-130, 2),
                fontsize=8, color=INK)
    ax.annotate("scaled polar, co-moving", (32, adapt[0.03125]["comoving"]), textcoords="offset points",
                xytext=(-125, 8), fontsize=8, color=INK)
    ax.set_xlabel("1/ε")
    ax.set_ylabel("max HOSVD rank at 1e-3")
    ax.set_title("NC gauss, t = T: the rank growth is geometric")
    ax.set_ylim(8, 150)
    plain_log_ticks(ax, xt=[4, 8, 16, 32], yt=[10, 20, 50, 100])
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig5_adapted.png", dpi=170)
    plt.close(fig)

    # Fig 6: fields (recomputed with the same module, gauss eps = 1/16, t = T)
    cmap = LinearSegmentedColormap.from_list("div", [COL["gauss"], "#f2f2f2", COL["bump"]])
    fam = family("gauss", 0.0625)
    N, Lx = grid_for(fam)
    fh = initial_hat(fam, N, Lx)
    P = -Lx + (2 * Lx / N) * np.arange(N)
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.5))
    fld = {}
    for ax, reg in zip(axs, ("R1r", "C2", "NC")):
        b, F, c = regime(reg)
        u0 = to_P(propagate(b, F, c, fh, fam["w"], 6.0, N, Lx), N, Lx)[0].real
        fld[reg] = float(np.abs(u0).max())
        v = np.abs(u0).max()
        im = ax.imshow(u0.T / v, origin="lower", extent=(P[0], P[-1], P[0], P[-1]), cmap=cmap,
                       norm=SymLogNorm(linthresh=1e-3, vmin=-1, vmax=1, base=10), interpolation="nearest")
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
        s = get(reg, "gauss", 0.0625, 6.0)
        ax.set_title(f"{reg}: u₀/max|u₀| (signed log), rank {rmax(s)} / n {nmax(s)}", fontsize=9)
        ax.set_xlabel("P₁")
        ax.set_ylabel("P₂")
        ax.tick_params(labelsize=7)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig6_fields.png", dpi=170)
    plt.close(fig)

    (out / "g09j_tables.md").write_text("\n".join(L) + "\n")
    (out / "g09j_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({"gate": gate, "resolution": res, "adapted": summ["adapted"]}, indent=1))


if __name__ == "__main__":
    main()
