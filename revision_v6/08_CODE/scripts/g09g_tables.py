#!/usr/bin/env python3
"""G09-G: tables and figures from the recorded run JSONs (read-only; no numerics are recomputed).

Usage: g09g_tables.py OUTDIR --runs RUNS_DIR
Reads RUNS_DIR/S20261113-02_G09G_{algebra, L1_*, L2_*_v2}/*.json and writes g09g_tables.md, g09g_time.png,
g09g_space.png into OUTDIR.
"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402

import numpy as np  # noqa: E402

# palette: dataviz reference categorical slots 1-4 (validated light mode; aqua/yellow below 3:1 on the surface,
# relieved by direct labels, distinct markers and the tables)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MK = ["o", "s", "^", "D"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load(runs, rid, name):
    return json.loads((runs / rid / name).read_text())


def e(x, d=2):
    return f"{x:.{d}e}"


def table(rows, head):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    runs, out = pathlib.Path(a.runs), pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    P = "S20261113-02_G09G_"
    alg = load(runs, P + "algebra", "g09g_algebra.json")
    l1 = {k: load(runs, P + "L1_" + k, f"g09g_level1_{k}.json") for k in ("equiv", "conv", "nonphys", "transfer")}
    l2 = {k: load(runs, P + f"L2_{k}_v2", f"g09g_level2_{k}.json")
          for k in ("ref", "timeR", "timeU", "spaceP", "spaceR", "equiv", "adapt")}
    md = ["# G09-G tables (generated from the recorded run JSONs)", ""]

    md += ["## T1. Independent symbolic closure check (exact rationals)", ""]
    rows = []
    for c in alg["part1"]["cases"]:
        rows.append([c["N"], c["K"], c["convention"] + (" (generic dH)" if c["generic_dH"] else ""), c["n_source_modes"],
                     f"{c['rot']['min_order_change']}..{c['rot']['max_order_change']}",
                     f"{c['force']['min_order_change']}..{c['force']['max_order_change']}",
                     f"{c['force_pb']['min_order_change']}..{c['force_pb']['max_order_change']}",
                     c["pb_raising_equals_adag_adag"],
                     e(c["submitted_rot_maxdiff"]) if c.get("submitted_rot_maxdiff") is not None else "-",
                     e(c["submitted_force_maxdiff"]) if c.get("submitted_force_maxdiff") is not None else "-"])
    md += [table(rows, ["N", "K", "convention", "modes", "rotation dK", "MQCLE force dK", "PBME force dK",
                        "PBME raise = a+a+/4", "max diff R (submitted)", "max diff G (submitted)"]), ""]

    p2 = alg["part2"]
    md += ["## T2. Metric structure of the coefficient generator (submitted matrices)", ""]
    rows = [[m["N"], m["K"], m["parity"], m["convention"], m["M"], e(m["G_skew_R"], 1), e(m["G_sym_force"], 1),
             e(m["W_skew_R"], 1), e(m["W_sym_force"]), f"{m['cond_G']:.1f}"] for m in p2["metric_structure"]]
    md += [table(rows, ["N", "K", "parity", "convention", "M", "G-skew defect R", "G-sym defect G_j",
                        "W-skew defect R", "W-sym defect G_j", "cond G"]), ""]
    md += [f"Gram matrices on Ran B_u (u0, ux, uy, uz): W: {p2['gram_W']}; G: {p2['gram_G']}.", "",
           f"Readout of physical data plus a vacuum component alpha e_0 (alpha = 0.1): ‖D_W c − u‖ = "
           f"{e(p2['readout']['DuW_error'])}, ‖D_G c − u‖ = {e(p2['readout']['DuG_error'])}; D_W e_0 = "
           f"{p2['readout']['DuW_e0']}.", ""]

    md += ["## T3. Level I (frozen R, 2-D momentum DG): 11-mode vs 4-field vs exact Fourier", ""]
    rows = []
    for r in l1["equiv"]["records"]:
        rows.append([r["mesh"], r["case"], r["ndof_scalar"], r["cheb_degree"], e(r["c_minus_Bu_u_rel"], 1),
                     e(r["traceless_minus_full_rel"], 1), e(r["eps_phys_G"], 1), e(r["err_vs_exact_rel"]),
                     e(r["norm_u_rel_change"], 1), e(r["normG_rel_change"], 1), f"{r['normW_rel_change']:+.4f}",
                     e(r["trace_change"], 1)])
    md += [table(rows, ["mesh", "case", "dofs/field", "Cheb m", "‖c − B_u u‖/‖c‖", "traceless vs full",
                        "eps_phys (G)", "error vs exact", "Δ‖u‖/‖u‖", "Δ‖c‖_G/‖c‖_G", "Δ‖c‖_W/‖c‖_W", "d trace"]), ""]
    rows = []
    for r in l1["equiv"]["records"]:
        if "arnoldi" in r:
            for lab, v in r["arnoldi"].items():
                rows.append([r["case"], lab, e(v["err4_vs_cheb"], 1), e(v["euclid11_eps_phys_G"], 1),
                             e(v["euclid11_minus_Bu_a4_rel"], 1), e(v["G11_minus_Bu_a4_rel"], 1)])
    md += ["Arnoldi (data-dependent polynomial) with two inner products:", "",
           table(rows, ["case", "Krylov setting", "4-field Krylov error", "11-mode Euclid: eps_phys",
                        "11-mode Euclid vs B_u(4-field)", "11-mode G vs B_u(4-field)"]), ""]
    rows = [[r["case"], r["kind"], r["N"], r["p"], e(r["err_rel"])] for r in l1["conv"]["records"]]
    md += ["Spatial convergence (4 fields; error against the L2 projection of the exact solution):", "",
           table(rows, ["case", "kind", "N cells/axis", "p", "rel. error"]), ""]
    md += ["Observed h-orders: " + "; ".join(f"{o['case']} p={o['p']} h={o['h'][0]}->{o['h'][1]}: {o['order']:.2f}"
                                             for o in l1["conv"]["orders"]), ""]
    rows = [[s["case"], e(s["max_rel_change_normG"], 1), e(s["max_rel_change_block_norms"], 1),
             f"{s['W_norm_range_rel'][0]:.4f}..{s['W_norm_range_rel'][1]:.4f}", e(s["max_DuG_minus_u_rel"], 1),
             e(s["max_DuW_minus_u_rel"]), e(s["DuG_full_vs_traceless_rel"], 1), e(s["DuW_full_vs_traceless_rel"])]
            for s in l1["nonphys"]["summary"]]
    md += ["Non-physical V_2 data (physical + vacuum + two-coherence components):", "",
           table(rows, ["case", "max Δ‖c‖_G", "max d(block G-norms)", "‖c‖_W range", "max ‖D_G c − u‖",
                        "max ‖D_W c − u‖", "D_G: full vs traceless", "D_W: full vs traceless"]), ""]
    t = l1["transfer"]
    md += ["Transfers and counterexamples:", "",
           table([["common injection (I x J)", e(t["common_injection"]["eps_phys_G"], 1),
                   f"J^T J - I: {e(t['common_injection']['JTJ_minus_I'], 1)}"],
                  ["common L2 coarsening", e(t["common_coarsening"]["eps_phys_G"], 1),
                   f"norm^2 loss {e(t['common_coarsening']['norm_loss_sq'])} = ledger {e(t['common_coarsening']['ledger_sq'])}"],
                  ["order-0 row coarsened alone", e(t["counterexample_componentwise_coarsening"]["order0_only"]["eps_phys_G"]), ""],
                  ["order-2 rows coarsened alone", e(t["counterexample_componentwise_coarsening"]["order2_only"]["eps_phys_G"]), ""],
                  ["componentwise limiter", e(t["counterexample_componentwise_limiter"]["eps_phys_G"]), ""]]
                 + [[f"force split by Hermite order ({r['case']})", e(r["orderwise_split_eps_phys_G"]),
                     f"error vs exact {e(r['orderwise_split_err_rel'])}"] for r in t["splitting"]]
                 + [[f"Strang split by direction ({r['case']})", e(max(d["eps_phys_G"] for d in r["direction_strang"]), 1),
                     "one-step errors " + ", ".join(e(d["err_rel"]) for d in r["direction_strang"])] for r in t["splitting"]],
                 ["operation", "eps_phys (G)", "note"]), ""]

    md += ["## T4. Level II (full composition, exact quantum reference): temporal convergence", ""]
    for cfg in ("timeR", "timeU"):
        d = l2[cfg]
        md += [f"{'Resolved' if cfg == 'timeR' else 'Under-resolved'} mesh: {d['ncell']} cells, p = {d['p']}, nR = {d['nR']}; "
               f"semi-discrete error vs quantum {e(d['semi_discrete_err_vs_quantum'])}; Lambda = {d['lambda']:.1f}.", ""]
        rows = []
        for s, v in d["schemes"].items():
            rows.append([s] + [e(r["err_vs_semidiscrete"]) for r in v["rows"]]
                        + [", ".join(f"{o:.2f}" for o in v["orders"])]
                        + [f"{v['richardson_estimate_vs_true_second_finest'][0]:.3e} / {v['richardson_estimate_vs_true_second_finest'][1]:.3e}"])
        n = len(next(iter(d["schemes"].values()))["rows"])
        md += [table(rows, ["scheme"] + [f"step set {i + 1}" for i in range(n)] + ["observed orders", "Richardson est. / true"]), ""]
        md += ["Steps: lie/strang n = 16, 32, 64, 128, 256; yoshida4 n = 8, 16, 32, 64, 128 (T = 2 pi).", ""]
    md += ["## T5. Level II spatial convergence (unsplit Chebyshev, semi-discrete exact)", ""]
    rows = [[r["kind"], r["ncell"], r["p"], r["nR"], r["LP"], e(r["err_rel"]), e(r["norm_change"], 1), e(r["trace_change"], 1)]
            for k in ("spaceP", "spaceR") for r in l2[k]["rows"]]
    md += [table(rows, ["kind", "P cells", "p", "nR", "box", "rel. error vs quantum", "Δ‖u‖/‖u‖", "d trace"]), ""]
    eq = l2["equiv"]
    md += ["## T6. Level II 11-mode vs 4-field (Strang A, 64 steps; both trace conventions)", "",
           table([["max ‖c − B_u u‖/‖c‖", e(max(r["c_minus_Bu_u_rel"] for r in eq["rows"]), 1)],
                  ["max traceless vs full", e(max(r["traceless_minus_full_rel"] for r in eq["rows"]), 1)],
                  ["max eps_phys (G)", e(max(r["eps_phys_G"] for r in eq["rows"]), 1)],
                  ["‖c‖_G drift", e(max(abs(r["normG"] / eq["initial"]["normG"] - 1) for r in eq["rows"]), 1)],
                  ["‖u‖ drift", e(max(abs(r["norm_u"] / eq["initial"]["norm_u"] - 1) for r in eq["rows"]), 1)],
                  ["‖c‖_W range (relative)", f"{eq['W_norm_range_rel'][0]:.4f}..{eq['W_norm_range_rel'][1]:.4f}"],
                  ["trace drift", e(max(abs(r["trace_u"] - eq["initial"]["trace"]) for r in eq["rows"]), 1)],
                  ["unsplit Chebyshev: ‖c − B_u u‖/‖c‖", e(eq["cheb"]["c_minus_Bu_u_rel"], 1)],
                  ["wall time 11 / 4 (Strang, VM)", f"{eq['wall_ratio']:.2f}"],
                  ["min eigenvalue of rho_W at nodes (numerical, T)", f"{eq['min_eig_rhoW_numerical_nodes']:.4f}"]],
                 ["quantity", "value"]), ""]
    ad = l2["adapt"]
    md += ["## T7. Level II adaptivity (modal tails, common mesh, Yoshida-4, 64 steps)", "",
           table([[f"{s['tol_r']:.0e}", s["buffer"], f"{s['mean_ndof_P']:.1f}", s["final_ndof_P"], e(s["err_vs_quantum"]),
                   e(s["ledger_sq"], 1), s["capped_events"]] for s in ad["adaptive_sweep_4"]],
                 ["tol_r", "buffer", "mean P dofs", "final P dofs", "error vs quantum", "ledger (norm^2)", "capped"]), "",
           table([[u["ncell"], u["p"], u["ndof_P"], e(u["err_vs_quantum"])] for u in ad["uniform"]],
                 ["uniform P cells", "p", "P dofs", "error vs quantum"]), "",
           f"11-mode adaptive run with the G-metric indicator: same mesh sequence as the 4-field run = "
           f"{ad['adaptive_11_G']['same_mesh_sequence_as_4']}, ‖c − B_u u‖/‖c‖ = {e(ad['adaptive_11_G']['c_minus_Bu_u_rel'], 1)}, "
           f"eps_phys = {e(ad['adaptive_11_G']['eps_phys_G'], 1)}; Euclidean-c indicator: same sequence = "
           f"{ad['adaptive_11_euclid']['same_mesh_sequence_as_4']} (here), eps_phys = {e(ad['adaptive_11_euclid']['eps_phys_G'], 1)}. "
           f"4-field: trace change {e(ad['adaptive_4']['trace_change'], 1)}, norm^2 change {e(ad['adaptive_4']['norm_sq_change'], 1)} "
           f"vs ledger {e(ad['adaptive_4']['ledger_sq'], 1)}.", ""]
    (out / "g09g_tables.md").write_text("\n".join(md))

    # ---- figures ------------------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
    names = {"lie": "Lie", "strangA": "Strang A (stream | rot+force)", "strangB": "Strang B (rot, force split)",
             "yoshida4": "Yoshida-4 (Strang A)"}
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    styles = {"lie": dict(ls="-", z=2), "strangA": dict(ls="-", z=4), "strangB": dict(ls=(0, (4, 2)), z=3),
              "yoshida4": dict(ls="-", z=2)}
    ticks = [0.025, 0.05, 0.1, 0.2, 0.4, 0.8]
    for ax, cfg, ttl in ((axs[0], "timeR", "resolved mesh (spatial error 6.4e-6)"),
                         (axs[1], "timeU", "under-resolved mesh (spatial error 2.1e-3)")):
        d = l2[cfg]
        for i, (s_, v) in enumerate(d["schemes"].items()):
            dt = [r["dt"] for r in v["rows"]]
            er = [r["err_vs_semidiscrete"] for r in v["rows"]]
            ax.loglog(dt, er, color=C[i], marker=MK[i], ms=5 if s_ != "strangB" else 4, lw=2, ls=styles[s_]["ls"],
                      zorder=styles[s_]["z"], label=names[s_])
        ax.axhline(d["semi_discrete_err_vs_quantum"], color=INK2, lw=1, ls=":")
        ax.text(0.9, d["semi_discrete_err_vs_quantum"] * 1.3, "spatial error vs quantum", color=INK2, fontsize=7.5,
                ha="right")
        ax.set_title(ttl, fontsize=9, color=INK)
        ax.set_xlabel("time step dt  (T = 2\u03c0)")
        for sl, y0, lab in ((2, 2e-3, "slope 2"), (4, 4e-6, "slope 4")):
            xs = np.array([0.03, 0.2])
            ax.loglog(xs, y0 * (xs / xs[0]) ** sl, color=INK2, lw=0.8, ls="--", zorder=1)
            ax.text(xs[1] * 1.06, y0 * (xs[1] / xs[0]) ** sl, lab, color=INK2, fontsize=7, va="center")
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(0.018, 1.1)
    axs[0].set_ylabel("error vs unsplit semi-discrete solution (rel.)")
    axs[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "g09g_time.png", dpi=160)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.2))
    rs = [r for r in l2["spaceP"]["rows"] if r["kind"] == "h"]
    axs[0].loglog([r["hP"] for r in rs], [r["err_rel"] for r in rs], color=C[0], marker="o", lw=2)
    axs[0].set_xlabel("P cell width h (p = 3)")
    axs[0].xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1.0, 2.0]))
    axs[0].xaxis.set_major_formatter(FixedFormatter(["0.25", "0.5", "1", "2"]))
    axs[0].xaxis.set_minor_formatter(NullFormatter())
    axs[0].set_title("momentum DG, h-refinement", fontsize=9)
    rs = [r for r in l2["spaceP"]["rows"] if r["kind"] == "p"]
    axs[1].semilogy([r["p"] for r in rs], [r["err_rel"] for r in rs], color=C[0], marker="o", lw=2)
    axs[1].set_xlabel("degree p (16 cells)")
    axs[1].set_title("momentum DG, p-refinement", fontsize=9)
    rs = [r for r in l2["spaceR"]["rows"] if r["kind"] == "R"]
    axs[2].semilogy([r["nR"] for r in rs], [r["err_rel"] for r in rs], color=C[0], marker="o", lw=2)
    axs[2].set_xlabel("Fourier points in R (P: 32 cells, p = 5)")
    axs[2].set_title("position collocation", fontsize=9)
    axs[0].set_ylabel("error vs exact quantum (rel.)")
    fig.tight_layout()
    fig.savefig(out / "g09g_space.png", dpi=160)
    plt.close(fig)
    print("tables and figures written")


if __name__ == "__main__":
    main()
