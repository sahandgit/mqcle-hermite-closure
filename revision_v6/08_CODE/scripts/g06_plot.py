#!/usr/bin/env python3
"""Figure for the G06 spatial-accuracy study (reads g06_convergence.json).

(a) relative L2 error against total unknowns in the momentum box,
(b) relative L2 error against the Chebyshev work proxy of one force substep
    (certified polynomial tolerance 1e-12), for the prototype-comparable
    compact-bump problem.  Force kernel only: not a full-solver cost.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

# reference categorical palette (light), fixed order; validated with the dataviz validator
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
MARK = {1: "o", 2: "s", 3: "^", 4: "D"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json", nargs="+", help="one or more g06_convergence_*.json (lists are merged)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--problem", default="bump_CI")
    a = ap.parse_args()
    R, P = None, {"dg": [], "cd": [], "dg_adaptive": []}
    for fn in a.json:
        Ri = json.loads(Path(fn).read_text())
        if a.problem not in Ri["problems"]:
            continue
        R = R or Ri
        for key in P:
            P[key].extend(Ri["problems"][a.problem].get(key, []))
    if R is None:
        raise SystemExit(f"problem {a.problem} not found")
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), constrained_layout=True, facecolor=SURF)
    for ax, xkey, xlabel in ((axes[0], "ndof_total", "unknowns in momentum box (4 Pauli components)"),
                             (axes[1], "work_proxy_flops", "work proxy of one force substep (flops)")):
        ax.set_facecolor(SURF)
        ax.grid(True, which="major", color=GRID, lw=0.6)
        for p in (1, 2, 3, 4):
            pts = sorted((r[xkey], r["e_tot"]) for r in P["dg"] if r["p"] == [p])
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.loglog(xs, ys, color=SLOT[p - 1], lw=1.6, marker=MARK[p], ms=6.5,
                      mec=SURF, mew=1.0, label=f"DG p={p}")
            ax.annotate(f"p={p}", (xs[-1], ys[-1]), xytext=(6, (-9, 4, -3, 4)[p - 1]),
                        textcoords="offset points", color=INK, fontsize=8)
        if P.get("cd"):
            xk = "ndof_total_in_box" if xkey == "ndof_total" else "work_proxy_flops"
            pts = sorted((r[xk], r["e_tot_discrete"]) for r in P["cd"])
            xs, ys = zip(*pts)
            ax.loglog(xs, ys, color=SLOT[4], lw=1.6, marker="X", ms=7, mec=SURF, mew=1.0,
                      label="central differences (V6 prototype)")
            ax.annotate("CD", (xs[-1], ys[-1]), xytext=(5, -2), textcoords="offset points",
                        color=INK, fontsize=8)
        for r, mk in zip(P.get("dg_adaptive", []), ("P", "*", "h")):
            ax.loglog([r[xkey]], [r["e_tot"]], ls="none", marker=mk, ms=9, color=INK2, mec=SURF,
                      mew=0.8, label="adaptive: " + r["mesh"].replace("_", " "))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(xlabel, color=INK)
        ax.set_ylabel("relative L2 error vs continuum", color=INK)
    axes[0].set_title("(a) accuracy per unknown", loc="left", color=INK, fontsize=10)
    axes[1].set_title("(b) accuracy per unit work (force kernel only)", loc="left", color=INK, fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(f"G06 frozen-force step, {a.problem.replace('_', ' ')}: tau={R['tau']}, "
                 f"reference N={R['N_ref']} Fourier", color=INK, fontsize=10)
    fig.savefig(a.out, dpi=170, facecolor=SURF)
    print("written", a.out)


if __name__ == "__main__":
    main()
