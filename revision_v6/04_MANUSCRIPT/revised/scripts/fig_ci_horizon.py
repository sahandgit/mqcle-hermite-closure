#!/usr/bin/env python3
"""Figures of the conical-intersection model (fig_ci) and of the first-order horizon (fig_horizon).

Reads hashed evidence files only (paths relative to --evidence, the layout of revision_v6/13_PIPELINE_RESULTS) and writes
../figures/fig_ci.{pdf,png}, ../figures/fig_horizon.{pdf,png} and ../figures/fig_ci_horizon.provenance.json.
Style follows scripts/16_paper_figures.py of the submitted paper.
"""
import argparse, hashlib, json, math, os
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_Q, C_QCLE, C_PB, C_PF, C_CCT, C_UNC = "#000000", "#2a78d6", "#D55E00", "#882255", "#117733", "#999999"
ONE, TWO = 3.37, 6.9
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "legend.frameon": False, "legend.handlelength": 1.8, "savefig.dpi": 400, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.015, "mathtext.fontset": "stix", "font.family": "STIXGeneral",
    "axes.formatter.use_mathtext": True})

INPUTS = {  # relative path: sha256 of the file (checked against its registered package on the workstation)
    "G13_2DCI_A5_1/table_qcle_vs_qm_saved_grid.csv": None,
    "G13_2DCI_A5_1/table_methods_vs_qcle_a51.csv": "8caeb43c9dc0d67728b111c9821819bd2e1867571bb41a5edb9d438f5305c7aa",
    "REV1/A4/table_g13ci_A4.csv": None,
    "configs/g13ci_v1.yaml": "65b9c1ca93fc4d8aa26354bdffb150ac17c1653deed0ce618951fbab9ab6b0f6",
    "REV3/table_sens_a.csv": None, "REV3/table_sens_b_DW.csv": "68ca95393e34270a",
    "REV3/table_sens_b_DW0.csv": None, "REV3/table_sens_b_DWshift.csv": None,
    "REV3/table_sens_b_DW_PBME.csv": None, "REV3/table_sens_b_HOX.csv": None,
    "REV2/table_h_lean.csv": "c913d0d61eab69bf",
    "REV3/results_rev3.json": "0dff51f8ac085d357e61aa0e22bbb946e3daab061d3f08ad5edbaf69d7564f48",
    "REV4_CI_DENSE/table_rev4_ci_dense.csv": None,
    "REV4_CI_DENSE/table_rev4_ci_cond.csv": None,
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--evidence", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"))
    a = ap.parse_args()
    E = lambda r: (os.path.join(a.evidence, r) if os.path.exists(os.path.join(a.evidence, r)) or not r.startswith("configs/")
                   else os.path.join(a.evidence, "..", r))
    prov = {}
    for rel, h in INPUTS.items():
        got = sha(E(rel))
        if h is not None and not got.startswith(h):
            raise SystemExit(f"hash mismatch {rel}")
        prov[rel] = got
    cfg = yaml.safe_load(open(E("configs/g13ci_v1.yaml")))["model"]
    meta = json.load(open(E("REV3/results_rev3.json")))["D_sens"]["B"]["DW"]["meta"]
    M, wx, Vb = cfg["M"], cfg["wx"], cfg["bw"] * cfg["wx"]
    aa = math.sqrt(8 * Vb / (M * wx ** 2)); beta = Vb / aa ** 4; kap, lam = meta["kappa"], meta["lam"]
    wy = cfg["ry"] * wx; sy = (2 * M * wy) ** -0.5; Ry0 = cfg["ny0"] * sy; x0 = meta["x0"]
    lam_b = math.sqrt(4 * beta * aa ** 2 / M)
    V0 = lambda x: beta * (x ** 2 - aa ** 2) ** 2
    w0 = math.sqrt(beta * (12 * x0 ** 2 - 4 * aa ** 2) / M); sx = (2 * M * w0) ** -0.5

    qq = pd.read_csv(E("G13_2DCI_A5_1/table_qcle_vs_qm_saved_grid.csv"))
    mm = pd.read_csv(E("G13_2DCI_A5_1/table_methods_vs_qcle_a51.csv")); mm = mm[mm.reference == "R_448"]
    a4 = pd.read_csv(E("REV1/A4/table_g13ci_A4.csv"))
    TW = 500.0; TCCT = 440.0     # the comparison is shown only where every method is reliable (t <= 500)

    # ------------------------------------------------------------------ fig_ci
    dn = pd.read_csv(E("REV4_CI_DENSE/table_rev4_ci_dense.csv"))       # PF-PBME and PF-CCT orbits every 11 a.u. to t = 495
    cn = pd.read_csv(E("REV4_CI_DENSE/table_rev4_ci_cond.csv"))        # conditional estimator at 418, 462, 484 (440: registered A6)
    fig = plt.figure(figsize=(TWO, 3.5))
    gs = fig.add_gridspec(2, 3, wspace=0.32, hspace=0.12, left=0.075, right=0.995, top=0.97, bottom=0.2)
    obs = [("p2", r"$\rho^{22}$"), ("re", r"${\rm Re}\,\rho^{12}$"), ("im", r"${\rm Im}\,\rho^{12}$")]
    letters_top, letters_bot = "abc", "def"
    cols = ["t", "value", "se", "e_qcle", "neff"]
    sel = lambda d, m, o, lo, hi: d[(d.method == m) & (d.obs == o) & (d.t >= lo) & (d.t <= hi)].sort_values("t")[cols]
    stats = {}
    for j, (o, lab) in enumerate(obs):
        axt = fig.add_subplot(gs[0, j]); axb = fig.add_subplot(gs[1, j], sharex=axt)
        q = qq[qq.obs == o].sort_values("t"); q = q[q.t <= TW]
        t0 = np.concatenate([[0.0], q.t.values])
        qm = np.concatenate([[0.0], q.qm.values]); qc = np.concatenate([[0.0], q.qcle_448.values]); uq = np.concatenate([[0.0], q.u_qcle_448.values])
        axt.fill_between(t0, qc - uq, qc + uq, color=C_QCLE, alpha=0.25, lw=0)
        axt.plot(t0, qc, color=C_QCLE, lw=1.6); axt.plot(t0, qm, color=C_Q, lw=0.9)
        # every 11 a.u.: A4 analysis (reference A3) up to t = 121; A5.1 (PBME), REV4 dense runs (PF-PBME, PF-CCT orbits) after
        pb = pd.concat([sel(a4, "PBME", o, 0, 121), sel(mm, "PBME", o, 122, TW)])
        pfx = pd.concat([sel(a4, "PF-PBME", o, 0, 121), sel(dn, "PF-PBME", o, 122, TW)])
        cc = pd.concat([sel(a4, "PF-CCT", o, 0, 121), sel(mm, "PF-CCT", o, 122, 330), sel(dn, "PF-CCT", o, 331, TW)])
        ok = (cc.neff >= 20).values; kx = int(np.argmin(ok)) if (~ok).any() else len(ok)
        cc = cc.iloc[:kx]                                        # certified orbit estimates, up to the first uncertified time
        a6 = pd.concat([sel(mm, "PF-CCT (A6)", o, 0, TW), sel(cn, "PF-CCT (A6)", o, 400, 430), sel(cn, "PF-CCT (A6)", o, 450, TW)]).sort_values("t")
        stats[o] = {"n_pbme": len(pb), "n_pfpbme": len(pfx), "n_cct_orbit_certified": len(cc), "last_certified_orbit_t": float(cc.t.max()),
                    "n_conditional": len(a6)}
        for ax, col in ((axt, "value"), (axb, "e_qcle")):
            for d, c_, mk, ms, mfc in ((pb, C_PB, "o", 1.9, C_PB), (pfx, C_PF, "D", 1.9, "white")):
                ax.plot(d.t, d[col], color=c_, lw=0.8, zorder=3)
                ax.errorbar(d.t, d[col], yerr=2 * d.se, fmt=mk, ms=ms, mfc=mfc, mec=c_, ecolor=c_, elinewidth=0.6, capsize=0, mew=0.6, zorder=4)
            ax.errorbar(cc.t, cc[col], yerr=2 * cc.se, fmt="s", ms=2.6, mfc="white", mec=C_CCT, ecolor="#8cc49b", elinewidth=0.6, capsize=0, zorder=6)
            ax.errorbar(a6.t, a6[col], yerr=2 * a6.se, fmt="s", ms=3.0, color=C_CCT, elinewidth=0.8, capsize=1.5, zorder=7)
            ax.axvline(TCCT, color=C_UNC, lw=0.6, ls=":"); ax.set_xlim(0, TW)
        axt.tick_params(labelbottom=False); axt.set_ylabel(lab, labelpad=1)
        axt.text(0.0, 1.01, f"({letters_top[j]})", transform=axt.transAxes, ha="left", va="bottom", fontweight="bold")
        eps = 0.005
        axb.axhspan(-eps, eps, color=C_UNC, alpha=0.25, lw=0)
        axb.plot(q.t, q.qm - q.qcle_448, color=C_Q, lw=0.9)
        axb.axhline(0, color="0.6", lw=0.4)
        axb.set_ylim(-0.05, 0.05); axb.set_xlabel(r"$t$ (a.u.)", labelpad=1)
        axb.set_ylabel(r"error vs QCLE", labelpad=1) if j == 0 else None
        axb.text(0.0, 1.01, f"({letters_bot[j]})", transform=axb.transAxes, ha="left", va="bottom", fontweight="bold")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C_Q, lw=0.9, label="exact quantum"),
         Line2D([], [], color=C_QCLE, lw=1.6, label="QCLE reference"),
         Line2D([], [], color=C_PB, lw=0.8, marker="o", ms=2.2, label=r"PBME ($\pm2\sigma$)"),
         Line2D([], [], color=C_PF, lw=0.8, marker="D", ms=2.2, mfc="white", label=r"PF-PBME ($\pm2\sigma$)"),
         Line2D([], [], ls="none", marker="s", ms=3, mfc="white", mec=C_CCT, label=r"PF-CCT, orbits ($\pm2\sigma$)"),
         Line2D([], [], ls="none", marker="s", ms=3, color=C_CCT, label=r"PF-CCT, conditional ($\pm2\sigma$)")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.53, 0.0), columnspacing=1.6, handlelength=1.8)
    os.makedirs(a.out, exist_ok=True)
    fig.savefig(os.path.join(a.out, "fig_ci.pdf")); fig.savefig(os.path.join(a.out, "fig_ci.png"), dpi=220); plt.close(fig)

    # ------------------------------------------------------------------ fig_horizon
    fig, axs = plt.subplots(1, 3, figsize=(TWO, 2.3), constrained_layout=True)
    ax = axs[0]
    styles = [("DW", "DW", C_Q, "-"), ("DW0", "DW0", C_UNC, "--"), ("DWshift", "DWshift", C_QCLE, "-."),
              ("DW_PBME", "PBME", C_PB, ":"), ("HOX", "HOX", C_CCT, "-")]
    dw = None
    for key, lab, col, ls in styles:
        d = pd.read_csv(E(f"REV3/table_sens_b_{key}.csv")).sort_values("t")
        ax.plot(d.t, d.log10_EJ3, color=col, ls=ls, lw=1.1, label=lab)
        if key == "DW": dw = d
    t1 = 220.0; y1 = float(dw[dw.t == t1].log10_EJ3.iloc[0]); tt = np.array([t1, 660.0])
    ax.plot(tt, y1 + 2 * lam_b * (tt - t1) / math.log(10) - 1.2, color="0.3", lw=0.9, ls=(0, (4, 2)))
    ax.text(560, y1 + 2 * lam_b * (560 - t1) / math.log(10) - 2.3, r"slope $2\lambda_b$", fontsize=6.5, color="0.3")
    ax.set_xlabel(r"$t$ (a.u.)"); ax.set_ylabel(r"$\log_{10}\langle\|J\|^3\rangle$"); ax.legend(loc="upper left", fontsize=6.3, ncol=1)
    ax.text(0.97, 0.05, "(a)", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")
    ax = axs[1]
    sa = pd.read_csv(E("REV3/table_sens_a.csv")).sort_values("t")
    for o, lab, mk in (("p2", r"$\rho^{22}$", "o"), ("re", r"${\rm Re}\,\rho^{12}$", "s"), ("im", r"${\rm Im}\,\rho^{12}$", "^")):
        ax.semilogy(sa.t, sa[f"{o}_hill30_c"], marker=mk, ms=2.6, lw=0.9, label=lab)
    ax.axhline(2.0, color=C_UNC, lw=0.8, ls=":"); ax.text(560, 2.25, "infinite variance below", fontsize=6.3, color="0.35")
    ax.set_xlabel(r"$t$ (a.u.)"); ax.set_ylabel("tail index of the correction"); ax.legend(loc="upper right", fontsize=6.3)
    ax.text(0.03, 0.05, "(b)", transform=ax.transAxes, ha="left", va="bottom", fontweight="bold")
    ax = axs[2]
    hl = pd.read_csv(E("REV2/table_h_lean.csv")).sort_values("t")
    ax.errorbar(hl.lambda_b_t, hl.ratio, yerr=[hl.ratio - hl.ratio_lo, hl.ratio_hi - hl.ratio], fmt="o-", ms=3, color=C_Q, lw=0.9, capsize=2)
    ax.axhline(1.0, color=C_UNC, lw=0.8, ls="--"); ax.axhline(0.0, color="0.6", lw=0.4)
    ax.set_xlabel(r"$\lambda_bt$"); ax.set_ylabel("first order / exact correction")
    for _, r_ in hl.iterrows():
        if int(round(r_.t)) in (440, 550, 660):
            ax.annotate(f"$t={int(round(r_.t))}$", (r_.lambda_b_t, r_.ratio), xytext=(-24, -11), textcoords="offset points", fontsize=6.3)
    ax.text(0.03, 0.05, "(c)", transform=ax.transAxes, ha="left", va="bottom", fontweight="bold")
    fig.savefig(os.path.join(a.out, "fig_horizon.pdf")); fig.savefig(os.path.join(a.out, "fig_horizon.png"), dpi=220); plt.close(fig)
    json.dump({"inputs_sha256": prov, "script": "fig_ci_horizon.py", "fig_ci_stats": stats}, open(os.path.join(a.out, "fig_ci_horizon.provenance.json"), "w"), indent=1)
    print("figures written")


if __name__ == "__main__":
    main()
