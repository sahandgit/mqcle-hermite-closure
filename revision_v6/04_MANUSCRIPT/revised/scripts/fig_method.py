"""How PF-PBME and PF-CCT work, and how well the correction does its job (main-text figure fig_method).

(a), (b) schematics of the projected-focused ring with a quarter-turn orbit, and of the first-order correction along a
PBME trajectory; (c), (d) the correction applied by PF-CCT against the correction needed to reach the QCLE, for the dual
avoided crossing (all ten recorded times per momentum, four observables) and for the conical-intersection model (t <= 440).
Reads hashed evidence files only (layout of revision_v6/13_PIPELINE_RESULTS; DAC series from 27_TULLY_DAC_ALL_METHODS,
checked against its MANIFEST.sha256).  Writes ../figures/fig_method.{pdf,png} and fig_method.provenance.json.
"""
import argparse, hashlib, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

C_Q, C_QCLE, C_PB, C_PF, C_CCT, C_UNC = "#000000", "#2a78d6", "#D55E00", "#882255", "#117733", "#999999"
TWO = 6.9
MOMENTA = (10, 20, 30, 40, 70, 100)
REG = {P: plt.cm.viridis(x) for P, x in zip(MOMENTA, (0.0, 0.2, 0.4, 0.58, 0.74, 0.88))}
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.015,
    "mathtext.fontset": "stix", "font.family": "STIXGeneral", "axes.formatter.use_mathtext": True})
EPS = 0.005
CI_FILES = {"G13_2DCI_A5_1/table_methods_vs_qcle_a51.csv": "8caeb43c9dc0d67728b111c9821819bd2e1867571bb41a5edb9d438f5305c7aa",
            "REV1/A4/table_g13ci_A4.csv": None}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def schematic_ring(ax):
    ax.set_aspect("equal"); ax.axis("off")
    r1, r2 = np.sqrt(3.0), np.sqrt(0.5)            # radii sqrt(2 n*) in units of hbar^(1/2): n1* = 3/2, n2* = 1/4
    c1, c2 = np.array([-1.25, -0.2]), np.array([2.0, -0.2])
    for c, r in ((c1, r1), (c2, r2)):
        ax.add_patch(Circle(c, r, fill=False, lw=1.0, color="k"))
        ax.annotate("", xy=c + [r + 0.35, 0], xytext=c - [r + 0.25, 0], arrowprops=dict(arrowstyle="->", lw=0.5, color="0.45"))
        ax.annotate("", xy=c + [0, r + 0.35], xytext=c - [0, r + 0.25], arrowprops=dict(arrowstyle="->", lw=0.5, color="0.45"))
    th1 = np.deg2rad(40.0); ax.plot(*(c1 + r1 * np.array([np.cos(th1), np.sin(th1)])), "o", color="k", ms=4.5)
    cols = (C_CCT, C_QCLE, C_PB, C_PF)
    for k in range(4):
        th = th1 + np.deg2rad(25.0) + k * np.pi / 2
        ax.plot(*(c2 + r2 * np.array([np.cos(th), np.sin(th)])), "o", color=cols[k], ms=4.5, mec="k", mew=0.3)
    ax.text(c1[0], c1[1] - r1 - 0.35, r"$\lambda=1$: $n_1^*=3/2$", fontsize=7, ha="center", va="top")
    ax.text(c2[0], c2[1] - r1 - 0.35, r"$\lambda=2$: $n_2^*=1/4$", fontsize=7, ha="center", va="top")
    ax.text(c2[0], c2[1] + r2 + 0.55, "quarter-turn\norbit, " + r"$\theta_0+k\pi/2$", fontsize=6.5, ha="center", va="bottom")
    ax.set_xlim(-3.2, 3.3); ax.set_ylim(-3.0, 2.25)


def schematic_correction(ax):
    ax.axis("off")
    s = np.linspace(0, 1, 200)
    R = -1.0 + 2.2 * s; P = 0.55 * np.sin(2.6 * s) + 0.25 * s
    ax.plot(R, P, color=C_PF, lw=1.4)
    ax.plot(R[0], P[0], "o", color=C_PF, ms=4); ax.plot(R[-1], P[-1], "o", color=C_PF, ms=4)
    ax.text(R[0] + 0.05, P[0] - 0.08, r"$X$", fontsize=8, ha="left", va="top")
    ax.text(R[-1] - 0.02, P[-1] - 0.08, r"$\Phi_tX$", fontsize=8, ha="center", va="top")
    j = 80
    ax.plot(R[j], P[j], "s", color=C_CCT, ms=4.5, zorder=5)
    ax.text(R[j] + 0.04, P[j] - 0.1, r"$\Phi_sX$", fontsize=8, ha="left", va="top")
    ax.add_patch(FancyArrowPatch((R[j], P[j]), (R[j], P[j] + 0.3), arrowstyle="->", mutation_scale=7, lw=0.9, color=C_CCT))
    ax.text(R[j] - 0.04, P[j] + 0.22, r"$i\mathcal{L}_m'$", fontsize=8, ha="right", color=C_CCT)
    u = (s[j:] - s[j]) / (1 - s[j])
    R2 = R[j:] + 0.05 * u; P2 = P[j:] + 0.3 * (1 - u) + 0.32 * u
    ax.plot(R2, P2, color=C_CCT, lw=0.9, ls="--")
    ax.annotate("", xy=(R2[-1], P2[-1]), xytext=(R[-1], P[-1]), arrowprops=dict(arrowstyle="<->", lw=0.6, color="0.3"))
    ax.text(R[-1] + 0.12, 0.5 * (P2[-1] + P[-1]), r"$g_{t-s}$", fontsize=8, va="center")
    ax.text(0.15, -0.72, r"$\langle O\rangle_{\rm CCT}=\langle O(\Phi_tX)\rangle+\int_0^t\!ds\,\langle g_{t-s}(\Phi_sX)\rangle$",
            fontsize=7.2, ha="center")
    ax.text(-1.2, 1.12, r"PBME trajectory in $(z,R,P)$", fontsize=7, color=C_PF)
    ax.set_xlim(-1.45, 1.85); ax.set_ylim(-0.9, 1.25)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--evidence", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"))
    a = ap.parse_args(); prov = {}
    man = open(os.path.join(a.evidence, "27_TULLY_DAC_ALL_METHODS", "MANIFEST.sha256")).read()
    dac = {}
    for P0 in MOMENTA:
        f = os.path.join(a.evidence, "27_TULLY_DAC_ALL_METHODS", f"P{P0:03d}", "pf_cct.csv"); h = sha(f)
        if h not in man:
            raise SystemExit(f"hash not in manifest: {f}")
        prov[f"27_TULLY_DAC_ALL_METHODS/P{P0:03d}/pf_cct.csv"] = h; dac[P0] = pd.read_csv(f)
    for rel, h in CI_FILES.items():
        got = sha(os.path.join(a.evidence, rel))
        if h is not None and got != h:
            raise SystemExit(f"hash mismatch {rel}")
        prov[rel] = got
    mm = pd.read_csv(os.path.join(a.evidence, "G13_2DCI_A5_1/table_methods_vs_qcle_a51.csv")); mm = mm[mm.reference == "R_448"]
    a4 = pd.read_csv(os.path.join(a.evidence, "REV1/A4/table_g13ci_A4.csv"))

    fig = plt.figure(figsize=(TWO, 2.55))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.15, 1, 1], wspace=0.34, left=0.0, right=0.995, top=0.95, bottom=0.17)
    axa, axb, axc, axd = (fig.add_subplot(gs[0, i]) for i in range(4))
    schematic_ring(axa); schematic_correction(axb)
    axa.text(0.0, 1.0, "(a)", transform=axa.transAxes, va="top"); axb.text(0.0, 1.0, "(b)", transform=axb.transAxes, va="top")
    OBS = (("rho22", "o", r"$\rho^{22}$"), ("adiab_upper", "^", "upper adiab."), ("re_rho12", "s", r"Re $\rho^{12}$"),
           ("im_rho12", "D", r"Im $\rho^{12}$"))
    stats = {"dac": {}, "ci": {}}
    for ax in (axc, axd):
        lim = 0.052; xx = np.linspace(-lim, lim, 801)
        ax.fill_between(xx, xx - EPS, xx + EPS, color=C_UNC, alpha=0.3, lw=0); ax.plot(xx, xx, color="0.4", lw=0.6)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xticks([-0.04, -0.02, 0, 0.02, 0.04]); ax.set_yticks([-0.04, -0.02, 0, 0.02, 0.04])
        ax.set_xlabel(r"needed: QCLE $-$ PF-PBME")
    n_in = n_all = 0
    for P0 in MOMENTA:
        d = dac[P0]; d = d[d.t > 0]
        for key, mk, _ in OBS:
            need = (d[f"qcle_{key}"] - d[f"pf_pbme_{key}"]).values; got = (d[f"pf_cct_{key}"] - d[f"pf_pbme_{key}"]).values
            se = d[f"pf_cct_{key}_se"].values
            axc.errorbar(need, got, yerr=2 * se, fmt=mk, ms=2.6, mfc="white" if key != "rho22" else REG[P0], mec=REG[P0], ecolor=REG[P0],
                         elinewidth=0.5, capsize=0, mew=0.7, lw=0, alpha=0.85)
            stats["dac"][f"maxneed_{P0}_{key}"] = float(np.max(np.abs(need)))
            sig = np.abs(need) > 2 * EPS
            n_all += int(sig.sum()); n_in += int((np.abs(got - need)[sig] < np.abs(need)[sig]).sum())
    stats["dac"].update({"cells_needed_gt_2eps": n_all, "moved_toward_qcle": n_in})
    axc.set_ylabel(r"applied: PF-CCT $-$ PF-PBME"); axc.text(0.04, 0.93, "(c) dual avoided crossing", transform=axc.transAxes, fontsize=7.5)
    for P0 in MOMENTA:
        axc.plot([], [], "o", color=REG[P0], ms=3, label=f"$P_0={P0}$")
    axc.legend(loc="lower right", fontsize=5.6, ncol=2, handletextpad=0.1, columnspacing=0.6, borderaxespad=0.2,
               frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    CIOBS = (("p2", "o", C_CCT), ("re", "s", C_QCLE), ("im", "D", C_PB))
    for o, mk, col in CIOBS:
        pfr = pd.concat([a4[(a4.method == "PF-PBME") & (a4.obs == o) & (a4.t <= 121)], mm[(mm.method == "PF-PBME") & (mm.obs == o)]])
        for meth, filled in (("PF-CCT", False), ("PF-CCT (A6)", True)):
            src = pd.concat([a4[(a4.method == meth) & (a4.obs == o) & (a4.t <= 121)], mm[(mm.method == meth) & (mm.obs == o)]]) if meth == "PF-CCT" \
                else mm[(mm.method == meth) & (mm.obs == o)]
            src = src[(src.t <= 440) & ((src.neff >= 20) | src.neff.isna())]
            j = src.merge(pfr[["t", "e_qcle"]].rename(columns={"e_qcle": "e_pf"}), on="t")
            need = -j.e_pf.values; got = (j.e_qcle - j.e_pf).values
            axd.errorbar(need, got, yerr=2 * j.se.values, fmt=mk, ms=3.0 if filled else 2.6, mfc=col if filled else "white", mec=col,
                         ecolor=col, elinewidth=0.5, capsize=0, mew=0.7, lw=0)
            stats["ci"][f"{o}_{meth}"] = int(len(j)); stats["ci"][f"{o}_{meth}_maxneed"] = float(np.max(np.abs(need)))
    for o, mk, col in CIOBS:
        axd.plot([], [], mk, ms=3, mfc="white", mec=col, label={"p2": r"$\rho^{22}$", "re": r"Re $\rho^{12}$", "im": r"Im $\rho^{12}$"}[o])
    axd.plot([], [], "s", ms=3, color="0.3", label="conditional"); axd.legend(loc="lower right", fontsize=5.8, handletextpad=0.1, borderaxespad=0.2,
               frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    axd.text(0.04, 0.93, r"(d) conical intersection, $t\leq440$", transform=axd.transAxes, fontsize=7.5)
    os.makedirs(a.out, exist_ok=True)
    fig.savefig(os.path.join(a.out, "fig_method.pdf")); fig.savefig(os.path.join(a.out, "fig_method.png"), dpi=220)
    json.dump({"inputs_sha256": prov, "stats": stats}, open(os.path.join(a.out, "fig_method.provenance.json"), "w"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
