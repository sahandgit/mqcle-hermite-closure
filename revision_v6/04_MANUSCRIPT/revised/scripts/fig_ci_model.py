"""The conical-intersection model and its quantum dynamics (main-text figure fig_ci_model).

Reads hashed evidence files only (paths relative to --evidence, the layout of revision_v6/13_PIPELINE_RESULTS):
  REV2/units/PQM_base.npz  exact quantum dynamics on the base grid, with density snapshots (REV2 unit PQM_base)
  REV2/units/PQX_320.npz   QCLE on the grid with 320 points along R_x (REV2 unit PQX_320), marginals at every save
  configs/g13ci_v1.yaml    model parameters (design rules of g13ci_model.CIParams)
Writes ../figures/fig_ci_model.{pdf,png} and ../figures/fig_ci_model.provenance.json.
"""
import argparse, hashlib, json, math, os, sys
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse

C_Q, C_QCLE, C_UNC = "#000000", "#2a78d6", "#999999"
TWO = 6.9
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "legend.frameon": False, "legend.handlelength": 1.8,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.015, "mathtext.fontset": "stix",
    "font.family": "STIXGeneral", "axes.formatter.use_mathtext": True})

INPUTS = {"REV2/units/PQM_base.npz": "b2d66b7fcf7455bfe53b6f6c144039cf9aad805a936c7f9187cde2c8505c9973",
          "REV2/units/PQX_320.npz": "27c1329a5e5fc795cf6c90a396fcbfa8ec8a8994f800388027c026c752db0e6a",
          "configs/g13ci_v1.yaml": "65b9c1ca93fc4d8aa26354bdffb150ac17c1653deed0ce618951fbab9ab6b0f6"}
TSNAP = (121, 242, 330, 440)
TMAX = 500.0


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
        if got != h:
            raise SystemExit(f"hash mismatch {rel}")
        prov[rel] = got
    cfg = yaml.safe_load(open(E("configs/g13ci_v1.yaml")))["model"]
    # design rules of g13ci_model.CIParams
    M, wx = cfg["M"], cfg["wx"]; Vb = cfg["bw"] * wx
    aa = math.sqrt(8 * Vb / (M * wx ** 2)); beta = Vb / aa ** 4
    kap = cfg["tau"] * wx / aa; wy = cfg["ry"] * wx
    sy = 1 / math.sqrt(2 * M * wy); y0 = cfg["ny0"] * sy
    v = math.sqrt(2 * cfg["eps"] * Vb / M); lam = math.sqrt(math.log(2) * v * kap / (math.pi * y0 ** 2))
    Vx = lambda x: beta * (x * x - aa * aa) ** 2
    Vy = lambda y: 0.5 * M * wy ** 2 * y * y
    gap = lambda x, y: np.sqrt((kap * x) ** 2 + (lam * y) ** 2)
    Q = np.load(E("REV2/units/PQM_base.npz")); X = np.load(E("REV2/units/PQX_320.npz"))
    gx, gy = Q["grid_x"], Q["grid_y"]; dx, dy = gx[1] - gx[0], gy[1] - gy[0]
    tq, tx = Q["t"], X["t"]
    # initial packet on the lower-x side: centre and widths from the QM marginal at t = 0 (density of state 1)
    r0 = Q["rho1_x_at_qcle320"][0]; xq = X["grid_x"]; w0 = r0 / r0.sum()
    x0 = float((w0 * xq).sum()); sx = float(math.sqrt((w0 * (xq - x0) ** 2).sum()))

    fig = plt.figure(figsize=(TWO, 7.2))
    gs = GridSpec(4, 4, figure=fig, height_ratios=[1.15, 0.9, 0.9, 1.0], hspace=0.42, wspace=0.36)
    # (a) lower adiabatic surface
    ax = fig.add_subplot(gs[0, 0:2])
    xs = np.linspace(-1.3, 1.3, 400); ys = np.linspace(-0.75, 0.75, 240); XX, YY = np.meshgrid(xs, ys)
    Vlow = Vx(XX) + Vy(YY) - gap(XX, YY)
    lev = np.linspace(-0.02, 0.12, 15)
    cf = ax.contourf(XX, YY, Vlow, levels=lev, cmap="Greys", extend="both", alpha=0.85)
    ax.contour(XX, YY, Vlow, levels=lev, colors="k", linewidths=0.25, alpha=0.6)
    ax.plot([0], [0], marker="*", ms=8, color="#D55E00", mec="k", mew=0.4, zorder=5)
    ax.annotate("conical intersection\nat the barrier top", xy=(0, 0), xytext=(0.18, -0.6), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", lw=0.5), ha="left")
    for k in (1, 2):
        ax.add_patch(Ellipse((x0, y0), 2 * k * sx, 2 * k * sy, fill=False, lw=0.8, color=C_QCLE, alpha=1.0 if k == 1 else 0.6))
    ax.annotate("", xy=(x0 + 0.33, y0), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.9, color=C_QCLE))
    ax.text(-1.27, 0.6, "initial packet", fontsize=6.5, color=C_QCLE, ha="left", va="bottom")
    ax.set_xlabel(r"$R_x$ (a.u.)"); ax.set_ylabel(r"$R_y$ (a.u.)")
    ax.text(0.98, 0.95, "(a)", transform=ax.transAxes, va="top", ha="right", color="w")
    # (b) cuts along R_x
    ax = fig.add_subplot(gs[0, 2])
    x = np.linspace(-1.3, 1.3, 600)
    ax.plot(x, Vx(x) + kap * x, color="k", lw=1.0, label="diabatic 1")
    ax.plot(x, Vx(x) - kap * x, color="k", lw=1.0, ls="--", label="diabatic 2")
    ax.plot(x, Vx(x) + Vy(y0) - gap(x, y0), color="#882255", lw=0.8, label=r"adiabatic, $R_y=R_{y0}$")
    ax.plot(x, Vx(x) + Vy(y0) + gap(x, y0), color="#882255", lw=0.8)
    ax.axhline(cfg["eps"] * Vb + Vb, color=C_UNC, lw=0.6, ls=":")
    ax.text(1.25, cfg["eps"] * Vb + Vb + 0.003, r"$E$", fontsize=7, ha="right", va="bottom", color="#555555")
    ax.fill_between(xq, 0, 0.035 * r0 / r0.max(), color=C_QCLE, alpha=0.35, lw=0)
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.02, 0.13); ax.set_xlabel(r"$R_x$ (a.u.)"); ax.set_ylabel("energy (a.u.)")
    ax.text(0.03, 0.95, "(b)", transform=ax.transAxes, va="top")
    # (c) reaction: population of the right well, exact quantum and QCLE
    ax = fig.add_subplot(gs[0, 3])
    mq, mx = tq <= TMAX, tx <= TMAX
    ax.plot(tq[mq], Q["right"][mq], color=C_Q, label="quantum")
    ax.plot(tx[mx], X["right"][mx], color=C_QCLE, ls="--", label="QCLE")
    ax.plot(tq[mq], Q["p2"][mq], color=C_Q, lw=0.8, alpha=0.6)
    ax.plot(tx[mx], X["p2"][mx], color=C_QCLE, ls="--", lw=0.8, alpha=0.6)
    ax.text(150, 0.82, "right well", fontsize=6.3); ax.text(240, 0.15, "state 2", fontsize=6.3)
    ax.set_xlim(0, TMAX); ax.set_ylim(0, 1); ax.set_xlabel(r"$t$ (a.u.)"); ax.set_ylabel("population")
    ax.legend(loc="upper right", fontsize=6.2, bbox_to_anchor=(1.0, 0.99))
    ax.text(0.03, 0.95, "(c)", transform=ax.transAxes, va="top")
    # (d)-(k) quantum densities of the two diabatic states at four times
    ext = [gx[0], gx[-1] + dx, gy[0], gy[-1] + dy]
    vmax = {s: max(Q[f"snap_{t}_rho{s}_xy"].max() for t in TSNAP) for s in (1, 2)}
    cmaps = {1: "Blues", 2: "Oranges"}
    lab = iter("defghijk")
    for row, s in ((1, 1), (2, 2)):
        for col, t in enumerate(TSNAP):
            ax = fig.add_subplot(gs[row, col])
            rho = Q[f"snap_{t}_rho{s}_xy"]
            pop = float(rho.sum() * dx * dy)
            ax.imshow(rho.T, origin="lower", extent=ext, cmap=cmaps[s], vmin=0, vmax=vmax[s], aspect="auto", interpolation="bilinear")
            ax.contour(XX, YY, Vlow, levels=lev[::2], colors="k", linewidths=0.2, alpha=0.35)
            ax.plot([0], [0], marker="*", ms=5, color="#D55E00", mec="k", mew=0.3)
            ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.75, 0.75)
            ax.text(0.03, 0.94, f"({next(lab)}) $t={t}$", transform=ax.transAxes, va="top", fontsize=7)
            ax.text(0.97, 0.06, f"state {s}: {pop:.2f}", transform=ax.transAxes, ha="right", fontsize=6.3)
            if col == 0: ax.set_ylabel(r"$R_y$ (a.u.)")
            else: ax.set_yticklabels([])
            if row == 2: ax.set_xlabel(r"$R_x$ (a.u.)")
            else: ax.set_xticklabels([])
    # (l) marginal of state 1 along R_x at t = 440: quantum and QCLE, with the negative part
    t_m = 440.0; iq = int(np.argmin(abs(tq - t_m))); ix = int(np.argmin(abs(tx - t_m)))
    ax = fig.add_subplot(gs[3, 0:2])
    ax.plot(xq, Q["rho1_x_at_qcle320"][iq], color=C_Q, label="quantum")
    ax.plot(xq, X["rho1_x"][ix], color=C_QCLE, ls="--", label="QCLE")
    ax.axhline(0, color=C_UNC, lw=0.5)
    ax.set_xlim(-1.3, 1.5); ax.set_xlabel(r"$R_x$ (a.u.)"); ax.set_ylabel(r"$\rho^{11}(R_x)$")
    ax.legend(loc="upper left", fontsize=6.5, bbox_to_anchor=(0.3, 1.0))
    ins = ax.inset_axes([0.6, 0.42, 0.37, 0.5])
    neg = X["rho1_x"][ix]; sel = (xq > 0.45) & (xq < 1.15)
    ins.plot(xq[sel], Q["rho1_x_at_qcle320"][iq][sel], color=C_Q, lw=0.8)
    ins.plot(xq[sel], neg[sel], color=C_QCLE, ls="--", lw=0.8)
    ins.fill_between(xq[sel], np.minimum(neg[sel], 0), 0, color="#D55E00", alpha=0.5, lw=0)
    ymin = 1.4 * neg[sel].min(); ins.set_ylim(ymin, -4 * ymin); ins.axhline(0, color=C_UNC, lw=0.4)
    ins.tick_params(labelsize=5.5)
    ax.text(0.97, 0.05, f"(l) $t={int(t_m)}$", transform=ax.transAxes, ha="right")
    # (m) negative weight of the QCLE marginals against time
    ax = fig.add_subplot(gs[3, 2:4])
    for key, lab_, ls in (("N1_x", r"state 1, $R_x$", "-"), ("N2_x", r"state 2, $R_x$", "--"),
                          ("N1_Px", r"state 1, $P_x$", "-."), ("N2_Px", r"state 2, $P_x$", ":")):
        ax.plot(tx[mx], X[key][mx], color=C_QCLE, ls=ls, label=lab_)
    ax.set_xlim(0, TMAX); ax.set_ylim(bottom=0); ax.set_xlabel(r"$t$ (a.u.)"); ax.set_ylabel("negative weight")
    ax.legend(loc="upper left", fontsize=6.2, ncol=2)
    ax.text(0.97, 0.05, "(m)", transform=ax.transAxes, ha="right")
    os.makedirs(a.out, exist_ok=True)
    fig.savefig(os.path.join(a.out, "fig_ci_model.pdf")); fig.savefig(os.path.join(a.out, "fig_ci_model.png"), dpi=200)
    info = {"inputs_sha256": prov, "x0_from_marginal": x0, "sx_from_marginal": sx, "kappa": kap, "lambda": lam, "a": aa,
            "beta": beta, "snap_populations": {f"{s}_{t}": float(Q[f'snap_{t}_rho{s}_xy'].sum() * dx * dy) for s in (1, 2) for t in TSNAP},
            "neg_weight_at_440": {k: float(X[k][ix]) for k in ("N1_x", "N2_x", "N1_Px", "N2_Px")}}
    json.dump(info, open(os.path.join(a.out, "fig_ci_model.provenance.json"), "w"), indent=1)
    print(json.dumps(info["snap_populations"]), json.dumps(info["neg_weight_at_440"]))


if __name__ == "__main__":
    main()
