#!/usr/bin/env python3
"""Dual avoided crossing: figures of the second revision stage, with PF-PBME and PF-CCT in every panel.
Stage 3 (2026-12-02): PBME errors relative to the Strang solution at shared instants, with bands and bars; bootstrap
intervals of the closure bound; outputs named *_s3 (the *_s2 files are kept).

Imports fig_tully_rev.py (and through it scripts/16_paper_figures.py of the submitted paper, unchanged), so all data and
the P0 = 10 PBME at the time step 0.125 are exactly those of the first revision stage.  New here:
  paper_fig2_numerics_s2     Fig. 2: residual; final-time differences with PF-PBME added
  paper_fig3_populations_s2  Fig. 4: populations with PF-PBME and PF-CCT, and errors relative to the QCLE (symmetric log)
  paper_figS_coherence_s2    SI: coherences with PF-PBME and PF-CCT
  paper_fig_leakage_s2       Fig. 5: grid defect rate D4 and the trajectory closure bound for PF-PBME and PF-CCT
Usage (from D:\\Paper_SNN_MQCLE):  python revision_v6\\04_MANUSCRIPT\\revised\\scripts\\fig_tully_stage2.py
"""
import importlib.util, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ftr", HERE / "fig_tully_rev.py")
ftr = importlib.util.module_from_spec(spec); spec.loader.exec_module(ftr)
pf, cct, sha, plt, Line2D = ftr.pf, ftr.cct, ftr.sha, ftr.pf.plt, ftr.pf.Line2D
C_CCT, C_PF = ftr.C_CCT, "#882255"
EPS = 0.005
G12G = ftr.ROOT / "revision_v6" / "13_PIPELINE_RESULTS" / "g12g" / "results_g12g.json"
OUT = HERE.parent / "figures"


def _pf_points(ax, T, t, y, se, **kw):
    ax.errorbar(np.asarray(t) / T, y, yerr=2 * np.asarray(se), fmt="D", ms=3.0, mfc="white", mec=C_PF, ecolor=C_PF,
                elinewidth=0.7, capsize=0, mew=0.9, zorder=7, **kw)


def _handles(err=False):
    h = [Line2D([], [], color=pf.C_Q, lw=1.1, label="full quantum"),
         Line2D([], [], ls="none", marker="o", ms=4.2, mfc="white", mec=pf.C_GH, mew=1.0, label="QCLE (Hermite coefficients)"),
         Line2D([], [], color=pf.C_PB, lw=2.2, label=r"PBME ($\pm2\sigma$)"),
         Line2D([], [], ls="none", marker="D", ms=3.4, mfc="white", mec=C_PF, mew=0.9, label=r"PF-PBME ($\pm2\sigma$)"),
         Line2D([], [], ls="none", marker="s", ms=3.6, color=C_CCT, label=r"PF-CCT ($\pm2\sigma$)")]
    if err:
        h.append(pf.plt.Rectangle((0, 0), 1, 1, color=pf.C_UNC, alpha=0.3, lw=0, label=r"tolerance $\pm0.005$"))
    return h


def _draw(ax, T, curves):
    for kind, t, y, *rest in curves:
        t = np.asarray(t, float); y = np.asarray(y, float)
        if kind == "quantum":
            ax.plot(t / T, y, color=pf.C_Q, lw=1.1, zorder=6)
        elif kind == "pbme":
            sem = rest[0]
            ax.fill_between(t / T, y - 2 * sem, y + 2 * sem, color=pf.C_PB, alpha=0.25, lw=0, zorder=1)
            ax.plot(t / T, y, color=pf.C_PB, lw=2.2, zorder=3)
        elif kind == "gh":
            i = pf._sparse(t, T, [(k + 0.5) / 10.0 for k in range(10)])
            ax.plot(t[i] / T, y[i], ls="none", marker="o", ms=4.2, mfc="white", mec=pf.C_GH, mew=1.0, zorder=5)


def _symlog_err(ax):
    ax.set_yscale("symlog", linthresh=EPS, linscale=0.9)
    ax.axhspan(-EPS, EPS, color=pf.C_UNC, alpha=0.3, lw=0, zorder=0); ax.axhline(0, color="0.5", lw=0.4)
    ax.set_ylim(-0.3, 0.3); ax.set_yticks([-0.1, -0.01, 0, 0.01, 0.1], [r"$-0.1$", r"$-0.01$", "0", "0.01", "0.1"])


# ------------------------------------------------------------------ Fig. 2 with PF-PBME
def fig2_s2():
    L = pf.ledger()["rows"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(pf.TWO, 2.35), constrained_layout=True, gridspec_kw={"width_ratios": [1.0, 1.1]})
    tol = None
    for P0 in pf.MOMENTA:
        g = pf.gh_history(P0); r = np.maximum(g["physical_frame_residual"], 1e-17)
        a.semilogy(g["t"] / g["T"], r, color=pf.REG[P0], marker=pf.MARK[P0], markersize=2.6, markevery=5, lw=1.0, label=f"$P_0={P0}$")
        tol = pf.jload(f"07g_gh_coefficient_propagation_P{P0}.json")["metadata"]["time"]["krylov_tol"]
    a.axhline(tol, color=pf.C_UNC, lw=0.7, ls="--"); a.text(0.02, tol * 1.5, "requested tolerance per time substep", color="0.4", fontsize=6)
    a.set_xlabel("$t/T$"); a.set_ylabel(r"$\epsilon_{\rm phys}(t)$"); a.set_ylim(1e-17, 1e-8); a.set_xlim(0, 1)
    a.legend(ncol=3, loc="lower right", handlelength=1.4, columnspacing=0.8); pf.panel_label(a, "(a)")
    P = np.array(pf.MOMENTA, float)
    col = lambda key: np.array([L[str(p)][key] for p in pf.MOMENTA], float)
    e_pb, pb_sem = col("e_pbme"), col("pb_sem")
    g10 = pf.gh_history(10); d10 = ftr.pbme_rev(10)
    e_pb[0] = abs(d10["pop"][-1, 1] - g10["populations"][-1, 1]); pb_sem[0] = d10["sem"][-1, 1]
    e_cc, s_cc, e_pf, s_pf = [], [], [], []
    for P0 in pf.MOMENTA:
        c = cct(P0); g = pf.gh_history(P0); assert abs(c.t.values[-1] - g["T"]) < 1e-6
        e_cc.append(abs(c.pf_cct_rho22.values[-1] - g["populations"][-1, 1])); s_cc.append(c.pf_cct_rho22_se.values[-1])
        e_pf.append(abs(c.pf_pbme_rho22.values[-1] - g["populations"][-1, 1])); s_pf.append(c.pf_pbme_rho22_se.values[-1])
    b.errorbar(P, e_pb, yerr=2 * pb_sem, color=pf.C_PB, marker="s", ms=4, mfc="white", mew=1.0, lw=1.0, capsize=2, elinewidth=0.8,
               label="PBME vs QCLE")
    b.errorbar(P, e_pf, yerr=2 * np.array(s_pf), color=C_PF, marker="D", ms=3.6, mfc="white", mew=1.0, lw=1.0, capsize=2,
               elinewidth=0.8, label="PF-PBME vs QCLE")
    e_cc_a, s_cc_a = np.array(e_cc), np.array(s_cc); res = e_cc_a > 2 * s_cc_a
    b.plot(P, np.where(res, e_cc_a, e_cc_a + 2 * s_cc_a), color=C_CCT, lw=1.0, zorder=2)
    b.errorbar(P[res], e_cc_a[res], yerr=2 * s_cc_a[res], color=C_CCT, marker="s", ms=3.8, lw=0, capsize=2, elinewidth=0.8,
               label="PF-CCT vs QCLE", zorder=3)
    b.plot(P[~res], (e_cc_a + 2 * s_cc_a)[~res], ls="none", marker="v", ms=4.2, mfc="white", mec=C_CCT, mew=1.0,
           label=r"PF-CCT, unresolved: $|e|+2\sigma$", zorder=3)
    b.plot(P, col("e_qcle"), color=pf.C_Q, marker="o", ms=3.6, mfc="white", mew=1.0, lw=0.9, label="QCLE vs quantum")
    b.plot(P, col("e_strang"), color=pf.C_STR, marker="^", ms=3.6, mfc="white", mew=1.0, lw=0.8, ls="--", label=r"Strang vs QCLE")
    b.plot(P, col("q_unc"), color=pf.C_UNC, marker="x", ms=3.4, lw=0.8, ls=":", label="quantum: uncertainty")
    b.set_xscale("log"); b.set_yscale("log"); b.set_xticks(P, [str(int(p)) for p in P]); b.minorticks_off()
    b.set_xlabel(r"$P_0$ (a.u.)"); b.set_ylabel(r"$|\Delta\rho^{22}(T)|$"); b.set_ylim(1e-12, 1.0); b.set_xlim(8.5, 118)
    b.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, handlelength=2.0, borderaxespad=0.0)
    pf.panel_label(b, "(b)"); pf.save(fig, "paper_fig2_numerics_s3")
    return {"e_pf_T": dict(zip(map(str, pf.MOMENTA), map(float, e_pf))), "s_pf_T": dict(zip(map(str, pf.MOMENTA), map(float, s_pf))),
            "e_cct_T": dict(zip(map(str, pf.MOMENTA), map(float, e_cc))), "e_pbme_P10": float(e_pb[0])}


def _pbme_err(ax, T, tA, yA, sA, tB, yB, ls="-", lw=1.6):
    """PBME error relative to the Strang solution of the QCLE at their shared instants (every 10 time units at every momentum,
    unlike the Hermite-coefficient outputs, which at P0 = 70 share only t = 0 and T with the PBME): line with a band of two
    standard errors, and error bars at the shared instants nearest to t = kT/10.  Returns the instants and errors."""
    tA = np.asarray(tA, float); tB = np.asarray(tB, float); iA, iB = [], []
    for i, t in enumerate(tA):
        j = int(np.argmin(np.abs(tB - t)))
        if abs(tB[j] - t) <= 1e-9 * max(1.0, abs(t)): iA.append(i); iB.append(j)
    t = tA[iA]; e = np.asarray(yA, float)[iA] - np.asarray(yB, float)[iB]; s_ = np.asarray(sA, float)[iA]
    ax.fill_between(t / T, e - 2 * s_, e + 2 * s_, color=pf.C_PB, alpha=0.30, lw=0, zorder=2)
    ax.plot(t / T, e, color=pf.C_PB, lw=lw, ls=ls, zorder=3)
    k = sorted({int(np.argmin(np.abs(t - kk * T / 10))) for kk in range(1, 11)})
    ax.errorbar(t[k] / T, e[k], yerr=2 * s_[k], fmt="o", ms=2.4, color=pf.C_PB, mfc=pf.C_PB if ls == "-" else "white",
                elinewidth=0.8, capsize=1.2, zorder=4)
    return t, e


# ------------------------------------------------------------------ populations with errors relative to the QCLE
def fig_pop_s2():
    fig = plt.figure(figsize=(pf.TWO, 8.1))
    outer = fig.add_gridspec(2, 1, hspace=0.16, left=0.085, right=0.995, top=0.975, bottom=0.085)
    first, stats = {}, {}
    for blk in range(2):
        gs = outer[blk].subgridspec(3, 3, height_ratios=[1.25, 1.25, 1.2], hspace=0.07, wspace=0.07)
        for c in range(3):
            k = 3 * blk + c; P0 = pf.MOMENTA[k]
            g = pf.gh_history(P0); qd = pf.quantum_dense(P0); pb = pf.pbme(P0); cc = cct(P0); T = float(g["T"])
            axd = fig.add_subplot(gs[0, c], sharey=first.get("d")); axa = fig.add_subplot(gs[1, c], sharex=axd, sharey=first.get("a"))
            axe = fig.add_subplot(gs[2, c], sharex=axd, sharey=first.get("e"))
            first.setdefault("d", axd); first.setdefault("a", axa); first.setdefault("e", axe)
            for ax, kq, kg, kp, ks, ccol in ((axd, "se_populations", "populations", "pop", "sem", "rho22"),
                                              (axa, "se_adiabatic_populations", "adiabatic_populations", "ad", "adsem", "adiab_upper")):
                for s_ in (0, 1):
                    _draw(ax, T, [("quantum", qd["se_t"], qd[kq][:, s_]), ("pbme", pb["t"], pb[kp][:, s_], pb[ks][:, s_]),
                                  ("gh", g["t"], g[kg][:, s_])])
                for y, se, f in ((cc[f"pf_pbme_{ccol}"].values, cc[f"pf_pbme_{ccol}_se"].values, _pf_points),
                                 (cc[f"pf_cct_{ccol}"].values, cc[f"pf_cct_{ccol}_se"].values, ftr._cct_points)):
                    f(ax, T, cc.t.values, y, se); f(ax, T, cc.t.values, 1.0 - y, se)
                ax.axhline(0, color="0.6", lw=0.4, ls=":"); ax.set_xlim(0, 1); ax.tick_params(labelbottom=False)
            # errors of rho22 relative to the QCLE
            _symlog_err(axe)
            tt, a1, b1 = pf.common(qd["se_t"], qd["se_populations"][:, 1], g["t"], g["populations"][:, 1])
            axe.plot(tt / T, a1 - b1, color=pf.C_Q, lw=0.9, zorder=4)
            st = pf.strang_series(P0)
            _, e_pb = _pbme_err(axe, T, pb["t"], pb["pop"][:, 1], pb["sem"][:, 1], st["coef_t"], st["coef_populations"][:, 1])
            _pf_points(axe, T, cc.t.values, cc.pf_pbme_rho22.values - cc.qcle_rho22.values, cc.pf_pbme_rho22_se.values)
            ftr._cct_points(axe, T, cc.t.values, cc.pf_cct_rho22.values - cc.qcle_rho22.values, cc.pf_cct_rho22_se.values)
            stats[str(P0)] = {"max_abs_pf": float(np.max(np.abs(cc.pf_pbme_rho22 - cc.qcle_rho22))),
                              "max_abs_cct": float(np.max(np.abs(cc.pf_cct_rho22 - cc.qcle_rho22))),
                              "max_abs_pbme": float(np.max(np.abs(e_pb))), "n_pbme_err_points": int(len(e_pb))}
            axe.set_xticks([0, 0.5, 1], ["0" if c == 0 else "", "0.5", "1"])
            if blk == 1:
                axe.set_xlabel("$t/T$", labelpad=1)
            if c > 0:
                for ax in (axd, axa, axe):
                    ax.tick_params(labelleft=False)
            else:
                axd.set_ylabel("diabatic"); axa.set_ylabel("adiabatic"); axe.set_ylabel(r"error of $\rho^{22}$ vs QCLE")
            axd.text(0.02, 1.03, f"({pf.PANEL[k]}) $P_0={P0}$", transform=axd.transAxes, fontsize=8, ha="left", va="bottom")
            if k == 0:
                for ax, top, bottom in ((axd, r"$\rho^{11}$", r"$\rho^{22}$"), (axa, "lower", "upper")):
                    ax.text(0.04, 0.85, top, transform=ax.get_yaxis_transform(), fontsize=7.5, ha="left", va="top")
                    ax.text(0.04, 0.05, bottom, transform=ax.get_yaxis_transform(), fontsize=7.5, ha="left", va="bottom")
    first["d"].set_ylim(-0.14, 1.1); first["a"].set_ylim(-0.14, 1.1)
    fig.legend(handles=_handles(err=True), loc="lower center", ncol=3, bbox_to_anchor=(0.54, 0.0), columnspacing=1.6, handlelength=2.2)
    pf.save(fig, "paper_fig3_populations_s3")
    return stats


# ------------------------------------------------------------------ SI: coherences
def fig_coh_s2():
    fig = plt.figure(figsize=(pf.TWO, 8.1))
    outer = fig.add_gridspec(2, 1, hspace=0.16, left=0.085, right=0.995, top=0.975, bottom=0.085)
    first_e = None
    for blk in range(2):
        gs = outer[blk].subgridspec(3, 3, height_ratios=[1.25, 1.25, 1.2], hspace=0.07, wspace=0.30)
        for c in range(3):
            k = 3 * blk + c; P0 = pf.MOMENTA[k]
            g = pf.gh_history(P0); qd = pf.quantum_dense(P0); pb = pf.pbme(P0); cc = cct(P0); T = float(g["T"]); q_im = -qd["se_coherence_im"]
            axr = fig.add_subplot(gs[0, c]); axi = fig.add_subplot(gs[1, c], sharex=axr, sharey=axr)
            axe = fig.add_subplot(gs[2, c], sharex=axr, sharey=first_e); first_e = first_e or axe
            for ax, kq, kg, kp, ks, ccol in ((axr, qd["se_coherence_re"], "coherence_re", "cre", "cresem", "re_rho12"),
                                              (axi, q_im, "coherence_im", "cim", "cimsem", "im_rho12")):
                _draw(ax, T, [("quantum", qd["se_t"], kq), ("pbme", pb["t"], pb[kp], pb[ks]), ("gh", g["t"], g[kg])])
                _pf_points(ax, T, cc.t.values, cc[f"pf_pbme_{ccol}"].values, cc[f"pf_pbme_{ccol}_se"].values)
                ftr._cct_points(ax, T, cc.t.values, cc[f"pf_cct_{ccol}"].values, cc[f"pf_cct_{ccol}_se"].values)
                ax.axhline(0, color="0.6", lw=0.4, ls=":"); ax.set_xlim(0, 1); ax.tick_params(labelbottom=False)
            lim = 1.12 * max(np.max(np.abs(qd["se_coherence_re"])), np.max(np.abs(q_im)), np.max(np.abs(pb["cre"])), np.max(np.abs(pb["cim"])))
            axr.set_ylim(-lim, lim)
            _symlog_err(axe)
            st = pf.strang_series(P0)
            for key, ls in (("re_rho12", "-"), ("im_rho12", "--")):
                kg = "coherence_re" if key == "re_rho12" else "coherence_im"; kp = "cre" if key == "re_rho12" else "cim"
                ks_ = "cresem" if key == "re_rho12" else "cimsem"; kst = "coef_" + kg
                tg, ag, bg = pf.common(g["t"], g[kg], st["coef_t"], st[kst])
                assert np.max(np.abs(ag - bg)) < 1e-3, f"Strang and Hermite-coefficient {kg} disagree at P0={P0}"   # same sign convention
                _pbme_err(axe, T, pb["t"], pb[kp], pb[ks_], st["coef_t"], st[kst], ls=ls, lw=1.4 if ls == "-" else 1.0)
                _pf_points(axe, T, cc.t.values, cc[f"pf_pbme_{key}"].values - cc[f"qcle_{key}"].values, cc[f"pf_pbme_{key}_se"].values)
                ftr._cct_points(axe, T, cc.t.values, cc[f"pf_cct_{key}"].values - cc[f"qcle_{key}"].values, cc[f"pf_cct_{key}_se"].values)
            axe.set_xticks([0, 0.5, 1], ["0" if c == 0 else "", "0.5", "1"])
            if blk == 1:
                axe.set_xlabel("$t/T$", labelpad=1)
            if c == 0:
                axr.set_ylabel(r"${\rm Re}\,\rho^{12}$"); axi.set_ylabel(r"${\rm Im}\,\rho^{12}$"); axe.set_ylabel("error vs QCLE")
            else:
                axe.tick_params(labelleft=False)
            axr.text(0.02, 1.03, f"({pf.PANEL[k]}) $P_0={P0}$", transform=axr.transAxes, fontsize=8, ha="left", va="bottom")
    fig.legend(handles=_handles(err=True), loc="lower center", ncol=3, bbox_to_anchor=(0.54, 0.0), columnspacing=1.6, handlelength=2.2)
    pf.save(fig, "paper_figS_coherence_s3")


# ------------------------------------------------------------------ leakage: grid defect rate and trajectory closure bound
def fig_leak_s2():
    sha(G12G); G = json.loads(G12G.read_text())
    fig, axs = plt.subplots(1, 4, figsize=(pf.TWO, 2.15), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    a, b, c, d = axs
    for P0 in pf.MOMENTA:
        dd = pf.jload(f"08_leakage_P{P0}.json")["results"]["route_A"]
        T = pf.jload(f"07g_gh_coefficient_propagation_P{P0}.json")["metadata"]["time"]["T"]
        a.semilogy(np.array(dd["t"]) / T, np.array(dd["leakage_relative"]), color=pf.REG[P0], lw=1.0, marker=pf.MARK[P0], ms=2.2,
                   markevery=4, label=f"$P_0={P0}$")
        cells = sorted([x for x in G["cells"] if x["P0"] == P0], key=lambda x: x["t"])
        t = np.array([x["t"] for x in cells]) / T
        bp = np.array([x["obs"]["p2"]["closure"]["beta_pbme"] for x in cells]); bc = np.array([x["obs"]["p2"]["closure"]["beta_cct"] for x in cells])
        for ax_, key, beta, mfc in ((b, "beta_pbme_ci", bp, "white"), (c, "beta_cct_ci", bc, pf.REG[P0])):
            ci_ = np.array([x["obs"]["p2"]["closure"][key] for x in cells], float)
            ax_.errorbar(t, beta, yerr=[np.clip(beta - ci_[:, 0], 0, None), np.clip(ci_[:, 1] - beta, 0, None)], color=pf.REG[P0], lw=1.0,
                         marker=pf.MARK[P0], ms=2.6, mfc=mfc, elinewidth=0.6, capsize=0)
            ax_.set_yscale("log")
        lam = [x["obs"]["p2"]["closure"]["Lambda"] for x in cells]; ci = [x["obs"]["p2"]["closure"]["Lambda_ci"] for x in cells]
        ok = np.array([l is not None and x["obs"]["p2"]["closure"]["class"] in ("reduced", "increased", "inconclusive")
                       for l, x in zip(lam, cells)])
        if ok.any():
            L_ = np.array([l for l, o in zip(lam, ok) if o]); lo = np.array([q[0] for q, o in zip(ci, ok) if o]); hi = np.array([q[1] for q, o in zip(ci, ok) if o])
            d.errorbar(t[ok], L_, yerr=[L_ - lo, hi - L_], color=pf.REG[P0], marker=pf.MARK[P0], ms=2.6, lw=0.8, elinewidth=0.6, capsize=0)
    a.set_ylabel(r"$\mathcal{D}_4(t)$ (a.u.)"); a.set_ylim(1e-8, 0.3); a.legend(ncol=2, loc="lower right", fontsize=5.8, handlelength=1.2, columnspacing=0.6)
    for ax in (b, c):
        ax.set_ylim(1e-17, 1.0)
    b.set_ylabel(r"$\beta$ for $\rho^{22}$"); c.tick_params(labelleft=False)
    d.set_yscale("log"); d.axhline(1.0, color="0.5", lw=0.6, ls="--"); d.set_ylabel(r"$\Lambda=\beta^2_{\rm PF\text{-}CCT}/\beta^2_{\rm PF\text{-}PBME}$")
    for ax, lab, tit in ((a, "(a)", "PBME, grid"), (b, "(b)", "PF-PBME"), (c, "(c)", "PF-CCT"), (d, "(d)", "")):
        ax.set_xlim(0, 1); ax.set_xlabel("$t/T$"); pf.panel_label(ax, lab)
        if tit:
            ax.text(0.04 if ax is a else 0.97, 0.9 if ax is a else 0.06, tit, transform=ax.transAxes, ha="left" if ax is a else "right", fontsize=7)
    pf.save(fig, "paper_fig_leakage_s3")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rep = ftr._check_reproduction()
    info = {"fig2": fig2_s2(), "populations": fig_pop_s2()}
    fig_coh_s2(); fig_leak_s2()
    json.dump({"reproduction_check_P10_d050_vs_archive": {k: float(v) for k, v in rep.items()}, "info": info, "inputs_sha256": ftr.prov},
              open(OUT / "fig_tully_stage3.provenance.json", "w"), indent=1)
    print("done", json.dumps(info)[:600])
