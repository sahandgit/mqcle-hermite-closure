#!/usr/bin/env python3
"""Revised Figs. 2, 3, 4 and 5 of the main text (dual avoided crossing).

Runs on the workstation, next to the submitted pipeline: it imports scripts/16_paper_figures.py of the submitted paper
(unchanged) and redraws its figures with three changes required by the revision:
  * the four-field RK4 solver is removed from the main-text figures (Reviewer 2, minor comment 6); the submitted
    figures with RK4 are kept for the supplementary material;
  * PF-CCT is added (Figs. 3 and 4: values at kT/10 with two standard errors; Fig. 2(b): its error at t = T);
  * the PBME at P0 = 10 is taken from the time step 0.125 run of REV3 (researcher decision 2026-12-01), after checking
    that the REV3 time step 0.5 run reproduces the archived P0 = 10 results used by the submitted figures.
Usage (from D:\\Paper_SNN_MQCLE):  python revision_v6\\04_MANUSCRIPT\\revised\\scripts\\fig_tully_rev.py
"""
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]                       # D:\Paper_SNN_MQCLE
OUT = HERE.parent / "figures"
DAC = ROOT / "revision_v6" / "27_TULLY_DAC_ALL_METHODS"
REV3 = ROOT / "revision_v6" / "13_PIPELINE_RESULTS" / "REV3"

spec = importlib.util.spec_from_file_location("pf16", ROOT / "scripts" / "16_paper_figures.py")
pf = importlib.util.module_from_spec(spec); sys.argv = [sys.argv[0]]; spec.loader.exec_module(pf)
pf.FIG = OUT
C_CCT = "#117733"
prov = {}


def sha(p):
    h = hashlib.sha256(Path(p).read_bytes()).hexdigest(); prov[str(Path(p).relative_to(ROOT))] = h; return h


# ------------------------------------------------------------------ PBME at P0 = 10 from the time step 0.125 run
_orig_pbme, _orig_focused = pf.pbme, pf.focused_series


def _rev3_proj(tag):
    f = REV3 / f"pbme_projected_P010_{tag}.csv"; sha(f); return pd.read_csv(f)


def _rev3_foc(tag):
    f = REV3 / f"pbme_focused_P010_{tag}.csv"; sha(f); return pd.read_csv(f)


def _check_reproduction():
    o = _orig_pbme(10); d = _rev3_proj("d050")
    assert np.allclose(d.t.values, o["t"]), "time grids differ"
    diffs = {"rho22": np.abs(d.rho22.values - o["pop"][:, 1]).max(), "rho22_sem": np.abs(d.rho22_sem.values - o["sem"][:, 1]).max(),
             "up": np.abs(d.adiab_upper.values - o["ad"][:, 1]).max(), "re": np.abs(d.re_rho12.values - o["cre"]).max(),
             "im": np.abs(d.im_rho12.values - o["cim"]).max()}
    fo = _orig_focused(10); fd = _rev3_foc("d050")
    tt, i1, i2 = np.intersect1d(fd.t.values, fo["t"], return_indices=True)
    diffs["focused_rho22"] = np.abs(fd.rho22.values[i1] - fo["pop"][i2, 1]).max()
    if max(diffs.values()) > 1e-10:
        raise SystemExit(f"REV3 d050 does not reproduce the archived P10 PBME: {diffs}")
    return diffs


def pbme_rev(P0):
    if P0 != 10:
        return _orig_pbme(P0)
    o = _orig_pbme(10); d = _rev3_proj("d0125")
    pop = np.stack([d.rho11.values, d.rho22.values], 1); sem = np.stack([d.rho11_sem.values, d.rho22_sem.values], 1)
    ad = np.stack([d.adiab_lower.values, d.adiab_upper.values], 1); adsem = np.stack([d.adiab_lower_sem.values, d.adiab_upper_sem.values], 1)
    return {"t": d.t.values, "pop": pop, "sem": sem, "ad": ad, "adsem": adsem, "cre": d.re_rho12.values, "cim": d.im_rho12.values,
            "cresem": d.re_rho12_sem.values, "cimsem": d.im_rho12_sem.values, "ft": o["ft"], "fpop": o["fpop"]}


def focused_rev(P0):
    if P0 != 10:
        return _orig_focused(P0)
    d = _rev3_foc("d0125")
    return {"t": d.t.values, "pop": np.stack([d.rho11.values, d.rho22.values], 1), "ad": np.stack([d.adiab_lower.values, d.adiab_upper.values], 1),
            "cre": d.re_rho12.values, "cim": d.im_rho12.values}


def cct(P0):
    f = DAC / f"P{P0:03d}" / "pf_cct.csv"; sha(f); return pd.read_csv(f)


pf.pbme, pf.focused_series = pbme_rev, focused_rev
plt, np_, Line2D = pf.plt, np, pf.Line2D


def _handles():
    return [Line2D([], [], color=pf.C_Q, lw=1.1, label="full quantum"),
            Line2D([], [], ls="none", marker="o", ms=4.4, mfc="white", mec=pf.C_GH, mew=1.1, label="QCLE, Hermite-coefficient propagation"),
            Line2D([], [], ls="none", marker="^", ms=4.6, mfc="white", mec=pf.C_STR, mew=1.1, label="QCLE, Strang"),
            Line2D([], [], color=pf.C_PB, lw=2.4, label=r"PBME, projected density ($\pm2\sigma$)"),
            Line2D([], [], color=pf.C_FOC, lw=1.5, ls="-.", label="PBME, focused"),
            Line2D([], [], ls="none", marker="s", ms=3.6, color=C_CCT, label=r"PF-CCT ($\pm2\sigma$)")]


def _draw(ax, T, curves):
    """As scripts/16 _draw, but the QCLE markers sit at (k+1/3)T/10 (Hermite coefficients) and (k+2/3)T/10 (Strang),
    so that the PF-CCT points at kT/10 stay visible."""
    for kind, t, y, *rest in curves:
        t = np.asarray(t, float); y = np.asarray(y, float)
        if kind == "quantum":
            ax.plot(t / T, y, color=pf.C_Q, lw=1.1, zorder=6)
        elif kind == "pbme":
            sem = rest[0]
            ax.fill_between(t / T, y - 2 * sem, y + 2 * sem, color=pf.C_PB, alpha=0.25, lw=0, zorder=1)
            ax.plot(t / T, y, color=pf.C_PB, lw=2.4, zorder=3)
        elif kind == "focused":
            ax.plot(t / T, y, color=pf.C_FOC, lw=1.5, ls="-.", zorder=4)
        else:
            col, mk, ms, off = {"gh": (pf.C_GH, "o", 4.4, 1.0 / 3.0), "strang": (pf.C_STR, "^", 4.6, 2.0 / 3.0)}[kind]
            i = pf._sparse(t, T, [(k + off) / 10.0 for k in range(10)])
            ax.plot(t[i] / T, y[i], ls="none", marker=mk, ms=ms, mfc="white", mec=col, mew=1.1, zorder=7)


def _cct_points(ax, T, t, y, se):
    ax.errorbar(np.asarray(t) / T, y, yerr=2 * np.asarray(se), fmt="s", ms=2.8, color=C_CCT, elinewidth=0.8, capsize=1.2, zorder=8)


# ------------------------------------------------------------------ Fig. 2
def fig2_rev():
    L = pf.ledger()["rows"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(pf.TWO, 2.35), constrained_layout=True, gridspec_kw={"width_ratios": [1.0, 1.1]})
    tol = None
    for P0 in pf.MOMENTA:
        g = pf.gh_history(P0); r = np.maximum(g["physical_frame_residual"], 1e-17)
        a.semilogy(g["t"] / g["T"], r, color=pf.REG[P0], marker=pf.MARK[P0], markersize=2.6, markevery=5, lw=1.0, label=f"$P_0={P0}$")
        tol = pf.jload(f"07g_gh_coefficient_propagation_P{P0}.json")["metadata"]["time"]["krylov_tol"]
    a.axhline(tol, color=pf.C_UNC, lw=0.7, ls="--"); a.text(0.02, tol * 1.5, "requested residual tolerance", color="0.4", fontsize=6)
    a.set_xlabel("$t/T$"); a.set_ylabel(r"$\epsilon_{\rm phys}(t)$"); a.set_ylim(1e-17, 1e-8); a.set_xlim(0, 1)
    a.legend(ncol=3, loc="lower right", handlelength=1.4, columnspacing=0.8); pf.panel_label(a, "(a)")
    P = np.array(pf.MOMENTA, float)
    col = lambda key: np.array([L[str(p)][key] for p in pf.MOMENTA], float)
    e_pb, pb_sem = col("e_pbme"), col("pb_sem")
    # P0 = 10 from the time step 0.125 run
    g10 = pf.gh_history(10); d10 = pbme_rev(10)
    e_pb[0] = abs(d10["pop"][-1, 1] - g10["populations"][-1, 1]); pb_sem[0] = d10["sem"][-1, 1]
    assert abs(d10["t"][-1] - g10["t"][-1]) < 1e-9
    e_cc, s_cc = [], []
    for P0 in pf.MOMENTA:
        c = cct(P0); g = pf.gh_history(P0); assert abs(c.t.values[-1] - g["T"]) < 1e-6
        e_cc.append(abs(c.pf_cct_rho22.values[-1] - g["populations"][-1, 1])); s_cc.append(c.pf_cct_rho22_se.values[-1])
    b.errorbar(P, e_pb, yerr=2 * pb_sem, color=pf.C_PB, marker="s", ms=4, mfc="white", mew=1.0, lw=1.0, capsize=2, elinewidth=0.8,
               label=r"$E_{\rm PBME}$: PBME vs QCLE")
    e_cc_a, s_cc_a = np.array(e_cc), np.array(s_cc); res = e_cc_a > 2 * s_cc_a
    b.plot(P, np.where(res, e_cc_a, e_cc_a + 2 * s_cc_a), color=C_CCT, lw=1.0, zorder=2)
    b.errorbar(P[res], e_cc_a[res], yerr=2 * s_cc_a[res], color=C_CCT, marker="D", ms=3.8, lw=0, capsize=2, elinewidth=0.8,
               label="PF-CCT vs QCLE", zorder=3)
    b.plot(P[~res], (e_cc_a + 2 * s_cc_a)[~res], ls="none", marker="v", ms=4.2, mfc="white", mec=C_CCT, mew=1.0,
           label=r"PF-CCT, unresolved: $|e|+2\sigma$", zorder=3)
    b.plot(P, col("e_qcle"), color=pf.C_GH, marker="o", ms=4, mfc="white", mew=1.0, lw=1.0, label=r"$E_{\rm QCLE}$: QCLE vs quantum")
    b.plot(P, col("e_strang"), color=pf.C_STR, marker="^", ms=4, mfc="white", mew=1.0, lw=0.9, ls="--", label=r"Strang ($\Delta t=0.5$) vs QCLE")
    b.plot(P, col("q_unc"), color=pf.C_UNC, marker="x", ms=3.6, lw=0.8, ls=":", label="quantum reference: uncertainty")
    b.set_xscale("log"); b.set_yscale("log"); b.set_xticks(P, [str(int(p)) for p in P]); b.minorticks_off()
    b.set_xlabel(r"$P_0$ (a.u.)"); b.set_ylabel(r"$|\Delta\rho^{22}(T)|$"); b.set_ylim(1e-12, 1.0); b.set_xlim(8.5, 118)
    hs, ls_ = b.get_legend_handles_labels()
    pri = lambda l: (0 if l.startswith("$E_{\\rm PBME}") else 1 if l.startswith("PF-CCT vs") else 2 if l.startswith("PF-CCT,") else
                     3 if l.startswith("$E_{\\rm QCLE}") else 4)
    order = sorted(range(len(ls_)), key=lambda i: pri(ls_[i]))
    b.legend([hs[i] for i in order], [ls_[i] for i in order], loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7,
             handlelength=2.0, borderaxespad=0.0)
    pf.panel_label(b, "(b)"); pf.save(fig, "paper_fig2_numerics_rev")
    return {"e_pbme_P10_dt0125": float(e_pb[0]), "pb_sem_P10_dt0125": float(pb_sem[0]), "e_cct_T": dict(zip(map(str, pf.MOMENTA), map(float, e_cc))),
            "s_cct_T": dict(zip(map(str, pf.MOMENTA), map(float, s_cc)))}


# ------------------------------------------------------------------ Figs. 3 and 4
def fig3_rev():
    fig = plt.figure(figsize=(pf.TWO, 7.9))
    outer = fig.add_gridspec(2, 1, hspace=0.15, left=0.085, right=0.995, top=0.975, bottom=0.082)
    first = {}
    for blk in range(2):
        gs = outer[blk].subgridspec(3, 3, height_ratios=[1.3, 1.3, 1.15], hspace=0.07, wspace=0.07)
        for c in range(3):
            k = 3 * blk + c; P0 = pf.MOMENTA[k]
            g = pf.gh_history(P0); qd = pf.quantum_dense(P0); pb = pf.pbme(P0); fo = pf.focused_series(P0); st = pf.strang_series(P0)
            qf = pf.quantum_finest(P0); cc = cct(P0); T = float(g["T"])
            axd = fig.add_subplot(gs[0, c], sharey=first.get("d")); axa = fig.add_subplot(gs[1, c], sharex=axd, sharey=first.get("a"))
            axe = fig.add_subplot(gs[2, c], sharex=axd, sharey=first.get("e"))
            first.setdefault("d", axd); first.setdefault("a", axa); first.setdefault("e", axe)
            for ax, kq, kg, kp, ks, kf, kst, ccol in (
                    (axd, "se_populations", "populations", "pop", "sem", "pop", "coef_populations", "rho22"),
                    (axa, "se_adiabatic_populations", "adiabatic_populations", "ad", "adsem", "ad", "coef_adiabatic_populations", "adiab_upper")):
                for s_ in (0, 1):
                    _draw(ax, T, [("quantum", qd["se_t"], qd[kq][:, s_]), ("pbme", pb["t"], pb[kp][:, s_], pb[ks][:, s_]),
                                     ("focused", fo["t"], fo[kf][:, s_]), ("gh", g["t"], g[kg][:, s_]), ("strang", st["coef_t"], st[kst][:, s_])])
                y = cc[f"pf_cct_{ccol}"].values; se = cc[f"pf_cct_{ccol}_se"].values
                _cct_points(ax, T, cc.t.values, y, se); _cct_points(ax, T, cc.t.values, 1.0 - y, se)
                ax.axhline(0, color="0.6", lw=0.4, ls=":"); ax.set_xlim(0, 1); ax.tick_params(labelbottom=False)
            tt, a1, b1 = pf.common(g["t"], g["populations"][:, 1], qf["t"], qf["pop"][:, 1])
            axe.semilogy(tt / T, np.maximum(np.abs(a1 - b1), 1e-12), color=pf.C_GH, lw=1.1, marker="o", ms=3.0, mfc="white", mew=0.9, zorder=5)
            for kind, t_, y_ in (("strang", st["coef_t"], st["coef_populations"][:, 1]), ("pbme", pb["t"], pb["pop"][:, 1]),
                                 ("focused", fo["t"], fo["pop"][:, 1])):
                tt, a2, b2 = pf.common(t_, y_, qd["se_t"], qd["se_populations"][:, 1])
                axe.semilogy(tt / T, np.maximum(np.abs(a2 - b2), 1e-12), **pf.DEV_STYLE[kind])
            axe.set_ylim(1e-7, 0.5); axe.set_xticks([0, 0.5, 1], ["0" if c == 0 else "", "0.5", "1"])
            if blk == 1:
                axe.set_xlabel("$t/T$", labelpad=1)
            if c > 0:
                for ax in (axd, axa, axe):
                    ax.tick_params(labelleft=False)
            else:
                axd.set_ylabel("diabatic"); axa.set_ylabel("adiabatic"); axe.set_ylabel(r"$|\Delta\rho^{22}|$")
            axd.text(0.02, 1.03, f"({pf.PANEL[k]}) $P_0={P0}$", transform=axd.transAxes, fontsize=8, ha="left", va="bottom")
            if k == 0:
                for ax, top, bottom in ((axd, r"$\rho^{11}$", r"$\rho^{22}$"), (axa, "lower", "upper")):
                    ax.text(0.04, 0.85, top, transform=ax.get_yaxis_transform(), fontsize=7.5, ha="left", va="top")
                    ax.text(0.04, 0.05, bottom, transform=ax.get_yaxis_transform(), fontsize=7.5, ha="left", va="bottom")
    first["d"].set_ylim(-0.14, 1.1); first["a"].set_ylim(-0.14, 1.1); first["e"].set_yticks([1e-6, 1e-4, 1e-2])
    fig.legend(handles=_handles(), loc="lower center", ncol=3, bbox_to_anchor=(0.54, 0.0), columnspacing=1.6, handlelength=2.4)
    pf.save(fig, "paper_fig3_populations_rev")


def fig4_rev():
    fig = plt.figure(figsize=(pf.TWO, 7.9))
    outer = fig.add_gridspec(2, 1, hspace=0.15, left=0.085, right=0.995, top=0.975, bottom=0.082)
    first_e = None
    for blk in range(2):
        gs = outer[blk].subgridspec(3, 3, height_ratios=[1.3, 1.3, 1.15], hspace=0.07, wspace=0.30)
        for c in range(3):
            k = 3 * blk + c; P0 = pf.MOMENTA[k]
            g = pf.gh_history(P0); qd = pf.quantum_dense(P0); pb = pf.pbme(P0); fo = pf.focused_series(P0); st = pf.strang_series(P0)
            cc = cct(P0); T = float(g["T"]); q_im = -qd["se_coherence_im"]
            axr = fig.add_subplot(gs[0, c]); axi = fig.add_subplot(gs[1, c], sharex=axr, sharey=axr)
            axe = fig.add_subplot(gs[2, c], sharex=axr, sharey=first_e); first_e = first_e or axe
            for ax, kq, kg, kp, ks, kf, kst, ccol in (
                    (axr, qd["se_coherence_re"], "coherence_re", "cre", "cresem", "cre", "coef_coherence_re", "re_rho12"),
                    (axi, q_im, "coherence_im", "cim", "cimsem", "cim", "coef_coherence_im", "im_rho12")):
                _draw(ax, T, [("quantum", qd["se_t"], kq), ("pbme", pb["t"], pb[kp], pb[ks]), ("focused", fo["t"], fo[kf]),
                                 ("gh", g["t"], g[kg]), ("strang", st["coef_t"], st[kst])])
                _cct_points(ax, T, cc.t.values, cc[f"pf_cct_{ccol}"].values, cc[f"pf_cct_{ccol}_se"].values)
                ax.axhline(0, color="0.6", lw=0.4, ls=":"); ax.set_xlim(0, 1); ax.tick_params(labelbottom=False)
            lim = 1.12 * max(np.max(np.abs(qd["se_coherence_re"])), np.max(np.abs(q_im)), np.max(np.abs(pb["cre"])), np.max(np.abs(pb["cim"])),
                             np.max(np.abs(fo["cre"])), np.max(np.abs(fo["cim"])))
            axr.set_ylim(-lim, lim)
            cq = qd["se_coherence_re"] + 1j * q_im
            iA, iB = pf._common_idx(g["t"], qd["se_t"])
            dg = np.abs(g["coherence_re"][iA] + 1j * g["coherence_im"][iA] - cq[iB])
            axe.semilogy(g["t"][iA] / T, np.maximum(dg, 1e-12), ls="none", marker="o", ms=3.0, mfc="white", mec=pf.C_GH, mew=0.9, zorder=5)
            for kind, t_, c_ in (("strang", st["coef_t"], st["coef_coherence_re"] + 1j * st["coef_coherence_im"]),
                                 ("pbme", pb["t"], pb["cre"] + 1j * pb["cim"]), ("focused", fo["t"], fo["cre"] + 1j * fo["cim"])):
                iA, iB = pf._common_idx(t_, qd["se_t"])
                axe.semilogy(np.asarray(t_)[iA] / T, np.maximum(np.abs(c_[iA] - cq[iB]), 1e-12), **pf.DEV_STYLE[kind])
            axe.set_ylim(1e-7, 0.5); axe.set_xticks([0, 0.5, 1], ["0" if c == 0 else "", "0.5", "1"])
            if blk == 1:
                axe.set_xlabel("$t/T$", labelpad=1)
            if c == 0:
                axr.set_ylabel(r"${\rm Re}\,\rho^{12}$"); axi.set_ylabel(r"${\rm Im}\,\rho^{12}$"); axe.set_ylabel(r"$|\Delta\rho^{12}|$")
            else:
                axe.tick_params(labelleft=False)
            axr.text(0.02, 1.03, f"({pf.PANEL[k]}) $P_0={P0}$", transform=axr.transAxes, fontsize=8, ha="left", va="bottom")
    first_e.set_yticks([1e-6, 1e-4, 1e-2])
    fig.legend(handles=_handles(), loc="lower center", ncol=3, bbox_to_anchor=(0.54, 0.0), columnspacing=1.6, handlelength=2.4)
    pf.save(fig, "paper_fig_coherence_rev")


# ------------------------------------------------------------------ Fig. 5 without the RK4 row
def fig5_rev():
    pf.PS_ROWS = (("quantum", "full quantum"), ("qcle", "QCLE (Hermite\ncoefficients)"), ("pbme", "PBME"))
    pf.C_GRID = "none"                      # the RK4 momentum curve is drawn invisibly ...
    orig_plot = pf.plt.Axes.plot

    def plot_no_grid(self, *args, **kw):    # ... and skipped altogether
        if kw.get("label") == "QCLE, grid":
            return []
        return orig_plot(self, *args, **kw)
    pf.plt.Axes.plot = plot_no_grid
    orig_legend = pf.plt.Figure.legend

    def legend_no_grid(self, *args, handles=None, **kw):
        if handles is not None:
            handles = [h for h in handles if h.get_label() != "QCLE, four-field RK4"]
            for h in handles:
                if h.get_label() == "QCLE, coefficient propagation":
                    h.set_label("QCLE, Hermite-coefficient propagation")
        return orig_legend(self, *args, handles=handles, **kw)
    pf.plt.Figure.legend = legend_no_grid
    try:
        pf._phase_figure((20, 30), ("A", "C"), True, "paper_fig_phasespace_rev", 6.6)
    finally:
        pf.plt.Axes.plot = orig_plot; pf.plt.Figure.legend = orig_legend


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rep = _check_reproduction()
    info = fig2_rev(); fig3_rev(); fig4_rev(); fig5_rev()
    for f in ["results/raw/11_pbme_projected_P10.json", "results/tables/paper_values.json"]:
        sha(ROOT / f)
    json.dump({"reproduction_check_P10_d050_vs_archive": {k: float(v) for k, v in rep.items()}, "fig2": info, "inputs_sha256": prov},
              open(OUT / "fig_tully_rev.provenance.json", "w"), indent=1)
    print("done", json.dumps(info))
