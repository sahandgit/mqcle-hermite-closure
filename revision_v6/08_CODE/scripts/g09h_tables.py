#!/usr/bin/env python3
"""G09-H: tables and figures from the recorded run outputs (read-only post-processing; no numerics recomputed).

Usage: g09h_tables.py OUTDIR [--runs RUNS_DIR] [--session S20261114-01]
Reads RUNS_DIR/<session>_G09H_*/{g09h_*.json, *_maps.npz, manifest.json}; writes g09h_tables.md and five figures.
"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402

import numpy as np  # noqa: E402

# dataviz reference categorical slots (fixed order) and neutral inks, as in the G09-G figures
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MK = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def table(rows, head):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def e2(x):
    return "-" if x is None else f"{x:.2e}"


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--session", default="S20261114-01")
    a = ap.parse_args()
    runs, out = pathlib.Path(a.runs), pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    P = f"{a.session}_G09H_"
    J = lambda rid, name: json.loads((runs / (P + rid) / name).read_text())
    alg = J("algebra", "g09h_algebra.json")
    val = J("frozen_valid", "g09h_frozen_valid.json")
    zeno = {(k, e): J(f"frozen_zeno_{'nc' if k == 'noncommuting' else 'c'}_e{e}", f"g09h_frozen_zeno_{k}_eps{e}.json")
            for k in ("noncommuting", "commuting") for e in ("0.5", "0.25")}
    obs = {k: J(f"frozen_obstruct_{'nc' if k == 'noncommuting' else 'c'}", f"g09h_frozen_obstruct_{k}.json")
           for k in ("noncommuting", "commuting")}
    mc = J("frozen_mc", "g09h_frozen_mc.json")
    dy = J("frozen_dyson", "g09h_frozen_dyson.json")
    lref = J("lvc_ref", "g09h_lvc_ref.json")
    lzen = J("lvc_zeno", "g09h_lvc_zeno.json")
    lpb = J("lvc_pbme", "g09h_lvc_pbme.json")
    lzp = {n: J(f"lvc_zp{n}", "g09h_lvc_zp.json") for n in (2, 4, 8, 16)}
    md = ["# G09-H tables (generated from the recorded run outputs)", ""]

    # ---- T1 algebra -------------------------------------------------------------------------------
    md += ["## T1. Exact operator algebra on V_K (fiber level)", ""]
    rows = [[r["K"], r["modes_VK"], e2(r["A1_mult_minus_raise_minus_T_max"]), e2(r["A2_exact_raising_block_max"]),
             f3(r["A3_PBME_raising_block_norm"]), e2(r["A3_PBME_raising_equals_U"]), e2(r["A4_R_W_skew_defect"]),
             e2(r["A4_GA_W_sym_defect_on_PKAPK"]), e2(r["A4_exact_G_G_sym_defect"]), f3(r["A4_exact_G_W_sym_defect"])]
            for r in alg["ladder"]["K"]]
    md += [table(rows, ["K", "dim V_K", "zz-I = a+a+ + T", "(I-P)L P", "‖(I-P)A P‖", "raise(A) vs U",
                        "R W-skew", "G^A W-sym", "G exact G-sym", "G exact W-sym defect"]), ""]
    z = alg["zeno"]
    md += [f"Zeno generator on V_2 (6 random bath points x 2 conventions): P2 G^A P2 - G = vacuum->degree-2 only: "
           f"{all(c['PUP_only_vacuum_to_deg2'] for c in z['cases'])}; traceless defect in u coordinates = kappa f in column 0 "
           f"with kappa = {z['kappa_traceless_mean']:.12f} (spread {z['kappa_traceless_spread']:.1e}); physical sector "
           f"invariant under the Zeno generator (traceless): max leak {max(c['phys_leak_zeno'] for c in z['cases'] if c['conv']=='traceless'):.1e}; "
           f"(full): min leak {min(c['phys_leak_zeno'] for c in z['cases'] if c['conv']=='full'):.3f}.", ""]
    k = alg["kernel"]
    md += ["Per-trajectory projection kernels (z ~ N(0, I), MC):", "",
           table([[n, k[n]["rank"], f3(k[n]["E_K_zz_plain_second_moment"]), f3(k[n]["E_L1"]),
                   f3(k[n]["E_L1_sq_min_variance_factor"])] for n in ("V2_even", "physical")],
                 ["kernel", "rank", "E K(z,z) (plain 2nd-moment factor)", "E ‖K(z,.)‖_L1", "E ‖K‖_L1^2 (min factor)"]),
           "", f"PBME initial weight (diabat 1): E q^2 = {k['pbme_initial_weight']['E_q2']:.3f} (exact 5), "
           f"E|q| = {k['pbme_initial_weight']['E_absq']:.4f} (exact {k['pbme_initial_weight']['exact_E_absq']:.4f}).", "",
           f"Duhamel identities (K = {alg['duhamel']['K']}, {alg['duhamel']['M']} modes): LA ordering rel. err "
           f"{alg['duhamel']['rel_err_LA_ordering']:.1e}, AL ordering {alg['duhamel']['rel_err_AL_ordering']:.1e}, observable "
           f"pairing formula abs. err {alg['duhamel']['pairing_formula_abs_err']:.1e}; exact closed on V_2 "
           f"({alg['duhamel']['exact_closed_on_V2']:.0e}), PBME leaks ({alg['duhamel']['PBME_leaks_from_V2']:.3f}).", ""]

    # ---- T2 frozen validation -----------------------------------------------------------------------
    md += ["## T2. Frozen-R validation (closed-form PBME fiber propagator and Zeno products)", ""]
    rows = []
    for kind in ("noncommuting", "commuting"):
        r = val[kind]
        cv = r["zeno_convergence"]
        rows.append([kind, e2(r["M0_vs_expm_RH"]), e2(max(r["wick_vs_hermite_K10_relmax"])), e2(r["lift_vs_uform"]),
                     f3(r["PBME_vs_exact_sample"]),
                     " / ".join(f"{c['ZPC_vs_exact']:.3f}" for c in cv[::2]),
                     " / ".join(f"{o:.2f}" for o in r["ZPC_vs_exact_orders"][-3:]),
                     " / ".join(f"{c['ZP_vs_exact']:.2f}" for c in cv[::2])])
    md += [table(rows, ["case", "M(0,t) vs e^{tR_H}", "Wick vs Hermite K=10", "11-mode lift vs u-form", "PBME err (sample k)",
                        "ZPC_n err, n=8/32/128/512", "ZPC orders (last 3)", "uncorrected ZP_n err, n=8/32/128/512"]), ""]

    # ---- T3 frozen accuracy ---------------------------------------------------------------------------
    md += ["## T3. Frozen-R momentum-resolved accuracy at T = 6 (relative L2 over the P grid; Weyl-symbol readout)", ""]
    meths = ["PBME", "zeno_limit", "ZP_4", "ZP_16", "ZP_64", "ZP_256", "ZPC_4", "ZPC_16", "ZPC_64", "ZPC_256", "ZPphys_16"]
    for kind in ("noncommuting", "commuting"):
        for e in ("0.5", "0.25"):
            d = zeno[(kind, e)]["cases"][kind][0]
            rows = []
            for m in meths:
                s = d["methods"][m]["sym"]
                rows.append([m, f3(s["relL2_rho11"]), f3(s["relL2_rho22"]), f3(s["relL2_rho12"]), f"{s['meanP1_rho11']:.3f}",
                             f3(d["methods"][m]["eps_phys_W"])])
            md += [f"**{kind}, eps = {e} (eta_max = {d['eta_max']:.1f}); exact <P_1>_11 = "
                   f"{d['methods']['PBME']['sym']['meanP1_rho11_exact']:.3f}; integrated populations identical for all methods "
                   f"({d['methods']['PBME']['sym']['pop11']:.4f}).**", "",
                   table(rows, ["method", "rho11", "rho22", "rho12", "<P_1>_11", "eps_phys (W)"]), ""]

    # ---- T4 obstruction -----------------------------------------------------------------------------
    md += ["## T4. Noncommuting-force obstruction: L1 norm and negative mass of the exact momentum densities", ""]
    rows = []
    for kind in ("noncommuting", "commuting"):
        for r in obs[kind]["rows"]:
            rows.append([kind, r["eps"], r["N"], f3(r["L1_rho11"]), f3(r["L1_rho22"]), f3(r["neg_rho11"]), f3(r["neg_rho22"]),
                         f3(r.get("PBME_L1_rho11")), f3(r.get("PBME_L1_rho22")), f3(r.get("PBME_relL2_rho22"))])
    md += [table(rows, ["case", "eps", "N", "L1 rho11", "L1 rho22", "neg rho11", "neg rho22", "PBME L1 rho11",
                        "PBME L1 rho22", "PBME relL2 rho22"]), "",
           f"Fitted exponent of (L1 rho11 + L1 rho22) vs 1/eps (three smallest eps): noncommuting "
           f"{obs['noncommuting']['slope_L1_noncommuting']:.3f}, commuting {obs['commuting']['slope_L1_commuting']:.3f}.", ""]

    # ---- T5 MC variance -----------------------------------------------------------------------------
    md += ["## T5. Per-trajectory Zeno projection (plain resampling): unbiasedness and variance", ""]
    rows = []
    for r in mc["rows"]:
        e0 = r["est"][0]
        rows.append([r["kernel"], r["n"], r["projections"], f"{e0['mc'][0]:.4f} +/- {e0['se']:.4f}", f"{e0['det'][0]:.4f}",
                     f"{max(x['z_score'] for x in r['est']):.2f}", e2(e0["second_moment"]), e2(r["max_abs_weight"])])
    md += [table(rows, ["kernel", "segments n", "projections", "MC (k=0)", "deterministic", "max z", "2nd moment", "max abs w"]), "",
           f"Fitted growth of the second moment per projection: V_2 kernel {mc['growth_per_projection_V2']:.2f}, physical kernel "
           f"{mc['growth_per_projection_phys']:.2f} (N = {mc['ntraj']} trajectories, t = {mc['t']}, eps = {mc['eps']}).", ""]

    # ---- T6 Dyson -----------------------------------------------------------------------------------
    md += ["## T6. Systematic correction expansion (Dyson orders in C around PBME), single wavevectors", ""]
    rows = [[r["eta_k"], f3(r["PBME_relerr"]), " / ".join(f3(x) for x in r["partial_relerr"][1:5]),
             r["orders_needed"]["0.1"], r["orders_needed"]["0.01"], r["orders_needed"]["0.001"], e2(r["PBME_trunc_check"])]
            for r in dy["rows"]]
    md += [table(rows, ["eta_k", "PBME rel. err", "partial sums m=1..4", "orders for 1e-1", "for 1e-2", "for 1e-3",
                        "V_K truncation of PBME"]), ""]

    # ---- T7 LVC -------------------------------------------------------------------------------------
    ex = lref["exact"]
    md += ["## T7. One-dimensional avoided crossing (LVC, exact quantum = QCLE reference)", "",
           f"Eulerian check (Fourier x DG, strangA 400 steps) vs exact quantum: populations {lref['exactDG_vs_quantum_pop_maxabs']:.1e}, "
           f"coherence {lref['exactDG_vs_quantum_coh_maxabs']:.1e}, marginals rel. L2 rho11(T) {lref['exactDG']['relL2_marg11_end']:.1e}, "
           f"rho22(T) {lref['exactDG']['relL2_marg22_end']:.1e}.", ""]
    rows = []
    zr = lzen["zeno"]
    rows.append(["Zeno limit (defect only, Eulerian)", "-", f3(lzen["zeno_vs_exact_pop_maxabs"]), "-", f3(zr["relL2_marg11_half"]),
                 f3(zr["relL2_marg22_half"]), f3(zr["relL2_marg11_end"]), f3(zr["relL2_marg22_end"]),
                 f"{zr['meanP_11_end']:.3f}", "-"])
    for name, blob in [("PBME", lpb)] + [(f"ZP, {n} segments", lzp[n]) for n in (2, 4, 8, 16)]:
        row = blob["rows"][0]
        s = row["score"]
        rows.append([name, blob["ntraj"], f3(s["pop1_maxabs_err"]), f3(s["pop1_max_se"]), f3(s["relL2_bins11_half"]),
                     f3(s["relL2_bins22_half"]), f3(s["relL2_bins11_end"]), f3(s["relL2_bins22_end"]),
                     f"{s['meanP_11_end']:.3f}", f3(s["relL2_noise_floor_11_end"])])
    md += [table(rows, ["method", "trajectories", "max abs pop err", "max SE", "rho11(T/2)", "rho22(T/2)", "rho11(T)", "rho22(T)",
                        "<P>_11(T)", "noise floor rho11(T)"]), "",
           f"Exact <P>_11(T) = {ex['meanP_11_end']:.4f}, <P>_22(T) = {ex['meanP_22_end']:.4f}; momentum marginals compared on "
           f"0.25-wide bins (trajectories) or in the DG space (Eulerian).", ""]

    # ---- T8 runtime --------------------------------------------------------------------------------
    md += ["## T8. Runtime and memory (from the run manifests)", ""]
    rows = []
    for d_ in sorted(runs.glob(P + "*")):
        mf = d_ / "manifest.json"
        if mf.exists() and d_.name != P + "tables":
            m = json.loads(mf.read_text())
            rows.append([d_.name.replace(P, ""), m.get("state"), m.get("wall_seconds"), m.get("peak_child_rss_mb")])
    md += [table(rows, ["run", "state", "wall s", "peak RSS MB"]), ""]
    (out / "g09h_tables.md").write_text("\n".join(md) + "\n")

    # ---- figures --------------------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 7.5,
                         "axes.labelcolor": INK, "text.color": INK})

    # F1: Zeno convergence
    fig, axs = plt.subplots(1, 4, figsize=(13.2, 3.3), sharey=True)
    for ax, (kind, e) in zip(axs, [("noncommuting", "0.5"), ("noncommuting", "0.25"), ("commuting", "0.5"), ("commuting", "0.25")]):
        d = zeno[(kind, e)]["cases"][kind][0]["methods"]
        ns = [n for n in (2, 4, 8, 16, 32, 64, 128, 256)]
        ax.plot(ns, [d[f"ZP_{n}"]["sym"]["relL2_rho22"] for n in ns], color=C[1], marker=MK[1], ms=4, lw=1.4,
                label="ZP$_n$ (W-projection, no correction)")
        ax.plot(ns, [d[f"ZPC_{n}"]["sym"]["relL2_rho22"] for n in ns], color=C[0], marker=MK[0], ms=4, lw=1.4,
                label="ZPC$_n$ (with nilpotent in-sector correction)")
        ax.axhline(d["PBME"]["sym"]["relL2_rho22"], color=INK2, lw=1.0, ls="--", label="PBME")
        ax.axhline(d["zeno_limit"]["sym"]["relL2_rho22"], color=C[3], lw=1.2, ls=":", label="Zeno limit (defect only)")
        ref = 0.5 * d["ZPC_256"]["sym"]["relL2_rho22"]
        ax.plot([64, 256], [ref * 4, ref], color=INK2, lw=0.8)
        ax.text(48, ref * 1.25, "slope $-1$", color=INK2, fontsize=7.5)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Zeno segments $n$ ($\\tau = T/n$)")
        ax.set_title(f"{kind}, $\\varepsilon$ = {e}")
        style(ax)
    axs[0].set_ylabel(r"rel. $L^2$ error of $\rho_{22}(\mathbf{P}, T)$")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "g09h_frozen_zeno.png", dpi=160, facecolor="white")
    plt.close(fig)

    # F2: momentum maps (noncommuting, eps = 0.25)
    rid = P + "frozen_zeno_nc_e0.25"
    mp = np.load(runs / rid / "g09h_frozen_zeno_noncommuting_eps0.25_maps.npz")
    Pg = mp["P"]
    cmap = LinearSegmentedColormap.from_list("div", ["#184f95", "#86b6ef", "#ecebe8", "#f2a07c", "#b4471a"])
    names = [("exact", "exact QCLE"), ("PBME", "PBME"), ("zeno_limit", "Zeno limit (defect only)"),
             ("ZP_16", "ZP$_{16}$ (no correction)"), ("ZPC_256", "ZPC$_{256}$")]
    fig, axs = plt.subplots(1, 5, figsize=(14.0, 3.0))
    vmax = float(np.abs(mp["noncommuting_eps0.25__exact"][1]).max())
    for ax, (key, lab) in zip(axs, names):
        arr = mp[f"noncommuting_eps0.25__{key}"][1]
        im = ax.imshow(arr.T, origin="lower", extent=[Pg[0], Pg[-1], Pg[0], Pg[-1]], cmap=cmap, vmin=-vmax, vmax=vmax)
        ax.set_xlim(-6, 4)
        ax.set_ylim(-5, 4)
        ax.set_title(lab)
        ax.set_xlabel("$P_1$")
        ax.tick_params(labelsize=7.5, colors=INK2)
    axs[0].set_ylabel("$P_2$")
    cb = fig.colorbar(im, ax=axs, fraction=0.012, pad=0.01)
    cb.set_label(r"$\rho_{22}(\mathbf{P}, T)$", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(out / "g09h_frozen_maps.png", dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # F3: obstruction
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
    for i, kind in enumerate(("noncommuting", "commuting")):
        rows = obs[kind]["rows"]
        x = np.array([1 / r["eps"] for r in rows])
        axs[0].plot(x, [r["L1_rho11"] + r["L1_rho22"] for r in rows], color=C[i], marker=MK[i], lw=1.4, label=f"exact, {kind}")
        axs[0].plot(x, [r["PBME_L1_rho11"] + r["PBME_L1_rho22"] for r in rows], color=C[i], marker=MK[i], lw=1.0, ls="--",
                    mfc="white", label=f"PBME, {kind}")
        axs[1].plot(x, [r["neg_rho11"] + r["neg_rho22"] for r in rows], color=C[i], marker=MK[i], lw=1.4, label=f"exact, {kind}")
    xs = np.array([4, 16])
    y0 = obs["noncommuting"]["rows"][2]["L1_rho11"] + obs["noncommuting"]["rows"][2]["L1_rho22"]
    axs[0].plot(xs, y0 * (xs / 4) ** 0.5, color=INK2, lw=0.8)
    axs[0].text(7.5, y0 * 1.75, r"$\propto \varepsilon^{-1/2}$", color=INK2, fontsize=8)
    for ax, yl in zip(axs, (r"$\|\rho_{11}\|_{L^1}+\|\rho_{22}\|_{L^1}$", "negative mass of $\\rho_{11}$ and $\\rho_{22}$")):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel(r"$1/\varepsilon$ (inverse initial momentum width)")
        ax.set_ylabel(yl)
        style(ax)
    axs[0].legend(frameon=False, loc="upper left")
    axs[1].set_ylim(1e-3, 10)
    axs[1].legend(frameon=False, loc="upper left")
    axs[0].set_title("frozen R, T = 6: total variation of the momentum densities")
    axs[1].set_title("non-positivity of the exact QCLE populations")
    fig.tight_layout()
    fig.savefig(out / "g09h_obstruction.png", dpi=160, facecolor="white")
    plt.close(fig)

    # F4: cost of per-trajectory correction and of the Dyson expansion
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
    for i, kern in enumerate(("V2", "phys")):
        rows = [r for r in mc["rows"] if r["kernel"] == kern]
        axs[0].plot([r["projections"] for r in rows], [r["est"][0]["second_moment"] for r in rows], color=C[i], marker=MK[i],
                    lw=1.4, label=f"frozen R, {'V$_2$' if kern == 'V2' else 'physical'} kernel")
    base = lpb["rows"][0]["score"]["pop1_max_se"] ** 2 * lpb["ntraj"]
    xs = [0] + [lzp[n]["rows"][0]["projections"] for n in (2, 4, 8, 16)]
    ys = [base] + [lzp[n]["rows"][0]["score"]["pop1_max_se"] ** 2 * lzp[n]["ntraj"] for n in (2, 4, 8, 16)]
    axs[0].plot(xs, ys, color=C[2], marker=MK[2], lw=1.4, label="1-D LVC, physical kernel (N·SE$^2$ of $P_1$)")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("number of per-trajectory projections")
    axs[0].set_ylabel("second moment of the estimator")
    axs[0].set_title("per-trajectory Zeno projection: variance growth")
    axs[0].legend(frameon=False, loc="upper left")
    style(axs[0])
    etas = [r["eta_k"] for r in dy["rows"]]
    for i, tol in enumerate(("0.1", "0.01", "0.001")):
        axs[1].plot(etas, [r["orders_needed"][tol] for r in dy["rows"]], color=C[i], marker=MK[i], lw=1.4,
                    label=f"rel. error < {tol}")
    axs[1].set_xlabel(r"$\eta_k = |k|\,|f|\,t$")
    axs[1].set_ylabel("Dyson orders in $C$ needed")
    axs[1].set_title("systematic correction expansion around PBME")
    axs[1].legend(frameon=False, loc="upper left")
    style(axs[1])
    fig.tight_layout()
    fig.savefig(out / "g09h_cost.png", dpi=160, facecolor="white")
    plt.close(fig)

    # F5: LVC
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 3.4))
    t = np.array(ex["times"])
    axs[0].plot(t, ex["pop1"], color=INK, lw=1.6, label="exact (quantum = QCLE)")
    pb = lpb["rows"][0]["record"]
    axs[0].errorbar(t, pb["pop1"], yerr=2 * np.array(pb["pop1_se"]), color=C[1], marker=MK[1], ms=3.5, lw=1.0, capsize=2,
                    label="PBME (±2 SE)")
    axs[0].plot(t, lzen["zeno"]["pop1"], color=C[0], marker=MK[0], ms=3.5, lw=1.2, label="Zeno limit (defect only)")
    z2 = lzp[2]["rows"][0]["record"]
    axs[0].errorbar(t, z2["pop1"], yerr=2 * np.array(z2["pop1_se"]), color=C[2], marker=MK[2], ms=3.5, lw=1.0, capsize=2,
                    label="ZP, 1 projection (±2 SE)")
    axs[0].set_xlabel("time")
    axs[0].set_ylabel("diabatic population $P_1(t)$")
    axs[0].legend(frameon=False, fontsize=7)
    style(axs[0])
    bins = np.linspace(-5.0, 6.0, 45)
    cen = 0.5 * (bins[1:] + bins[:-1])
    for ax, s in zip(axs[1:], ("11", "22")):
        ax.plot(cen, ex[f"marg{s}_end"], color=INK, lw=1.6, label="exact")
        ax.plot(cen, pb[f"bins{s}_end"], color=C[1], lw=1.0, marker=MK[1], ms=2.5, label="PBME")
        ax.plot(cen, lzen["zeno"][f"bins{s}_end"], color=C[0], lw=1.2, label="Zeno limit (defect only)")
        ax.set_xlim(-4, 4.5)
        ax.set_xlabel("$P$")
        ax.set_ylabel(fr"$\rho_{{{s}}}(P, T)$")
        ax.legend(frameon=False, fontsize=7)
        style(ax)
    axs[0].set_title("1-D avoided crossing: populations")
    axs[1].set_title("momentum marginal, state 1, t = T")
    axs[2].set_title("momentum marginal, state 2, t = T")
    fig.tight_layout()
    fig.savefig(out / "g09h_lvc.png", dpi=160, facecolor="white")
    plt.close(fig)
    print(json.dumps({"tables": str(out / "g09h_tables.md"), "figures": 5}))


if __name__ == "__main__":
    main()
