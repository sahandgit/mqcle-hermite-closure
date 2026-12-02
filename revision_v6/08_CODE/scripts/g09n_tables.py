#!/usr/bin/env python3
"""G09-N (S20261115-02): gate summary, tables and figures from VM runs.  Verifies every run manifest it reads (state
DONE, exit 0, output hashes).  Usage: g09n_tables.py RUN_DIR --eval-run ID --check-run ID
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]   # validated (light): CVD 7.6 -> markers + line styles + tables
INK, MUTED = "#222222", "#666666"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


VERIFIED = {}


def verified(run_id):
    d = RUNS / run_id
    if run_id not in VERIFIED:
        m = json.loads((d / "manifest.json").read_text())
        assert m["state"] == "DONE" and m["exit_code"] == 0, run_id
        for f, h in m["outputs"].items():
            assert sha(d / f) == h, (run_id, f)
        VERIFIED[run_id] = {"wall_seconds": m["wall_seconds"], "peak_rss_mb": m.get("peak_child_rss_mb"),
                            "n_outputs": len(m["outputs"])}
    return d


def jload(run_id, name):
    return json.loads((verified(run_id) / name).read_text())


def cct():
    an = {p: jload(f"S20261115-02_G09N_CCT_an_{p}_r2", f"g09n_CCT_analytic_{p}.json")[p] for p in ("b0", "brot")}
    ga = {p: jload(f"S20261115-02_G09N_CCT_an_{p}_r2", f"g09n_CCT_analytic_{p}.json")["gates"] for p in ("b0", "brot")}
    mc = {}
    for t, Ns in ((0.5, (25000, 100000, 400000)), (1, (25000, 100000, 400000)), (2, (100000,)), (3, (100000,))):
        for N in Ns:
            d = jload(f"S20261115-02_G09N_CCT_mc_t{t:g}_N{N}", f"g09n_CCT_mc_t{t:g}_N{N}.json")
            mc[(t, N)] = {"an_pb": d["e_pbme_analytic"], "an_cc": d["e_cct_analytic"], **d["runs"][str(N)]}
    slope = {t: float(np.log(mc[(t, 400000)]["cc"]["dev_vs_analytic"] / mc[(t, 25000)]["cc"]["dev_vs_analytic"]) / np.log(16))
             for t in (0.5, 1)}
    g = {"C0": all(ga[p]["C0"] for p in ga) and all(v["pb"]["z_score"] <= 4 for v in mc.values()),
         "C1_cct": all(ga[p]["C1_cct"] for p in ga), "C1_pbme": all(ga[p]["C1_pbme"] for p in ga),
         "C2": all(ga[p]["C2"] for p in ga),
         "C3": (all(v["cc"]["z_score"] <= 4 for v in mc.values())
                and mc[(1, 400000)]["cc"]["rel_std_error"] / mc[(1, 400000)]["pb"]["rel_std_error"] <= 3
                and all(-0.6 <= s <= -0.4 for s in slope.values()))}
    return an, mc, slope, g


def frh(eval_run, check_run):
    ev = jload(eval_run, "g09n_FRH_eval.json")
    ck = jload(check_run, "g09n_FRH_check.json")
    return ev, ck


def records(run_id):
    meta = json.loads(str(np.load(verified(run_id) / "ckpt.npz")["meta"]))
    return meta


def fmt(x, p=3):
    return "—" if x is None else (f"{x:.{p}e}" if (abs(x) < 1e-3 or abs(x) >= 1e4) and x != 0 else f"{x:.{p + 1}g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--eval-run", required=True)
    ap.add_argument("--check-run", required=True)
    ap.add_argument("--chains", required=True)
    a = ap.parse_args()
    out = Path(a.run_dir)
    an, mc, slope, gc = cct()
    ev, ck = frh(a.eval_run, a.check_run)
    ch = json.loads(a.chains)
    L = ["# G09-N tables (VM runs, S20261115-02)", ""]
    L += ["## N2 CCT, frozen-R toy: relative L2 error over k vs exact four-field symbol", "",
          "| t | PBME (b=0) | CCT (b=0) | CCT/PBME | PBME (b rot.) | CCT (b rot.) | CCT/PBME |", "|---|---|---|---|---|---|---|"]
    for t in an["b0"]["e_pbme"]:
        r0, r1 = an["b0"], an["brot"]
        L.append(f"| {t} | {fmt(r0['e_pbme'][t])} | {fmt(r0['e_cct'][t])} | {r0['ratio_cct_over_pbme'][t]:.3f} | "
                 f"{fmt(r1['e_pbme'][t])} | {fmt(r1['e_cct'][t])} | {r1['ratio_cct_over_pbme'][t]:.3f} |")
    L += ["", f"Orders over t∈{{0.025,0.05,0.1}}: PBME {an['b0']['order_pbme']:.4f} / {an['brot']['order_pbme']:.4f}; "
          f"CCT {an['b0']['order_cct']:.4f} / {an['brot']['order_cct']:.4f}. t=0 readout {fmt(max(an[p]['t0_readout'] for p in an))}; "
          f"s-quadrature change {fmt(max(an[p]['s_quadrature_change_t1'] for p in an))}.", ""]
    L += ["## N2 CCT Monte Carlo (b=0; signed weights; k-grid 31×31)", "",
          "| t | N | z PBME | z CCT | s.e. PBME | s.e. CCT | s.e. ratio | CCT err vs exact (analytic) |", "|---|---|---|---|---|---|---|---|"]
    for (t, N), v in sorted(mc.items()):
        L.append(f"| {t} | {N} | {v['pb']['z_score']:.2f} | {v['cc']['z_score']:.2f} | {fmt(v['pb']['rel_std_error'])} | "
                 f"{fmt(v['cc']['rel_std_error'])} | {v['cc']['rel_std_error'] / v['pb']['rel_std_error']:.2f} | "
                 f"{fmt(v['cc']['e_vs_exact'])} ({fmt(v['an_cc'])}) |")
    L += ["", f"Slope of |MC−analytic| (CCT) vs N: t=0.5 {slope[0.5]:.3f}, t=1 {slope[1]:.3f}.", ""]
    F0, F1, F2, F3, F4 = (ev[k] for k in ("F0", "F1", "F2", "F3", "F4"))
    L += ["## N1 FRH, 3-D streaming toy", "",
          f"F0: generator vs u_form {fmt(ck['generator_max_diff'])}; frozen-R Strang errors "
          + "; ".join(f"R={k}: " + ", ".join(fmt(x) for x in v['err'].values()) + f" (ratios {v['ratio_1']:.4f}, {v['ratio_2']:.4f})"
                      for k, v in ck["frozen_R"].items())
          + f"; streaming toy dt-ratio {F0['ratio']:.4f}; Richardson error of reference {fmt(F0['richardson_ref_error'])}; "
          f"edge fractions P {fmt(F0['edge_P'])}, R {fmt(F0['edge_R'])}.", "",
          "| chain | n | norm drift T | norm drift 4T | trace drift 4T | imag residue | R-Nyquist energy at T |", "|---|---|---|---|---|---|---|"]
    for k, v in F1.items():
        if not isinstance(v, dict):
            continue
        if k.endswith("_odd"):
            L.append(f"| {k} (odd grid, diagnostic) | {v['n_reached']} | — | {fmt(v['norm_drift_max'])} (max) | "
                     f"{fmt(v['trace_drift_max'])} (max) | {fmt(v['imag_max'])} | — |")
        else:
            L.append(f"| {k} | {v['n_reached']} | {fmt(v['norm_drift_T'])} | {fmt(v['norm_drift_4T'])} | {fmt(v['trace_drift_4T'])} | "
                     f"{fmt(v['imag_max'])} | {fmt(v['R_nyquist_energy_T'])} |")
    L += ["", "| ε | e(ε) at T | certified bound | e/bound | translation columns | translation mass | force s/step |",
          "|---|---|---|---|---|---|---|"]
    for k, v in F2.items():
        if isinstance(v, dict):
            L.append(f"| {k} | {fmt(v['e'])} | {fmt(v['bound_rel'])} | {v['tightness']:.3f} | {v['col_trans_frac']:.3f} | "
                     f"{v['mass_trans_frac']:.3f} | {v['t_force_per_step']:.4f} |")
    L += ["", f"F3: translation column fraction {F3['col_trans_frac_1e-3']:.3f}, mass fraction {F3['mass_trans_frac_1e-3']:.3f}, "
          f"force-step time ratio FRH(1e-3)/wave {F3['force_time_ratio_1e-3']:.3f}.",
          f"F4 (dt=0.0125): max |Δ pop1| {fmt(F4['pop1_maxdev'])}; P_y-marginal L1 {fmt(F4['py_L1'])}; "
          f"FRH(1e-3) at dt=0.05 vs reference (no gate) {fmt(F4['pop1_maxdev_dt005_nogate'])}; reference pop1(T) {F4['pop1_ref_T']:.6f}.", ""]
    sys.path.insert(0, str(ROOT / "08_CODE"))
    from hgcp.g09n_frh import Propagator, Toy
    toy = Toy()
    spec = {}
    for role in ("wave_005", "frh_1e-2_005"):
        for tag, u in (("T", np.load(verified(ch[role + "_T"]) / "uT.npy")),
                       ("4T", Propagator(toy, 0.05, "wave").physical(np.load(verified(ch[role]) / "ckpt.npz")["v"]))):
            row = {}
            for ax_, name in ((1, "R"), (2, "Px"), (3, "Py")):
                e = np.sum(np.abs(np.fft.fft(u, axis=ax_)) ** 2, axis=tuple(i for i in range(4) if i != ax_))
                e /= e.sum()
                n = u.shape[ax_]
                row[name] = {"nyquist": float(e[n // 2]), "top_eighth": float(e[3 * n // 8:5 * n // 8 + 1].sum())}
            spec[f"{role}@{tag}"] = row
    L += ["Spectral tail energy fractions (even grid; Nyquist / top eighth of the band):", "",
          "| state | R | P_x | P_y |", "|---|---|---|---|"]
    for k, v in spec.items():
        L.append(f"| {k} | " + " | ".join(f"{fmt(v[a]['nyquist'])} / {fmt(v[a]['top_eighth'])}" for a in ("R", "Px", "Py")) + " |")
    L.append("")
    gates = {"N2_CCT": gc, "N1_FRH": {"F0": bool(F0["pass"] and ck["gates"]["F0a_generator"] and ck["gates"]["F0b_frozen_R_order"]),
                                       "F1": bool(F1["pass"]), "F2": bool(F2["pass"]), "F3": bool(F3["pass"]), "F4": bool(F4["pass"])}}
    L += ["## Gates", "", "```", json.dumps(gates, indent=1), "```", ""]
    (out / "g09n_tables.md").write_text("\n".join(L), encoding="utf-8")

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    ts = [float(t) for t in an["b0"]["e_pbme"]]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for p, ls in (("b0", "-"), ("brot", "--")):
        ax.loglog(ts, list(an[p]["e_pbme"].values()), ls, color=PAL[1], lw=2, marker="o", ms=4,
                  label=f"PBME ({'b=0' if p == 'b0' else 'rotating b'})")
        ax.loglog(ts, list(an[p]["e_cct"].values()), ls, color=PAL[0], lw=2, marker="s", ms=4,
                  label=f"CCT ({'b=0' if p == 'b0' else 'rotating b'})")
    ax.set_xlabel("t"), ax.set_ylabel("relative L2 error vs exact")
    ax.set_title("N2: closure-corrected trajectories, frozen-R toy", color=INK, fontsize=9)
    ax.grid(alpha=0.25, lw=0.5), ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(out / "fig1_cct_error.png", dpi=160), plt.close(fig)

    eps = [1e-1, 1e-2, 1e-3, 1e-4]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.loglog(eps, [F2[f"{e:.0e}".replace("e-0", "e-")]["e"] for e in eps], "-", color=PAL[0], lw=2, marker="o", ms=5,
              label="e(ε) = ‖u_FRH − u_wave‖/‖u_wave‖")
    ax.loglog(eps, [F2[f"{e:.0e}".replace("e-0", "e-")]["bound_rel"] for e in eps], "--", color=PAL[1], lw=2, marker="^", ms=5,
              label="certified a-posteriori bound")
    ax.axhline(F2["trans"]["e"], color=PAL[2], lw=1.5, ls=":", label="translation only (e)")
    ax.set_xlabel("switching threshold ε (ν = σ₂/σ₁ ≤ ε → translation)"), ax.set_ylabel("relative error at T = 10")
    ax.set_title("N1: force-rank hybrid switching error, dt = 0.05", color=INK, fontsize=9)
    ax.grid(alpha=0.25, lw=0.5), ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(out / "fig2_frh_switch.png", dpi=160), plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for (role, lab, c, ls, mk) in (("wave_005", "wave-only, even grid", PAL[0], "-", "o"),
                                   ("frh_1e-2_005", "FRH(1e-2), even grid", PAL[1], "-", "s"),
                                   ("wave_005_odd", "wave-only, odd grid", PAL[2], "--", "^"),
                                   ("frh_1e-2_005_odd", "FRH(1e-2), odd grid", PAL[3], "--", "v")):
        m = records(ch[role])
        r = m["records"]
        tt = [x["n"] * m["dt"] for x in r[1:]]
        dd = [max(abs(x["norm"] / r[0]["norm"] - 1), 1e-17) for x in r[1:]]
        ax.semilogy(tt, dd, ls, color=c, lw=1.5, marker=mk, ms=3, markevery=8, label=lab)
    ax.axhline(1e-12, color=MUTED, lw=0.8, ls=":")
    ax.text(0.5, 1.4e-12, "F1 threshold", color=MUTED, fontsize=7)
    ax.set_xlabel("t"), ax.set_ylabel("|‖u(t)‖/‖u(0)‖ − 1|")
    ax.set_title("N1: L2-norm drift to 4T (even vs odd grid)", color=INK, fontsize=9)
    ax.grid(alpha=0.25, lw=0.5), ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(out / "fig3_frh_norm.png", dpi=160), plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for (role, lab, c, ls, mk) in (("wave_00125", "reference (wave, dt=0.0125)", PAL[0], "-", "o"),
                                   ("frh_1e-3_00125", "FRH(1e-3), dt=0.0125", PAL[1], "--", "s"),
                                   ("trans_005", "translation only, dt=0.05", PAL[2], ":", "^")):
        m = records(ch[role])
        r = m["records"]
        ax.plot([x["n"] * m["dt"] for x in r], [x["pop1"] for x in r], ls, color=c, lw=1.8, marker=mk, ms=3, label=lab)
    ax.set_xlabel("t"), ax.set_ylabel("state-1 population")
    ax.set_title("N1: populations through the avoided crossing / CI region", color=INK, fontsize=9)
    ax.grid(alpha=0.25, lw=0.5), ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(out / "fig4_frh_pop.png", dpi=160), plt.close(fig)

    summary = {"gates": gates, "cct_slopes": slope, "spectral_tails": spec, "verified_runs": VERIFIED}
    (out / "g09n_summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps(gates))


if __name__ == "__main__":
    main()
