r"""G09-K tables, figures and summary from the VM run outputs only.

Inputs (each accepted only if every output hash equals its manifest entry): runs S20261114-04_G09K_K1, _K34_main,
_K34_dop, _K5_N1e3, _K5_N1e4, _K5_N1e5_b00_05 .. _b15_20, _K5_gate.
One post-hoc diagnostic (not pre-registered, no gate): "decorrelated HCDC" at N = 1e5, i.e. the PBME baseline of batch
b combined with the sources of batch (b + 1) mod 20, to show that the K5 accuracy rests on the sample-wise cancellation
of Theorem T.
Outputs (run dir): g09k_tables.md, g09k_summary.json, fig1_decomposition.png, fig2_truncation.png,
fig3_mc_convergence.png, fig4_hcdc_vs_pbme.png, fig5_telescoping.png.
Usage: g09k_tables.py RUN_DIR --src SOURCE_ROOT
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

from g09k_K34 import Setup  # noqa: E402
from hgcp.g09k_hcdc import u_exact  # noqa: E402

RUNS = ROOT / "runs"
P = "S20261114-04_G09K_"
K5_IDS = ["K5_N1e3", "K5_N1e4", "K5_N1e5_b00_05", "K5_N1e5_b05_10", "K5_N1e5_b10_15", "K5_N1e5_b15_20"]
ALL_IDS = ["K1", "K34_main", "K34_dop"] + K5_IDS + ["K5_gate"]
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#1f2328", "#57606a", "#d0d7de"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_run(rid):
    rd = RUNS / (P + rid)
    man = json.loads((rd / "manifest.json").read_text())
    if man.get("state") != "DONE" or man.get("exit_code") != 0:
        raise SystemExit(f"{rd.name} not DONE/0")
    for fn, h in man["outputs"].items():
        if sha(rd / fn) != h:
            raise SystemExit(f"hash mismatch {rd.name}/{fn}")
    return rd, man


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


def e(x, d=2):
    if x == 0:
        return "0"
    if abs(x) < 0.01 or abs(x) >= 1e3:
        return f"{x:.{d - 1}e}".replace("e-0", "e-").replace("e+0", "e")
    return f"{x:.{d + 1}f}" if abs(x) < 1 else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--src", required=True)
    a = ap.parse_args()
    out = Path(a.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = {rid: load_run(rid) for rid in ALL_IDS}
    K1 = json.loads((runs["K1"][0] / "g09k_K1.json").read_text())
    KM = json.loads((runs["K34_main"][0] / "g09k_K34_main.json").read_text())
    KD = json.loads((runs["K34_dop"][0] / "g09k_K34_dop.json").read_text())
    G = json.loads((runs["K5_gate"][0] / "g09k_K5_gate.json").read_text())
    T_SET = KM["T_SET"]
    K_SET = np.array(KM["K_SET"])
    md = []
    S = {}

    # ---------------- Table 1: K1
    md += ["## Table 1. K1 structural checks (run S20261114-04_G09K_K1)", "",
           "| check | quantity | value | threshold |", "|---|---|---|---|"]
    rows1 = [("a", "B_u(1,0,0,1) − Hermite coefficients of w", K1["a_physical_init"]["Bu(1,0,0,1)_minus_w_coeffs"], 1e-15),
             ("a", "Hermite expansion of w (pointwise)", K1["a_physical_init"]["w_expansion_check"], None),
             ("b", "submitted grad_mapping_hamiltonian_R − a(z)", K1["b_force"]["grad_HmR_minus_a"], 1e-14),
             ("b", "submitted PBME vector field: Ṗ + a(z)", K1["b_force"]["Pdot_plus_a"], 1e-14),
             ("c", "Gauss–Hermite vs ladder matrices (order ≤ 6)", K1["c_matrices"]["gh_vs_ladder_order6"], 1e-13),
             ("c", "A vs submitted force_matrix + ¼∂H·U (order ≤ 4)", K1["c_matrices"]["A_vs_submitted_G_plus_U_order4"], 1e-13),
             ("d", "max \\|P A Q_{≥6}\\|", K1["d_leakage"]["max|PAQ6|"], 1e-14),
             ("d", "max \\|P A Q_4 − P G_H Q_4\\|", K1["d_leakage"]["max|PAQ4 - PG_HQ4|"], 1e-14),
             ("e", "G_H − A_PP outside the vacuum column", K1["e_in_sector"]["max_off_vacuum_column"], 1e-14),
             ("e", "vacuum column outside Ran B_u", K1["e_in_sector"]["vacuum_column_outside_RanBu"], 1e-14),
             ("e", "readout of (PAP−L_P)f₀ vs ¼(∂_R h̄)∂_P Tr ρ_W (D_W, D_G)",
              max(max(v.values()) for v in K1["e_in_sector"]["readout_vs_quarter_dh_dP_tr"].values()), 1e-14),
             ("f", "vacuum/physical/coherence block invariance", K1["f_block_invariance"], 1e-14)]
    for c, q, v, th in rows1:
        md.append(f"| {c} | {q} | {e(v)} | {'—' if th is None else e(th, 1)} |")
    md += ["", f"Rank of the stacked $PA^{{(j)}}Q_4$: {K1['d_leakage']['rank_PAQ4_stack']}; K1 PASS = {K1['PASS']}.", ""]

    # ---------------- Table 2: K3
    md += ["## Table 2. K3 references and acceptance (runs _K34_main, _K34_dop)", "",
           "| quantity | value | threshold |", "|---|---|---|",
           f"| Reference A: e^{{itk·G}} (expm) vs two-sided SU(2) vs G06 exact_force_fourier | {e(KM['refA']['max_diff_expm_twosided_G06'])} | 1e-13 |",
           f"| sector invariance e^{{tL}}B_u u₀ − B_u e^{{tM}}u₀ | {e(KM['refA']['sector_invariance'])} | — |",
           f"| Reference B: Wick vs Gauss–Hermite (n = 128), relative to max moment | {e(KM['refB']['wick_vs_gh128_rel'])} | 1e-12 |",
           f"| Gauss–Hermite n = 96 vs 128 | {e(KM['refB']['gh96_vs_gh128_rel'])} | 1e-13 |",
           f"| DOP853 vs Gauss–Legendre Duhamel (relative) | {e(KD['max_dop_vs_gl'])} | 1e-11 |",
           f"| **acceptance** max‖ĝ_P + δ̂ − f̂‖_W/‖f̂‖_W (GL, 40 nodes) | **{e(KM['accept_max'])}** | 1e-10 |",
           f"| acceptance with DOP853 | {e(KD['max_dop_accept'])} | 1e-10 |",
           f"| split consistency ‖δ − δ_in − δ₄‖/‖δ‖ | {e(max(r['split_consistency'] for r in KM['accept']))} | — |", ""]
    S["K3"] = {"refA": KM["refA"]["max_diff_expm_twosided_G06"], "refB": KM["refB"]["wick_vs_gh128_rel"],
               "gh_conv": KM["refB"]["gh96_vs_gh128_rel"], "dop_vs_gl": KD["max_dop_vs_gl"], "accept": KM["accept_max"],
               "accept_dop": KD["max_dop_accept"]}

    # ---------------- Table 3: K4 decomposition
    md += ["## Table 3. K4 error decomposition with exact moments (medians over the eight k; [min, max])", "",
           "W-norm quantities are relative to ‖f̂‖_W; readouts relative to ‖û‖. ‖f − (ĝ_P+δ_in)‖ = ‖δ₄‖ and "
           "‖f − (ĝ_P+δ₄)‖ = ‖δ_in‖ identically.", "",
           "| t | PBME ‖ĝ_P − f̂‖_W | ‖δ_in‖_W | ‖δ₄‖_W | ‖ĝ_P+δ − f̂‖_W | PBME D_G readout | in-only D_G | order-4-only D_G | ε_phys(ĝ_P) | ε_phys(ĝ_P+δ) | in-only worse than PBME |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    S["K4"] = {}
    for t in T_SET:
        rs = [r for r in KM["accept"] if r["t"] == t]

        def mm(key):
            v = [r[key] for r in rs]
            return float(np.median(v)), float(min(v)), float(max(v))
        cols = ["pbme_err_W", "norm_delta_in_W", "norm_delta_4_W", "accept_rel", "readout_pbme_DG", "readout_in_only_DG",
                "readout_4_only_DG", "eps_phys_pbme", "eps_phys_corrected"]
        vals = {c: mm(c) for c in cols}
        worse = sum(r["err_with_in_only_W"] > r["pbme_err_W"] for r in rs)
        md.append(f"| {t} | " + " | ".join(f"{e(vals[c][0])} [{e(vals[c][1])}, {e(vals[c][2])}]" if c not in
                                             ("accept_rel", "eps_phys_corrected") else e(vals[c][2])
                                             for c in cols) + f" | {worse}/8 |")
        S["K4"][str(t)] = {c: vals[c] for c in cols}
        S["K4"][str(t)]["in_only_worse_than_pbme"] = worse
    md += ["", "Rows (k, t) and (2k, t/2) coincide (e.g. (1,0), t = 1 and (2,0), t = ½): relative errors depend on tk only.", ""]

    # ---------------- Table 4: orders
    md += ["## Table 4. K4 short-time behaviour (pre-registered limits)", "",
           "| k | order ‖δ_in‖ | order ‖δ₄‖ | dev δ_in/t at 1e-4 | dev δ₄/t² at 1e-4 | dev order (in, 4) | (f̂−ĝ_P)/t vs S_in(0) at 1e-5 |",
           "|---|---|---|---|---|---|---|"]
    for o in KM["orders"]:
        md.append(f"| ({o['k'][0]:g}, {o['k'][1]:g}) | {o['order_in']:.7f} | {o['order_4']:.7f} | {e(o['dev_in_t1e-4'])} | "
                  f"{e(o['dev_4_t1e-4'])} | {o['dev_order_in']:.4f}, {o['dev_order_4']:.4f} | {e(o['fd_consistency_t1e-5'])} |")
    md.append("")
    S["K4_orders"] = {"order_in": [min(o["order_in"] for o in KM["orders"]), max(o["order_in"] for o in KM["orders"])],
                      "order_4": [min(o["order_4"] for o in KM["orders"]), max(o["order_4"] for o in KM["orders"])],
                      "dev_in_max": max(o["dev_in_t1e-4"] for o in KM["orders"]),
                      "dev_4_max": max(o["dev_4_t1e-4"] for o in KM["orders"])}

    # ---------------- Table 5: truncation
    md += ["## Table 5. Indirect role of orders ≥ 6: order-4 moments of order-K-truncated PBME Hermite evolution", "",
           "| K | modes | max rel. error t = 0.5 | max rel. error t = 1 |", "|---|---|---|---|"]
    for r in KM["trunc"]:
        md.append(f"| {r['K']} | {r['n_modes']} | {e(r['max_rel_err_order4']['0.5'])} | {e(r['max_rel_err_order4']['1.0'])} |")
    md.append("")
    S["trunc"] = KM["trunc"]

    # ---------------- decorrelated diagnostic (N = 1e5)
    St = Setup(a.src)
    MH, s_nodes, ws = [], None, None
    for rid in K5_IDS[2:]:
        rd = runs[rid][0]
        z = np.load(next(rd.glob("g09k_K5_N*.npz")))
        MH.append(z["m_hat"])
        s_nodes, ws = z["s_nodes"], z["gl_weights"]
    MH = np.concatenate(MH)                                   # (20, nK, nS, 46)
    nB, nK = MH.shape[0], MH.shape[1]
    ngl = ws.shape[1]
    nT = len(T_SET)
    end_idx = [nT * ngl + j for j in range(nT)]
    dec = np.zeros((nB, nK, nT))
    for ik, kk in enumerate(K_SET):
        L, Sin, S4 = St.mats(kk)
        for it, t in enumerate(T_SET):
            EP = np.array([expm((t - s_nodes[it * ngl + i]) * L) for i in range(ngl)])
            ue = u_exact(kk[None], t, 1.0)[0]
            sl = slice(it * ngl, (it + 1) * ngl)
            for b in range(nB):
                b2 = (b + 1) % nB
                src = MH[b2, ik, sl, :11] @ Sin.T + MH[b2, ik, sl, 11:] @ S4.T
                d = np.einsum("i,iab,ib->a", ws[it], EP, src)
                dec[b, ik, it] = np.linalg.norm(St.sec.DuG @ (MH[b, ik, end_idx[it], :11] + d) - ue) / np.linalg.norm(ue)
    E_dec = np.sqrt(np.mean(dec ** 2, axis=0))                # (nK, nT)

    # ---------------- Table 6: K5 criteria
    ci, cii, ciii, tel = G["crit_i"], G["crit_ii"], G["crit_iii"], G["telescoping"]
    md += ["## Table 6. K5 usable-source criterion (runs _K5_*, gate run _K5_gate)", "",
           "| criterion | N = 10³ | N = 10⁴ | N = 10⁵ | threshold | result |", "|---|---|---|---|---|---|",
           f"| (i) fraction of within-batch \\|z\\| > 3 | {ci['1000']['fraction'] * 100:.2f} % | {ci['10000']['fraction'] * 100:.2f} % | "
           f"{ci['100000']['fraction'] * 100:.2f} % | ≤ 1 % | {'PASS' if all(v['pass'] for v in ci.values()) else 'FAIL'} |",
           f"| (i) diagnostic: batch-scatter \\|z\\| > 3 (t₁₉ expectation 0.74 %) | {ci['1000']['diag_batch_scatter_fraction'] * 100:.2f} % | "
           f"{ci['10000']['diag_batch_scatter_fraction'] * 100:.2f} % | {ci['100000']['diag_batch_scatter_fraction'] * 100:.2f} % | — | — |",
           f"| (ii) e_mom | {e(cii['e_mom']['1000'])} | {e(cii['e_mom']['10000'])} | {e(cii['e_mom']['100000'])} | slope ∈ [−0.6, −0.4] | "
           f"slope {cii['slope_mom']:.3f} |",
           f"| (ii) e_read (HCDC readout) | {e(cii['e_read']['1000'])} | {e(cii['e_read']['10000'])} | {e(cii['e_read']['100000'])} | "
           f"slope ∈ [−0.6, −0.4] | slope {cii['slope_read']:.3f} ({'PASS' if cii['pass'] else 'FAIL'}) |", ""]
    md += ["| (iii) at N = 10⁵ | median_k E_HCDC | median_k E_PBME (D_G = sym) | ratio | threshold | result |",
           "|---|---|---|---|---|---|"]
    for t in T_SET:
        v = ciii[str(float(t))]
        res = "—" if v["pass"] is None else ("PASS" if v["pass"] else "**FAIL**")
        md.append(f"| t = {t} | {e(v['median']['hcdc_DG'])} | {e(v['median']['pbme_DG'])} | {v['ratio_hcdc_over_pbme']:.3f} | "
                  f"{'≤ 0.2' if v['pass'] is not None else 'not gated'} | {res} |")
    md += ["", f"Telescoping check (Theorem T): max residual {e(tel['max_resid_W'])} (W), {e(tel['max_resid_DG'])} (D_G); "
           f"max |E_HCDC − E_init| per batch {e(tel['max_abs_hcdc_minus_init_err'])} (threshold 1e-12) — "
           f"{'PASS' if tel['pass'] else 'FAIL'}. **K5 PASS = {G['K5_PASS']}.**", ""]

    # ---------------- Table 7: per-k at N = 1e5
    md += ["## Table 7. K5 per-mode RMS readout errors at N = 10⁵ (20 batches)", "",
           "E_init = error of the sampled initial physical coefficients propagated exactly; 'decorrelated' = post-hoc "
           "diagnostic (baseline of batch b, sources of batch b+1); 'PBME bias' = exact-moment PBME error (K4).", "",
           "| t | k | E_HCDC | E_init | E_PBME | E_in-only | decorrelated (diag.) | PBME bias |", "|---|---|---|---|---|---|---|---|"]
    S["K5_table"] = []
    for it, t in enumerate(T_SET):
        for ik, kk in enumerate(K_SET):
            r = next(x for x in G["table_N1e5"] if x["t"] == float(t) and np.allclose(x["k"], kk))
            bias = next(x["readout_pbme_DG"] for x in KM["accept"] if x["t"] == t and np.allclose(x["k"], kk))
            md.append(f"| {t} | ({kk[0]:g}, {kk[1]:g}) | {e(r['hcdc_DG'])} | {e(r['init_DG'])} | {e(r['pbme_DG'])} | "
                      f"{e(r['in_only_DG'])} | {e(E_dec[ik, it])} | {e(bias)} |")
            S["K5_table"].append({"t": t, "k": kk.tolist(), "hcdc": r["hcdc_DG"], "init": r["init_DG"], "pbme": r["pbme_DG"],
                                  "in_only": r["in_only_DG"], "decorrelated": float(E_dec[ik, it]), "pbme_bias": bias})
    md.append("")
    med_dec = {str(t): float(np.median(E_dec[:, it])) for it, t in enumerate(T_SET)}
    med_bias = {str(t): float(np.median([x["readout_pbme_DG"] for x in KM["accept"] if x["t"] == t])) for t in T_SET}
    md += ["| t | median E_HCDC | median E_PBME | median decorrelated | median PBME bias |", "|---|---|---|---|---|"]
    for t in T_SET:
        v = ciii[str(float(t))]["median"]
        md.append(f"| {t} | {e(v['hcdc_DG'])} | {e(v['pbme_DG'])} | {e(med_dec[str(t)])} | {e(med_bias[str(t)])} |")
    md.append("")
    S["K5_medians"] = {str(t): {"hcdc": ciii[str(float(t))]["median"]["hcdc_DG"], "pbme": ciii[str(float(t))]["median"]["pbme_DG"],
                                "in_only": ciii[str(float(t))]["median"]["in_only_DG"], "decorrelated": med_dec[str(t)],
                                "pbme_bias": med_bias[str(t)], "ratio": ciii[str(float(t))]["ratio_hcdc_over_pbme"]}
                       for t in T_SET}

    # ---------------- Table 8: rare weights and source SE
    rw = G["rare_weights_summary"]
    md += ["## Table 8. Rare weights (2 × 10⁶ samples at N = 10⁵) and source standard errors", "",
           "| Hermite order of h_n = w He_n/n! | max \\|h\\|/RMS (max over modes) | kurtosis (median) | kurtosis (max) |",
           "|---|---|---|---|"]
    for o in ("order0", "order2", "order4"):
        md.append(f"| {o[-1]} | {rw[o]['max_over_rms_max']:.0f} | {e(rw[o]['kurtosis_median'])} | {e(rw[o]['kurtosis_max'])} |")
    md += ["", "| N | order-4 source rel. SE (median over k, GL nodes) | max | in-sector source rel. SE (median) | max |",
           "|---|---|---|---|---|"]
    for N in ("1000", "10000", "100000"):
        s = G["source_rel_se"][N]
        md.append(f"| {int(N):,} | {e(s['order4_rel_se_median'])} | {e(s['order4_rel_se_max'])} | {e(s['in_rel_se_median'])} | "
                  f"{e(s['in_rel_se_max'])} |")
    md.append("")
    S["rare"] = rw
    S["source_rel_se"] = G["source_rel_se"]

    # ---------------- Table 9: runs
    md += ["## Table 9. Runs (host, wall time, peak child RSS, main output SHA-256)", "",
           "| run | host | wall s | RSS MB | output |", "|---|---|---|---|---|"]
    S["runs"] = {}
    for rid in ALL_IDS:
        rd, man = runs[rid]
        main_out = [k for k in man["outputs"] if k.endswith(".json") or k.endswith(".npz")]
        md.append(f"| {rd.name} | {man['host']['hostname']} | {man['wall_seconds']:.1f} | {man['peak_child_rss_mb']:.0f} | "
                  + ", ".join(f"{k} {man['outputs'][k][:8]}…" for k in sorted(main_out)) + " |")
        S["runs"][rd.name] = {"wall": man["wall_seconds"], "rss": man["peak_child_rss_mb"], "outputs": man["outputs"]}
    md.append("")
    (out / "g09k_tables.md").write_text("# G09-K tables (generated by g09k_tables.py from VM outputs)\n\n" + "\n".join(md))

    # ---------------- Figures
    ks = list(KM["series"].keys())
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.2), sharex=True)
    for j, key in enumerate(ks):
        ser = KM["series"][key]
        tt = np.array([r["t"] for r in ser])
        ax = axs[0, j]
        ax.semilogy(tt, [r["pbme_DG"] for r in ser], color=C1, lw=1.8, label="PBME")
        ax.semilogy(tt, [r["in_only_DG"] for r in ser], color=C2, lw=1.8, ls="--", label="PBME + δ_in")
        ax.semilogy(tt, [r["four_only_DG"] for r in ser], color=C3, lw=1.8, ls="-.", label="PBME + δ₄")
        ax.semilogy(tt, np.maximum([r["corrected_DG"] for r in ser], 1e-17), color=C4, lw=1.8, ls=":", label="PBME + δ (HCDC)")
        ax.set_title(f"k = {key.replace('[', '(').replace(']', ')')}", fontsize=9)
        ax.set_ylim(1e-17, 3)
        style(ax)
        ax2 = axs[1, j]
        ax2.loglog(tt, [r["norm_delta_in_W"] for r in ser], color=C2, lw=1.8, ls="--", label="‖δ_in‖_W/‖f‖_W")
        ax2.loglog(tt, [r["norm_delta_4_W"] for r in ser], color=C3, lw=1.8, ls="-.", label="‖δ₄‖_W/‖f‖_W")
        r0 = ser[0]
        ax2.loglog(tt, r0["norm_delta_in_W"] * tt / tt[0], color=INK2, lw=0.8, ls=":", label="∝ t, ∝ t²")
        ax2.loglog(tt, r0["norm_delta_4_W"] * (tt / tt[0]) ** 2, color=INK2, lw=0.8, ls=":")
        ax2.set_xlabel("t")
        style(ax2)
    axs[0, 0].set_ylabel("D_G readout error / ‖û‖")
    axs[1, 0].set_ylabel("relative W-norm")
    axs[0, 0].legend(fontsize=7, frameon=False, loc="lower right")
    axs[1, 0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Fig. 1  K4: exact-moment error decomposition (σ = 1, frozen R)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig1_decomposition.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    Ks = [r["K"] for r in KM["trunc"]]
    ax.semilogy(Ks, [r["max_rel_err_order4"]["0.5"] for r in KM["trunc"]], "o-", color=C1, lw=1.8, ms=6, label="t = 0.5")
    ax.semilogy(Ks, [r["max_rel_err_order4"]["1.0"] for r in KM["trunc"]], "s--", color=C2, lw=1.8, ms=6, label="t = 1")
    ax.set_xticks(Ks)
    ax.set_xlabel("truncation order K of PBME Hermite evolution")
    ax.set_ylabel("max relative error of order-4 moments")
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    ax.set_title("Fig. 2  orders ≥ 6 drive the order-4 source", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig2_truncation.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    Ns = np.array([1e3, 1e4, 1e5])
    em = [cii["e_mom"][k] for k in ("1000", "10000", "100000")]
    er = [cii["e_read"][k] for k in ("1000", "10000", "100000")]
    ax.loglog(Ns, em, "o-", color=C1, lw=1.8, ms=6, label=f"moments e_mom (slope {cii['slope_mom']:.3f})")
    ax.loglog(Ns, er, "s--", color=C2, lw=1.8, ms=6, label=f"HCDC readout e_read (slope {cii['slope_read']:.3f})")
    ax.loglog(Ns, er[0] * (Ns / 1e3) ** -0.5, color=INK2, lw=0.8, ls=":", label="∝ N^(−1/2)")
    ax.set_xlabel("trajectories per batch N")
    ax.set_ylabel("RMS relative error")
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    ax.set_title("Fig. 3  K5 Monte Carlo convergence", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig3_mc_convergence.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    tt = np.array(T_SET)
    mh = [ciii[str(float(t))]["median"]["hcdc_DG"] for t in T_SET]
    mp = [ciii[str(float(t))]["median"]["pbme_DG"] for t in T_SET]
    mi = [ciii[str(float(t))]["median"]["in_only_DG"] for t in T_SET]
    ax.semilogy(tt, mp, "o-", color=C1, lw=1.8, ms=6, label="PBME, N = 10⁵")
    ax.semilogy(tt, mi, "^--", color=C2, lw=1.8, ms=6, label="PBME + δ_in, N = 10⁵")
    ax.semilogy(tt, mh, "s-", color=C4, lw=1.8, ms=6, label="HCDC, N = 10⁵ (= E_init)")
    ax.semilogy(tt, [med_dec[str(t)] for t in T_SET], "d-.", color=C3, lw=1.8, ms=6, label="decorrelated HCDC (diag.)")
    ax.semilogy(tt, [med_bias[str(t)] for t in T_SET], "x:", color=INK2, lw=1.2, ms=6, label="PBME bias (exact moments)")
    gated = [t for t in T_SET if t in (0.2, 0.5, 1.0)]
    ax.plot(gated, [0.2 * ciii[str(float(t))]["median"]["pbme_DG"] for t in gated], "_", color=INK, ms=16, mew=2,
            label="gate: 0.2 × PBME")
    ax.set_xlabel("t")
    ax.set_ylabel("median over k of RMS readout error / ‖û‖")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    style(ax)
    ax.set_title("Fig. 4  K5 criterion (iii): HCDC error is the initial sampling error", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig4_hcdc_vs_pbme.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    for rid, col, mk in (("K5_N1e3", C1, "o"), ("K5_N1e4", C2, "s"), ("K5_N1e5_b00_05", C3, "^")):
        rd = runs[rid][0]
        d = json.loads(next(rd.glob("g09k_K5_N*.json")).read_text())
        x = [r["init_DG"] for b in d["batches"] for r in b["rows"]]
        y = [r["hcdc_DG"] for b in d["batches"] for r in b["rows"]]
        ax.loglog(x, y, mk, color=col, ms=3.5, alpha=0.8, label=f"N = {d['N']:,} ({len(x)} points)")
    lim = [3e-3, 3]
    ax.loglog(lim, lim, color=INK2, lw=0.8, ls=":", label="identity")
    ax.set_xlabel("error of sampled initial coefficients, propagated exactly")
    ax.set_ylabel("HCDC readout error (all t, k, batches)")
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    ax.set_title(f"Fig. 5  Theorem T on the VM (max residual {e(tel['max_resid_W'])})", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig5_telescoping.png", dpi=160)
    plt.close(fig)

    S["K5"] = {"crit_i": {k: v["fraction"] for k, v in ci.items()},
               "crit_i_batch_scatter": {k: v["diag_batch_scatter_fraction"] for k, v in ci.items()},
               "slopes": [cii["slope_mom"], cii["slope_read"]], "e_mom": cii["e_mom"], "e_read": cii["e_read"],
               "ratios": {k: v["ratio_hcdc_over_pbme"] for k, v in ciii.items()}, "telescoping": tel,
               "K5_PASS": G["K5_PASS"]}
    S["inputs_verified"] = True
    (out / "g09k_summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps({"K5_PASS": G["K5_PASS"], "ratios": S["K5"]["ratios"], "decorrelated_median": med_dec}, indent=1))


if __name__ == "__main__":
    main()
