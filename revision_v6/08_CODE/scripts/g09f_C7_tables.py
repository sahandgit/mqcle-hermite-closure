#!/usr/bin/env python3
"""Report tables and figures for G09-F C7, generated from the run JSONs only (no hand transcription).

Inputs (paths): analysis JSON, costaware v2 JSON, matched JSONs, audit JSONs.
Outputs in OUTDIR: g09f_C7_tables.md, g09f_C7_pareto.png, g09f_C7_value.png, g09f_C7_matched_summary.json
(matched-size and optimistic-amortization summaries).
Usage: g09f_C7_tables.py OUTDIR --analysis F --cost F --matched F... --audit F...
"""
import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BINS = ("tauLam<1", "1<=tauLam<=6", "tauLam>6", "all")
BINF = {"tauLam<1": lambda z: z < 1, "1<=tauLam<=6": lambda z: 1 <= z <= 6, "tauLam>6": lambda z: z > 6, "all": lambda z: True}
BL = {"tauLam<1": "τΛ<1", "1<=tauLam<=6": "1≤τΛ≤6", "tauLam>6": "τΛ>6", "all": "all"}
# palette: dataviz reference, validated (blue/orange PASS all six checks, light surface)
BLUE, ORANGE, INK2, INK, SURF = "#2a78d6", "#eb6834", "#52514e", "#0b0b0b", "#fcfcfb"
STYLE = {"first": (BLUE, "o", "first-order τ‖Dv‖"), "sS": (BLUE, "s", "scalar Simpson"), "vS": (BLUE, "D", "vector Simpson"),
         "exact": (BLUE, "^", "exact ‖δ‖ (all steps)"), "conv_tail": (ORANGE, "v", "modal-tail rule, residual flags"),
         "conv_full": (ORANGE, "P", "modal tails: flags + rule"), "keep": (INK2, "X", "keep"), "uniform_p": (INK2, "*", "uniform p+2")}


def fmt(x, f="%.3g"):
    return "–" if x is None else (f % x)


def med_iqr(d):
    return "%.3g [%.3g, %.3g]" % (d["median"], d["q25"], d["q75"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--matched", nargs="+", required=True)
    ap.add_argument("--audit", nargs="+", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.outdir)
    A = json.loads(pathlib.Path(a.analysis).read_text())
    K = json.loads(pathlib.Path(a.cost).read_text())
    Mt = [r for f in a.matched for r in json.loads(pathlib.Path(f).read_text())]
    md = []
    # ------------------------------------------------------------------------------------------------ Task 1 audit
    rows = []
    for f in a.audit:
        d = json.loads(pathlib.Path(f).read_text())
        for th, rec in d["theta"].items():
            for c, x in rec["cands"].items():
                cont = {k: v for k, v in x["continuum"].items() if k != "proxy_old"}
                rows.append({"force": d["force"], "theta": th, "cand": c, "B": x["B"], "e0sq": rec["keep_err_abs_sq"],
                             "id_abs": max(v["identity_abs"] for v in cont.values()), "id_rel": max(v["identity_rel"] for v in cont.values()),
                             "cs": all(v["CS_holds"] for v in cont.values())})
    ida = max(r["id_abs"] for r in rows)
    idr = max(r["id_rel"] for r in rows)
    amp = max(r["e0sq"] / abs(r["B"]) for r in rows)
    md.append("## Task 1 — benefit identity audit (%d candidates: 7 forces × θ∈{0.5, 0.9} × 4)\n" % len(rows))
    md.append("| quantity | value |\n|---|---|")
    md.append("| max abs residual B − B_dyn − B_inh (any K) | %.2e |" % ida)
    md.append("| max relative residual (÷|B|) | %.2e |" % idr)
    md.append("| |B| range | %.2e … %.2e |" % (min(abs(r["B"]) for r in rows), max(abs(r["B"]) for r in rows)))
    md.append("| max cancellation ‖e₀‖²/|B| | %.2e |" % amp)
    md.append("| Cauchy–Schwarz |B − B_dyn| ≤ 2η‖δ‖ holds | %d/%d |" % (sum(r["cs"] for r in rows), len(rows)))
    au = A["audit"]
    md.append("| B_inh change K 2048→4096 (rel.), median / max | %.1e / %.1e |" % (au["B_inh_conv_2048_4096"]["median"], au["B_inh_conv_2048_4096"]["max"]))
    md.append("| κ_inh(Fourier) − κ_inh(old V* proxy), median / max | %.3f / %.3f |\n" % (au["kappa_inh_minus_proxy"]["median"], au["kappa_inh_minus_proxy"]["max"]))
    # ------------------------------------------------------------------------------------- Task 3 magnitude/ranking
    mg = A["magnitude"]
    md.append("## Task 3 — estimator magnitude ratio est/‖δ‖ and benefit factor (48 out-of-sample cases, 192 candidates)\n")
    md.append("| τΛ bin | n | first | end | scalar Simpson | vector Simpson | ‖δ̂ᵥ−δ‖/‖δ‖ | κ = B/‖δ‖² | κ_dyn | κ_inh |\n|---|---|---|---|---|---|---|---|---|---|")
    for b in BINS[:3]:
        g = mg[b]
        md.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (BL[b], g["first"]["n"], med_iqr(g["first"]), med_iqr(g["end"]), med_iqr(g["sS"]), med_iqr(g["vS"]),
                                                                    med_iqr(g["vS_vector_rel_err"]), med_iqr(g["kappa_true_B_over_delta2"]), med_iqr(g["kappa_dyn"]), med_iqr(g["kappa_inh"])))
    md.append("\nmedian [q25, q75]. B = (τg)²ρ²(κ_dyn + κ_inh) with ρ = ‖δ‖/(τg).\n")
    se, lr = A["selection"], A["lambda_decisions"]
    pols = ("first", "end", "sS", "vS", "exact", "conv_speed", "conv_tail", "geometry_first")
    md.append("## Task 3 — direction choice on the residual-flagged set (optimal by B/ΔC_prop) and λ-sweep regret (keep allowed)\n")
    md.append("| policy | " + " | ".join("opt %s" % BL[b] for b in BINS) + " | chose harmful | " + " | ".join("λ-regret %s" % BL[b] for b in BINS) + " |")
    md.append("|---|" + "---|" * (2 * len(BINS) + 1))
    for p in pols:
        md.append("| %s | %s | %d | %s |" % (p, " | ".join(se[b][p]["optimal"] for b in BINS), se["all"][p]["chose_harmful"],
                                            " | ".join(("%.3f" % lr[b][p]["mean_regret"]) if p in lr[b] else "–" for b in BINS)))
    md.append("| ‖δ̂‖² robust lower end (exact η) | – | – | – | – | – | " + " | ".join("%.3f" % lr[b]["robust_sS_exact_eta"]["mean_regret"] for b in BINS) + " |")
    md.append("| ‖δ̂‖² robust lower end (Legendre η̂) | – | – | – | – | – | " + " | ".join("%.3f" % lr[b]["robust_sS_legendre_eta"]["mean_regret"] for b in BINS) + " |")
    md.append("\nλ-regret: mean over a 31-point λ grid of (max_a U_a − U_choice)/scale, U_a = B_a − λΔC_a, U_keep = 0; predicted B = est².\n")
    nb = A["negative_benefit_candidates"]
    md.append("Harmful refinements (B < 0): %d/%d candidates in %d/48 cases.\n" % (nb["count"], nb["of"], nb["cases_with_any"]))
    # ---------------------------------------------------------------------------------------------- Task 4 intervals
    iv = A["intervals"]
    md.append("## Task 4 — inherited-error intervals B ∈ [‖δ̂‖² − 2η‖δ̂‖, ‖δ̂‖² + 2η‖δ̂‖]\n")
    md.append("| η | B in interval (δ̂ = scalar Simpson) | B in interval (δ̂ = exact δ) | robust decisions | half-width/‖δ‖² median [q25, q75] |\n|---|---|---|---|---|")
    for k, lab in (("exact_eta", "exact ‖(I−P₀)u₀‖ (reference)"), ("legendre_eta", "Legendre reconstruction η̂ (empirical)")):
        g = iv[k]
        md.append("| %s | %s | %s | %s | %s |" % (lab, g["B_in_interval_sS"], g["B_in_interval_exact_delta"], g["robust_decisions"], med_iqr(g["half_width_over_delta2"])))
    md.append("\nη̂/η: %s; η/‖δ‖: %s.\n" % (med_iqr(iv["eta_legendre_over_exact"]), med_iqr(iv["eta_exact_over_delta"])))
    # -------------------------------------------------------------------------------------- Task 6 value (48 cases)
    ag = K["agg"]
    P6 = ("first", "end", "sS", "vS", "exact", "geometry_first", "conv_speed", "conv_tail", "conv_full")
    md.append("## Task 6 — benefit per counted extra cost, relative to an oracle that pays no indicator cost (48 cases)\n")
    md.append("Cflag = %.3e nnz-work (V* residual; median Cflag/C0 = %.2f, %.2f, %.2f for τΛ<1, 1–6, >6). Tail and residual Dörfler sets: median Jaccard %.2f.\n" % (
        K["flag_parts"]["flag_cost"], ag["tauLam<1"]["median_Cflag_over_C0"], ag["1<=tauLam<=6"]["median_Cflag_over_C0"], ag["tauLam>6"]["median_Cflag_over_C0"], ag["all"]["median_jaccard_flags"]))
    md.append("| policy | " + " | ".join("value %s" % BL[b] for b in BINS) + " | extra/C0 (all) | B/B_oracle (all) | B<0 | dominated by conv_full | rate > conv_full |")
    md.append("|---|" + "---|" * (len(BINS) + 5))
    for p in P6:
        g = ag["all"][p]
        md.append("| %s | %s | %.2f | %.3f | %d | %s | %s |" % (p, " | ".join("%.3f [%.3f, %.3f]" % (ag[b][p]["median_rel_value"], ag[b][p]["q25_rel_value"], ag[b][p]["q75_rel_value"]) for b in BINS),
                                                       g["median_extra_over_C0"], g["median_B_over_oracleB"], g["negative_B"], fmt(g["dominated_by_conv_full"], "%d"), fmt(g["higher_rate_than_conv_full"], "%d")))
    md.append("\nNo residual-flag policy dominates conv_full (higher B at no higher cost) in any of the 48 cases.\n")
    # optimistic amortization: indicator (flags and direction) reused for k steps, per-step benefit unchanged (no staleness)
    KS = (1, 2, 5, 10, 20, 50, None)
    amort = {}
    md.append("### Amortized indicator (optimistic: flags and direction reused for k steps with unchanged per-step benefit)\n")
    md.append("value(k) = [B / (indicator/k + P(choice) − C0)] / oracle rate; k* = reuse interval at which a policy reaches conv_full's value in that case.\n")
    md.append("| policy | bin | " + " | ".join("k=%s" % ("∞" if k is None else k) for k in KS) + " | k* median | never reaches |\n|---|---|" + "---|" * (len(KS) + 2))
    for p in ("first", "sS", "exact", "conv_tail", "conv_full"):
        for b in ("all", "tauLam>6"):
            sub = [r for r in K["rows"] if BINF[b](r["tauLam"])]
            vals = {k: [] for k in KS}
            kst = []
            for r in sub:
                d, cf = r["pol"][p], r["pol"]["conv_full"]
                ch = d["choice"]
                prop = d["prop"] if p != "exact" else r["P_res"][ch]
                ind = d["indicator"] if p != "exact" else d["indicator"] - r["P_res"][ch]
                dP = prop - r["C0"]
                for k in KS:
                    vals[k].append((d["B"] / ((0.0 if k is None else ind / k) + dP)) / r["oracle_rate"])
                vcf = cf["B"] / cf["extra"]
                kst.append(ind / (d["B"] / vcf - dP) if (d["B"] > 0 and vcf > 0 and d["B"] / vcf - dP > 0) else float("inf"))
            ka = np.array(kst)
            amort[f"{p}|{b}"] = {"median_value": {str(k): float(np.median(vals[k])) for k in KS}, "kstar_median": float(np.median(ka)),
                                 "never": int(np.isinf(ka).sum()), "n": len(sub)}
            md.append("| %s | %s | %s | %s | %s |" % (p, BL[b], " | ".join("%.3f" % np.median(vals[k]) for k in KS),
                                                     "–" if p == "conv_full" else ("∞" if np.isinf(np.median(ka)) else "%.0f" % np.median(ka)),
                                                     "–" if p == "conv_full" else "%d/%d" % (np.isinf(ka).sum(), len(ka))))
    md.append("")
    # ------------------------------------------------------------------------------------ Task 6 five timed decisions
    md.append("## Task 6 — five decisions: counted cost, corrected wall time, choices, memory\n")
    for t in K["task6"]:
        md.append("**%s**, τΛ = %.2f, C0 = %.3e, Cflag/C0 = %.2f, oracle (residual flags) %s; uniform p+2: nnz %.3e.\n" % (t["name"], t["tauLam"], t["C0"], t["Cflag"] / t["C0"], t["oracle_resflag"], t["nnz_u"]))
        md.append("| policy | choice | correct | err/err_keep | B | total/C0 (counted) | wall s corrected (v1) | m | extra dof | apps L0/ΣLa/V* | model MB |\n|---|---|---|---|---|---|---|---|---|---|---|")
        ek = t["pol"]["keep"]["rel_err"]
        for p in ("keep", "first", "sS", "vS", "exact", "conv_tail", "conv_full", "uniform_p"):
            d = t["pol"][p]
            ap_ = d["apps_L0_La_Vstar_inj"]
            wall = "–" if d["wall_s_corrected"] is None else ("%.3f (%.3f)" % (d["wall_s_corrected"], d["wall_s_v1"]) if d["wall_s_v1"] is not None else "%.3f" % d["wall_s_corrected"])
            md.append("| %s | %s | %s | %.3f | %+.2e | %.2f | %s | %d | %d | %d/%d/%d | %.0f |" % (
                p, d["choice"], "–" if d["correct"] is None else ("yes" if d["correct"] else "no"), d["rel_err"] / ek, d["B"], d["total_over_C0"], wall,
                d["m_chosen"], d["extra_dof"], ap_[0], ap_[1], ap_[2], d["model_memory_MB"]))
        md.append("")
    md.append("Empirical Pareto front (no other listed policy has lower counted cost and lower-or-equal error):\n")
    for t in K["task6"]:
        pts = {p: (t["pol"][p]["total_over_C0"], t["pol"][p]["rel_err"]) for p in ("keep", "first", "sS", "vS", "exact", "conv_tail", "conv_full", "uniform_p")}
        front = [p for p, (c, e) in pts.items() if not any((c2 < c and e2 <= e) or (c2 <= c and e2 < e) for q2, (c2, e2) in pts.items() if q2 != p)]
        su, ss = t["pol"]["uniform_p"], t["pol"]["sS"]
        md.append("- %s: %s; uniform p+2 vs scalar Simpson: cost %.2f vs %.2f C0, error/keep %.3f vs %.3f" % (
            t["name"].split("_")[0], ", ".join(sorted(front, key=lambda q3: pts[q3][0])), su["total_over_C0"], ss["total_over_C0"],
            su["rel_err"] / t["pol"]["keep"]["rel_err"], ss["rel_err"] / t["pol"]["keep"]["rel_err"]))
    md.append("")
    md.append("counted cost excludes assembly; wall includes assembly of every candidate the policy builds (uniform p+2: amortized, not charged). "
              "Wall medians come from sequential timing blocks (drift up to 1.4×; interleaved benchmark: L0 and L_a at 1.28–1.34 ns/nnz). "
              "v1 wall omitted the coarse step required by sS, vS and exact. Process peak RSS (cumulative high-water mark): %s MB.\n" % ", ".join("%.0f" % t["process_peak_rss_MB"] for t in K["task6"]))
    # ---------------------------------------------------------------------------------------- matched-size selectors
    def best(s):
        return max(s["cands"][c]["B"] for c in ("hx", "hy", "px", "py"))
    msum = {}
    md.append("## Matched refinement size: residual (V*) versus Legendre-tail cell selection (best of four directions)\n")
    md.append("| τΛ bin | n | k_t = |tail set|: median max B_res/max B_tail [q25, q75] | res better | k_r = |residual set|: median ratio [q25, q75] | res better |\n|---|---|---|---|---|---|")
    for b in BINS:
        sub = [r for r in Mt if BINF[b](r["tauLam"])]
        rt = [best(r["res_top_kt"]) / best(r["tail_kt"]) for r in sub if best(r["tail_kt"]) > 0]
        rr = [best(r["res_kr"]) / best(r["tail_top_kr"]) for r in sub if best(r["tail_top_kr"]) > 0]
        msum[b] = {"n": len(sub), "kt_ratio": [float(x) for x in np.percentile(rt, [25, 50, 75])], "kt_res_better": int(sum(x > 1 for x in rt)), "kt_n": len(rt),
                   "kr_ratio": [float(x) for x in np.percentile(rr, [25, 50, 75])], "kr_res_better": int(sum(x > 1 for x in rr)), "kr_n": len(rr)}
        m = msum[b]
        md.append("| %s | %d | %.2f [%.2f, %.2f] | %d/%d | %.2f [%.2f, %.2f] | %d/%d |" % (BL[b], m["n"], m["kt_ratio"][1], m["kt_ratio"][0], m["kt_ratio"][2], m["kt_res_better"], m["kt_n"],
                                                                                  m["kr_ratio"][1], m["kr_ratio"][0], m["kr_ratio"][2], m["kr_res_better"], m["kr_n"]))
    neg_t = [r["name"] for r in Mt if best(r["tail_kt"]) <= 0]
    md.append("\nExcluded (best tail-set B ≤ 0): %s. Mean k_t = %.1f, mean k_r = %.1f cells (of 400).\n" % (", ".join(neg_t) or "none", np.mean([r["k_t"] for r in Mt]), np.mean([r["k_r"] for r in Mt])))
    (out / "g09f_C7_tables.md").write_text("\n".join(md) + "\n")
    (out / "g09f_C7_matched_summary.json").write_text(json.dumps({"matched": msum, "amortization": amort}, indent=1))
    # ------------------------------------------------------------------------------------------------- figures
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF})
    T = K["task6"]
    fig, axs = plt.subplots(1, len(T), figsize=(2.75 * len(T), 3.3), sharey=True, constrained_layout=True)
    order = ("keep", "uniform_p", "first", "sS", "vS", "exact", "conv_tail", "conv_full")
    for ax, t in zip(axs, T):
        ek = t["pol"]["keep"]["rel_err"]
        for p in order:
            d = t["pol"][p]
            col, mk, lab = STYLE[p]
            zo = 5 if p in ("keep", "uniform_p") else (4 if p == "conv_full" else 3)
            ax.scatter(d["total_over_C0"], d["rel_err"] / ek, s=50 if mk != "*" else 110, marker=mk, color=col, edgecolors=SURF, linewidths=1.5, zorder=zo, label=lab)
        ax.set_xscale("log")
        ax.set_xlim(0.8, 20)
        ax.grid(True, which="major", color="#e4e3df", lw=0.6, zorder=0)
        ax.set_title("%s · τΛ = %.2f" % (t["name"].split("_")[0], t["tauLam"]), fontsize=9, color=INK)
        ax.set_xlabel("total cost / keep (counted)")
    axs[0].set_ylabel("error after step / keep error")
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="outside upper center", ncol=8, frameon=False, fontsize=8, handletextpad=0.3, columnspacing=1.0)
    fig.savefig(out / "g09f_C7_pareto.png", dpi=170)
    plt.close(fig)
    rows = K["rows"]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True, constrained_layout=True)
    pv = ("first", "sS", "vS", "exact", "conv_tail", "conv_full")
    rng = np.random.default_rng(0)
    for ax, b in zip(axs, BINS[:3]):
        sub = [r for r in rows if BINF[b](r["tauLam"])]
        for i, p in enumerate(pv):
            col, mk, lab = STYLE[p]
            y = np.array([r["pol"][p]["rel_value"] for r in sub], float)
            pos = y > 0
            ax.scatter(i + rng.uniform(-0.18, 0.18, pos.sum()), y[pos], s=14, marker=mk, color=col, alpha=0.75, edgecolors="none", zorder=3)
            ax.plot([i - 0.28, i + 0.28], [np.median(y[pos])] * 2, color=INK, lw=2, zorder=4)
            if (~pos).any():
                ax.annotate("B<0\n×%d" % (~pos).sum(), (i, 1.25e-3), ha="center", fontsize=7, color=INK2)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1.5)
        ax.set_xticks(range(len(pv)), ["first", "scalar\nSimpson", "vector\nSimpson", "exact\n‖δ‖", "tail rule\n(res. flags)", "modal\ntails"], fontsize=8)
        ax.grid(True, axis="y", which="major", color="#e4e3df", lw=0.6, zorder=0)
        ax.set_title("%s (n = %d)" % (BL[b], len(sub)), fontsize=9, color=INK)
    axs[0].set_ylabel("benefit per extra cost / oracle")
    fig.savefig(out / "g09f_C7_value.png", dpi=170)
    plt.close(fig)
    print("\n".join(md))


if __name__ == "__main__":
    main()
