#!/usr/bin/env python3
"""G09-I tables and figures from the recorded run outputs (read-only; no computation beyond aggregation).

Reads runs/S20261114-02_G09I_*/ (outputs + manifest.json) and writes into OUTDIR:
  g09i_tables.md         all quantitative tables of the G09-I report
  g09i_summary.json      the aggregated numbers used in the tables
  fig1_quadrature.png    fixed-order convergence (t = 0.5, 2, 8) and adaptive cost versus t
  fig2_narrow_width.png  error and cost versus momentum width; signed structure of the exact solution
  fig3_repeated.png      evaluation-tree growth versus steps; Strang splitting order
  fig4_matched.png       matched-accuracy cost: G07 test problem and the force + rotation problem
  fig5_points.png        point-query workloads (1, 10, 100 targets) at eps = 1 and 1/16
Usage: g09i_tables.py OUTDIR
"""
import sys
sys.dont_write_bytecode = True
import glob  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import resource  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
PFX = "S20261114-02_G09I_"

# palette: validated categorical slots 1-4 (light surface #fcfcfb); identity is also carried by marker + line style
SURF, INK, INK2, GRID = "#fcfcfb", "#1f1f1e", "#5f5e5a", "#e4e3de"
C_CD, C_DG, C_FT, C_UN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
STY = {"cd": dict(color=C_CD, marker="o", ls="-"), "dg": dict(color=C_DG, marker="s", ls="--"),
       "ft": dict(color=C_FT, marker="^", ls="-."), "un": dict(color=C_UN, marker="D", ls=":")}
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 8, "legend.frameon": False,
                     "lines.linewidth": 1.5, "lines.markersize": 5.5, "lines.markeredgecolor": SURF,
                     "lines.markeredgewidth": 0.8})


def J(name):
    d = RUNS / (PFX + name)
    files = [p for p in sorted(d.glob("*.json")) if p.name != "manifest.json"]
    return json.loads(files[0].read_text())


def M(name):
    return json.loads((RUNS / (PFX + name) / "manifest.json").read_text())


def e(x, p=1):
    return f"{x:.{p}e}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    T, S = [], {}

    # ---------------------------------------------------------------- provenance
    mans = {pathlib.Path(p).parent.name[len(PFX):]: json.loads(pathlib.Path(p).read_text())
            for p in sorted(glob.glob(str(RUNS / (PFX + "*") / "manifest.json")))
            if not pathlib.Path(p).parent.name[len(PFX):].startswith("tables")}  # aggregation runs (incl. this one) excluded
    stages = {}
    for k, m in mans.items():
        st = k.split("_")[0]
        s = stages.setdefault(st, {"runs": 0, "done": 0, "other": [], "wall": 0.0, "rss": 0.0})
        s["runs"] += 1
        if m.get("state") == "DONE" and m.get("exit_code") == 0:
            s["done"] += 1
            s["wall"] = max(s["wall"], m["wall_seconds"])
            s["rss"] = max(s["rss"], m["peak_child_rss_mb"])
        else:
            s["other"].append(f"{k} ({m.get('state')})")
    T.append("### Table P. Logged experiment runs (host `claude`, Linux VM; 2 threads; per-run limits 120 s, 2 GB; table-generation runs excluded)\n")
    T.append(table(["stage", "runs", "DONE", "not DONE (preserved)", "max wall [s]", "max peak RSS [MB]"],
                   [[k, v["runs"], v["done"], "; ".join(v["other"]) or "-", f"{v['wall']:.1f}", f"{v['rss']:.0f}"]
                    for k, v in sorted(stages.items())]))
    S["provenance"] = stages

    # ---------------------------------------------------------------- A: identities
    A = J("A")
    a6, a10, a11 = A["A6_poisson"], A["A10_rank"], A["A11_compose"]
    rowsA = [
        ["A1 force system, wave equation, symbol, rotation (SymPy)", A["A1_symbolic"]["PASS"], "exact 0"],
        ["A2 G_H,j B_u = B_u G_j and exp-intertwining, 11 Hermite modes, submitted generator", A["A2_hermite"]["PASS"],
         e(A["A2_hermite"]["worst"])],
        ["A3 spectrum of Gamma = squared singular values; symbol vs FFT", A["A3_operator"]["PASS"],
         e(A["A3_operator"]["symbol_vs_fft_relmax"])],
        ["A4 closed-form multiplier vs expm and reference.py", A["A4_symbol"]["PASS"], e(A["A4_symbol"]["worst"])],
        ["A5 reconstruction identity; stable sinc limits at w -> 0", A["A5_recon"]["PASS"],
         e(A["A5_recon"]["worst_symbol_identity"])],
        ["A6 Poisson kernel: constants, plane waves (w t <= 45.7), Gaussians; Bessel J0 check", a6["PASS"],
         f"{e(a6['worst_scaled'])}; {e(a6['bessel_worst'])}"],
        ["A7 unitarity / reversibility / semigroup", A["A7_invariants"]["PASS"],
         f"{e(A['A7_invariants']['unitarity'])} / {e(A['A7_invariants']['reversibility'])} / {e(A['A7_invariants']['semigroup'])}"],
        ["A8 transverse (normal) component stationary", A["A8_transverse"]["PASS"], e(A["A8_transverse"]["normal_component"])],
        ["A9 small-t Taylor remainder order", A["A9_taylor"]["PASS"],
         "orders " + ", ".join(f"{o:.3f}" for o in A["A9_taylor"]["observed_orders"])],
        ["A10 rank 0 / rank-1 channels / E4 bound (max diff/bound)", a10["PASS"],
         f"{e(a10['rank0'])} / {e(a10['rank1_channels'])} / {max(r['max diff/bound'] for r in a10['rank_reduction_E4']):.5f}"],
        ["A11 two-block product: antisymmetric u-u block (single block)", a11["PASS"],
         f"{a11['product_uu_antisymmetric_max']:.3f} ({a11['single_uu_antisymmetric_max']:.0f})"],
    ]
    T.append("\n### Table A. Stage A identities\n")
    T.append(table(["check", "PASS", "residual / value"], rowsA))

    # ---------------------------------------------------------------- B: quadrature
    conv = {g: J("B_conv_" + g)["rows"] for g in ("iso", "aniso_rot30", "near_singular")}
    rowsB = []
    for g, rows in conv.items():
        for t in sorted({r["t"] for r in rows}):
            for rule in ("uniform", "geometric"):
                rr = [r for r in rows if r["t"] == t and r["rule"] == rule]
                best = min(rr, key=lambda r: r["maxrel"])
                first = next((r for r in rr if r["maxrel"] < 1e-12), None)
                rowsB.append([g, t, rule, e(best["maxrel"]), int(best["evals_per_pt"]),
                              int(first["evals_per_pt"]) if first else "not reached"])
    T.append("\n### Table B1. Fixed-order wave-kernel quadrature versus exact Fourier reference (relative max error)\n")
    T.append(table(["geometry", "t", "rule", "best error", "nodes at best", "nodes for error < 1e-12"], rowsB))
    ts = J("B_tscale")["rows"]
    T.append("\n### Table B2. Adaptive evaluation versus propagation time (tol 1e-10)\n")
    T.append(table(["t", "rule", "max error", "evaluations / point", "seconds"],
                   [[r["t"], r["rule"], e(r["max_err"]), f"{r['evals_per_pt']:.0f}", f"{r['sec']:.2f}"] for r in ts]))
    lad = J("B_ladder")["rows"]
    T.append("\n### Table B3. Ladder indicator eta_Q: achieved error versus requested tolerance\n")
    T.append(table(["geometry", "tol", "mode", "max error", "fraction > tol", "max err/eta", "evaluations / point"],
                   [[r["geom"], r["tol"], r["mode"], e(r["max_err"]), r["frac_err_gt_tol"],
                     e(r["ratio_err_over_eta_max"]), f"{r['evals_per_pt']:.0f}"] for r in lad]))
    ind = J("B_indep")["rows"]
    bump = J("B_bump")
    T.append("\n### Table B4. Independent quadrature (QUADPACK dblquad) and the compact-support bump\n")
    T.append(table(["quantity", "value"], [
        ["max abs difference of S_t f, CDAWP vs QUADPACK", e(max(r["dSx"] for r in ind))],
        ["max abs difference of I_t f, CDAWP vs QUADPACK", e(max(r["dIxx"] for r in ind))],
        ["QUADPACK seconds per point (range)", f"{min(r['sec_quadpack'] for r in ind):.1f}-{max(r['sec_quadpack'] for r in ind):.1f}"],
        ["CDAWP seconds per point (range)", f"{min(r['sec_cdawp'] for r in ind):.3f}-{max(r['sec_cdawp'] for r in ind):.3f}"],
        ["bump: reference self-convergence 768 vs 1536", e(bump["ref_convergence"]["768_vs_1536"])],
    ] + [[f"bump {r['rule']} n = {r['n']}", f"{e(r['maxrel_vs_ref1536'])} ({r['evals_per_pt']:.0f} nodes)"]
         for r in bump["rows"] if r["n"] in (32, 64, 128, 192)]))

    # ---------------------------------------------------------------- C
    rank = J("C_rank")["rows"]
    T.append("\n### Table C1. Rank transition s2 -> 0 (no threshold switching)\n")
    T.append(table(["s2", "CDAWP vs Fourier", "evals/pt", "CDAWP(F) vs rank-1 channels", "E4 bound (rel)",
                    "measured truncation (rel)", "CDAWP(F1) vs channels"],
                   [[r["s2"], e(r["cdawp_maxrel_vs_fourier"]), f"{r['evals_per_pt']:.0f}",
                     e(r["maxrel_cdawp_vs_rank1_channels"]), e(r["rank_bound_rel"]), e(r["rank_measured_rel"]),
                     e(r["maxrel_cdawpF1_vs_channels"])] for r in rank]))
    vec = [J("C_vector_t0.7")["rows"][0], J("C_vector_t1.6")["rows"][0]]
    T.append("\n### Table C2. Full four-component reconstruction on a full field (versus exact Fourier)\n")
    T.append(table(["t", "points", "evals/pt", "rel L2 (all)", "rel L2 rho11 / rho22 / coherence", "trace drift",
                    "norm drift", "n.u translation"],
                   [[r["t"], r["points"], f"{r['evals_per_pt']:.0f}", e(r["relL2_all"]),
                     f"{e(r['relL2_rho11'])} / {e(r['relL2_rho22'])} / {e(r['relL2_coh'])}",
                     e(abs(r["trace_cdawp"] - r["trace_ref"])), e(abs(r["norm2_cdawp"] - r["norm2_ref"])),
                     e(r["n_dot_u_translation_maxabs"])] for r in vec]))
    rev = J("C_reverse")["rows"]
    T.append("\n### Table C3. Reversibility and semigroup through a two-level evaluation tree (5 targets, t = 0.6)\n")
    T.append(table(["n (nodes per direction)", "reversibility max abs", "semigroup max abs", "leaf points"],
                   [[r["n"], e(r["reversibility_maxabs"]), e(r["semigroup_maxabs"]), r["leaf_points_semigroup"]]
                    for r in rev]))

    # ---------------------------------------------------------------- D / E
    Drows = []
    for f in sorted(glob.glob(str(RUNS / (PFX + "DE_D_*") / "g09i_DE_D_*.json"))):
        Drows += json.loads(pathlib.Path(f).read_text())["rows"]
    fam = {}
    for r in Drows:
        fam.setdefault(r["data"], []).append(r)
    T.append(f"\n### Table D1. Benchmark suite: {len(Drows)} cases (8 force configurations x 4 data families x T = 1, 3; bump at 6 forces)\n")
    T.append(table(["data family", "cases", "max rel error (points)", "max rel error (cuts)", "max coherence error",
                    "evals/pt (range)", "nonconverged"],
                   [[k, len(v), e(max(r["maxrel_points"] for r in v)), e(max(r["maxrel_cut"] for r in v)),
                     e(max(r["maxrel_coherence"] for r in v)),
                     f"{min(r['evals_per_pt'] for r in v):.0f}-{max(r['evals_per_pt'] for r in v):.0f}",
                     sum(r["nonconverged"] for r in v)] for k, v in sorted(fam.items())]))
    T.append("\n### Table D2. Signed structure of the exact solution (Gaussian data, ratios to the conserved trace)\n")
    T.append(table(["force", "singular values", "T", "negative mass / trace", "L1(u0) / trace", "TV(u0)"],
                   [[r["force"], "/".join(f"{s:.3g}" for s in r["s"]), r["T"],
                     f"{r['ref_metrics']['neg_u0'] / r['ref_metrics']['trace']:.3f}",
                     f"{r['ref_metrics']['L1_u0'] / r['ref_metrics']['trace']:.3f}",
                     f"{r['ref_metrics']['TV_u0']:.2f}"] for r in Drows if r["data"] == "gauss"]))
    full = J("DE_Dfull")["rows"]
    T.append("\n### Table D3. Full-field evaluation (all metrics from the CDAWP field versus the exact field)\n")
    T.append(table(["force", "data", "T", "points", "rel L2", "abs L1 error (all comps)", "neg mass CDAWP / exact",
                    "TV CDAWP / exact"],
                   [[r["force"], r["data"], r["T"], r["points"], e(r["relL2"]), e(r["absL1_err_all"]),
                     f"{r['metrics_cdawp']['neg_u0']:.6f} / {r['metrics_ref']['neg_u0']:.6f}",
                     f"{r['metrics_cdawp']['TV_u0']:.5f} / {r['metrics_ref']['TV_u0']:.5f}"] for r in full]))
    pb = J("DE_pbme")["rows"]
    T.append("\n### Table D4. PBME (closed-form fiber propagator, Weyl readout) versus the exact solution at the CI (1, 1)\n")
    T.append(table(["T", "populations exact", "populations PBME", "rel L2 rho11", "rel L2 rho22", "rel L2 coherence",
                    "neg mass exact", "neg mass PBME"],
                   [[r["T"], "/".join(f"{p:.4f}" for p in r["pop_exact"]), "/".join(f"{p:.4f}" for p in r["pop_pbme"]),
                     f"{r['relL2_rho11']:.3f}", f"{r['relL2_rho22']:.3f}", f"{r['relL2_coherence']:.3f}",
                     f"{r['neg_u0_exact']:.4f}", f"{r['neg_u0_pbme']:.4f}"] for r in pb]))
    W = []
    for tag in ("1", "0.5", "0.25", "0.125", "0.0625_v2"):
        r = J("DE_Ewidth_" + tag)
        W.append(r)
    T.append("\n### Table E1. Narrow-width series (CI (1, 0.5), T = 2, sigma = 0.3 eps)\n")
    T.append(table(["eps", "ref N", "geometric max error (points / cut)", "geometric evals/pt",
                    "uniform max error", "uniform evals/pt", "L1/trace", "neg/trace",
                    "full-field points (est.)"],
                   [[r["eps"], r["ref_N"],
                     f"{e(r['rules']['geometric']['maxrel_points'])} / {e(r['rules']['geometric']['maxrel_cut'])}",
                     f"{r['rules']['geometric']['evals_per_pt']:.0f}", e(r["rules"]["uniform"]["maxrel_points"]),
                     f"{r['rules']['uniform']['evals_per_pt']:.0f}",
                     f"{r['ref_metrics']['L1_u0'] / r['ref_metrics']['trace']:.2f}",
                     f"{r['ref_metrics']['neg_u0'] / r['ref_metrics']['trace']:.2f}",
                     f"{r['fullfield_points_estimate']:.3g}"] for r in W]))
    osc = J("DE_Eosc")["rows"]
    T.append("\n### Table E2. Signed oscillatory data cos(k0.x) Gaussian (geometric rule)\n")
    T.append(table(["k0 magnitude", "max error", "evals/pt", "norm2 (conserved)", "L1(u0) of exact", "negative mass of exact",
                    "TV(u0) of exact"],
                   [[r["k0"], e(r["geometric"]["maxrel"]), f"{r['geometric']['evals_per_pt']:.0f}",
                     f"{r['ref_metrics']['norm2']:.4f}", f"{r['ref_metrics']['L1_u0']:.4f}",
                     f"{r['ref_metrics']['neg_u0']:.4f}", f"{r['ref_metrics']['TV_u0']:.2f}"] for r in osc]))
    es = J("DE_etastress")
    T.append("\n### Table E3. eta_Q stress test (155 targets, tol_rel 1e-10, generic force, mixed data, T = 3)\n")
    T.append(table(["ladder start", "max error", "targets with error > tol", "eta at worst target", "order at worst",
                    "max err/eta (err > 1e-13)", "evals/pt"],
                   [[k, e(es[k]["max_err"]), es[k]["n_err_gt_tol"], e(es[k]["worst_eta"]), es[k]["worst_order"],
                     f"{es[k]['max_err_over_eta_where_err_gt_1e-13']:.1f}", f"{es[k]['evals_per_pt']:.0f}"]
                    for k in ("start8", "start16")]))

    # ---------------------------------------------------------------- F
    st = J("F_strang")
    T.append("\n### Table F1. Strang splitting e^{tau Om/2} U_F(tau) e^{tau Om/2} versus exp[T(Om + i k.G)], T = 3\n")
    T.append(table(["n", "tau", "rel L2 (noncommuting)", "observed order", "rel L2 (commuting)"],
                   [[a["n"], a["tau"], e(a["relL2"]), f"{o:.2f}" if o is not None else "-", e(c["relL2"])]
                    for a, o, c in zip(st["noncommuting"]["rows"], [None] + st["noncommuting"]["observed_orders"],
                                       st["commuting"]["rows"])]))
    tr = J("F_tree")
    T.append("\n### Table F2. Exact evaluation tree for n steps (constant F, T = 1.2): leaf evaluations per target\n")
    T.append(table(["N_q", "n", "leaf evaluations / target", "(N_q + 1)^n", "seconds / target", "max rel error"],
                   [[r["N_q"], r["n"], f"{r['leaf_per_target']:.0f}", f"{(r['N_q'] + 1) ** r['n']:.0f}",
                     f"{r['sec_per_target']:.3g}", e(r["maxrel_vs_reference"])] for r in tr["rows"]]))
    stt, ch = J("F_stree"), J("F_change")
    T.append("\n### Table F3. Force + rotation through the tree (b = (-0.1, 0, 0.3), T = 1.2) and changing force blocks\n")
    T.append(table(["case", "nq", "n / blocks", "leaf / target", "s / target", "max rel error", "splitting error of the symbol"],
                   [["force+rotation", r["nq"], r["n"], f"{r['leaf_per_target']:.0f}", f"{r['sec_per_target']:.3g}",
                     e(r["maxrel_vs_exact"]), e(r["splitting_relL2_symbol"])] for r in stt["rows"]] +
                   [["3 changing blocks", r["nq"], r["blocks"], f"{r['leaf_per_target']:.0f}", f"{r['sec_per_target']:.3g}",
                     e(r["maxrel"]), "0 (exact composition)"] for r in ch["rows"]]))
    rec = [J(f"F_recon_n{n}_s{s}") for n, s in ((1, 3), (2, 3), (4, 3), (1, 2))]
    T.append("\n### Table F4. Controlled reconstruction (quintic spline on a sub-lattice; force + rotation, T = 1.2)\n")
    T.append(table(["steps", "stride (h)", "grid", "s / step", "quadrature nodes", "rel L2 at T",
                    "symbol splitting error", "local recon+quad loss", "interpolation loss (off-lattice)"],
                   [[r["steps"], f"{r['stride']} ({r['h']:.4g})", f"{r['grid']}^2", f"{r['sec_per_step']:.2f}",
                     r["quadrature_nodes"], e(r["relL2_T"]), e(r["splitting_relL2_symbol_n"]),
                     e(r["local_recon_quad_relL2"]), e(r["interp_loss_relL2_offlattice"])] for r in rec]))

    # ---------------------------------------------------------------- G
    g07 = {k: J("G_g07assemble_" + k) for k in ("p24t6", "p46t4", "p46t6")}
    fp = J("G_fourierproj")
    T.append("\n### Table G1. G07 test problem (bump, CI-type F, T = 1, periodic box 12 x 12): matched-accuracy cost on the same adaptive mesh\n")
    rowsG = [["G07 DG-Chebyshev (L2, p 2-4)", e(g07["p24t6"]["g07_e_tot_recomputed"]), e(g07["p24t6"]["g07_e_dyn_recomputed"]), "-",
              f"{g07['p24t6']['g07_wall_s']:.1f}", g07["p24t6"]["ndof_per_comp"]],
             ["G07 DG-Chebyshev (L2, p 4-6)", e(g07["p46t6"]["g07_e_tot_recomputed"]), e(g07["p46t6"]["g07_e_dyn_recomputed"]), "-",
              f"{g07['p46t6']['g07_wall_s']:.1f}", g07["p46t6"]["ndof_per_comp"]]]
    for k, lab in (("p24t6", "CDAWP -> p 2-4 mesh, tol 1e-6"), ("p46t4", "CDAWP -> p 4-6 mesh, tol 1e-4"),
                   ("p46t6", "CDAWP -> p 4-6 mesh, tol 1e-6")):
        r = g07[k]
        rowsG.append([lab, e(r["cdawp_e_tot"]), e(r["cdawp_e_dyn"]), e(r["cdawp_evals"], 2),
                      f"{r['cdawp_sec_total']:.1f}", r["ndof_per_comp"]])
    for r in fp["rows"]:
        rowsG.append([f"Fourier (torus N = {r['N']}) -> p 4-6 mesh", e(r["e_tot_vs_N512"]), e(r["e_dyn_vs_N512"]), "-",
                      f"{r['sec_total']:.2f}", fp["ndof_per_comp"]])
    T.append(table(["method", "e_tot", "e_dyn", "source evaluations", "wall [s]", "DOF / component"], rowsG))
    dgr = [J(f"G_dgrot_{k}") for k in ("L1p4", "L1p6", "L2p4")]
    fr = J("G_fourierrot")
    T.append("\n### Table G2. Force + noncommuting rotation (T = 1.2): DG+Omega Chebyshev, CDAWP reconstruction, Fourier\n")
    rowsR = [[f"DG+Omega L{r['level']} p{r['p']}", e(r["e_tot"]), f"{r['sec_total']:.2f}", r["ndof_per_comp"],
              f"Chebyshev degree {r['cheb_degree']}, tail {e(r['cheb_tail'])}"] for r in dgr]
    rowsR += [[f"CDAWP recon n = {r['steps']}, stride {r['stride']}", e(r["relL2_T"]), f"{r['sec']:.1f}", f"{r['grid']}^2",
               "splitting-limited"] for r in rec[:3]]
    rowsR += [[f"Fourier N = {r['N']}", e(r.get("maxrel_vs_512", 0.0)) if "maxrel_vs_512" in r else "reference",
               f"{r['sec']:.2f}", f"{r['N']}^2", "exact exponential per mode"] for r in fr["rows"]]
    T.append(table(["method", "error at T", "wall [s]", "DOF", "note"], rowsR))
    pts = J("G_points")["rows"]
    T.append("\n### Table G3. Point-query workloads (CI (1, 0.5), T = 2, sigma = 0.3 eps)\n")
    T.append(table(["eps", "targets", "CDAWP s", "CDAWP evals/pt", "CDAWP error", "k-space quadrature s",
                    "k-space nodes/pt", "FFT full grid s (N)", "FFT error"],
                   [[r["eps"], r["points"], f"{r['cdawp_sec']:.3f}", f"{r['cdawp_evals_per_pt']:.0f}", e(r["cdawp_maxrel"]),
                     f"{r['kspace_sec']:.3f}", r["kspace_nodes_per_pt"], f"{r['fft_sec_fullgrid']:.3f} ({r['fft_N']})",
                     e(r["fft_maxrel_vs_ref"])] for r in pts]))
    aud = J("audit")
    T.append("\n### Table N. Structural audit (novelty-relevant identities)\n")
    T.append(table(["identity", "residual", "PASS"], [
        ["S1 U_F = exp(i t a.k) T^T [U_acoustic(Mk) (+) 1] T (200 random F, a, k, t)", e(aud["S1_acoustic_equivalence"]["max_abs_dev"]), aud["S1_acoustic_equivalence"]["PASS"]],
        ["S2 det(lam - H) = lam^4 - lam^2 (w.w + 4 b.b) + 4 (b.w)^2, w = Fk (500 random)", e(aud["S2_rotation_dispersion"]["max_rel_coeff_dev"]), aud["S2_rotation_dispersion"]["PASS"]],
        ["S3 real Hamiltonians: max abs cos(b, n) (200 random)", e(aud["S3_real_hamiltonians"]["max_abs_cos_b_n"]), aud["S3_real_hamiltonians"]["PASS"]],
        ["S4 Klein-Gordon Poisson-type kernel vs Fourier", e(aud["S4_klein_gordon_kernel"]["max_rel_err"]), aud["S4_klein_gordon_kernel"]["PASS"]],
        ["S5 smallest max-norm of [Om, A(f_j)] over the LVC configurations", e(min(r["max_commutator"] for r in aud["S5_commutators"]["rows"])), aud["S5_commutators"]["PASS"]],
    ]))
    (out / "g09i_tables.md").write_text("\n".join(T) + "\n")

    # ================================================================ figures
    # Fig 1
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    rows = conv["iso"]
    for t, ls, col in ((0.5, "-", "#6da7ec"), (2.0, "--", C_CD), (8.0, "-.", "#184f95")):
        rr = sorted([r for r in rows if r["t"] == t and r["rule"] == "geometric"], key=lambda r: r["n"])
        ax[0].loglog([r["evals_per_pt"] for r in rr], [max(r["maxrel"], 1e-16) for r in rr], color=col, marker="o", ls=ls,
                     label=f"geometric panels, t = {t:g}")
    rr = sorted([r for r in rows if r["t"] == 8.0 and r["rule"] == "uniform"], key=lambda r: r["n"])
    ax[0].loglog([r["evals_per_pt"] for r in rr], [max(r["maxrel"], 1e-16) for r in rr], color=C_UN, marker="D", ls=":",
                 label="uniform rule, t = 8")
    ax[0].set_xlabel("source evaluations per target point")
    ax[0].set_ylabel("max relative error vs exact Fourier")
    ax[0].set_title("(a) fixed-order convergence, isotropic Gaussian")
    ax[0].legend(loc="lower left")
    for rule, key in (("geometric", "cd"), ("uniform", "un")):
        rr = sorted([r for r in ts if r["rule"] == rule], key=lambda r: r["t"])
        ax[1].loglog([r["t"] for r in rr], [r["evals_per_pt"] for r in rr], **STY[key],
                     label=f"{rule} (adaptive, tol 1e-10)")
        offs = {("geometric", 1.0): (7, -3), ("geometric", 4.0): (4, -12), ("geometric", 16.0): (-34, -13),
                ("uniform", 4.0): (-54, 3), ("uniform", 16.0): (-54, -4)}
        for r in rr:
            if (rule, r["t"]) not in offs:
                continue
            ax[1].annotate(f"err {r['max_err']:.0e}", (r["t"], r["evals_per_pt"]), textcoords="offset points",
                           xytext=offs[(rule, r["t"])], fontsize=7, color=INK2)
    ax[1].set_xlabel("propagation time t")
    ax[1].set_ylabel("source evaluations per target point")
    ax[1].set_title("(b) adaptive cost versus t")
    ax[1].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig1_quadrature.png", dpi=160)
    plt.close(fig)

    # Fig 2
    fig, ax = plt.subplots(1, 3, figsize=(11.4, 3.5))
    eps = [r["eps"] for r in W]
    ax[0].loglog(eps, [max(r["rules"]["geometric"]["maxrel_points"], 1e-16) for r in W], **STY["cd"], label="geometric panels")
    ax[0].loglog(eps, [max(r["rules"]["uniform"]["maxrel_points"], 1e-16) for r in W], **STY["un"], label="uniform rule")
    ax[0].set_xlabel("width parameter eps (sigma = 0.3 eps)")
    ax[0].set_ylabel("max relative error at targets")
    ax[0].set_title("(a) accuracy (adaptive, tol 1e-10)")
    ax[0].legend(loc="center left")
    ax[1].loglog(eps, [r["rules"]["geometric"]["evals_per_pt"] for r in W], **STY["cd"], label="geometric panels")
    ax[1].loglog(eps, [r["rules"]["uniform"]["evals_per_pt"] for r in W], **STY["un"], label="uniform rule")
    ax[1].set_xlabel("width parameter eps")
    ax[1].set_ylabel("source evaluations per target point")
    ax[1].set_title("(b) cost per point")
    ax[1].legend(loc="center left")
    for key, lab, sty in (("L1_u0", "L1(u0) / trace", dict(color=C_CD, marker="o", ls="-")),
                          ("neg_u0", "negative mass / trace", dict(color=C_DG, marker="s", ls="--"))):
        ax[2].loglog(eps, [r["ref_metrics"][key] / r["ref_metrics"]["trace"] for r in W], **sty, label=lab)
    ax[2].set_xlabel("width parameter eps")
    ax[2].set_ylabel("ratio to the conserved trace")
    ax[2].set_title("(c) signed structure of the exact solution")
    ax[2].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig2_narrow_width.png", dpi=160)
    plt.close(fig)

    # Fig 3
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for Nq, sty in ((144, dict(color="#6da7ec", marker="D", ls=":")), (256, dict(color=C_CD, marker="o", ls="-"))):
        rr = sorted([r for r in tr["rows"] if r["N_q"] == Nq], key=lambda r: r["n"])
        ax[0].semilogy([r["n"] for r in rr], [r["leaf_per_target"] for r in rr], **sty,
                       label=f"exact evaluation tree, N_q = {Nq}")
    nn = np.arange(1, 5)
    ax[0].semilogy(nn, nn * 256.0, color="#184f95", marker="^", ls="-.",
                   label="grid reconstruction, N_q = 256: n N_q per grid point")
    ax[0].set_xlabel("number of steps n")
    ax[0].set_ylabel("source evaluations per output point")
    ax[0].set_title("(a) composition cost: (N_q + 1)^n versus n N_q")
    ax[0].set_xticks([1, 2, 3, 4])
    ax[0].legend(loc="upper left")
    nc = st["noncommuting"]["rows"]
    ax[1].loglog([r["tau"] for r in nc], [r["relL2"] for r in nc], **STY["cd"], label="noncommuting b, F")
    cc = st["commuting"]["rows"]
    ax[1].loglog([r["tau"] for r in cc], [max(r["relL2"], 1e-16) for r in cc], color="#6da7ec", marker="D", ls="-.",
                 label="commuting (all f_j parallel to b)")
    tau = np.array([r["tau"] for r in nc])
    ax[1].loglog(tau, nc[-1]["relL2"] * (tau / tau[-1]) ** 2, color=INK2, lw=0.8, ls=":", marker=None, label="slope 2")
    ax[1].set_xlabel("step tau")
    ax[1].set_ylabel("relative L2 error at T = 3")
    ax[1].set_title("(b) Strang splitting versus the exact exponential")
    ax[1].legend(loc="center right")
    fig.tight_layout()
    fig.savefig(out / "fig3_repeated.png", dpi=160)
    plt.close(fig)

    # Fig 4
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
    gx = [g07["p24t6"]["g07_wall_s"], g07["p46t6"]["g07_wall_s"]]
    gy = [g07["p24t6"]["g07_e_tot_recomputed"], g07["p46t6"]["g07_e_tot_recomputed"]]
    ax[0].loglog(gx, gy, **{**STY["dg"], "ls": "none"}, label="G07 DG-Chebyshev")
    cx = [g07[k]["cdawp_sec_total"] for k in ("p46t4", "p24t6", "p46t6")]
    cy = [g07[k]["cdawp_e_tot"] for k in ("p46t4", "p24t6", "p46t6")]
    ax[0].loglog(cx, cy, **{**STY["cd"], "ls": "none"}, label="CDAWP projected on the mesh")
    fx, fy = [r["sec_total"] for r in fp["rows"]], [r["e_tot_vs_N512"] for r in fp["rows"]]
    ax[0].loglog(fx, fy, **{**STY["ft"], "ls": "none"}, label="Fourier projected on the mesh")
    for x, y, lab, off in [(gx[0], gy[0], "p 2-4", (6, -3)), (gx[1], gy[1], "p 4-6", (6, -3)),
                           (cx[0], cy[0], "p 4-6, tol 1e-4", (6, -3)), (cx[1], cy[1], "p 2-4, tol 1e-6", (6, -3)),
                           (cx[2], cy[2], "p 4-6, tol 1e-6", (-30, 7)), (fx[0], fy[0], "N = 256", (5, 5)),
                           (fx[1], fy[1], "N = 512", (5, -10))]:
        ax[0].annotate(lab, (x, y), textcoords="offset points", xytext=off, fontsize=7, color=INK2)
    ax[0].axhline(g07["p46t6"]["cdawp_e_proj"], color=INK2, lw=0.8, ls=":")
    ax[0].annotate("projection floor, p 4-6 mesh", (2.2, g07["p46t6"]["cdawp_e_proj"]), textcoords="offset points",
                   xytext=(0, 3), fontsize=7, color=INK2)
    ax[0].set_xlim(0.7, 60)
    ax[0].set_xlabel("wall time [s] (CDAWP: sum over chunks)")
    ax[0].set_ylabel("e_tot (G07 error measure)")
    ax[0].set_title("(a) single constant-F step (G07 test problem)")
    ax[0].legend(loc="upper left")
    ax[1].loglog([r["sec_total"] for r in dgr], [r["e_tot"] for r in dgr], **{**STY["dg"], "ls": "none"},
                 label="DG+Omega Chebyshev")
    ax[1].loglog([r["sec"] for r in rec[:3]], [r["relL2_T"] for r in rec[:3]], **STY["cd"],
                 label="CDAWP + spline reconstruction")
    ax[1].loglog([r["sec"] for r in fr["rows"] if "maxrel_vs_512" in r],
                 [max(r["maxrel_vs_512"], 1e-16) for r in fr["rows"] if "maxrel_vs_512" in r], **{**STY["ft"], "ls": "none"},
                 label="Fourier (exact per mode)")
    for r in rec[:3]:
        ax[1].annotate(f"n = {r['steps']}", (r["sec"], r["relL2_T"]), textcoords="offset points", xytext=(6, 2),
                       fontsize=7, color=INK2)
    for r in dgr:
        ax[1].annotate(f"L{r['level']} p{r['p']}", (r["sec_total"], r["e_tot"]), textcoords="offset points",
                       xytext=(6, -3), fontsize=7, color=INK2)
    ax[1].set_xlabel("wall time [s]")
    ax[1].set_ylabel("relative error at T = 1.2")
    ax[1].set_title("(b) force + noncommuting rotation")
    ax[1].legend(loc="center right")
    fig.tight_layout()
    fig.savefig(out / "fig4_matched.png", dpi=160)
    plt.close(fig)

    # Fig 5
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.5), sharey=True)
    for i, ev in enumerate((1.0, 0.0625)):
        rr = sorted([r for r in pts if r["eps"] == ev], key=lambda r: r["points"])
        npt = [r["points"] for r in rr]
        ax[i].loglog(npt, [r["cdawp_sec"] for r in rr], **STY["cd"], label="CDAWP (geometric panels)")
        ax[i].loglog(npt, [r["kspace_sec"] for r in rr], **STY["un"], label="pointwise k-space quadrature")
        ax[i].loglog(npt, [rr[0]["fft_sec_fullgrid"]] * len(npt), **STY["ft"], label=f"FFT full grid (N = {rr[0]['fft_N']})")
        ax[i].set_xlabel("number of target points")
        ax[i].set_title(f"({'ab'[i]}) eps = {ev:g} (sigma = {0.3 * ev:g})")
        ax[i].legend(loc="upper left")
    ax[0].set_ylabel("wall time [s]")
    fig.tight_layout()
    fig.savefig(out / "fig5_points.png", dpi=160)
    plt.close(fig)

    S.update({"strang_orders": st["noncommuting"]["observed_orders"], "tree_growth": tr["growth_exponent_per_step_in_logNq"],
              "maxrss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0})
    (out / "g09i_summary.json").write_text(json.dumps(S, indent=1, default=float))
    print("tables + 5 figures written to", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
