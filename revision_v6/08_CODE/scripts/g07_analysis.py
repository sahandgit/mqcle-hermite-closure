#!/usr/bin/env python3
"""G07 analysis: tables and figures from logged run directories (read-only).

    python3 g07_analysis.py --runs RUNS_DIR --out OUT_DIR

Reads only the result JSON written by g07_run.py, g07_baselines.py and
g07_compare.py (one per run directory, run ids listed below), never re-runs a
solver, and writes CSV/Markdown tables plus four PNG figures to OUT_DIR.

Error norms: DG errors are relative L2(P) errors against the exact Fourier
solution (e_tot^2 = e_dyn^2 + e_proj^2, e_proj = best-approximation error in the
current space).  Central-difference errors are relative discrete l2 errors on
the grid (a different but comparable norm); this is stated in every table.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

P = "S20261112-02_G07_"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

ADAPTIVE = [  # run id suffix, label, study
    ("E2_h_L1_tau004", "h: Lmax=1", "h"), ("E2_h_L2_tau004", "h: Lmax=2", "h"),
    ("E2_h_L3_tau004", "h: Lmax=3", "h"),
    ("E3_tau020rb04", "tau=0.20, r_buf 0.4", "tau"), ("E3_tau020rb08", "tau=0.20, r_buf 0.8", "tau"),
    ("E3_tau010", "tau=0.10", "tau"), ("E3_tau005", "tau=0.05", "tau"),
    ("E1_main_sector", "tau=0.02 (50 steps, 11-mode lift)", "tau"), ("E3_tau001", "tau=0.01", "tau"),
    ("E4_p2only", "p in {2}", "p"), ("E6_L1_p46", "Lmax=1, p in {4,6}", "p"),
    ("E6_L2_p46", "Lmax=2, p in {4,6}", "p"),
    ("E11_generic_sector", "generic F (all Pauli rows), 11-mode lift", "force"),
    ("E10_bigbox12", "torus [-12,12]^2, T=0.3", "halo"),
    ("E7a_weakmark_diag", "weak marking, estimator off (T=0.4)", "rollback"),
    ("E7b_weakmark_rollback", "weak marking + reject/retry (T=0.4)", "rollback"),
    ("E5_testE_L1", "Test E, Lmax=1", "testE"), ("E5_testE_L2", "Test E, Lmax=2", "testE"),
    ("E12_perf_L1p24_tau004", "timing: Lmax=1 p{2,4} tau 0.04", "perf"),
    ("E12_perf_L2p24_tau004", "timing: Lmax=2 p{2,4} tau 0.04", "perf"),
    ("E12_perf_L2p24_tau020", "timing: Lmax=2 p{2,4} tau 0.20", "perf"),
    ("E12_perf_L2p46_tau020", "timing: Lmax=2 p{4,6} tau 0.20", "perf"),
    ("E8_closed_box3", "closed box [-3,3]^2", "boundary"),
    ("E13_L1_tau002_50steps", "Test D: Lmax=1, tau=0.02, 50 steps", "testD"),
]
UNIFORM = [("E9_uniform_L1p4_n1", 1, 4, 1), ("E9_uniform_L2p2_n1", 2, 2, 1),
           ("E9_uniform_L2p4_n1", 2, 4, 1), ("E9_uniform_L2p4_n25", 2, 4, 25),
           ("E9_uniform_L2p6_n1", 2, 6, 1)]
CD = [("E9_cd_N256", 256), ("E9_cd_N512", 512), ("E9_cd_N1024", 1024)]
# trajectory estimators: compare id, run A (estimated), run B (companion)
TRAJ = [("cmp_p_L1", "E2_h_L1_tau004", "E6_L1_p46", "p-enrichment, Lmax=1"),
        ("cmp_p_L2", "E2_h_L2_tau004", "E6_L2_p46", "p-enrichment, Lmax=2"),
        ("cmp_h_L1L2", "E2_h_L1_tau004", "E2_h_L2_tau004", "h-refinement, Lmax 1->2"),
        ("cmp_h_L2L3", "E2_h_L2_tau004", "E2_h_L3_tau004", "h-refinement, Lmax 2->3"),
        ("cmp_E1_vs_uniformL2p6", "E1_main_sector", "E9_uniform_L2p6_n1", "fixed uniform L2 p6 vs E1 (50 steps)"),
        ("cmp_E13_vs_uniformL2p4", "E13_L1_tau002_50steps", "E9_uniform_L2p4_n1", "fixed uniform L2 p4 vs Lmax=1 (50 steps)")]


def load(runs: Path, suffix: str) -> dict:
    d = runs / (P + suffix)
    files = [f for f in d.glob("*.json") if f.name != "manifest.json"]
    if len(files) != 1:
        raise SystemExit(f"{d}: expected one result json, found {[f.name for f in files]}")
    return json.loads(files[0].read_text())


def final_error(r: dict) -> dict:
    if "checkpoints" in r:
        return r["checkpoints"][-1] if r["checkpoints"] else {}
    return r.get("error", {})


def ref_error(r: dict) -> float:
    e = final_error(r)
    return float(e.get("e_tot", e.get("e_tot_discrete", np.nan)))


def adaptive_row(sfx, label, study, r):
    a, L, e = r["args"], r["ledger"], final_error(r)
    chg = [x for x in L if (x.get("n_refined", 0) + x.get("n_merge", 0) + x.get("n_preduce", 0)
                            + x.get("n_penrich", 0) + x.get("n_deactivated", 0)
                            + abs(x.get("newly_active_leaves_net", 0) or 0)) > 0]
    mx = lambda k: max((abs(x[k]) for x in L if x.get(k) is not None), default=np.nan)
    sm = lambda k: int(sum(x.get(k, 0) or 0 for x in L))
    norm_ineq = max((abs(x["norm_step_change"]) - x["eta_cheb"] for x in L
                     if x.get("norm_step_change") is not None), default=np.nan)
    ip, i0 = np.array(L[-1]["integral_post"]), np.array(r["integral_initial"])
    return {
        "run": P + sfx, "label": label, "study": study, "Lmax": a.get("Lmax"),
        "p": f"{a.get('plo')},{a.get('phi')}", "tau": a.get("tau"), "steps": len(L),
        "T_reached": L[-1]["t"], "status": r.get("status"),
        "e_tot": e.get("e_tot"), "e_dyn": e.get("e_dyn"), "e_proj": e.get("e_proj"),
        "edge_energy_fraction": e.get("edge_energy_fraction"),
        "ndof_final": L[-1]["ndof"], "ndof_max": max(x["ndof"] for x in L),
        "leaves_max": max(x["leaves"] for x in L), "halo_leaves_max": mx("halo_leaves"),
        "m_min": min(x["m"] for x in L), "m_max": max(x["m"] for x in L),
        "applies": r.get("applies_total"),
        "solver_s": float(sum(x.get("t_step_s", 0) + x.get("t_adapt_s", 0) for x in L)),
        "wall_s": r.get("wall_s"), "peak_rss_mb": r.get("peak_rss_mb"),
        "verify_every": a.get("verify_every"),
        "steps_mesh_changed": len(chg), "n_refined": sm("n_refined"), "n_merge": sm("n_merge"),
        "n_preduce": sm("n_preduce"), "n_penrich": sm("n_penrich"), "n_rejected_merges": sm("n_rejected"),
        "n_deactivated": sm("n_deactivated"), "retries": sm("retries"),
        "sum_eta_cheb": r["cumulative"]["cheb"], "sum_eta_proj": r["cumulative"]["proj"],
        "sum_eta_deact": r["cumulative"]["deact"],
        "rss_proj_losses": float(np.sqrt(sum((x.get("proj_discarded") or 0) ** 2 for x in L))),
        "max_norm_identity_residual": mx("norm_identity_residual"),
        "max_norm_step_minus_eta_cheb": norm_ineq,
        "max_patch_vs_global": mx("verify_patch_vs_global_maxabs"),
        "max_global_outside_halo": mx("verify_global_outside_halo_maxabs"),
        "max_sector_residual_W": mx("sector_residual_W"),
        "max_sector_readout_vs_4comp": mx("sector_readout_vs_4comp"),
        "integral_drift_max": float(np.max(np.abs(ip - i0))),
        "integral_loss_recorded_max": float(np.max(np.abs(r["cumulative"]["integral_loss"]))),
        "norm0": r.get("norm_initial"),
    }


def write_table(rows, out: Path, name: str, cols=None, fmt=None):
    cols = cols or list(rows[0])
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def cell(v):
        if isinstance(v, float):
            if np.isnan(v):
                return "-"
            return f"{v:.3g}" if (abs(v) >= 1e-3 and abs(v) < 1e4) or v == 0 else f"{v:.2e}"
        return "-" if v is None else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(r.get(c)) for c in cols) + " |" for r in rows]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")


def style(plt):
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "axes.facecolor": SURF,
                         "figure.facecolor": SURF, "legend.frameon": False, "lines.linewidth": 1.6,
                         "axes.spines.top": False, "axes.spines.right": False})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = {sfx: load(runs, sfx) for sfx, _, _ in ADAPTIVE}
    U = {sfx: load(runs, sfx) for sfx, *_ in UNIFORM}
    CDR = {sfx: load(runs, sfx) for sfx, _ in CD}
    X = {cid: load(runs, cid) for cid, *_ in TRAJ}

    # ---------------------------------------------------------------- tables
    arows = [adaptive_row(s, l, st, R[s]) for s, l, st in ADAPTIVE]
    write_table(arows, out, "g07_adaptive_runs")
    brows = []
    for sfx, lev, p, n in UNIFORM:
        b = U[sfx]
        brows.append({"run": P + sfx, "method": f"uniform DG L{lev} p{p}", "steps": n,
                      "error": b["error"]["e_tot"], "error_norm": "L2 rel", "unknowns_per_comp": b["ndof"],
                      "cheb_degree_total": b["applies"], "solver_s": b["t_assemble_s"] + b["t_cheb_s"],
                      "wall_s": b["wall_s"], "peak_rss_mb": b["peak_rss_mb"],
                      "edge_energy_fraction": b.get("edge_energy_fraction")})
    for sfx, N in CD:
        b = CDR[sfx]
        brows.append({"run": P + sfx, "method": f"central differences N={N}", "steps": 1,
                      "error": b["error"]["e_tot_discrete"], "error_norm": "discrete l2 rel",
                      "unknowns_per_comp": N * N, "cheb_degree_total": b["applies"],
                      "solver_s": b["t_cheb_s"], "wall_s": b["wall_s"], "peak_rss_mb": b["peak_rss_mb"]})
    write_table(brows, out, "g07_baselines")

    # estimators: Test E one-step (current discrete state and exact projection) + trajectory
    erows = []
    for sfx in ("E5_testE_L1", "E5_testE_L2"):
        glob_err = ref_error(R[sfx])
        an = R[sfx]["analysis"]
        s_est = sum(x["estimate_one_step"] for x in an) / len(an) * len(R[sfx]["ledger"])
        for x in an:
            row = {"run": P + sfx, "kind": "one-step (current discrete state)", "step": x["n"],
                   "actual": x["actual_one_step"], "estimate": x["estimate_one_step"],
                   "effectivity": x["effectivity"],
                   "exact_proj_actual": x["on_exact_projection"]["actual_one_step"],
                   "exact_proj_estimate": x["on_exact_projection"].get("estimate_one_step"),
                   "global_error_T_abs": glob_err * R[sfx]["norm_initial"],
                   "sum_of_one_step_estimates_over_global": s_est / (glob_err * R[sfx]["norm_initial"])}
            for cls, v in x["classes"].items():
                row[f"eff_{cls}"] = v["effectivity"]
                row[f"under2x_{cls}"] = v["underestimated_by_2x"]
                row[f"leaves_{cls}"] = v["leaves"]
            erows.append(row)
    write_table(erows, out, "g07_testE_one_step")
    trows = []
    for cid, ra, rb, lab in TRAJ:
        ea = ref_error(R[ra])
        eb = ref_error(R[rb]) if rb in R else ref_error(U[rb])
        d = X[cid]["relative_to_B_norm"]
        trows.append({"compare_run": P + cid, "estimator": lab, "estimated_run": P + ra,
                      "true_error_A": ea, "true_error_B": eb, "estimate_||uA-uB||/||uB||": d,
                      "effectivity": d / ea, "saturation_ratio_eB/eA": eb / ea,
                      "guaranteed_range": f"[{1 - eb / ea:.3f}, {1 + eb / ea:.3f}]"})
    write_table(trows, out, "g07_trajectory_estimators")

    # matched-error performance
    def arow(s):
        return next(r for r in arows if r["run"] == P + s)

    def brow(s):
        return next(r for r in brows if r["run"] == P + s)
    perf = []
    for s in ("E12_perf_L1p24_tau004", "E12_perf_L2p24_tau020", "E12_perf_L2p24_tau004",
              "E12_perf_L2p46_tau020", "E6_L2_p46", "E2_h_L3_tau004"):
        x = arow(s)
        perf.append({"run": x["run"], "method": "adaptive DG " + x["label"].replace("timing: ", ""),
                     "error": x["e_tot"], "unknowns_per_comp(max)": x["ndof_max"],
                     "operator_applications": x["applies"], "solver_s": x["solver_s"],
                     "wall_s": x["wall_s"], "peak_rss_mb": x["peak_rss_mb"],
                     "note": "verification every %s steps included" % x["verify_every"] if x["verify_every"] else ""})
    for s in ("E9_uniform_L1p4_n1", "E9_uniform_L2p2_n1", "E9_uniform_L2p4_n1", "E9_uniform_L2p6_n1",
              "E9_cd_N256", "E9_cd_N512", "E9_cd_N1024"):
        x = brow(s)
        perf.append({"run": x["run"], "method": x["method"], "error": x["error"],
                     "unknowns_per_comp(max)": x["unknowns_per_comp"],
                     "operator_applications": x["cheb_degree_total"], "solver_s": x["solver_s"],
                     "wall_s": x["wall_s"], "peak_rss_mb": x["peak_rss_mb"],
                     "note": "discrete l2 error" if "cd" in s else ""})
    write_table(perf, out, "g07_performance")

    # E1 per-step ledger
    L = R["E1_main_sector"]["ledger"]
    keys = ["n", "t", "leaves", "ndof", "n_refined", "n_penrich", "n_merge", "n_preduce", "n_rejected",
            "n_deactivated", "newly_active_leaves_net", "proj_discarded", "proj_budget_check", "deact_discarded",
            "eta_cheb", "Lambda", "z", "m", "tail", "halo_leaves", "active_leaves", "ndof_patch",
            "norm_identity_residual", "norm_step_change", "sector_residual_W", "sector_readout_vs_4comp",
            "verify_patch_vs_global_maxabs", "t_step_s", "t_adapt_s"]
    write_table([{k: x.get(k) for k in keys} for x in L], out, "g07_E1_ledger", cols=keys)

    # ---------------------------------------------------------------- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)

    # Fig 1: convergence
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
    groups = [("adaptive p{2,4}", ["E2_h_L1_tau004", "E2_h_L2_tau004", "E2_h_L3_tau004"], SLOT[0], "o-"),
              ("adaptive p{4,6}", ["E6_L1_p46", "E6_L2_p46"], SLOT[2], "s-")]
    for lab, ss, col, mk in groups:
        ax[0].plot([arow(s)["ndof_max"] for s in ss], [arow(s)["e_tot"] for s in ss], mk, color=col,
                   label=lab, ms=5)
    ub = [("uniform DG p4", ["E9_uniform_L1p4_n1", "E9_uniform_L2p4_n1"], SLOT[1], "^--"),
          ("uniform DG p6 (L2)", ["E9_uniform_L2p6_n1"], SLOT[4], "v"),
          ("central differences", ["E9_cd_N256", "E9_cd_N512", "E9_cd_N1024"], SLOT[3], "d:")]
    for lab, ss, col, mk in ub:
        ax[0].plot([brow(s)["unknowns_per_comp"] for s in ss], [brow(s)["error"] for s in ss], mk,
                   color=col, label=lab, ms=5)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("unknowns per Pauli component (max over run)")
    ax[0].set_ylabel("relative error at T = 1")
    ax[0].set_title("(a) error vs size, force-only step to T = 1", loc="left", fontsize=8.5)
    ax[0].legend(fontsize=7.5)
    for i, (s, lab) in enumerate([("E2_h_L1_tau004", "Lmax=1"), ("E2_h_L2_tau004", "Lmax=2"),
                                  ("E2_h_L3_tau004", "Lmax=3"), ("E6_L2_p46", "Lmax=2, p{4,6}"),
                                  ("E1_main_sector", "Lmax=2, tau=0.02")]):
        cp = R[s]["checkpoints"]
        ax[1].plot([c["t"] for c in cp], [c["e_tot"] for c in cp], "o-" if i < 4 else "x--",
                   color=SLOT[i], ms=4, label=lab)
    ax[1].set_yscale("log"); ax[1].set_xlabel("t"); ax[1].set_ylabel("relative L2 error vs exact Fourier")
    ax[1].set_title("(b) adaptive error history", loc="left", fontsize=8.5)
    ax[1].legend(fontsize=7.5, ncol=2)
    fig.tight_layout(); fig.savefig(out / "g07_fig1_convergence.png", dpi=170); plt.close(fig)

    # Fig 2: E1 ledger
    n = np.array([x["n"] for x in L])          # ledger steps are numbered from 1
    fig, ax = plt.subplots(2, 2, figsize=(9.2, 6.0))
    ax[0, 0].plot(n, [x["ndof"] for x in L], color=SLOT[0], label="DG unknowns per component")
    ax[0, 0].plot(n, [x["ndof_patch"] / 1.0 for x in L], color=SLOT[1], ls="--", label="halo patch unknowns")
    ax[0, 0].set_ylabel("unknowns"); ax[0, 0].legend(fontsize=7.5)
    ax[0, 0].set_title("(a) active space and halo patch", loc="left", fontsize=8.5)
    for i, (k, lab) in enumerate([("n_refined", "h-refined"), ("n_merge", "h-coarsened families"),
                                  ("n_preduce", "p-reduced"), ("n_penrich", "p-enriched"),
                                  ("n_deactivated", "deactivated")]):
        ax[0, 1].plot(n, [x.get(k, 0) for x in L], ".-", ms=3, lw=0.9, color=SLOT[i], label=lab)
    ax[0, 1].set_ylabel("leaves per step"); ax[0, 1].legend(fontsize=7, ncol=2)
    nchg = next(r for r in arows if r["run"] == P + "E1_main_sector")["steps_mesh_changed"]
    ax[0, 1].set_title(f"(b) mesh changes per step ({nchg}/{len(L)} steps change)", loc="left", fontsize=8.5)
    for i, (k, lab) in enumerate([("proj_discarded", "coarsening loss (exact)"),
                                  ("deact_discarded", "deactivation loss (exact)"),
                                  ("eta_cheb", "Chebyshev tail (certified)")]):
        v = np.array([x.get(k) or 0.0 for x in L])
        ax[1, 0].semilogy(n[v > 0], v[v > 0], ".-", ms=3, lw=0.9, color=SLOT[i], label=lab)
    allow = R["E1_main_sector"]["args"]["eps_proj"] * R["E1_main_sector"]["norm_initial"] * 0.02
    ax[1, 0].axhline(allow, color=INK2, lw=0.8, ls=":", label="per-step coarsening allowance")
    ax[1, 0].set_xlabel("step"); ax[1, 0].set_ylabel("norm (absolute)"); ax[1, 0].legend(fontsize=7)
    ax[1, 0].set_title("(c) per-step ledger", loc="left", fontsize=8.5)
    for i, (k, lab) in enumerate([("sector_residual_W", "11-mode sector residual"),
                                  ("sector_readout_vs_4comp", "readout vs 4-component"),
                                  ("norm_identity_residual", "norm identity residual")]):
        v = np.array([abs(x.get(k) or 0.0) for x in L])
        ax[1, 1].semilogy(n, np.maximum(v, 1e-18), ".", ms=4, color=SLOT[i], label=lab)
    ax[1, 1].axhline(np.finfo(float).eps, color=INK2, lw=0.8, ls=":", label="machine epsilon")
    ax[1, 1].set_xlabel("step"); ax[1, 1].set_ylabel("residual"); ax[1, 1].legend(fontsize=7)
    ax[1, 1].set_title("(d) invariants (zeros drawn at 1e-18)", loc="left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(out / "g07_fig2_ledger_E1.png", dpi=170); plt.close(fig)

    # Fig 3: estimators
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    for i, sfx in enumerate(("E5_testE_L1", "E5_testE_L2")):
        an = R[sfx]["analysis"]
        ax[0].plot([x["n"] for x in an], [x["effectivity"] for x in an], "o-", color=SLOT[i], ms=4,
                   label=f"global, Lmax={i + 1}")
        for j, cls in enumerate(("front", "interface", "bulk")):
            ys = [x["classes"][cls]["effectivity"] for x in an]
            ax[0].plot([x["n"] for x in an], ys, ["^", "s", "d"][j], color=SLOT[i], ms=3.5, alpha=0.7,
                       label=f"{cls}, Lmax={i + 1}")
    ax[0].axhline(1.0, color=INK2, lw=0.8, ls=":")
    ax[0].set_xlabel("step"); ax[0].set_ylabel("one-step effectivity (estimate / actual)")
    ax[0].set_title("(a) p+2 one-step estimator vs (h/2, p+2) reference", loc="left", fontsize=8.5)
    ax[0].legend(fontsize=6.5, ncol=2)
    eff = [t["effectivity"] for t in trows]
    rho = [t["saturation_ratio_eB/eA"] for t in trows]
    y = np.arange(len(trows))
    ax[1].errorbar(eff, y, xerr=[rho, rho], fmt="o", color=SLOT[0], ecolor=SLOT[0], elinewidth=1, capsize=3)
    ax[1].axvline(1.0, color=INK2, lw=0.8, ls=":")
    ax[1].set_yticks(y); ax[1].set_yticklabels([t["estimator"] for t in trows], fontsize=7)
    ax[1].set_xlabel("||uA-uB|| / ||uA-u||  (bars: range implied by eB/eA)")
    ax[1].set_title("(b) companion-run estimators at T", loc="left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(out / "g07_fig3_estimators.png", dpi=170); plt.close(fig)

    # Fig 4: performance
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
    fam = {"adaptive": (SLOT[0], "o"), "uniform": (SLOT[1], "^"), "central": (SLOT[3], "d")}
    for row in perf:
        key = row["method"].split()[0]
        col, mk = fam[key]
        for k, axx in (("solver_s", ax[0]), ("peak_rss_mb", ax[1])):
            axx.plot(row[k], row["error"], mk, color=col, ms=6)
    for k, axx in (("solver_s", ax[0]), ("peak_rss_mb", ax[1])):
        axx.set_xscale("log"); axx.set_yscale("log")
        for key, (col, mk) in fam.items():
            axx.plot([], [], mk, color=col, label={"adaptive": "adaptive DG", "uniform": "uniform DG",
                                                   "central": "central differences"}[key])
        axx.legend(fontsize=7.5)
        axx.set_ylabel("error at T = 1")
    for row in perf:
        if row["run"].endswith(("L2p46_tau020", "uniform_L2p6_n1", "L2p24_tau020", "uniform_L2p4_n1", "cd_N1024")):
            left = row["method"].startswith("adaptive")
            ax[0].annotate(row["method"].replace("adaptive DG ", "adaptive ").replace("uniform DG ", "uniform ")
                           .replace("central differences ", "CD "), (row["solver_s"], row["error"]),
                           textcoords="offset points", xytext=(-6, -9) if left else (5, 3),
                           ha="right" if left else "left", fontsize=6.5, color=INK2)
    ax[0].set_xlabel("measured solver time [s] (2 threads, workstation Linux VM)")
    ax[1].set_xlabel("measured peak RSS [MB]")
    ax[0].set_title("(a) error vs time", loc="left", fontsize=8.5)
    ax[1].set_title("(b) error vs memory", loc="left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(out / "g07_fig4_performance.png", dpi=170); plt.close(fig)
    print(json.dumps({"tables": sorted(p.name for p in out.glob("*.csv")),
                      "figures": sorted(p.name for p in out.glob("*.png"))}))


if __name__ == "__main__":
    main()
