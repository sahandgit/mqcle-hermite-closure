"""G12-G outputs: results_g12g.json, SUMMARY_G12G.md, table_g12g.csv, fig_g12g_closure.png."""
import csv, io
from pathlib import Path
import numpy as np
from .util import atomic_json, atomic_bytes
COL = {"p2": "#0072B2", "re_c12": "#D55E00", "im_c12": "#009E73"}


def _f(x, nd=4, sign=True):
    if x is None: return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _e(x): return "—" if x is None else f"{x:.2e}"


def _ci(c, nd=2): return "—" if c is None or c[0] is None else f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def write(res, out, cfg):
    out = Path(out); atomic_json(out / "results_g12g.json", res); I = res["infrastructure"]; F = res["interpretation"]
    L = ["# G12-G summary (registration 02_ALGORITHMS/G12G_REGISTRATION.md)", ""]
    if res["non_inferential"]: L += ["**SMOKE / TEST RUN — non-inferential.**", ""]
    D1 = F["D1_orbit_design"]
    L += [f"Units {I['units_complete']}/{I['units_registered']}{' — INTERIM' if I['missing'] else ''}; platforms {I['platforms']}; fingerprints {I['fingerprints']}; "
          f"non-finite {len(I['nonfinite'])}; trace violations {I['trace_violations']}; truth files verified {I['truth_files_verified']}; infrastructure **{'PASS' if I['pass'] else 'FAIL'}**; "
          f"h refinement {'PASS' if F['refine_pass'] else 'FAIL'}.", "",
          f"**D1 (orbit design, p2 correction):** g4 range {_ci(D1['range_g4_D_p2'])}, smallest 95 % lower bound {_f(D1['min_lo95_g4_D_p2'], 2, False)} → "
          f"{'PASS (never worse than independent phases)' if D1['pass'] else 'per-cell reporting'}.",
          f"**D3 (flag vs registered p2 accuracy):** flagged {F['D3_table']['flagged']}, not flagged {F['D3_table']['not_flagged']}; "
          f"consistent on the {F['D3_registered_cells']} registered cells with verified truth: **{F['D3_consistent_on_registered_cells']}** (None = truth incomplete).", "",
          "Closure bound β = RMS b₂ (certified lower bound on the RMS trajectory-level error; exact MQCLE: β = 0). Λ = β²_CCT/β²_PBME, 95 % bootstrap CI; "
          "class: reduced (CI < 1), increased (CI > 1), inconclusive, uncertified (n_eff < 20), negligible (β < 1e-6).", "",
          "| P0 | t | draws | flag | p2 accuracy (source) | obs | β PBME | β CCT | Λ [95 %] | class | n_eff P/C | g4 Δ [95 %] | g2 Δ |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in res["cells"]:
        for k, (o, v) in enumerate(c["obs"].items()):
            cl = v["closure"]; lam = "—" if cl["Lambda"] is None else f"{cl['Lambda']:.3g} {_ci(cl['Lambda_ci'], 3)}"
            head = f"| {c['P0']} | {c['t']:g} | {c['N_draws']} | {'**FLAG**' if c['flag'] else '–'} | {c['accuracy_p2']} ({c['accuracy_source']}) |" if k == 0 else "| | | | | |"
            L.append(f"{head} {o} | {_e(cl['beta_pbme'])} | {_e(cl['beta_cct'])} | {lam} | {cl['class']} | {cl['neff_pbme']:.0f}/{cl['neff_cct']:.0f} | "
                     f"{_f(v['g4_D'], 2, False)} {_ci(v['g4_D_ci'])} | {_f(v['g2_D'], 2, False)} |")
    L += ["", "## CCT = P_F + mean correction vs QCLE", "", "| P0 | t | obs | QCLE | P_F ± SE | Δ̄ ± SE (draws) | PBME − QCLE | CCT − QCLE ± SE | category | label 95 % | Δ tail top-1 / n99 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in res["cells"]:
        for o, v in c["obs"].items():
            r = v.get("pbme_ref") or {}; t = v["delta_tail"]
            L.append(f"| {c['P0']} | {c['t']:g} | {o} | {_f(v.get('qcle'))} | {_f(r.get('mean'))} ± {_f(r.get('se'), 4, False)} | {_f(v['delta'])} ± {v['delta_se']:.4f} ({c['N_draws']}) | "
                     f"{_f(v.get('eP'))} | {_f(v.get('eC'))} ± {_f(v.get('cct_se'), 4, False)} | {v.get('category')} | {v.get('label95')} | {100 * t['L1']:.1f}% / {t['n99']} |")
    L += ["", "## h refinement (paired h vs h/2)", ""] + [f"- P{r['P0']} t={r['t']:g} {r['obs']}: β PBME {_e(r['X_h'])}/{_e(r['X_h2'])}, β CCT {_e(r['Y_h'])}/{_e(r['Y_h2'])}, "
                                                        f"mean Δ(h) − Δ(h/2) {r['mean_dO_h_minus_h2']:.1e}: {'PASS' if r['pass'] else 'FAIL'}" for r in res["refine"]]
    SA = res.get("single_algorithm") or {}
    if SA.get("rows"):
        L += ["", "## D4 — PF-CCT (n1* = 3/2) as the single algorithm (amendment A1)", ""]
        for o, v in SA["summary"].items():
            L.append(f"- {o}: {v['cells']} cells; |PF-CCT − QCLE| mean {v['mean_abs_error_pf_cct']:.4f}, max {v['max_abs_error_pf_cct']:.4f}; paper PBME mean "
                     f"{_f(v['mean_abs_error_paper_pbme'], 4, False)}; categories {v['categories']}; labels vs PF-PBME {v['labels_vs_pf_pbme']}; significantly better than the "
                     f"paper's PBME at {v['improves_on_paper_pbme']}, not worse at {v['not_worse_than_paper_pbme']}; representation spread |PF − EX| (P0 ≥ 30) PBME "
                     f"{_f(v['spread_pbme_mean'], 4, False)} → CCT {_f(v['spread_cct_mean'], 4, False)}")
        L += ["", "| P0 | t | PF-CCT − QCLE ± SE (source) | G12-G replication | PF-PBME − QCLE | paper PBME − QCLE | exact-density CCT − QCLE | category | label vs PF-PBME | better than paper PBME |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in SA["rows"]:
            if r["obs"] != "p2": continue
            L.append(f"| {r['P0']} | {r['t']:g} | {_f(r['eC_pf'])} ± {_f(r['eC_pf_se'], 4, False)} ({r['source']}) | {_f(r['eC_pf_g12g'])} ± {_f(r['eC_pf_g12g_se'], 4, False)} | "
                     f"{_f(r['eP_pf'])} | {_f(r['eP_paper'])} | {_f(r['eC_ex'])} | {r['category']} | {r['label_vs_pf_pbme']} | {r.get('improves_on_paper_pbme')} |")
    atomic_bytes(out / "SUMMARY_G12G.md", ("\n".join(L) + "\n").encode())
    b = io.StringIO(); w = csv.writer(b)
    w.writerow(["P0", "t", "obs", "N_draws", "flag", "accuracy_p2", "beta_pbme", "beta_cct", "Lambda", "Lambda_lo", "Lambda_hi", "class", "neff_pbme", "neff_cct",
                "g4_D", "g4_D_lo", "g4_D_hi", "g2_D", "delta", "delta_se", "qcle", "u_Q", "pbme_ref", "pbme_ref_se", "cct", "eP", "eC", "cct_se", "category", "label95",
                "paper_pbme", "paper_pbme_se"])
    for c in res["cells"]:
        for o, v in c["obs"].items():
            cl = v["closure"]; r = v.get("pbme_ref") or {}
            w.writerow([c["P0"], c["t"], o, c["N_draws"], c["flag"], c["accuracy_p2"], cl["beta_pbme"], cl["beta_cct"], cl["Lambda"], cl["Lambda_ci"][0], cl["Lambda_ci"][1], cl["class"],
                        cl["neff_pbme"], cl["neff_cct"], v["g4_D"], v["g4_D_ci"][0], v["g4_D_ci"][1], v["g2_D"], v["delta"], v["delta_se"], v.get("qcle"), v.get("u_Q"), r.get("mean"),
                        r.get("se"), v.get("cct"), v.get("eP"),
                        v.get("eC"), v.get("cct_se"), v.get("category"), v.get("label95"), *(v.get("paper_pbme") or (None, None))])
    atomic_bytes(out / "table_g12g.csv", b.getvalue().encode())
    try: _figure(res, out)
    except Exception as e: atomic_bytes(out / "fig_g12g_closure.error.txt", repr(e).encode())


def _figure(res, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    P0s = sorted({c["P0"] for c in res["cells"]})
    if not P0s: return
    fig, axs = plt.subplots(1, len(P0s), figsize=(5.2 * len(P0s), 4.2), squeeze=False)
    for j, P0 in enumerate(P0s):
        ax = axs[0, j]; cc = sorted([c for c in res["cells"] if c["P0"] == P0], key=lambda c: c["t"]); ts = np.array([c["t"] for c in cc])
        for k, o in enumerate(("p2", "re_c12", "im_c12")):
            dx = (k - 1) * 0.006 * (ts.max() - ts.min() + 1)
            for key, mk, ls, lab in (("pbme", "o", "--", "PF-PBME"), ("cct", "s", "-", "PF-CCT")):
                y = np.array([max(c["obs"][o]["closure"][f"beta_{key}"], 1e-14) for c in cc])
                ci = np.array([[max(v, 1e-14) for v in (c["obs"][o]["closure"][f"beta_{key}_ci"])] for c in cc])
                ax.errorbar(ts + dx, y, yerr=[y - ci[:, 0], ci[:, 1] - y], fmt=mk + ls, color=COL[o], mfc=("none" if key == "pbme" else COL[o]), ms=4, lw=1, capsize=2,
                            label=f"{lab} {o}" if j == 0 else None)
        for c in cc:
            if c["flag"]: ax.axvline(c["t"], color="#999999", lw=0.6, ls=":")
        ax.set_yscale("log"); ax.set_xlabel("t (a.u.)"); ax.set_title(f"P0 = {P0}: β = RMS b₂ (floor 1e-14; dotted: flagged)"); ax.set_ylabel("β (population units)")
    axs[0, 0].legend(fontsize=7, frameon=False, ncol=2); fig.tight_layout(); fig.savefig(out / "fig_g12g_closure.png", dpi=130); plt.close(fig)
