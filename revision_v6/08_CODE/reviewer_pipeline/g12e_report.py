"""G12-E outputs (registration sections E, F): results_g12e.json, SUMMARY_G12E.md, table_g12e.csv, figures."""
import csv, io, json, math
from pathlib import Path
import numpy as np
from .util import atomic_json, atomic_bytes
from .g12e import PRIMARY, SHELLS, PAIR
def _f(x, nd=4):
    if x is None: return "—"
    if isinstance(x, (int, np.integer)): return str(int(x))
    return f"{x:.{nd}f}" if abs(x) < 1e3 else f"{x:.2e}"
def _tail(t): return "—" if not t else f"{100 * t['L1']:.1f}% / {t['n99']} / {_f(t['hill'], 2)}{'' if t['pass'] else ' FAIL'}"
def write(res, out, cfg):
    out = Path(out); atomic_json(out / "results_g12e.json", res)
    cols = ["P0", "t", "obs", "shell", "primary", "N", "batches", "qcle", "u_Q", "pbme", "pbme_se", "dO", "dO_se", "cct", "cct_se", "eP", "eC", "label95", "label_bonf"]
    b = io.StringIO(); w = csv.writer(b); w.writerow(cols + ["tail_L1", "tail_n99", "tail_hill", "tail_pass"])
    for c in res["E_cells"]: w.writerow([c.get(k) for k in cols] + [c["tail"]["L1"], c["tail"]["n99"], c["tail"]["hill"], c["tail"]["pass"]])
    atomic_bytes(out / "table_g12e.csv", b.getvalue().encode())
    L = summary_lines(res, cfg); atomic_bytes(out / "SUMMARY_G12E.md", ("\n".join(L) + "\n").encode())
    try: figures(res, out)
    except Exception as e: atomic_bytes(out / "figures_error.txt", repr(e).encode())
def summary_lines(res, cfg):
    I = res["infrastructure"]; F = res.get("interpretation", {}); L = ["# G12-E summary (registration 02_ALGORITHMS/G12E_REGISTRATION.md)", ""]
    if res.get("non_inferential"): L += ["**SMOKE / TEST RUN — non-inferential; no scientific conclusion may be drawn.**", ""]
    interim = I["units_complete"] < res["units_registered"]
    L += [f"Units {I['units_complete']}/{res['units_registered']}{' — INTERIM analysis, units pending' if interim else ''}; platforms {I['platforms']}; code fingerprints {I['fingerprints']}; "
          f"non-finite {len(I['nonfinite'])}; trace violations {I['trace_violations'] or 0}; infrastructure **{'PASS' if I.get('pass') else 'FAIL'}**.", "",
          "## Registered interpretation (F; not an automatic adoption)", "", f"**{F.get('outcome')}**", ""]
    for k in ("E1_infrastructure", "E2_tail_primary_P10_P20", "E3_primary_labels_P10_P20", "E4_any_growth_P10_P20", "E5_refine", "E6_stability", "high_momentum_PF_regressions"):
        if k in F: L.append(f"- {k}: {F[k]}")
    g12d = {(r["P0"], r["t"]): r for r in res.get("G12D_posthoc", []) if r["obs"] == "p2"}
    sp = {(s["P0"], s["t"], s["obs"]): s for s in res["spread"]}
    L += ["", f"## Populations p2 — primary PF shell n1* = {PRIMARY} against the exact-density CCT (G12-D)", "",
          "Labels: I resolved improvement, W resolved regression, E CCT within 0.005, U unresolved, X tail certificate failed (not assessable). Tail: top-1 share / n99 / Hill.", "",
          "| P0 | t | QCLE | EX PBME (r11) | EX CCT | EX R2 orig / post hoc | EX tail | PF PBME | PF CCT ± SE | PF 95 % / Bonf | PF tail | spread d_P → d_C | spread |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in [c for c in res["E_cells"] if c["primary"] and c["obs"] == "p2"]:
        gd = g12d.get((c["P0"], c["t"]), {}); s = sp.get((c["P0"], c["t"], "p2"), {})
        L.append(f"| {c['P0']} | {c['t']:g} | {_f(c['qcle'])} | {_f(gd.get('r11'))} | {_f(gd.get('cct'))} | {gd.get('original_R2_class_95_eps0.005')} / {gd.get('label95')} | {_tail(gd.get('tail'))} | "
                 f"{_f(c['pbme'])} | {_f(c['cct'])} ± {_f(c['cct_se'])} | {c.get('label95')} / {c.get('label_bonf')} | {_tail(c['tail'])} | {_f(s.get('dP'))} → {_f(s.get('dC'))} | {s.get('label95')} |")
    L += ["", "## All shells, p2 (PBME → CCT; label)", "", "| P0 | t | QCLE | " + " | ".join(f"n1* = {n}" for n in SHELLS) + " |", "|---|---|---|" + "---|" * len(SHELLS)]
    by = {}
    for c in res["E_cells"]:
        if c["obs"] == "p2": by.setdefault((c["P0"], c["t"]), {})[c["shell"]] = c
    for (P0, t), d in by.items():
        L.append(f"| {P0} | {t:g} | {_f(next(iter(d.values()))['qcle'])} | " + " | ".join(f"{_f(d[n]['pbme'])} → {_f(d[n]['cct'])} ({d[n].get('label95')})" if n in d else "—" for n in SHELLS) + " |")
    L += ["", "## Coherences, primary shell (label counts over gate times)", ""]
    for o in ("re_c12", "im_c12"):
        cnt = {}
        for c in res["E_cells"]:
            if c["primary"] and c["obs"] == o: cnt.setdefault(c["P0"], []).append(c.get("label95"))
        L.append(f"- {o}: " + "; ".join(f"P{k}: {''.join(str(x) for x in v)}" for k, v in cnt.items()))
    rf = res["refine"]; L += ["", f"## h consistency (refinement units): {sum(r['pass'] for r in rf)}/{len(rf)} cells pass"]
    for r in [r for r in rf if not r["pass"]][:12]: L.append(f"- FAIL P{r['P0']} t={r['t']:g} {r['obs']} n1*={r['shell']}: mean dO(h)-dO(h/2) {r['mean_dO_h_minus_h2']:.2e}, O {r['mean_O_h_minus_h2']:.2e}, threshold {r['threshold']:.1e}")
    L += ["", "## Stage S1 — forward integrator stability to 4T (max |<p2>_h - <p2>_h/2| over checkpoints; observed order at 4T; energy drift at 4T)", "",
          "| P0 | ensemble | max Δ<p2> | order (median) | |ΔE| max h=1 / 1/2 / 1/4 | Casimir | sensitivity q99 / max at T, 4T | dwell q99.9 / max | pass |", "|---|---|---|---|---|---|---|---|---|"]
    for r in res["S1"]:
        e = r["energy_drift_max"]; ks = list(e); sens = r.get("sens_q50_q99_max"); jT = r["checkpoints"].index(min(r["checkpoints"], key=lambda x: abs(x - r["checkpoints"][-1] / 4))) if r["checkpoints"] else 0
        sx = f"{sens[jT][1]:.2g}/{sens[jT][2]:.2g}, {sens[-1][1]:.2g}/{sens[-1][2]:.2g}" if sens else "—"; dw = r.get("dwell_q50_q999_max")
        L.append(f"| {r['P0']} | {r['ensemble']} | {r['max_dp2']:.2e} | {_f(r['order_median'][-1] if r['order_median'] else None, 2)} | " + " / ".join(f"{e[k][-1]:.1e}" for k in ks) +
                 f" | {r['casimir_max']:.1e} | {sx} | {(f'{dw[1]:.0f} / {dw[2]:.0f}') if dw else '—'} | {'PASS' if r['pass'] else ('FAIL' if r['required'] else 'reported')} |")
    L += ["", "## Stage S2 — CCT at T and 2T, h vs h/2 (p2)", "", "| P0 | group | t | mean dO | SD dO | mean dO(h)-dO(h/2) ± SE | max per traj | threshold | tail | pass |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in [r for r in res["S2"] if r["obs"] == "p2"]:
        se = "—" if r["se_diff"] is None else f"{r['se_diff']:.1e}"
        L.append(f"| {r['P0']} | {r['group']} | {r['t']:g} | {_f(r['mean_dO_h'])} | {_f(r['sd_dO_h'])} | {r['mean_diff_h_h2']:.1e} ± {se} | "
                 f"{r['max_abs_traj_diff']:.1e} | {_f(r['threshold'])} | {_tail(r['tail'])} | {r['pass']} |")
    R = res.get("references")
    if R:
        L += ["", "## Reference compilation (problem 7)", ""]
        for P0 in sorted({c["P0"] for c in R["cells"] if "error" not in c}):
            cs = [c for c in R["cells"] if c.get("P0") == P0 and "error" not in c and c["abs_07_minus_07g"] is not None]
            qm = [c["qcle_minus_quantum"] for c in R["cells"] if c.get("P0") == P0 and c.get("qcle_minus_quantum") is not None]
            L.append(f"- P{P0}: max |Q07 − Q07g| = {max((c['abs_07_minus_07g'] for c in cs), default=float('nan')):.1e} over gate cells; max u_Q = {max((c['u_Q'] or 0) for c in R['cells'] if c.get('P0') == P0):.1e}; "
                     f"QCLE − quantum (p2) = {', '.join(f'{x:+.4f}' for x in qm) or '—'}")
        for x in R["10b"]: L.append(f"- 10b: {json.dumps(x)[:300]}")
        L.append(f"- 07c P10 refinement acceptance: {R['07c_p10']}")
    return L
def figures(res, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = {1.25: "#0072B2", 1.5: "#D55E00", 2.0: "#009E73", "EX": "#555555"}
    P0s = sorted({c["P0"] for c in res["E_cells"]})
    if P0s:
        fig, axs = plt.subplots(2, 3, figsize=(13, 7), squeeze=False); g12d = {(r["P0"], r["t"]): r for r in res.get("G12D_posthoc", []) if r["obs"] == "p2"}
        for ax, P0 in zip(axs.ravel(), P0s):
            cs = [c for c in res["E_cells"] if c["P0"] == P0 and c["obs"] == "p2" and c.get("eP") is not None]; ts = sorted({c["t"] for c in cs}); x = np.arange(len(ts))
            clip = lambda v: float(np.clip(v, -0.12, 0.12))
            for k, n in enumerate(SHELLS):
                cc = [next(c for c in cs if c["t"] == t and c["shell"] == n) for t in ts]; dx = (k - 1) * 0.12
                ax.plot(x + dx - 0.04, [clip(c["eP"]) for c in cc], "o", mfc="none", color=cols[n], ms=5, label=f"PF {n} PBME" if P0 == P0s[0] else None)
                ax.errorbar(x + dx + 0.04, [clip(c["eC"]) for c in cc], yerr=[1.96 * c["cct_se"] for c in cc], fmt="s", color=cols[n], ms=4, lw=1, label=f"PF {n} CCT" if P0 == P0s[0] else None)
            ex = [g12d.get((P0, t)) for t in ts]
            ax.plot(x + 0.36, [clip(e["eP"]) if e and e.get("eP") is not None else np.nan for e in ex], "o", mfc="none", color=cols["EX"], ms=5, label="EX PBME" if P0 == P0s[0] else None)
            ax.plot(x + 0.36, [clip(e["eC"]) if e and e.get("eC") is not None else np.nan for e in ex], "x", color=cols["EX"], ms=6, label="EX CCT (clipped at ±0.12)" if P0 == P0s[0] else None)
            ax.axhline(0, color="#999999", lw=0.8); ax.axhspan(-0.005, 0.005, color="#dddddd", lw=0); ax.set_xticks(x); ax.set_xticklabels([f"{t:g}" for t in ts]); ax.set_title(f"P0 = {P0}"); ax.set_ylabel("p2 − QCLE")
        for ax in axs.ravel()[len(P0s):]: ax.axis("off")
        fig.legend(loc="lower center", ncol=4, frameon=False); fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(out / "fig_g12e_population_errors.png", dpi=130); plt.close(fig)
    if res["S1"]:
        P0s = sorted({r["P0"] for r in res["S1"]}); fig, axs = plt.subplots(2, len(P0s), figsize=(4.4 * len(P0s), 7), squeeze=False)
        for j, P0 in enumerate(P0s):
            for r in [r for r in res["S1"] if r["P0"] == P0]:
                n = {"PF n1*=1.25": 1.25, "PF n1*=1.5": 1.5, "PF n1*=2": 2.0}.get(r["ensemble"], "EX"); cp = r["checkpoints"]
                for key, ls in zip(r["dp2"], ("-", "--")): axs[0, j].semilogy(cp, np.maximum(r["dp2"][key], 1e-17), ls, marker="o", ms=3, color=cols[n], label=f"{r['ensemble']} {key}" if j == 0 else None)
                if r.get("sens_q50_q99_max"): axs[1, j].semilogy(cp, [s[1] for s in r["sens_q50_q99_max"]], "-", marker="o", ms=3, color=cols[n], label=r["ensemble"] if j == 0 else None)
            axs[0, j].axhline(1e-4, color="#999999", lw=0.8); axs[0, j].set_title(f"P0 = {P0}: |<p2>_h − <p2>_h'|"); axs[1, j].set_title("sensitivity q99 (h = 1/2)"); axs[1, j].set_xlabel("t (a.u.)")
        axs[0, 0].legend(fontsize=6, frameon=False); axs[1, 0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(out / "fig_g12e_stability.png", dpi=130); plt.close(fig)
