"""G13-DW report: SUMMARY_G13DW.md, table_g13dw.csv, fig_g13dw.png and results_g13dw.json (registration F wording rules)."""
import csv, json
import numpy as np
from .util import atomic_json
METHODS = ("quantum", "QCLE (Strang)", "GH coefficients", "PBME (projected)", "PF-PBME", "PF-CCT")


def _f(x, n=4): return "—" if x is None else f"{x:.{n}f}"


def write(res, out, cfg):
    def clean(o):
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items() if k != "curves"}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, np.generic): return o.item()
        return o
    atomic_json(out / "results_g13dw.json", clean(res))
    rows = [r for m in res["models"].values() for r in m.get("rows", [])]
    with open(out / "table_g13dw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "t", "obs", "method", "value", "se", "e_qcle", "e_qm", "u_qcle", "u_qm", "cat_qcle", "cat_qm", "neff"]); w.writeheader()
        for r in rows: w.writerow(r)
    I, Gt, Dd = res["infrastructure"], res["gates"], res["decisions"]; L = []
    L += ["# G13-DW — QCLE failure in a two-state quartic double well: all methods", "",
          f"Registration `02_ALGORITHMS/G13DW_REGISTRATION.md`; config `{cfg.get('_path')}`; T = {res['T']:g}; registered times kT/10.", "",
          "## Infrastructure", f"- units {I['units_complete']}/{I['units_registered']}; finite {I['finite']}; code {I['code_fingerprints']}; submitted src {I['src_hashes']}; "
          f"platforms {I['platforms']}; {I['cpu_hours']} CPU-h; **{'PASS' if I['pass'] else 'FAIL/INCOMPLETE'}**", "", "## Gates"]
    if "C1" in Gt: L.append(f"- C1 (HO control, Strang vs quantum, all saved times): {Gt['C1']['max_abs_strang_minus_qm']} (tol {Gt['C1']['tol']}) → **{'PASS' if Gt['C1']['pass'] else 'FAIL'}**")
    for m, g in Gt.get("C2", {}).items():
        L.append(f"- C2 ({m}, GH vs Richardson Strang, same grid): p2 {g['max_abs_gh_minus_richardson_strang']['p2']:.2e}; frame residual {g['max_frame_residual']:.1e}; "
                 f"max Hermite order {g['max_hermite_order']:g} → **{'PASS' if g['pass'] else 'FAIL'}**")
    if "C3" in Gt: L.append(f"- C3a (DW quantum uncertainty at t_k, p2): u_QM {Gt['C3']['u_QM_p2_max']:.1e} (≤ {Gt['C3']['tol_QM']}) → **{'PASS' if Gt['C3']['pass'] else 'FAIL'}**; "
                            f"C3b (QCLE, reported): u_Q at t_k {[round(x, 5) for x in Gt['C3']['u_Q_p2_tk']]}, within {Gt['C3']['tol_Q']} at t = {Gt['C3']['qcle_within_tol_tk']}")
    L += ["", "## Decisions"]
    if "D1" in Dd: L.append(f"- D1 QCLE failure (DW): max resolved |QCLE − QM| in ρ22 = {Dd['D1']['max']:.4f} (threshold {Dd['D1']['threshold']}) at t = {Dd['D1']['cells']} → "
                            f"**{'ESTABLISHED' if Dd['D1']['established'] else 'not established'}**")
    if "D3" in Dd: L.append(f"- D3 wording 'the QCLE-based methods reproduce QCLE, not the quantum dynamics': {Dd['D3']['by_method']} → "
                            f"**{'allowed' if Dd['D3']['wording_allowed'] else 'not allowed'}**")
    for m, R in res["models"].items():
        if "rows" not in R: continue
        L += ["", f"## {m}: ρ22 at the registered times (value; error vs QCLE / vs quantum; category vs QCLE / vs quantum)", "",
              "| t | " + " | ".join(METHODS) + " |", "|---" * (len(METHODS) + 1) + "|"]
        for t in res["times"]:
            cell = []
            for meth in METHODS:
                r = next((x for x in R["rows"] if x["t"] == t and x["obs"] == "p2" and x["method"] == meth), None)
                cell.append("—" if r is None else f"{r['value']:.4f}" + ("" if meth in ("quantum", "QCLE (Strang)") else f" ({r['e_qcle']:+.4f}/{r['e_qm']:+.4f}; {r['cat_qcle']}/{r['cat_qm']})"))
            L.append(f"| {t:g} | " + " | ".join(cell) + " |")
        L.append(f"\nRight-well population at t_k — quantum {np.round(R['right_tk']['qm'], 4).tolist()}; QCLE {np.round(R['right_tk']['qcle'], 4).tolist()}")
        if "pf_consistency_max_abs_z" in R: L.append(f"PF-PBME orbit vs forward consistency max |z| = {R['pf_consistency_max_abs_z']:.2f}; h-refinement max |ΔΔ| = {R.get('pf_refine_max_abs_dDelta', float('nan')):.1e}")
        L.append(f"Numerical uncertainty max over t_k: u_QM {R['u_QM_max']}; u_Q {R['u_Q_max']}; QCLE diagnostics {R['qcle_diagnostics']}")
    L += ["", "Wording rules (registration F): no 'PF-CCT corrects QCLE'; no 'corrects PBME' without the counts; D1/D3 as stated above."]
    (out / "SUMMARY_G13DW.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex="col")
        for c, m in enumerate(("DW", "HO")):
            C = res["models"].get(m, {}).get("curves")
            if not C: continue
            for r, o in enumerate(("p2", "right")):
                a = ax[r, c]; a.plot(C["t"], C["qm"][o], "k-", lw=1.4, label="quantum"); a.plot(C["t"], C["qcle"][o], "-", color="#2a6fb0", lw=1.2, label="QCLE (Strang)")
                if "gh" in C: a.plot(C["gh"]["t"], C["gh"][o], "o", ms=3, mfc="none", color="#2a6fb0", label="GH coefficients")
                if o == "p2":
                    if "pb" in C: a.plot(C["pb"]["t"], C["pb"]["p2"], "-", color="#c8781e", lw=0.9, label="PBME (projected)")
                    for meth, mk, col in (("PF-PBME", "s", "#7a7a7a"), ("PF-CCT", "D", "#b02a5b")):
                        rr = [x for x in res["models"][m]["rows"] if x["method"] == meth and x["obs"] == "p2"]
                        if rr: a.errorbar([x["t"] for x in rr], [x["value"] for x in rr], yerr=[1.96 * x["se"] for x in rr], fmt=mk, ms=4, color=col, label=meth, capsize=2)
                a.set_title(f"{m}: {'ρ22' if o == 'p2' else 'right-well population'}"); a.grid(alpha=0.3)
            ax[1, c].set_xlabel("t (a.u.)")
        ax[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "fig_g13dw.png", dpi=150); plt.close(fig)
    except Exception as e:
        (out / "fig_g13dw_error.txt").write_text(repr(e))
