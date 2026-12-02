"""G12-A figure and derived numbers (S20261116-03): cumulative correction at P30 t=2000 and e_PBME vs e_CCT at all pilot points."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from .g12a_analysis import d_arrays
from .util import TullyReference
from .tully import NAMES
def main(root="13_PIPELINE_RESULTS", raw="../results/raw"):
    r = json.load(open(f"{root}/g12a/results.json")); w, O, dO = d_arrays(f"{root}/g12a/units", 20); ref = TullyReference(raw, 30); out = {}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8)); lab = {"p2": r"$\rho_{22}$", "re_c12": r"Re $\rho_{12}$", "im_c12": r"Im $\rho_{12}$"}
    for j, o in enumerate(("p2", "re_c12", "im_c12")):
        k = NAMES.index(o); x = w * dO[k]; n = np.arange(1, x.size + 1); m = np.cumsum(x) / n; s = np.array([x[:i].std(ddof=1) / np.sqrt(i) if i > 1 else np.nan for i in n])
        tgt = ref.qcle(o, 2000.0) - ref.pbme(o, 2000.0)[0]; a = ax[0] if o == "p2" else ax[1]
        q = n >= 120; n, m, s = n[q], m[q], s[q]
        a.plot(n, m, color=["#1f4e79", "#c0504d", "#2e7d32"][j], lw=1.4, label=f"{lab[o]}: running $\\bar\\Delta$"); a.fill_between(n, m - 1.96 * s, m + 1.96 * s, color=["#1f4e79", "#c0504d", "#2e7d32"][j], alpha=0.15, lw=0)
        a.axhline(tgt, color=["#1f4e79", "#c0504d", "#2e7d32"][j], ls="--", lw=1, label=f"{lab[o]}: QCLE $-$ PBME$_{{ref}}$")
        out[o] = {"target_correction": tgt, "final": float(m[-1]), "se": float(s[-1])}
    for a in ax[:2]: a.axvline(600, color="0.6", lw=0.8, ls=":"); a.axvline(1200, color="0.6", lw=0.8, ls=":"); a.set_xlabel("trajectories N"); a.legend(fontsize=7, frameon=False); a.set_ylabel(r"$\bar\Delta O$")
    ax[0].set_ylim(0.0, 0.06); ax[1].set_ylim(-0.04, 0.03); ax[0].set_xlim(0, 2450); ax[1].set_xlim(0, 2450)
    ax[0].set_title("P0 = 30, t = 2000: population correction", fontsize=9); ax[1].set_title("P0 = 30, t = 2000: coherence corrections", fontsize=9)
    mk = {"I": "o", "E": "s", "U": "^", "W": "x"}; cl = {"p2": "#1f4e79", "re_c12": "#c0504d", "im_c12": "#2e7d32"}
    for key, v in r["E_R2_rows"].items():
        for o in ("p2", "re_c12", "im_c12"):
            c = v[o]["class"]["0.005"].rstrip("*"); ax[2].errorbar(v[o]["eP"], v[o]["eC"], yerr=[[max(v[o]["eC"] - v[o]["eC_ci95"][0], 0.0)], [max(v[o]["eC_ci95"][1] - v[o]["eC"], 0.0)]], fmt=mk[c], color=cl[o], ms=5, lw=0.8, capsize=0)
    g = np.logspace(-5, -1, 10); ax[2].plot(g, g, color="0.5", lw=0.8); ax[2].axhline(5e-3, color="0.3", ls=":", lw=0.8); ax[2].axvline(5e-3, color="0.3", ls=":", lw=0.8)
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlim(1e-5, 1e-1); ax[2].set_ylim(1e-5, 1e-1); ax[2].set_xlabel(r"$e_P=|$PBME$-$QCLE$|$"); ax[2].set_ylabel(r"$e_C=|$CCT$-$QCLE$|$ (95% CI)")
    ax[2].set_title(r"R2 classes at $\varepsilon=5\times10^{-3}$: o I, s E, ^ U, x W; blue $\rho_{22}$, red Re, green Im", fontsize=7.5)
    fig.tight_layout(); fig.savefig(f"{root}/g12a/g12a_figure.png", dpi=150)
    D = r["D"]["2400"]["im_c12"]; sd_D = float(np.sqrt(4 * 0.000716 ** 2 + D["dO_se"] ** 2)); sdtraj = D["dO_se"] * np.sqrt(2400)
    out["power_Im"] = {"traj_sd": float(sdtraj), "N_for_z2.24_at_observed_D": float((sdtraj / np.sqrt((abs(D["D"]) / 2.2414) ** 2 - 4 * 0.000716 ** 2)) ** 2)}
    pw = [v[o]["old_rule_if_cct_exact"]["P_resolved_worse"] for v in r["E_R2_rows"].values() for o in ("p2", "re_c12", "im_c12")]
    out["old_rule_P_no_false_worse_if_cct_exact"] = float(np.prod([1 - p for p in pw]))
    im = [(v["im_c12"]["qcle"], v["im_c12"]["qcle"] + r["F_provenance"][k]["quantum_minus_qcle"]["im_c12"]) for k, v in r["E_R2_rows"].items()]
    out["max_abs_Im_quantum_plus_Im_qcle"] = float(max(abs(a + b) for a, b in im)); out["max_abs_Im_quantum_minus_Im_qcle"] = float(max(abs(b - a) for a, b in im))
    out["C3"] = r["C"]["C3"]; json.dump(out, open(f"{root}/g12a/g12a_derived.json", "w"), indent=1); return out
if __name__ == "__main__":
    o = main(); print(json.dumps({k: v for k, v in o.items() if k != "C3"})); print("C3", {k: ["%.1e" % x for x in v] for k, v in o["C3"].items()})
