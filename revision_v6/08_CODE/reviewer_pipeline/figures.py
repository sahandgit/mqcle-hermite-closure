"""Tully figure: p2 and coherences vs time (QCLE, projected PBME, quantum) with CCT points at the registered times."""
import csv
import numpy as np
from .util import TullyReference
from .tully import times_for
def tully_figure(sc, res, raw, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    P0s = sc["P0"]; fig, axs = plt.subplots(3, len(P0s), figsize=(5 * len(P0s), 9), squeeze=False); rows = []
    for c, P0 in enumerate(P0s):
        ref = TullyReference(raw, P0)
        for r, k in enumerate(("p2", "re_c12", "im_c12")):
            ax = axs[r, c]; ax.plot(ref.qt, ref.q[k], color="#000000", lw=1.4, label="QCLE (coefficient propagation)")
            if k in ref.p: ax.plot(ref.pt, ref.p[k][0], "--", color="#0072B2", lw=1.2, label="PBME (projected, 1.2 M)")
            if k == "p2": ax.plot(ref.qt, ref.q["quantum_p2"], ":", color="#666666", lw=1.0, label="quantum")
            for t in times_for(P0):
                v = res.get(f"P{P0}|{t:g}", {}).get(k)
                if v: ax.errorbar([t], [v["cct"]], yerr=[v["U_cct"]], fmt="o", color="#D55E00", ms=5, capsize=3, label="CCT (± U)" if t == times_for(P0)[0] else None); rows.append([P0, t, k, v["qcle"], v["pbme_ref"], v["U_pbme"], v["cct"], v["U_cct"]])
            ax.set_title(f"P0 = {P0}: {k}"); ax.set_xlabel("t (a.u.)"); ax.grid(alpha=0.25, lw=0.5)
            if r == 0 and c == 0: ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(out / "tully_figure.png", dpi=150); plt.close(fig)
    with open(out / "tully_figure_points.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["P0", "t", "observable", "qcle", "pbme_ref", "U_pbme", "cct", "U_cct"]); w.writerows(rows)
