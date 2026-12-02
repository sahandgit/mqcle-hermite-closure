#!/usr/bin/env python3
"""Supplementary figures with the four-field RK4 solution (Reviewer 2, minor comment 6).

The main-text Figs. 3 and 5 no longer show the four-field Runge-Kutta (RK4) solution.  This script redraws the
submitted versions of these two figures, which do show it, for Secs. S6 and S7 of the supplementary material.  It
imports fig_tully_rev.py, so the data are exactly those of the revised main-text figures (in particular the PBME at
P0 = 10 from the time step 0.125 run); the only other changes are the terms required by Reviewer 2 (minor comment 3):
"Hermite-coefficient propagation" in legends and row labels.  Outputs go to revised/figures/si_rk4/.
Usage (from D:\\Paper_SNN_MQCLE):  python revision_v6\\04_MANUSCRIPT\\revised\\scripts\\fig_si_rk4.py
"""
import importlib.util, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ftr", HERE / "fig_tully_rev.py")
ftr = importlib.util.module_from_spec(spec); spec.loader.exec_module(ftr)
pf = ftr.pf
OUT = HERE.parent / "figures" / "si_rk4"
RENAME = {"QCLE, coefficient propagation": "QCLE, Hermite-coefficient propagation"}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pf.FIG = OUT
    rep = ftr._check_reproduction()
    orig_legend = pf.plt.Figure.legend

    def legend_renamed(self, *args, handles=None, **kw):
        hs = handles if handles is not None else (args[0] if args and isinstance(args[0], (list, tuple)) else [])
        for h in hs:
            if hasattr(h, "get_label") and h.get_label() in RENAME:
                h.set_label(RENAME[h.get_label()])
        if handles is not None:
            kw["handles"] = handles
        return orig_legend(self, *args, **kw)
    pf.plt.Figure.legend = legend_renamed
    pf.PS_ROWS = (("quantum", "full quantum"), ("qcle", "QCLE (Hermite\ncoefficients)"),
                  ("grid", "QCLE\n(four-field RK4)"), ("pbme", "PBME"))
    try:
        pf.fig3_populations()
        pf.fig_phasespace()
    finally:
        pf.plt.Figure.legend = orig_legend
    json.dump({"reproduction_check_P10_d050_vs_archive": {k: float(v) for k, v in rep.items()},
               "inputs_sha256": ftr.prov, "outputs": sorted(p.name for p in OUT.iterdir())},
              open(OUT / "fig_si_rk4.provenance.json", "w"), indent=1)
    print("done", sorted(p.name for p in OUT.iterdir()))
