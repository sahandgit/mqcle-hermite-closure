#!/usr/bin/env python3
"""Confound controls for the resolved C6 (reuses g09f_C6r.run unchanged; only the inputs differ).

swapped   : f_x = (0, 0, 0.1), f_y = (1, 0, 0) — the force geometry now favours P_y; a = (0.3, 0.2) unchanged.
symcentre : near_degenerate_axis with the Gaussian centre at (0.3, -0.3), so its sub-cell offsets on the
            20 x 20 base (h = 0.4) are equal in P_x and P_y (the default centre (0.3, -0.2) sits on a P_y
            cell centre but not on a P_x one).
Usage: g09f_C6r_controls.py OUTDIR {swapped|symcentre} --N0 N --p0 P
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import g09f_C6r as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("case", choices=("swapped", "symcentre"))
ap.add_argument("--N0", type=int, required=True)
ap.add_argument("--p0", type=int, required=True)
a = ap.parse_args()
if a.case == "swapped":
    C.FORCES["anisotropic_swapped"] = [[0, 1], [0, 0], [.1, 0]]
    C.run(a.outdir, "anisotropic_swapped", a.N0, a.p0, [0.5, 0.9])
else:
    C.CENTER = (0.3, -0.3)
    C.FORCES["near_degenerate_axis_symcentre"] = C.FORCES["near_degenerate_axis"]
    C.run(a.outdir, "near_degenerate_axis_symcentre", a.N0, a.p0, [0.5, 0.9])
