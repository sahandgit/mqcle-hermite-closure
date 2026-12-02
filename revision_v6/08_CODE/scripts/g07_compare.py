#!/usr/bin/env python3
"""Compare final states at t = T in a common space (exact prolongations).

  adaptive vs uniform : --adaptive A.npz --uniform U.npy --level L --p P
  adaptive vs adaptive: --adaptive A.npz --adaptive2 B.npz   (common refinement of the two meshes)
Optionally --reference-error E (actual error of A vs the exact solution) to report effectivity
of the difference as an estimator of A's error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from hgcp.dg import DGSpace, prolongation  # noqa: E402
from hgcp.mesh import Leaf, QuadMesh  # noqa: E402
from hgcp.transfer import common_refinement  # noqa: E402


def load_adaptive(fn):
    Z = np.load(fn)
    box, base, ml = tuple(float(x) for x in Z["box"]), tuple(int(x) for x in Z["base"]), int(Z["max_level"])
    leaves = [Leaf(*map(int, r)) for r in Z["leaves"]]
    return QuadMesh(box, base, leaves, (True, True), ml), Z["U"], float(Z["t"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adaptive", required=True)
    ap.add_argument("--uniform")
    ap.add_argument("--adaptive2")
    ap.add_argument("--level", type=int)
    ap.add_argument("--p", type=int)
    ap.add_argument("--reference-error", type=float, default=None, help="||u_A - u_exact|| (absolute)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ma, Ua, ta = load_adaptive(a.adaptive)
    sa = DGSpace(ma)
    if a.uniform:
        mu = QuadMesh.uniform(ma.box, ma.base, a.level, p=a.p, periodic=(True, True))
        mu.max_level = ma.max_level
        su = DGSpace(mu)
        P = prolongation(sa, su)
        Ub = np.load(a.uniform)
        diff = (P @ Ua.T).T - Ub
        res = {"mode": "adaptive_vs_uniform", "ndof_A": sa.ndof, "ndof_B": su.ndof}
    else:
        mb, Ub0, tb = load_adaptive(a.adaptive2)
        if abs(ta - tb) > 1e-12:
            raise SystemExit("different final times")
        sb = DGSpace(mb)
        sc = DGSpace(common_refinement(ma, mb))
        Pa, Pb = prolongation(sa, sc), prolongation(sb, sc)
        diff = (Pa @ Ua.T).T - (Pb @ Ub0.T).T
        Ub = (Pb @ Ub0.T).T
        res = {"mode": "adaptive_vs_adaptive", "ndof_A": sa.ndof, "ndof_B": sb.ndof, "ndof_common": sc.ndof}
    res.update({"difference": float(np.linalg.norm(diff)),
                "relative_to_B_norm": float(np.linalg.norm(diff) / np.linalg.norm(Ub)),
                "by_component_rel": [float(np.linalg.norm(diff[c]) / max(np.linalg.norm(Ub[c]), 1e-300))
                                     for c in range(4)]})
    if a.reference_error:
        res["effectivity_vs_reference_error"] = res["difference"] / a.reference_error
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
