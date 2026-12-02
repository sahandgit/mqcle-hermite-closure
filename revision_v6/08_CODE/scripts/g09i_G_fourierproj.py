#!/usr/bin/env python3
"""G09-I-G supplement: cost of the conventional Fourier route for the G07 test problem on the same output mesh.

Times (i) the exact torus evolution of the sampled initial data (hgcp.g07_experiment.Reference.at, N = 256 / 512) and
(ii) its exact L2 projection onto the final adaptive mesh of a G07 run (hgcp.reference.project_trig_poly), and reports
the resulting e_tot with the G07 error measure (N = 512 reference).  Read-only use of existing modules.
Usage: g09i_G_fourierproj.py OUTDIR --g07run DIR
"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
from hgcp.dg import DGSpace  # noqa: E402
from hgcp.g07_experiment import Reference, bump, errors_vs_reference  # noqa: E402
from hgcp.mesh import Leaf, QuadMesh  # noqa: E402

G07_F = np.array([[0.0, 0.8], [0.0, 0.0], [1.0, 0.0]])
G07_G = np.array([1.5, -1.0])
G07_W = [1.0, 0.4, -0.3, 0.2]
G07_C = (0.75, -0.5)
G07_BOX = (-6.0, 6.0, -6.0, 6.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--g07run", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    npz = sorted(pathlib.Path(a.g07run).glob("g07_*_final.npz"))[0]
    d = np.load(npz)
    leaves = [Leaf(int(L), int(i), int(j), int(p)) for L, i, j, p in d["leaves"]]
    space = DGSpace(QuadMesh(tuple(d["box"]), tuple(int(x) for x in d["base"]), leaves, (True, True), int(d["max_level"])))
    ref512 = Reference(G07_BOX, 512, lambda X, Y: bump(X, Y, 0.35, 1.0), G07_C, G07_W, G07_F, G07_G)
    rows = []
    for N in (256, 512):
        t0 = time.perf_counter()
        ref = Reference(G07_BOX, N, lambda X, Y: bump(X, Y, 0.35, 1.0), G07_C, G07_W, G07_F, G07_G)
        Ut = ref.at(1.0)
        t1 = time.perf_counter()
        c, imag = ref.project(space, Ut)
        t2 = time.perf_counter()
        e = errors_vs_reference(space, c, ref512, 1.0)
        rows.append({"N": N, "sec_evolve": t1 - t0, "sec_project": t2 - t1, "sec_total": t2 - t0,
                     "e_tot_vs_N512": e["e_tot"], "e_dyn_vs_N512": e["e_dyn"], "e_proj": e["e_proj"]})
    res = {"g07_npz": npz.name, "ndof_per_comp": int(space.ndof), "rows": rows, "PASS": True,
           "maxrss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0}
    (out / "g09i_G_fourierproj.json").write_text(json.dumps(res, indent=1, default=float))
    print("fourierproj", [(r["N"], round(r["sec_total"], 2), r["e_tot_vs_N512"]) for r in rows])
    return 0


if __name__ == "__main__":
    sys.exit(main())
