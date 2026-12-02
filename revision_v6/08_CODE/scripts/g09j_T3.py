r"""G09-J Task 3: low-rank compressibility of exact frozen-R QCLE states (definitions: S20261114-03_RUNBOOK.md).

Parts
  states   for each family x eps (one grid) x regime x t: exact state, component / common-basis spectra and ranks at
           tau = 1e-2, 1e-3, 1e-4, dense band-limited dimensions, compression ratio, signed-structure diagnostics.
           The JSON is rewritten after every state, so a run stopped by its time limit keeps its completed states.
  adapted  supplementary: NC gauss at t = T, ranks on the characteristic-adapted scaled-polar k grid.
Usage: g09j_T3.py RUN_DIR --tag TAG [--part states|adapted] --regimes NC,C2 --families gauss,bump
                  --eps 0.0625,0.125 --times 0,1.5,3,4.5,6 [--refine 1]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from hgcp.g09j_rank import (T_END, adapted_polar, analyse, family, grid_for, initial_hat, propagate,  # noqa: E402
                            regime, to_P)


def floats(s):
    return [float(x) for x in s.split(",") if x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--part", default="states", choices=["states", "adapted"])
    ap.add_argument("--regimes", default="NC")
    ap.add_argument("--families", default="gauss")
    ap.add_argument("--eps", default="0.0625")
    ap.add_argument("--times", default="0,1.5,3,4.5,6")
    ap.add_argument("--refine", type=int, default=1)
    a = ap.parse_args()
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    out_path = run / f"g09j_T3_{a.tag}.json"
    meta = {"spec": "G09-J Task 3", "part": a.part, "tag": a.tag, "host": platform.node(),
            "python": platform.python_version(), "numpy": np.__version__,
            "threads": os.environ.get("OMP_NUM_THREADS", "unset"), "args": vars(a), "states": [], "complete": False}
    t_all = time.perf_counter()
    regs = a.regimes.split(",")
    fams = a.families.split(",")
    if a.part == "adapted":
        for fname in fams:
            for eps in floats(a.eps):
                fam = family(fname, eps)
                for reg in regs:
                    b, F, c = regime(reg)
                    for t in floats(a.times):
                        t0 = time.perf_counter()
                        rec = adapted_polar(b, F, c, fam, t)
                        rec.update({"regime": reg, "family": fname, "eps": eps, "sigma": fam["sigma"], "t": t,
                                    "elapsed_s": time.perf_counter() - t0})
                        meta["states"].append(rec)
                        out_path.write_text(json.dumps(meta))
                        print(reg, fname, eps, t, rec["rank_hosvd"], flush=True)
    else:
        for fname in fams:
            for eps in floats(a.eps):
                fam = family(fname, eps)
                N, L = grid_for(fam, T=T_END, refine=a.refine)
                fhat = initial_hat(fam, N, L)
                for reg in regs:
                    b, F, c = regime(reg)
                    for t in floats(a.times):
                        t0 = time.perf_counter()
                        uh = propagate(b, F, c, fhat, fam["w"], t, N, L)
                        uc = to_P(uh, N, L)
                        imag = float(np.abs(uc.imag).max() / np.abs(uc.real).max())
                        u = np.ascontiguousarray(uc.real)
                        del uc
                        rec = analyse(u, uh, N, L)
                        del u, uh
                        rec.update({"regime": reg, "family": fname, "eps": eps, "sigma": fam["sigma"], "t": t,
                                    "N": N, "L": L, "refine": a.refine, "imag_residual": imag,
                                    "elapsed_s": time.perf_counter() - t0})
                        meta["states"].append(rec)
                        out_path.write_text(json.dumps(meta))
                        print(reg, fname, f"eps={eps:g}", f"t={t:g}", f"N={N}", "hosvd(1e-3)",
                              rec["rank_hosvd"]["m1"]["0.001"], rec["rank_hosvd"]["m2"]["0.001"],
                              "n", rec["dense_n"]["0.001"], f"CR={rec['CR']['0.001']:.2f}",
                              f"{rec['elapsed_s']:.1f}s", flush=True)
    meta["complete"] = True
    meta["elapsed_s"] = time.perf_counter() - t_all
    out_path.write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
