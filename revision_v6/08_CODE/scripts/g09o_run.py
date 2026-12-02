#!/usr/bin/env python3
"""G09-O CCT/PBME runs on the linear vibronic model.  Deterministic product quadrature (--mode det) or Monte Carlo
(--mode mc, --sampler standard|signopt), optionally one part of a split (--part i --nparts n).  Writes weighted sums per
output time and observable.  Usage: g09o_run.py RUN_DIR --mode det|mc --outputs 0.1,0.2 --dt 0.005 [...]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from hgcp.g09o_cct import CLASS, Model, OBS_NAMES, det_nodes, mc_nodes, run_cct  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--mode", choices=["det", "mc"], required=True)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--hmax", type=float, default=0.5)
    ap.add_argument("--ngl", type=int, default=8)
    ap.add_argument("--quad", default="6,8,8")
    ap.add_argument("--N", type=int, default=4000)
    ap.add_argument("--sampler", default="standard")
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--no-cct", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    outs = [float(x) for x in a.outputs.split(",")]
    if a.mode == "det":
        nGL, nTh, nRP = (int(x) for x in a.quad.split(","))
        y0, w = det_nodes(nGL, nTh, nRP)
    else:
        y0, w = mc_nodes(a.N, np.random.default_rng(a.seed), a.sampler)
    idx = np.array_split(np.arange(y0.shape[1]), a.nparts)[a.part]
    y0, w = y0[:, idx], w[idx]
    model = Model()
    acc = {t: {k: np.zeros(len(OBS_NAMES)) for k in ("S0", "S1", "Q0", "Q1", "Qd")} for t in outs}
    dmax = {t: np.zeros(len(OBS_NAMES)) for t in outs}
    info = None
    for sl in np.array_split(np.arange(y0.shape[1]), max(1, int(np.ceil(y0.shape[1] / a.batch)))):
        res, info = run_cct(model, y0[:, sl], outs, a.dt, hmax=a.hmax, ngl=a.ngl, with_cct=not a.no_cct)
        ws = w[sl]
        for t in outs:
            O, dO = res[t]["O"], res[t]["dO"]
            acc[t]["S0"] += (ws * O).sum(1)
            acc[t]["S1"] += (ws * (O + dO)).sum(1)
            acc[t]["Q0"] += ((ws * O) ** 2).sum(1)
            acc[t]["Q1"] += ((ws * (O + dO)) ** 2).sum(1)
            acc[t]["Qd"] += ((ws * dO) ** 2).sum(1)
            dmax[t] = np.maximum(dmax[t], np.abs(dO).max(1))
    out = {"mode": a.mode, "outputs": outs, "dt": a.dt, "hmax": a.hmax, "ngl": a.ngl, "quad": a.quad, "N": a.N,
           "sampler": a.sampler, "seed": a.seed, "part": a.part, "nparts": a.nparts, "n_traj": int(len(idx)),
           "observables": OBS_NAMES, "classes": [CLASS[k] for k in OBS_NAMES], "steps": info["steps"],
           "n_nodes": int(len(info["nodes"])), "with_cct": not a.no_cct,
           "sums": {str(t): {k: v.tolist() for k, v in acc[t].items()} for t in outs},
           "max_abs_dO": {str(t): dmax[t].tolist() for t in outs},
           "seconds": round(time.time() - t0, 2), "python": platform.python_version(), "numpy": np.__version__}
    name = f"g09o_run_{a.mode}_{a.part}of{a.nparts}.json"
    Path(a.run_dir, name).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"n_traj": out["n_traj"], "steps": out["steps"], "nodes": out["n_nodes"], "seconds": out["seconds"]}))


if __name__ == "__main__":
    main()
