#!/usr/bin/env python3
"""G09-P PBME/CCT runs: models A, B, NL; deterministic families F1 (G09-O rule) and F2 (s0 x sphere x GH) or Monte Carlo;
optional part of a split.  Writes weighted sums per output time and observable (S0 = PBME, S1 = CCT).
Usage: g09p_run.py RUN_DIR --model A --family F2 --quad 5,4,7 --outputs ... --dt 0.005 [--hmax 0.4 --ngl 8 ...]"""
import argparse, json, platform, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
from hgcp.g09o_cct import OBS_NAMES, det_nodes, mc_nodes  # noqa: E402
from hgcp.g09p_cct import GModel, f2_nodes, run_cct_general  # noqa: E402
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--model", required=True)
    ap.add_argument("--family", choices=["F1", "F2", "MC"], required=True); ap.add_argument("--quad", default="5,8,7")
    ap.add_argument("--outputs", required=True); ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--hmax", type=float, default=0.4); ap.add_argument("--ngl", type=int, default=8)
    ap.add_argument("--N", type=int, default=4000); ap.add_argument("--sampler", default="standard"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1); ap.add_argument("--batch", type=int, default=1400)
    ap.add_argument("--no-cct", action="store_true"); a = ap.parse_args(); t0 = time.time()
    outs = [float(x) for x in a.outputs.split(",")]
    if a.family == "F1": y0, w = det_nodes(*(int(x) for x in a.quad.split(",")))
    elif a.family == "F2": y0, w = f2_nodes(*(int(x) for x in a.quad.split(",")))
    else: y0, w = mc_nodes(a.N, np.random.default_rng(a.seed), a.sampler)
    idx = np.array_split(np.arange(y0.shape[1]), a.nparts)[a.part]; y0, w = y0[:, idx], w[idx]
    model = GModel(a.model); acc = {t: {k: np.zeros(len(OBS_NAMES)) for k in ("S0", "S1", "Q0", "Q1", "Qd")} for t in outs}; info = None
    for sl in np.array_split(np.arange(y0.shape[1]), max(1, int(np.ceil(y0.shape[1] / a.batch)))):
        res, info = run_cct_general(model, y0[:, sl], outs, a.dt, hmax=a.hmax, ngl=a.ngl, with_cct=not a.no_cct); ws = w[sl]
        for t in outs:
            O, dO = res[t]["O"], res[t]["dO"]
            acc[t]["S0"] += (ws * O).sum(1); acc[t]["S1"] += (ws * (O + dO)).sum(1)
            acc[t]["Q0"] += ((ws * O)**2).sum(1); acc[t]["Q1"] += ((ws * (O + dO))**2).sum(1); acc[t]["Qd"] += ((ws * dO)**2).sum(1)
    out = {"model": a.model, "family": a.family, "quad": a.quad, "outputs": outs, "dt": a.dt, "hmax": a.hmax, "ngl": a.ngl,
           "N": a.N, "sampler": a.sampler, "seed": a.seed, "part": a.part, "nparts": a.nparts, "n_traj": int(len(idx)),
           "n_total": int(y0.shape[1]) if a.nparts == 1 else None, "observables": OBS_NAMES, "with_cct": not a.no_cct,
           "steps": info["steps"], "n_nodes": int(len(info["nodes"])),
           "sums": {str(t): {k: v.tolist() for k, v in acc[t].items()} for t in outs},
           "seconds": round(time.time() - t0, 2), "python": platform.python_version(), "numpy": np.__version__}
    Path(a.run_dir, f"g09p_run_{a.model}_{a.family}_{a.part}of{a.nparts}.json").write_text(json.dumps(out) + "\n")
    print(json.dumps({"n_traj": out["n_traj"], "steps": out["steps"], "nodes": out["n_nodes"], "seconds": out["seconds"]}))
if __name__ == "__main__": main()
