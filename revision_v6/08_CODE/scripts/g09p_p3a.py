#!/usr/bin/env python3
"""G09-P P3a (Amendment 3): (n_q, dt) sensitivity on part 0/35 of the F1 L1 rule.  Differences x35.
Usage: g09p_p3a.py RUN_DIR MODEL [TIMES DT]"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from hgcp.g09o_cct import OBS_NAMES, det_nodes
from hgcp.g09p_cct import GModel, run_cct_general
def main():
    rd, kind = sys.argv[1], sys.argv[2]; t0 = time.time(); m = GModel(kind)
    blk = {"S": ([0.003125, 0.0125, 0.05, 0.1, 0.2, 0.4], 0.01), "L": ([0.8, 1.6], 0.02)} if len(sys.argv) < 5 else \
          {"S": ([float(x) for x in sys.argv[3].split(",")], float(sys.argv[4]))}
    y0, w = det_nodes(5, 8, 7); idx = np.array_split(np.arange(y0.shape[1]), 35)[0]; y, ww = y0[:, idx], w[idx]
    out = {"model": kind, "n_sub": int(len(idx)), "scale": 35, "obs": OBS_NAMES, "blocks": {}}
    for b, (T, dt) in blk.items():
        vals = {}
        for q, d in ((4, dt), (8, dt), (4, dt / 2)):
            r, _ = run_cct_general(m, y, T, d, hmax=0.4, ngl=q)
            vals[(q, d)] = {str(t): {"pbme": (ww * r[t]["O"]).sum(1), "cct": (ww * (r[t]["O"] + r[t]["dO"])).sum(1)} for t in T}
        base, kq, kt = vals[(4, dt)], vals[(8, dt)], vals[(4, dt / 2)]
        dif = lambda X: {t: {k: (35 * np.abs(X[t][k] - base[t][k])).tolist() for k in ("pbme", "cct")} for t in base}
        out["blocks"][b] = {"times": T, "dt": dt, "Dq": dif(kq), "Dt": dif(kt)}
    out["seconds"] = round(time.time() - t0, 1)
    Path(rd, f"g09p_p3a_{kind}.json").write_text(json.dumps(out) + "\n")
    print(json.dumps({"model": kind, "s": out["seconds"], **{f"max_{b}_{x}": max(max(v["cct"]) for v in out["blocks"][b][x].values()) for b in out["blocks"] for x in ("Dq", "Dt")}}))
if __name__ == "__main__": main()
