#!/usr/bin/env python3
"""G09-P post-registered diagnostic (Amendment 6): effect of the D^3 f term on the NL CCT correction at the P4 times,
on part 0 of the CN_F2 split (F2 6,5,8; 1200 trajectories), production setting.  Usage: g09p_d3probe.py RUN_DIR"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from hgcp.g09o_cct import OBS_NAMES
from hgcp.g09p_cct import GModel, f2_nodes, run_cct_general
T4 = [0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2, 0.4]
def main():
    t0 = time.time(); y0, w = f2_nodes(6, 5, 8); idx = np.array_split(np.arange(y0.shape[1]), 16)[0]; y, ww = y0[:, idx], w[idx]; m = GModel("NL"); r = {}
    for d3 in (True, False):
        res, _ = run_cct_general(m, y, T4, 0.01, hmax=0.4, ngl=4, use_d3=d3); r[d3] = {t: (ww * res[t]["dO"]).sum(1) for t in T4}
    reg = json.loads(Path(sorted(Path(sys.argv[2]).glob("g09p_run_*.json"))[0]).read_text())
    out = {"n": int(len(idx)), "obs": OBS_NAMES, "seconds": None,
           "regression_vs_registered_part0": max(float(np.abs(np.array(reg["sums"][str(t)]["S1"]) - np.array(reg["sums"][str(t)]["S0"]) - r[True][t]).max()) for t in T4),
           "d3_effect_x16": {str(t): (16 * np.abs(r[True][t] - r[False][t])).tolist() for t in T4},
           "corr_x16": {str(t): (16 * np.abs(r[True][t])).tolist() for t in T4}}
    out["seconds"] = round(time.time() - t0, 1); Path(sys.argv[1], "g09p_d3probe.json").write_text(json.dumps(out) + "\n")
    print(json.dumps({"regression": out["regression_vs_registered_part0"], "max_d3_effect_x16": {t: max(v) for t, v in out["d3_effect_x16"].items()}, "s": out["seconds"]}))
if __name__ == "__main__": main()
