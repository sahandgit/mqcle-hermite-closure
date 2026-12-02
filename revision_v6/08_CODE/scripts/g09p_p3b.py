#!/usr/bin/env python3
"""G09-P P3b: PBME quadrature scans (families F1 and F2) at the eight registered times for one model.
Usage: g09p_p3b.py RUN_DIR MODEL"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from hgcp.g09o_cct import OBS_NAMES, det_nodes
from hgcp.g09p_cct import GModel, f2_nodes, run_cct_general
T8 = [0.003125, 0.0125, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
LEV = {"F1": [(5, 8, 7), (7, 10, 9), (9, 12, 11)], "F2": [(4, 3, 6), (5, 4, 7), (6, 5, 8), (8, 6, 10), (10, 8, 12)]}
def main():
    rd, kind, t0 = sys.argv[1], sys.argv[2], time.time(); m = GModel(kind); out = {"model": kind, "times": T8, "obs": OBS_NAMES, "levels": {}}
    for fam, levs in LEV.items():
        for lv in levs:
            y0, w = (det_nodes if fam == "F1" else f2_nodes)(*lv); val = {str(t): np.zeros(len(OBS_NAMES)) for t in T8}
            for sl in np.array_split(np.arange(y0.shape[1]), max(1, y0.shape[1] // 20000 + 1)):
                res, _ = run_cct_general(m, y0[:, sl], T8, 0.005, hmax=0.4, ngl=8, with_cct=False)
                for t in T8: val[str(t)] += (w[sl] * res[t]["O"]).sum(1)
            out["levels"][f"{fam}{lv}"] = {"n": int(y0.shape[1]), "pbme": {t: v.tolist() for t, v in val.items()}}
    ref = out["levels"]["F2(10, 8, 12)"]["pbme"]
    out["max_dev_from_finest_F2"] = {k: max(float(np.abs(np.array(v["pbme"][t]) - np.array(ref[t])).max()) for t in ref) for k, v in out["levels"].items()}
    out["seconds"] = round(time.time() - t0, 1)
    Path(rd, f"g09p_p3b_{kind}.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps({"model": kind, "dev": out["max_dev_from_finest_F2"], "s": out["seconds"]}))
if __name__ == "__main__": main()
