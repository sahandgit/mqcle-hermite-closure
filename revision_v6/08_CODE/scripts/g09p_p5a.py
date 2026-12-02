#!/usr/bin/env python3
"""G09-P P5a: samplers of rho0.  Z and the low-X mass by quadrature; E_phi[p0 g] at N = 10^6 for both samplers.
Usage: g09p_p5a.py RUN_DIR"""
import json, math, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from scipy.integrate import quad
from hgcp.g09o_cct import mc_nodes
def main():
    t0 = time.time(); f = lambda x: 0.5 * math.exp(-x / 2)
    Zq = quad(lambda x: abs(x - 1) * f(x), 0, 1)[0] + quad(lambda x: abs(x - 1) * f(x), 1, np.inf)[0]
    out = {"Z_quad_minus_formula": Zq - (4 * math.exp(-0.5) - 1),
           "p_low_quad_minus_formula": quad(lambda x: (1 - x) * f(x), 0, 1)[0] / Zq - (2 * math.exp(-0.5) - 1) / (4 * math.exp(-0.5) - 1), "samplers": {}}
    EX = {"1": 1.0, "n1": 1.5, "n2": 0.5, "n1^2": 2.5, "n1n2": 0.75}
    for kind, seed in (("standard", 20261123), ("signopt", 20261124)):
        y, w = mc_nodes(10**6, np.random.default_rng(seed), kind); N = y.shape[1]
        n1, n2 = (y[0] + y[3]) / 2, (y[0] - y[3]) / 2; G = {"1": 1.0 + 0 * n1, "n1": n1, "n2": n2, "n1^2": n1**2, "n1n2": n1 * n2}; res = {}
        for k, gk in G.items():
            est = float((w * gk).sum()) / N; se = math.sqrt(max(float(((w * gk)**2).sum()) / N - est**2, 0) / N); res[k] = [est, se, (est - EX[k]) / se]   # weights carry no 1/N
        out["samplers"][kind] = res
    out["max_abs_z"] = max(abs(v[2]) for s in out["samplers"].values() for v in s.values()); out["seconds"] = round(time.time() - t0, 1)
    out["PASS"] = bool(out["max_abs_z"] <= 4 and abs(out["Z_quad_minus_formula"]) < 1e-12 and abs(out["p_low_quad_minus_formula"]) < 1e-12)
    Path(sys.argv[1], "g09p_p5a.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps({k: out[k] for k in ("Z_quad_minus_formula", "max_abs_z", "PASS", "seconds")}))
if __name__ == "__main__": main()
