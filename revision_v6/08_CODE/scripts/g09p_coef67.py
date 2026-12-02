#!/usr/bin/env python3
"""Amendment 8 stage 2: exact Taylor coefficients to order 7 for one (model, observable).  Usage: g09p_coef67.py RUN_DIR MODEL OBS"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from g09p_p1g import coefficients
from g09p_sym import Ops, obs
rd, m, k = sys.argv[1:4]; t0 = time.time(); c, d, n = coefficients(Ops(m), obs(k), nmax=7)
out = {"model": m, "obs": k, "pbme": {i: float(v) for i, v in c.items()}, "cct": {i: float(v) for i, v in d.items()}, "chains": n, "seconds": round(time.time() - t0, 1)}
Path(rd, f"g09p_coef67_{m}_{k.replace('*', '_')}.json").write_text(json.dumps(out) + "\n"); print(json.dumps(out))
