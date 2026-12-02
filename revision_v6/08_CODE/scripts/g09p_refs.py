#!/usr/bin/env python3
"""G09-P references: subsystem-QCLE grid for one model (Richardson in dt) at given times; optionally full quantum (80, 120
oscillator states).  Usage: g09p_refs.py RUN_DIR MODEL TIMES DT [L n] [--quantum]"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from hgcp.g09p_ref import QCLEGridGeneral, NAMES, quantum
def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; rd, kind, times, dt = a[0], a[1], [float(x) for x in a[2].split(",")], float(a[3])
    L, n = (float(a[4]), int(a[5])) if len(a) > 5 else (8.0, 128); t0 = time.time()
    g = QCLEGridGeneral(kind, L, n); c1, c2 = g.run(times, dt), g.run(times, dt / 2)
    out = {"model": kind, "times": times, "dt": dt, "L": L, "n": n, "qcle": {k: ((4 * c2[k] - c1[k]) / 3).tolist() for k in NAMES},
           "richardson_change": max(float(np.abs(c2[k] - c1[k]).max()) for k in NAMES)}
    if "--quantum" in sys.argv:
        q80, q120 = quantum(times, 80), quantum(times, 120)
        out["quantum"] = {k: q120[k].tolist() for k in NAMES}; out["quantum_80_vs_120"] = max(float(np.abs(q80[k] - q120[k]).max()) for k in NAMES)
        out["qcle_vs_quantum"] = max(float(np.abs(np.array(out["qcle"][k]) - q120[k]).max()) for k in NAMES)
    out["seconds"] = round(time.time() - t0, 1)
    Path(rd, f"g09p_refs_{kind}_n{n}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in out if k in ("model", "richardson_change", "quantum_80_vs_120", "qcle_vs_quantum", "seconds")}))
if __name__ == "__main__": main()
