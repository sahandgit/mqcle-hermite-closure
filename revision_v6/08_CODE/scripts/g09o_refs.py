#!/usr/bin/env python3
"""G09-O gate O1: full quantum (HO basis, 80 vs 120 states) at all report times and an independent four-field QCLE
grid solver (128 x 128, dt = 0.005 and 0.0025, Richardson) on t = 0.1 k.  Usage: g09o_refs.py RUN_DIR"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from hgcp.g09o_ref import NAMES, QCLEGrid, quantum  # noqa: E402

T_ALL = sorted(set([0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, np.pi, 2 * np.pi]
                   + list(np.round(np.linspace(0, 2 * np.pi, 65)[1:], 12))))


def main():
    rd = sys.argv[1]
    t0 = time.time()
    q80, q120 = quantum(T_ALL, 80), quantum(T_ALL, 120)
    dq = max(float(np.max(np.abs(q80[k] - q120[k]))) for k in NAMES)
    tg = [round(0.1 * k, 10) for k in range(1, 63)]
    g = QCLEGrid()
    c1, c2 = g.run(tg, 0.005), g.run(tg, 0.0025)
    qg = quantum(tg, 120)
    rich = {k: (4 * c2[k] - c1[k]) / 3 for k in NAMES}
    cls = {"pop": ["Sz*1", "Sx*1", "Sy*1", "psi0*1"], "mom": ["Sz*cosP", "Sz*sinP", "psi0*cosP", "psi0*sinP"],
           "pos": ["Sz*R", "psi0*R"]}
    dev = {c: max(float(np.max(np.abs(rich[k] - qg[k]))) for k in ks) for c, ks in cls.items()}
    dev_raw = {c: max(float(np.max(np.abs(c2[k] - qg[k]))) for k in ks) for c, ks in cls.items()}
    out = {"times": T_ALL, "quantum": {k: q120[k].tolist() for k in NAMES}, "quantum_80_vs_120": dq,
           "qcle_times": tg, "qcle_richardson": {k: rich[k].tolist() for k in NAMES}, "qcle_vs_quantum": dev,
           "qcle_dt0025_vs_quantum": dev_raw,
           "gates": {"O1_quantum_basis": dq <= 1e-10, "O1_qcle_pop": dev["pop"] <= 1e-5,
                     "O1_qcle_mom": dev["mom"] <= 1e-4},
           "seconds": round(time.time() - t0, 2), "python": platform.python_version(), "numpy": np.__version__}
    Path(rd, "g09o_refs.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("quantum_80_vs_120", "qcle_vs_quantum", "gates", "seconds")}))


if __name__ == "__main__":
    main()
