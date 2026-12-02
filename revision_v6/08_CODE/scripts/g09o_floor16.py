#!/usr/bin/env python3
"""G09-O Amendment 5: quadrature floor of the deterministic t = 1.6 comparison (registered O2 floor rule:
10 |PBME(L1) - PBME(L2)|, minimum 1e-12) and resolution of the t = 1.6 PBME/CCT errors.  Reads the verified manifests of
runs C_p*of7 (L1, CCT) and L2C (L2, PBME only).  Usage: g09o_floor16.py RUN_DIR"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import g09o_tables as T  # noqa: E402


def main():
    out = Path(sys.argv[1])
    refs = T.load("O1")
    qt = np.array(refs["times"])
    C = T.agg([f"C_p{i}of7" for i in range(7)])
    L2 = T.agg(["L2C"])
    s1, s2 = C["sums"]["1.6"], L2["sums"]["1.6"]
    rows = []
    for i, k in enumerate(C["names"]):
        ex = float(np.array(refs["quantum"][k])[np.argmin(np.abs(qt - 1.6))])
        fl = max(1e-12, 10 * abs(float(s1["S0"][i] - s2["S0"][i])))
        ep, ec = abs(float(s1["S0"][i]) - ex), abs(float(s1["S1"][i]) - ex)
        rows.append({"obs": k, "exact": ex, "floor": fl, "err_pbme": ep, "err_cct": ec,
                     "pbme_L2_err": abs(float(s2["S0"][i]) - ex), "pbme_resolved": ep > fl, "cct_resolved": ec > fl})
    res = {"t": 1.6, "rows": rows, "verified_runs": T.VER}
    (out / "g09o_floor16.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for r in rows:
        print(f"{r['obs']:10s} floor {r['floor']:.1e}  PBME {r['err_pbme']:.2e}{'' if r['pbme_resolved'] else ' (<floor)'}"
              f"  CCT {r['err_cct']:.2e}{'' if r['cct_resolved'] else ' (<floor)'}")


if __name__ == "__main__":
    main()
