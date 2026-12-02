#!/usr/bin/env python3
"""G08 evidence: identities, Duhamel bounds (continuum and DG), Hermite lift, controller cases and traces.

    python3 g08_evidence.py --out DIR [--source-root D:/Paper_SNN_MQCLE]
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hgcp import g08_checks as C  # noqa: E402
from hgcp.dg import DGSpace  # noqa: E402
from hgcp.g07_experiment import bump  # noqa: E402
from hgcp.mesh import QuadMesh  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--source-root", default=str(pathlib.Path(__file__).resolve().parents[3]))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    res, t0 = {}, time.perf_counter()
    for name, fn in [("identities", C.check_identities), ("continuum_duhamel", C.check_continuum_duhamel),
                     ("dg_duhamel", C.check_dg_duhamel), ("hermite_lift", lambda: C.check_hermite_lift(a.source_root)),
                     ("controller_cases", C.check_controller_cases)]:
        t = time.perf_counter()
        res[name] = fn()
        res[name]["seconds"] = time.perf_counter() - t
        print(name, res[name]["pass"], round(res[name]["seconds"], 1), flush=True)
    mesh = QuadMesh.uniform((-6.0, 6.0, -6.0, 6.0), (12, 12), 1, p=4, periodic=(True, True))
    space = DGSpace(mesh)
    S = space.assemble_cached()
    v0 = np.stack([space.project(lambda X, Y: bump(X - 0.75, Y + 0.5) * c) for c in (1.0, 0.4, -0.3, 0.2)])
    for mode in ("certify", "predict"):
        t = time.perf_counter()
        tr = C.controller_trace(space, S, v0, mode=mode)
        tr["seconds"] = time.perf_counter() - t
        res[f"trace_{mode}"] = tr
        print("trace", mode, tr["pass"], tr["choices"], "rejections", tr["rejections"],
              "dev %.2e <= %.2e" % (tr["deviation_vs_always_wave"], tr["sum_certified"]),
              "decision/step s %.3f/%.3f" % (tr["decision_seconds_total"], tr["step_seconds_total"]), flush=True)
    res["all_pass"] = all(v["pass"] for v in res.values() if isinstance(v, dict) and "pass" in v)
    res["total_seconds"] = time.perf_counter() - t0
    (out / "g08_evidence.json").write_text(json.dumps(res, indent=1, default=float))
    print("all_pass", res["all_pass"], round(res["total_seconds"], 1))


if __name__ == "__main__":
    main()
