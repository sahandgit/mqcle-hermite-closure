#!/usr/bin/env python3
"""G09-H Level 0 supplement: Zeno projection of PBME in the Hilbert-Schmidt (G) metric instead of the Hermite (W) metric.

The exact generator is skew in the Hilbert-Schmidt metric G_mn ~ int phi^2 He_m He_n dz (= the plain L2(dz) inner product of
rho_W = q phi), and the PBME Liouvillian is skew in both L2(dz) and the W metric.  This check asks whether the G-orthogonal
projector onto V_2 (even) removes the in-sector defect of the W-projected Zeno generator.  For random bath points it reports,
in u coordinates, P_G G^A P_2 - G_exact and the leakage of P_G G^A P_2 out of the physical sector.  The projected vector
G^A c (c in V_2) has total order <= 4, so the result is independent of any ambient truncation K >= 4 (checked: K = 4, 6, 8).
Usage: g09h_gproj.py OUTDIR [--src SUBMITTED_ROOT] [--seed 20261114]
"""
import sys
sys.dont_write_bytecode = True          # never write caches into the submitted package
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
sys.path.insert(0, str(ROOT / "08_CODE" / "scripts"))
from hgcp.g09h_fiber import Fiber, ladders, real_form_vec  # noqa: E402
from g09h_algebra import hs_metric  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--src", default=str(ROOT.parent))
    ap.add_argument("--seed", type=int, default=20261114)
    a = ap.parse_args()
    t0 = time.time()
    fib = Fiber(a.src)
    from mqcle.hermite.operator import active_modes
    rng = np.random.default_rng(a.seed)
    params = [(rng.normal(size=3), rng.normal(size=3), float(rng.normal()), float(rng.normal())) for _ in range(6)]
    res = {"cases": [], "ambient_K": [4, 6, 8]}
    per_K = {}
    for Kamb in res["ambient_K"]:
        allm = active_modes(2, Kamb + 2)
        upa, dna = ladders(allm)
        mult = upa + dna
        amb = active_modes(2, Kamb, "even")
        ia = [allm.index(m) for m in amb]
        v2 = [amb.index(m) for m in fib.modes]
        G = hs_metric(amb)
        B = np.zeros((len(amb), 11))
        B[v2, np.arange(11)] = 1.0
        PG = B @ np.linalg.solve(B.T @ G @ B, B.T @ G)
        out = []
        for (b, f, aa, tt) in params:
            RH, GH, GA, U = fib.ops(b, [f], [aa], [tt], "traceless")
            D = real_form_vec(f)
            zz = sum(D[i, j] * (mult[i] @ mult[j]) for i in range(4) for j in range(4))[np.ix_(ia, ia)]
            GAamb = (aa + tt) * np.eye(len(amb)) + 0.25 * (zz - np.trace(D) * np.eye(len(amb)))
            Zg = (PG @ GAamb @ B)[v2]                       # G-projected PBME force on V_2
            Zw = GA[0]                                        # W-projected (= P2 G^A P2)
            dG = fib.DuW @ (Zg - GH[0]) @ fib.Bu
            dW = fib.DuW @ (Zw - GH[0]) @ fib.Bu
            out.append({"G_defect_col0_over_f": (dG[1:, 0] / f).tolist(), "G_defect_other_max": float(np.abs(dG[:, 1:]).max()),
                        "G_defect_00": float(dG[0, 0]), "G_phys_leak": float(np.abs((np.eye(11) - fib.Pphys) @ Zg @ fib.Bu).max()),
                        "W_defect_col0_over_f": (dW[1:, 0] / f).tolist(), "W_defect_other_max": float(np.abs(dW[:, 1:]).max()),
                        "W_phys_leak": float(np.abs((np.eye(11) - fib.Pphys) @ Zw @ fib.Bu).max()),
                        "Zg": Zg.round(14).tolist()})
        per_K[Kamb] = out
    ref = np.array([c["Zg"] for c in per_K[4]])
    res["ambient_independence_maxdiff"] = float(max(np.abs(np.array([c["Zg"] for c in per_K[K]]) - ref).max() for K in (6, 8)))
    for c in per_K[4]:
        c.pop("Zg")
        res["cases"].append(c)
    res["G_col0_over_f_range"] = [float(min(min(c["G_defect_col0_over_f"]) for c in res["cases"])),
                                  float(max(max(c["G_defect_col0_over_f"]) for c in res["cases"]))]
    res["G_other_max_range"] = [float(min(c["G_defect_other_max"] for c in res["cases"])),
                                float(max(c["G_defect_other_max"] for c in res["cases"]))]
    res["G_phys_leak_min"] = float(min(c["G_phys_leak"] for c in res["cases"]))
    res["W_phys_leak_max"] = float(max(c["W_phys_leak"] for c in res["cases"]))
    res["PASS"] = bool(res["ambient_independence_maxdiff"] < 1e-10 and res["W_phys_leak_max"] < 1e-12)
    res["runtime_s"] = time.time() - t0
    outd = pathlib.Path(a.outdir)
    outd.mkdir(parents=True, exist_ok=True)
    (outd / "g09h_gproj.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("ambient_independence_maxdiff", "G_col0_over_f_range", "G_other_max_range",
                                          "G_phys_leak_min", "W_phys_leak_max", "PASS")}))


if __name__ == "__main__":
    main()
