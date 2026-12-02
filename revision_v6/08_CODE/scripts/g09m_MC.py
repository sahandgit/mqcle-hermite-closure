#!/usr/bin/env python3
"""G09-M stage M-C: reproduction of the specification checkpoints against an independent Fourier reference (frozen R).

Usage: g09m_MC.py RUN_DIR --src SOURCE_ROOT
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

from hgcp.g09g_sector import Sector  # noqa: E402
from hgcp.g09m_ghcap import (A_SCAL, HX, HY, W0, A_u, B2_from_polys, Jets, fourier_ref, gamma, grade_modes,  # noqa: E402
                             jet_integral, jets_ft, kgrid, rel_err, run_adaptive, scale_closed, shell, T_matrix)

DT, TT, TOL = 0.05, 0.2, 0.0125
SPEC = {"K2_unadapted": .066494673, "K2_adaptive": .0076614405, "K4_unadapted": .38169195, "K4_adaptive": .04607286}
SPEC_S7 = {"trace_drift_M1": -0.00441, "M1_before": .00765162, "M1_after": .19903215, "M3_before": .000107828,
           "M3_after": .139847}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--src", required=True)
    a = ap.parse_args()
    t0 = time.time()
    sec = Sector(a.src)
    from mqcle.hermite.operator import real_hamiltonian
    SZ = np.array([[1, 0], [0, -1]], complex)
    SX = np.array([[0, 1], [1, 0]], complex)
    out = {"H_check": float(max(np.abs(real_hamiltonian(SZ[None])[0] - HX).max(),
                                np.abs(real_hamiltonian(0.5 * SX[None])[0] - HY).max()))}
    T2 = T_matrix(sec.modes, list(grade_modes(0)) + list(grade_modes(2)), scale_closed(2))
    B2, _ = B2_from_polys(sec.modes, T2, slice(1, 11))
    F = {K: [gamma(HX, K) / 2, gamma(HY, K) / 2] for K in (2, 4)}
    m2, m4 = grade_modes(2), grade_modes(4)
    q0 = {2: np.zeros(10), 4: np.zeros(35)}
    q0[2][m2.index((2, 0, 0, 0))] = q0[2][m2.index((0, 0, 2, 0))] = 1 / np.sqrt(2)
    q0[4][m4.index((4, 0, 0, 0))] = 1.0
    u0 = np.array([1.0, 0.0, 0.0, 1.0])
    out["q0_minus_B2u"] = float(np.abs(q0[2] - B2 @ u0).max())
    vopt = np.array([-(q0[2] @ ((A_SCAL[j] * np.eye(10) + F[2][j]) @ q0[2])) for j in (0, 1)])
    out["v_opt"] = vopt.tolist()
    V = {2: vopt, 4: -A_SCAL}
    j0 = Jets(F[2], A_SCAL, vopt, W0, [(0, 0)], q0[2][None])
    cand = j0.candidates()
    res = {str(mu): (2 * B2.T @ j0.residual(mu)).tolist() for mu in cand}
    out["R5_initial_residual_u"] = res
    out["R5_ux_01"] = res[str((0, 1))][1]
    out["R5_ok"] = (abs(res[str((0, 1))][1] + 0.4714045208) <= 1e-9 and float(np.abs(res[str((1, 0))]).max()) <= 1e-15
                    and float(np.abs(np.delete(res[str((0, 1))], 1)).max()) <= 1e-15)
    kA, kB = kgrid(10.0, 0.2), kgrid(12.0, 0.125)
    ref = {}
    chk = {}
    for K in (2, 4):
        tt = time.time()
        rA = fourier_ref(kA, F[K], A_SCAL, q0[K], W0, TT, method="expm")
        rAe = fourier_ref(kA, F[K], A_SCAL, q0[K], W0, TT, method="eigh")
        ref[K] = (rA, fourier_ref(kB, F[K], A_SCAL, q0[K], W0, TT, method="eigh"))
        chk[f"K{K}_expm_vs_eigh_max"] = float(np.abs(rA - rAe).max())
        chk[f"K{K}_seconds"] = round(time.time() - tt, 2)
    ru = fourier_ref(kA, [A_u((0, 0, 1)), A_u((0.5, 0, 0))], A_SCAL, u0, W0, TT, method="expm")
    chk["K2_vs_fourfield_symbol_max"] = float(np.abs(B2 @ ru - ref[2][0]).max())
    chk["ref_norm_A"] = {K: float(np.sqrt(np.sum(np.abs(ref[K][0]) ** 2) * 0.2 ** 2) / (2 * np.pi)) for K in (2, 4)}
    out["reference_checks"] = chk
    runs = {}
    for K in (2, 4):
        for rule in ("none", "a", "b"):
            jt = Jets(F[K], A_SCAL, V[K], W0, [(0, 0)], q0[K][None])
            n0 = jt.norm()
            log = run_adaptive(jt, DT, TT, TOL, rule=rule)
            eA, eB = rel_err(jets_ft(kA, jt), ref[K][0]), rel_err(jets_ft(kB, jt), ref[K][1])
            runs[f"K{K}_{rule}"] = {"error": eA, "error_refined_grid": eB, "grid_change": abs(eA - eB),
                                    "births": [(t, list(mu), ind) for t, mu, ind in log], "n_births": len(log),
                                    "dim_A": len(jt.A), "norm_drift": abs(jt.norm() - n0)}
    out["runs"] = runs
    rep = {}
    for rule in ("a", "b"):
        rows = {"K2_unadapted": runs["K2_none"]["error"], "K2_adaptive": runs[f"K2_{rule}"]["error"],
                "K4_unadapted": runs["K4_none"]["error"], "K4_adaptive": runs[f"K4_{rule}"]["error"]}
        dev = {k: rows[k] - SPEC[k] for k in rows}
        rep[rule] = {"deviation": dev, "births": (runs[f"K2_{rule}"]["n_births"], runs[f"K4_{rule}"]["n_births"]),
                     "pass": all(abs(v) <= 1e-8 for v in dev.values())
                     and runs[f"K2_{rule}"]["n_births"] == 1 and runs[f"K4_{rule}"]["n_births"] == 3}
    out["R1_R4"] = rep
    # ---- S7: static shells, trace drift and the QLQ projection (secondary)
    s7 = {}
    for kind in ("total", "max"):
        for M in range(5):
            A = shell(M, kind)
            Q0 = np.zeros((len(A), 10))
            Q0[A.index((0, 0))] = q0[2]
            jt = Jets(F[2], A_SCAL, vopt, W0, A, Q0)
            L = jt.gen()
            e = np.outer(jet_integral(A, W0), 2 * B2[:, 0]).reshape(-1)
            tr0 = e @ Q0.reshape(-1)
            eh = e / np.linalg.norm(e)
            P = np.eye(len(e)) - np.outer(eh, eh)
            row = {}
            for lab, G in (("before", L), ("after", P @ L @ P)):
                q = expm(TT * G) @ Q0.reshape(-1)
                jt.Q, jt.t = q.reshape(Q0.shape), TT
                row[lab] = {"error": rel_err(jets_ft(kA, jt), ref[2][0]), "trace_drift_rel": float((e @ q - tr0) / tr0),
                            "norm_drift": float(abs(np.linalg.norm(q) - 1.0))}
            s7[f"{kind}_M{M}"] = row
    out["S7"] = s7
    cmp = {"trace_drift_M1": s7["total_M1"]["before"]["trace_drift_rel"], "M1_before": s7["total_M1"]["before"]["error"],
           "M1_after": s7["total_M1"]["after"]["error"], "M3_before": s7["total_M3"]["before"]["error"],
           "M3_after": s7["total_M3"]["after"]["error"]}
    out["S7_total_shell_vs_spec_rel"] = {k: (cmp[k] - SPEC_S7[k]) / abs(SPEC_S7[k]) for k in cmp}
    # ---- C-EQ: four-field u-space adaptive Hermite Galerkin with the Hilbert-Schmidt residual norm
    ceq = {}
    for rule in ("a", "b"):
        jg = Jets(F[2], A_SCAL, vopt, W0, [(0, 0)], q0[2][None])
        ju = Jets([A_u((0, 0, 1)), A_u((0.5, 0, 0))], A_SCAL, vopt, W0, [(0, 0)], u0[None], norm_scale=1 / np.sqrt(2))
        lg, lu, dev = [], [], 0.0
        for s in range(int(round(TT / DT))):
            lg += [(s * DT + x[0], x[1], x[2]) for x in run_adaptive(jg, DT, DT, TOL, rule=rule)]
            lu += [(s * DT + x[0], x[1], x[2]) for x in run_adaptive(ju, DT, DT, TOL, rule=rule)]
            dev = max(dev, float(np.abs(jg.Q - ju.Q @ B2.T).max()) if jg.A == ju.A else np.inf)
        ceq[rule] = {"same_birth_sequence": [x[1] for x in lg] == [x[1] for x in lu],
                     "indicator_maxdiff": max([abs(x[2] - y[2]) for x, y in zip(lg, lu)] + [0.0]),
                     "max_lift_deviation": dev}
    out["C_EQ"] = ceq
    gates = {"reference": chk["K2_expm_vs_eigh_max"] <= 1e-12 and chk["K4_expm_vs_eigh_max"] <= 1e-12
             and chk["K2_vs_fourfield_symbol_max"] <= 1e-13
             and all(r["grid_change"] <= 1e-10 for r in runs.values()),
             "R1_R4": rep["a"]["pass"] or rep["b"]["pass"], "R5": out["R5_ok"],
             "R6": all(r["norm_drift"] <= 1e-13 for r in runs.values()),
             "C_EQ": all(c["same_birth_sequence"] and c["max_lift_deviation"] <= 1e-13 for c in ceq.values())}
    out["gates"] = gates
    out["S7_secondary_pass"] = all(abs(v) <= 1e-4 for v in out["S7_total_shell_vs_spec_rel"].values())
    out["TOY_NUMERICAL_PASS"] = gates["reference"] and gates["R1_R4"] and gates["R5"] and gates["R6"]
    out.update({"seconds": round(time.time() - t0, 2), "python": platform.python_version(), "numpy": np.__version__})
    Path(a.run_dir, "g09m_MC.json").write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("gates", "TOY_NUMERICAL_PASS", "S7_secondary_pass", "seconds")}))


if __name__ == "__main__":
    main()
