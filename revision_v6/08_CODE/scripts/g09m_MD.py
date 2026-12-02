#!/usr/bin/env python3
"""G09-M stage M-D: dynamic adaptivity (runbook S20261115-01, Amendment 1).

Usage: g09m_MD.py RUN_DIR --part D1|D2|D345|D6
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

from hgcp.g09m_ghcap import (A_SCAL, HX, HY, J4, W0, B2_from_polys, Jets, all_modes, fourier_ref, gamma,  # noqa: E402
                             grade_modes, jet_integral, jets_ft, kgrid, rel_err, run_adaptive, scale_closed, shell,
                             T_matrix)

CHK = (0.2, 0.5, 1.0)
DT, TOL0 = 0.05, 0.0125
SX = np.array([[0.0, 1.0], [1.0, 0.0]])
H0_ROT = 0.4 * np.block([[SX, np.zeros((2, 2))], [np.zeros((2, 2)), SX]])   # real form of h(R0) = 0.4 sigma_x


def _b2():
    src = [m for m in all_modes(2) if sum(m) % 2 == 0]
    T = T_matrix(src, list(grade_modes(0)) + list(grade_modes(2)), scale_closed(2))
    return B2_from_polys(src, T, slice(1, 11))[0]


B2 = _b2()


def setup(K, lam=0.5, kappa=1.0, w=W0, rot=False, L=None, dk=0.2):
    F = [gamma(kappa * HX, K) / 2, gamma((lam / 0.5) * HY, K) / 2]
    R = gamma(J4 @ H0_ROT, K) if rot else None
    m = grade_modes(K)
    q0 = np.zeros(len(m))
    if K == 2:
        q0[m.index((2, 0, 0, 0))] = q0[m.index((0, 0, 2, 0))] = 1 / np.sqrt(2)
        v = -np.array([q0 @ ((A_SCAL[j] * np.eye(len(m)) + F[j]) @ q0) for j in (0, 1)])
    else:
        q0[m.index((4, 0, 0, 0))] = 1.0
        v = -A_SCAL
    Lk = 9.0 / w if L is None else L
    k, kf = kgrid(Lk, dk), kgrid(1.2 * Lk, 0.75 * dk)
    refs = fourier_ref(k, F, A_SCAL, q0, w, np.array(CHK), R=R, method="eigh")
    reff = fourier_ref(kf, F, A_SCAL, q0, w, np.array([1.0]), R=R, method="eigh")[0]
    return dict(K=K, F=F, R=R, q0=q0, v=v, w=w, k=k, refs=refs, kf=kf, reff=reff)


def run_case(S, rule, tol, dt=DT, T=1.0, A0=None, remove=None, bound=False):
    A0 = [(0, 0)] if A0 is None else A0
    Q0 = np.zeros((len(A0), len(S["q0"])))
    Q0[A0.index((0, 0))] = S["q0"]
    jet = Jets(S["F"], A_SCAL, S["v"], S["w"], A0, Q0, R=S["R"], sparse=True)
    tr = (lambda j: float(jet_integral(j.A, j.w) @ (j.Q @ (2 * B2[:, 0])))) if S["K"] == 2 else (lambda j: 0.0)
    tr0, n0 = tr(jet), jet.norm()
    rec = {}

    def cb(j, s):
        t = round(s * dt, 10)
        if t in CHK:
            rec[t] = {"err": rel_err(jets_ft(S["k"], j), S["refs"][CHK.index(t)]), "dim": len(j.A),
                      "norm_drift": abs(j.norm() - n0), "trace_drift_rel": (tr(j) - tr0) / tr0 if tr0 else 0.0}
            if t == 1.0:
                rec[t]["grid_change"] = abs(rec[t]["err"] - rel_err(jets_ft(S["kf"], j), S["reff"]))
    stats, blog = {}, ([] if bound else None)
    t0 = time.time()
    log = run_adaptive(jet, dt, T, tol, rule=rule, remove_tol=remove, bound_log=blog, callback=cb, stats=stats)
    out = {"checkpoints": rec, "births": sum(1 for x in log if x[1] != "remove"),
           "removals": [list(x[2:]) for x in log if x[1] == "remove"], "stats": stats, "dim_final": len(jet.A),
           "seconds": round(time.time() - t0, 3), "first_births": [[x[0], list(x[1])] for x in log[:6] if x[1] != "remove"]}
    if bound:
        out["bound_violations"] = sum(1 for a_, b_ in blog if a_ > b_ + 1e-12)
        out["bound_checks"] = len(blog)
        out["max_actual_over_bound"] = max([a_ / b_ for a_, b_ in blog if b_ > 0] + [0.0])
        Lf = jet.gen(sparse=True)
        out["dt_normL_final"] = float(dt * np.linalg.norm(Lf.toarray(), 2))
    return out


def part_D1():
    res = {}
    for K in (2, 4):
        S = setup(K)
        res[f"K{K}"] = {"static": {M: run_case(S, "none", 0.0, A0=shell(M)) for M in range(7)},
                        "adaptive": {rule: {m: run_case(S, rule, TOL0 / 2 ** m) for m in range(6)} for rule in ("a", "b")}}
    return res


def part_D2():
    res = {}
    for K in (2, 4):
        S = setup(K)
        res[f"K{K}"] = {str(dt): {"a": run_case(S, "a", TOL0, dt=dt, bound=True), "c": run_case(S, "c", TOL0, dt=dt),
                                  "a_rate": run_case(S, "a", 0.25 * dt, dt=dt)}
                        for dt in (0.025, 0.05, 0.1, 0.2)}
    return res


def part_D345():
    res = {"D3": {}, "D4": {}, "D5": {}}
    for K in (2, 4):
        S = setup(K)
        tol = TOL0 / 4
        res["D3"][f"K{K}"] = {"with_removal_tol10": run_case(S, "b", tol, remove=tol / 10),
                              "with_removal_tol1": run_case(S, "b", tol, remove=tol),
                              "with_removal_x10": run_case(S, "b", tol, remove=10 * tol), "without": run_case(S, "b", tol)}
        for lam in (0.05, 0.25, 0.5, 1.0):
            S = setup(K, lam=lam)
            res["D4"][f"K{K}_lam{lam}"] = {m: run_case(S, "b", TOL0 / 2 ** m) for m in (0, 3, 5)}
    for name, kw in (("narrow_w0.25", dict(w=0.25, dk=0.4)), ("strong_kappa3", dict(kappa=3.0, dk=0.15))):
        S = setup(2, **kw)
        res["D5"][name] = {m: run_case(S, "b", TOL0 / 2 ** m) for m in (0, 3, 5)}
    return res


def part_D6():
    res = {}
    for K in (2, 4):
        S = setup(K, rot=True)
        res[f"K{K}"] = {rule: {m: run_case(S, rule, TOL0 / 2 ** m) for m in range(6)} for rule in ("a", "b")}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--part", choices=["D1", "D2", "D345", "D6"], required=True)
    a = ap.parse_args()
    t0 = time.time()
    res = {"D1": part_D1, "D2": part_D2, "D345": part_D345, "D6": part_D6}[a.part]()
    out = {"part": a.part, "results": res, "seconds": round(time.time() - t0, 2), "python": platform.python_version(),
           "numpy": np.__version__}
    Path(a.run_dir, f"g09m_MD_{a.part}.json").write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"part": a.part, "seconds": out["seconds"]}))


if __name__ == "__main__":
    main()
