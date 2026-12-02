#!/usr/bin/env python3
"""G09-N track N1 (FRH) on the 3-D streaming toy.  Parts:
  check  F0(a) generator vs u_form, F0(b) frozen-R columns vs the exact per-k exponential (Amendment 2)
  seg    one chained segment:  --scheme wave|frh|trans --dt DT [--eps E] --target N --save-at NT [--resume CKPT]
  eval   gates F0-F4 from finished chains:  --runs-root DIR --chains JSON (role -> run id of the last segment)
Usage: g09n_FRH.py RUN_DIR --part check|seg|eval [...]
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

from hgcp.g09g_sector import u_form  # noqa: E402
from hgcp.g09n_frh import (GRID, GRID_ODD, INIT, Propagator, Toy, bvec, edge_fractions, fvecs,  # noqa: E402
                           generator_matrices, observables)

ACC_KEYS = ("bound", "imag", "nsteps", "col_trans", "col_total", "mass_trans", "mass_total", "t_force", "t_total")


def check():
    out = {}
    R = np.linspace(-6.0, 6.0, 16)
    gm = generator_matrices(R)
    b = bvec(R)
    fx, fy = fvecs(R)
    d = 0.0
    for i in range(len(R)):
        Om, G = u_form(b[i], [fx[i], fy[i]], [0.0, 0.0], [0.0, 0.0])
        d = max(d, np.abs(Om - gm[i][0]).max(), np.abs(G[0] - gm[i][1]).max(), np.abs(G[1] - gm[i][2]).max())
    out["generator_max_diff"] = float(d)
    T = 2.0
    cols = {}
    for Rc in (0.0, -1.5):
        toy = Toy(R=[Rc])
        q = INIT
        g = (np.exp(-(toy.Px[:, None] - q["P0"]) ** 2 / (2 * q["sP"] ** 2))
             * np.exp(-(toy.Py[None, :] - q["Py0"]) ** 2 / (2 * q["sPy"] ** 2)))
        u0 = np.stack([g, 0 * g, 0 * g, g])[:, None]
        Om, G = u_form(toy.b[0], [fvecs(toy.R)[0][0], fvecs(toy.R)[1][0]], [0.0, 0.0], [0.0, 0.0])
        KX, KY = np.meshgrid(toy.kx, toy.ky, indexing="ij")
        Hk = -1j * Om[None] + KX.ravel()[:, None, None] * G[0][None] + KY.ravel()[:, None, None] * G[1][None]
        lam, V = np.linalg.eigh(Hk)
        uh0 = np.fft.fft2(u0[:, 0], axes=(1, 2)).reshape(4, -1).T
        c = np.einsum("kba,kb->ka", V.conj(), uh0)
        uhT = np.einsum("kab,kb->ka", V, np.exp(1j * T * lam) * c)
        ex = np.real(np.fft.ifft2(uhT.T.reshape(4, *g.shape), axes=(1, 2)))
        errs = {}
        for dt in (0.05, 0.025, 0.0125):
            pr = Propagator(toy, dt, "wave", M=np.inf)
            v, n = pr.advance(pr.start(u0), int(round(T / dt)), 0)
            uT = pr.physical(v)[:, 0]
            errs[dt] = float(np.sqrt(np.sum((uT - ex) ** 2) / np.sum(ex ** 2)))
        cols[str(Rc)] = {"err": errs, "ratio_1": errs[0.05] / errs[0.025], "ratio_2": errs[0.025] / errs[0.0125]}
    out["frozen_R"] = cols
    out["gates"] = {"F0a_generator": out["generator_max_diff"] <= 1e-14,
                    "F0b_frozen_R_order": all(3 <= cols[k][r] <= 5 for k in cols for r in ("ratio_1", "ratio_2"))}
    return out


def seg(a, run_dir):
    toy = Toy(grid=GRID_ODD if a.grid == "odd" else GRID)
    pr = Propagator(toy, a.dt, a.scheme, eps=a.eps, bound=a.scheme != "wave")
    every = int(round(0.5 / a.dt))
    if a.resume:
        ck = np.load(a.resume, allow_pickle=False)
        v, n = ck["v"], int(ck["n"])
        meta = json.loads(str(ck["meta"]))
        assert (meta["scheme"], meta["dt"], meta["eps"], meta.get("grid", "even")) == (a.scheme, a.dt, a.eps, a.grid), \
            "chain mismatch"
        pr.acc.update(meta["acc"])
        recs, snapT = meta["records"], meta.get("snapT")
    else:
        u0 = toy.initial()
        o = observables(toy, u0)
        recs = [{"n": 0, **{k: o[k] for k in ("pop1", "pop2", "trace", "norm")}}]
        v, n, snapT = pr.start(u0), 0, None

    def record(m, u):
        nonlocal snapT
        o = observables(toy, u)
        recs.append({"n": m, **{k: o[k] for k in ("pop1", "pop2", "trace", "norm")}})
        if m == a.save_at:
            np.save(Path(run_dir, "uT.npy"), u)
            snapT = {"n": m, "acc": {k: pr.acc[k] for k in ACC_KEYS}, "py1": o["py1"].tolist(),
                     "py2": o["py2"].tolist(), **edge_fractions(toy, u)}

    t0 = time.time()
    v, n = pr.advance(v, a.target, n, wall=a.wall, every=every, record=record)
    meta = {"scheme": a.scheme, "dt": a.dt, "eps": a.eps, "grid": a.grid, "n": n, "target": a.target, "save_at": a.save_at,
            "acc": {k: pr.acc[k] for k in ACC_KEYS}, "records": recs, "snapT": snapT,
            "n_trans_cols": int(pr.trans.sum()), "n_cols": len(pr.trans)}
    np.savez(Path(run_dir, "ckpt.npz"), v=v, n=n, meta=json.dumps(meta))
    return {"scheme": a.scheme, "dt": a.dt, "eps": a.eps, "n": n, "target": a.target, "done": n >= a.target,
            "seconds": round(time.time() - t0, 2), "imag_max": pr.acc["imag"], "bound": pr.acc["bound"],
            "n_trans_cols": int(pr.trans.sum())}


def evaluate(a):
    root = Path(a.runs_root)
    ch = json.loads(a.chains)

    def load(role):
        d = root / ch[role]
        meta = json.loads(str(np.load(d / "ckpt.npz")["meta"]))
        return meta

    def uT(role):
        return np.load(root / ch[role + "_T"] / "uT.npy")

    rel = lambda x, y: float(np.sqrt(np.sum((x - y) ** 2) / np.sum(y ** 2)))
    out = {}
    w05, w025, w0125 = uT("wave_005"), uT("wave_0025"), uT("wave_00125")
    d1, d2 = float(np.sqrt(np.sum((w05 - w025) ** 2))), float(np.sqrt(np.sum((w025 - w0125) ** 2)))
    ref_meta = load("wave_00125")
    out["F0"] = {"diff_005_0025": d1 / np.sqrt(np.sum(w0125 ** 2)), "diff_0025_00125": d2 / np.sqrt(np.sum(w0125 ** 2)),
                 "ratio": d1 / d2, "richardson_ref_error": d2 / 3 / float(np.sqrt(np.sum(w0125 ** 2))),
                 "edge_P": ref_meta["snapT"]["P_strip"], "edge_R": ref_meta["snapT"]["R_strip"]}
    out["F0"]["pass"] = 3 <= out["F0"]["ratio"] <= 5 and out["F0"]["edge_P"] <= 1e-6
    f1 = {}
    for role in ("wave_005", "frh_1e-2_005"):
        m = load(role)
        r = {x["n"]: x for x in m["records"]}
        n0, nT, n4 = 0, m["save_at"], m["target"]
        f1[role] = {"n_reached": m["n"], "imag_max": m["acc"]["imag"],
                    "norm_drift_T": abs(r[nT]["norm"] / r[n0]["norm"] - 1),
                    "norm_drift_4T": abs(r[n4]["norm"] / r[n0]["norm"] - 1) if n4 in r else None,
                    "trace_drift_T": abs(r[nT]["trace"] / r[n0]["trace"] - 1),
                    "trace_drift_4T": abs(r[n4]["trace"] / r[n0]["trace"] - 1) if n4 in r else None}
    for role in ("wave_005_odd", "frh_1e-2_005_odd"):
        if role in ch:
            m = load(role)
            r = {x["n"]: x for x in m["records"]}
            f1[role] = {"n_reached": m["n"], "imag_max": m["acc"]["imag"], "diagnostic_no_gate": True,
                        "norm_drift_max": max(abs(x["norm"] / r[0]["norm"] - 1) for x in m["records"]),
                        "trace_drift_max": max(abs(x["trace"] / r[0]["trace"] - 1) for x in m["records"])}
    for role in ("wave_005", "frh_1e-2_005"):
        m = load(role)
        f1[role]["norm_drift_series"] = [[x["n"], abs(x["norm"] / m["records"][0]["norm"] - 1)] for x in m["records"]]
        u = uT(role)
        F = np.fft.fft(u, axis=1)
        e = np.sum(np.abs(F) ** 2, axis=(0, 2, 3))
        f1[role]["R_nyquist_energy_T"] = float(e[u.shape[1] // 2] / e.sum())
    out["F1"] = f1
    out["F1"]["pass"] = all(v["norm_drift_4T"] is not None and max(v["norm_drift_T"], v["norm_drift_4T"],
                            v["trace_drift_T"], v["trace_drift_4T"], v["imag_max"]) <= 1e-12
                            for k, v in f1.items() if not k.endswith("_odd"))
    f2 = {}
    for eps in ("1e-1", "1e-2", "1e-3", "1e-4", "trans"):
        role = "frh_" + eps + "_005" if eps != "trans" else "trans_005"
        m = load(role)
        u = uT(role)
        acc = m["snapT"]["acc"]
        e = rel(u, w05)
        bnd = acc["bound"] / float(np.sqrt(np.sum(w05 ** 2)))
        f2[eps] = {"e": e, "bound_rel": bnd, "tightness": e / bnd if bnd > 0 else None,
                   "col_trans_frac": acc["col_trans"] / acc["col_total"],
                   "mass_trans_frac": acc["mass_trans"] / acc["mass_total"], "t_force_per_step": acc["t_force"] / acc["nsteps"]}
    out["F2"] = f2
    es = [f2[k]["e"] for k in ("1e-1", "1e-2", "1e-3", "1e-4")]
    out["F2"]["pass"] = (all(es[i] >= es[i + 1] for i in range(3)) and f2["1e-3"]["e"] <= 1e-3
                         and all(f2[k]["bound_rel"] >= f2[k]["e"] for k in ("1e-1", "1e-2", "1e-3", "1e-4", "trans"))
                         and f2["trans"]["e"] >= 0.05)
    tw = load("wave_005")["snapT"]["acc"]
    out["F3"] = {"col_trans_frac_1e-3": f2["1e-3"]["col_trans_frac"], "mass_trans_frac_1e-3": f2["1e-3"]["mass_trans_frac"],
                 "force_time_ratio_1e-3": f2["1e-3"]["t_force_per_step"] / (tw["t_force"] / tw["nsteps"])}
    out["F3"]["pass"] = out["F3"]["col_trans_frac_1e-3"] >= 0.5
    mr, mf, mc = load("wave_00125"), load("frh_1e-3_00125"), load("frh_1e-3_005")
    t_of = lambda m: {round(x["n"] * m["dt"], 6): x["pop1"] for x in m["records"]}
    pr_, pf, pc = t_of(mr), t_of(mf), t_of(mc)
    ts = sorted(t for t in pr_ if t > 0)
    out["F4"] = {"pop1_maxdev": max(abs(pf[t] - pr_[t]) for t in ts),
                 "py_L1": float(sum(np.sum(np.abs(np.array(mf["snapT"][k]) - np.array(mr["snapT"][k]))) for k in ("py1", "py2"))
                                * Toy().dPy),
                 "pop1_maxdev_dt005_nogate": max(abs(pc[t] - pr_[t]) for t in ts),
                 "pop1_ref_T": pr_[ts[-1]]}
    out["F4"]["pass"] = out["F4"]["pop1_maxdev"] <= 1e-3 and out["F4"]["py_L1"] <= 1e-3
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--part", choices=["check", "seg", "eval"], required=True)
    ap.add_argument("--scheme", choices=["wave", "frh", "trans"])
    ap.add_argument("--dt", type=float)
    ap.add_argument("--eps", type=float, default=0.0)
    ap.add_argument("--target", type=int)
    ap.add_argument("--save-at", type=int, dest="save_at")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--wall", type=float, default=90.0)
    ap.add_argument("--grid", choices=["even", "odd"], default="even")
    ap.add_argument("--runs-root", dest="runs_root")
    ap.add_argument("--chains")
    a = ap.parse_args()
    t0 = time.time()
    res = check() if a.part == "check" else seg(a, a.run_dir) if a.part == "seg" else evaluate(a)
    res.update({"part": a.part, "seconds_total": round(time.time() - t0, 2), "python": platform.python_version(),
                "numpy": np.__version__})
    Path(a.run_dir, f"g09n_FRH_{a.part}.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in res if k in ("gates", "n", "done", "seconds", "imag_max")} or res, default=float)[:600])


if __name__ == "__main__":
    main()
