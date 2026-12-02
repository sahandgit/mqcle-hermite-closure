r"""G09-K Stage K5 gate: aggregate the K5 Monte Carlo runs and evaluate the pre-registered usable-source criterion.
Definitions: S20261114-04_RUNBOOK.md (K5 and Amendment 2).  Every input run is accepted only if the SHA-256 of each of
its output files equals the value recorded in that run's manifest.json.

Usage: g09k_K5_gate.py RUN_DIR --src SOURCE_ROOT --runs RUN [RUN ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from g09k_K34 import Setup  # noqa: E402
from hgcp.g09k_hcdc import mode_factorial, moments_wick  # noqa: E402

NB = 20
N_LIST = (1000, 10000, 100000)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--src", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    out_dir = Path(a.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    S = Setup(a.src)
    # ---- load runs, verify hashes
    data = {N: {"batches": {}, "MH": {}, "SE": {}} for N in N_LIST}
    provenance = []
    meta = None
    for rd in a.runs:
        rd = Path(rd)
        man = json.loads((rd / "manifest.json").read_text())
        if man.get("state") != "DONE" or man.get("exit_code") != 0:
            raise SystemExit(f"run {rd.name} not DONE/0")
        for fn, h in man["outputs"].items():
            if sha(rd / fn) != h:
                raise SystemExit(f"hash mismatch {rd.name}/{fn}")
        js = [p for p in rd.glob("g09k_K5_N*.json")]
        nz = [p for p in rd.glob("g09k_K5_N*.npz")]
        if len(js) != 1 or len(nz) != 1:
            raise SystemExit(f"run {rd.name}: expected one json and one npz")
        d = json.loads(js[0].read_text())
        z = np.load(nz[0])
        N = d["N"]
        provenance.append({"run": rd.name, "N": N, "b0": d["b0"], "b1": d["b1"], "json_sha256": sha(js[0]),
                           "npz_sha256": sha(nz[0]), "wall_seconds": man["wall_seconds"],
                           "peak_child_rss_mb": man["peak_child_rss_mb"], "host": man["host"]["hostname"]})
        if meta is None:
            meta = {"s_nodes": z["s_nodes"], "gl_weights": z["gl_weights"], "k_set": z["k_set"], "t_set": z["t_set"],
                    "modes": [tuple(m) for m in d["modes"]]}
        else:
            for key in ("s_nodes", "gl_weights", "k_set", "t_set"):
                if not np.array_equal(meta[key], z[key]):
                    raise SystemExit(f"grid mismatch in {rd.name}: {key}")
        MHr = z["m_hat"]
        SEr = z["se"]
        for ib, rec in enumerate(d["batches"]):
            b = rec["batch"]
            if b in data[N]["batches"]:
                raise SystemExit(f"duplicate batch N={N} b={b}")
            data[N]["batches"][b] = rec
            data[N]["MH"][b] = MHr[ib]
            data[N]["SE"][b] = SEr[ib]
    for N in N_LIST:
        if sorted(data[N]["batches"]) != list(range(NB)):
            raise SystemExit(f"N={N}: batches {sorted(data[N]['batches'])}")
    s_all, k_set, t_set, modes = meta["s_nodes"], meta["k_set"], meta["t_set"], meta["modes"]
    nK, nS, nM, nT = len(k_set), len(s_all), len(modes), len(t_set)
    ngl = meta["gl_weights"].shape[1]
    zero_idx = nT * ngl + nT
    Wd = np.array([float(mode_factorial(n)) for n in modes])
    EX = np.empty((nK, nS, nM), complex)
    for ik, kk in enumerate(k_set):
        EX[ik] = moments_wick(np.repeat(kk[None], nS, 0), s_all, list(modes), sigma=1.0)
    res = {"spec": "G09-K K5 gate", "host": platform.node(), "numpy": np.__version__, "inputs": provenance}
    # ---- (i) unbiasedness: within-batch z-scores (gate) and batch-scatter z-scores (diagnostic)
    crit_i = {}
    for N in N_LIST:
        exc, cnt, zmax, exc_rep = 0, 0, 0.0, 0
        for b in range(NB):
            M, E = data[N]["MH"][b], data[N]["SE"][b].astype(float)
            zr = (M.real - EX.real) / E[..., 0]
            zi = (M.imag - EX.imag) / E[..., 1]
            exc += int(np.sum(np.abs(zr) > 3) + np.sum(np.abs(zi) > 3))
            cnt += zr.size + zi.size
            zmax = max(zmax, float(np.abs(zr).max()), float(np.abs(zi).max()))
            exc_rep += data[N]["batches"][b]["z_exceed3"]
        Mb = np.stack([data[N]["MH"][b] for b in range(NB)])
        mbar = Mb.mean(0)
        se_r = Mb.real.std(0, ddof=1) / np.sqrt(NB)
        se_i = Mb.imag.std(0, ddof=1) / np.sqrt(NB)
        zr = (mbar.real - EX.real) / se_r
        zi = (mbar.imag - EX.imag) / se_i
        crit_i[str(N)] = {"exceed": exc, "count": cnt, "fraction": exc / cnt, "max_abs_z": zmax,
                          "exceed_reported_by_runs": exc_rep, "pass": exc / cnt <= 0.01,
                          "diag_batch_scatter_fraction": float((np.sum(np.abs(zr) > 3) + np.sum(np.abs(zi) > 3))
                                                               / (zr.size + zi.size)),
                          "diag_batch_scatter_expected_t19": 0.0074}
    res["crit_i"] = crit_i
    # ---- (ii) RMS-error slopes
    e_mom, e_read = {}, {}
    norm2 = float(np.sum(Wd * np.abs(EX) ** 2))
    for N in N_LIST:
        e_mom[N] = float(np.sqrt(np.mean([np.sum(Wd * np.abs(data[N]["MH"][b] - EX) ** 2) for b in range(NB)]) / norm2))
        e_read[N] = float(np.sqrt(np.mean([r["hcdc_DG"] ** 2 for b in range(NB) for r in data[N]["batches"][b]["rows"]])))
    lN = np.log10(np.array(N_LIST, float))
    sl_m = float(np.polyfit(lN, np.log10([e_mom[N] for N in N_LIST]), 1)[0])
    sl_r = float(np.polyfit(lN, np.log10([e_read[N] for N in N_LIST]), 1)[0])
    res["crit_ii"] = {"e_mom": {str(N): e_mom[N] for N in N_LIST}, "e_read": {str(N): e_read[N] for N in N_LIST},
                      "slope_mom": sl_m, "slope_read": sl_r,
                      "pass": bool(-0.6 <= sl_m <= -0.4 and -0.6 <= sl_r <= -0.4)}
    per_t = {}
    for t in t_set:
        ee = [float(np.sqrt(np.mean([r["hcdc_DG"] ** 2 for b in range(NB) for r in data[N]["batches"][b]["rows"]
                                     if r["t"] == t]))) for N in N_LIST]
        per_t[str(float(t))] = {"e_read": ee, "slope": float(np.polyfit(lN, np.log10(ee), 1)[0])}
    res["crit_ii"]["diag_per_t"] = per_t
    # ---- (iii) HCDC vs PBME at N = 1e5
    N = 100000
    crit_iii, table = {}, []
    for t in t_set:
        rowsE = []
        for kk in k_set:
            sel = [r for b in range(NB) for r in data[N]["batches"][b]["rows"]
                   if r["t"] == t and np.allclose(r["k"], kk)]
            assert len(sel) == NB
            E = {key: float(np.sqrt(np.mean([r[key] ** 2 for r in sel])))
                 for key in ("hcdc_DG", "pbme_DG", "pbme_sym", "in_only_DG", "init_DG")}
            E["k"] = kk.tolist()
            E["t"] = float(t)
            rowsE.append(E)
            table.append(E)
        med = {key: float(np.median([e[key] for e in rowsE])) for key in ("hcdc_DG", "pbme_DG", "pbme_sym",
                                                                          "in_only_DG", "init_DG")}
        comp = min(med["pbme_DG"], med["pbme_sym"])
        crit_iii[str(float(t))] = {"median": med, "ratio_hcdc_over_pbme": med["hcdc_DG"] / comp,
                                   "pass": (med["hcdc_DG"] <= 0.2 * comp) if float(t) in (0.2, 0.5, 1.0) else None}
    res["crit_iii"] = crit_iii
    res["table_N1e5"] = table
    # ---- telescoping identity (implementation check)
    tel_W = max(data[N]["batches"][b]["telescoping_resid_W"] for N in N_LIST for b in range(NB))
    tel_D = max(data[N]["batches"][b]["telescoping_resid_DG"] for N in N_LIST for b in range(NB))
    dev_init = max(abs(r["hcdc_DG"] - r["init_DG"]) for N in N_LIST for b in range(NB)
                   for r in data[N]["batches"][b]["rows"])
    res["telescoping"] = {"max_resid_W": tel_W, "max_resid_DG": tel_D, "max_abs_hcdc_minus_init_err": dev_init,
                          "pass": bool(tel_W <= 1e-12 and tel_D <= 1e-12)}
    # ---- rare weights (N = 1e5 pooled) and source relative standard errors
    n_tot, S1, S2, S3, S4s, mx = 0, np.zeros(nM), np.zeros(nM), np.zeros(nM), np.zeros(nM), np.zeros(nM)
    for b in range(NB):
        hs = data[100000]["batches"][b]["hstats"]
        n_tot += 100000
        S1 += hs["sum1"]
        S2 += hs["sum2"]
        S3 += hs["sum3"]
        S4s += hs["sum4"]
        mx = np.maximum(mx, hs["maxabs"])
    mu = S1 / n_tot
    var = S2 / n_tot - mu ** 2
    kurt = (S4s / n_tot - 4 * mu * S3 / n_tot + 6 * mu ** 2 * S2 / n_tot - 3 * mu ** 4) / var ** 2
    rms = np.sqrt(S2 / n_tot)
    res["rare_weights_N1e5"] = [{"mode": list(modes[j]), "order": int(sum(modes[j])), "max_over_rms": float(mx[j] / rms[j]),
                                 "kurtosis": float(kurt[j]), "rms": float(rms[j])} for j in range(nM)]
    res["rare_weights_summary"] = {
        f"order{o}": {"max_over_rms_max": float(max(mx[j] / rms[j] for j in range(nM) if sum(modes[j]) == o)),
                      "kurtosis_max": float(max(kurt[j] for j in range(nM) if sum(modes[j]) == o)),
                      "kurtosis_median": float(np.median([kurt[j] for j in range(nM) if sum(modes[j]) == o]))}
        for o in (0, 2, 4)}
    gl_idx = np.arange(nT * ngl)
    src_se = {}
    for N in N_LIST:
        rel4, relin = [], []
        for ik, kk in enumerate(k_set):
            _, Sin, S4m = S.mats(kk)
            ex4 = EX[ik, gl_idx, 11:] @ S4m.T
            exin = EX[ik, gl_idx, :11] @ Sin.T
            er4 = np.stack([data[N]["MH"][b][ik, gl_idx, 11:] @ S4m.T - ex4 for b in range(NB)])
            erin = np.stack([data[N]["MH"][b][ik, gl_idx, :11] @ Sin.T - exin for b in range(NB)])
            n4 = np.sqrt(np.sum(S.Wd * np.abs(ex4) ** 2, axis=1))
            nin = np.sqrt(np.sum(S.Wd * np.abs(exin) ** 2, axis=1))
            rel4 += list(np.sqrt(np.mean(np.sum(S.Wd * np.abs(er4) ** 2, axis=2), axis=0)) / n4)
            relin += list(np.sqrt(np.mean(np.sum(S.Wd * np.abs(erin) ** 2, axis=2), axis=0)) / nin)
        src_se[str(N)] = {"order4_rel_se_median": float(np.median(rel4)), "order4_rel_se_max": float(np.max(rel4)),
                          "in_rel_se_median": float(np.median(relin)), "in_rel_se_max": float(np.max(relin))}
    res["source_rel_se"] = src_se
    res["K5_PASS"] = bool(all(v["pass"] for v in crit_i.values()) and res["crit_ii"]["pass"]
                          and all(v["pass"] for v in crit_iii.values() if v["pass"] is not None)
                          and res["telescoping"]["pass"])
    res["elapsed_s"] = time.perf_counter() - t0
    (out_dir / "g09k_K5_gate.json").write_text(json.dumps(res))
    summ = {"K5_PASS": res["K5_PASS"], "crit_i": {N: (v["fraction"], v["pass"]) for N, v in crit_i.items()},
            "crit_ii": (sl_m, sl_r, res["crit_ii"]["pass"]),
            "crit_iii": {t: (v["ratio_hcdc_over_pbme"], v["pass"]) for t, v in crit_iii.items()},
            "telescoping": res["telescoping"], "elapsed_s": res["elapsed_s"]}
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
