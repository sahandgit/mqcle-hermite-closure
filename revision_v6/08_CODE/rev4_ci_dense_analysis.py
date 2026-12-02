"""Analysis of REV4-CI-DENSE (see rev4_ci_dense.py): PF-PBME and PF-CCT (A4 estimator: PF-PBME mean over the 10^6 PF trajectories
plus the mean orbit correction over the 1000 quarter-turn orbits; Kish size of the orbit corrections) at the dense output times,
the reproduction check against the registered A4 values at shared times, and categories against the extended QCLE reference R_448.
Usage: python rev4_ci_dense_analysis.py <units_dir> <evidence_root> <out_dir> [--partial]"""
import sys, os, json, hashlib
import numpy as np, pandas as pd
EOBS, QOBS, EPS, NEFF_MIN = ("p2", "re", "im", "up"), ("p2", "re", "im"), 0.005, 20.0


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def kish(c): c2 = np.asarray(c) ** 2; return c2.sum(-1) ** 2 / np.maximum((c2 ** 2).sum(-1), 1e-300)
def orbit_means(a, nodes=4): *lead, c = a.shape; return a.reshape(*lead, nodes, c // nodes).mean(-2)
def cat(e, s, u):
    if abs(e) + 1.96 * s + u <= EPS: return "A"
    if abs(e) - 1.96 * s - u > EPS: return "B"
    return "U"


def main(units, ev, out, partial=False):
    os.makedirs(out, exist_ok=True); prov = {}
    pfu = [os.path.join(units, f"PF_b{i:02d}.npz") for i in range(10)]; pqu = [os.path.join(units, f"PQ_b{i:02d}.npz") for i in range(40)]
    if partial: pqu = [f for f in pqu if os.path.exists(f)]
    assert all(os.path.exists(f) for f in pfu + pqu) and (partial or len(pqu) == 40)
    for f in pfu + pqu: prov[os.path.relpath(f, units)] = sha(f)
    # PF-PBME: pooled mean and variance over batches (Chan et al.)
    n = 0; m = None; M2 = None
    for f in pfu:
        d = np.load(f); nb = int(d["n"]); mb = d["mean"]; M2b = d["M2"]; tPF = d["t"]
        if n == 0: n, m, M2 = nb, mb, M2b; continue
        dl = mb - m; nn = n + nb; m = m + dl * nb / nn; M2 = M2 + M2b + dl ** 2 * n * nb / nn; n = nn
    se = np.sqrt(M2 / (n - 1) / n)
    PF = {o: (m[:, j], se[:, j]) for j, o in enumerate(EOBS)}
    q = [np.load(f) for f in pqu]; tPQ = q[0]["t"]
    cg = np.concatenate([orbit_means(a["dO"]) for a in q], -1); nB = cg.shape[-1]
    iPF = [int(np.argmin(np.abs(tPF - t))) for t in tPQ]; assert np.allclose(tPF[iPF], tPQ)
    CCT = {}
    for j, o in enumerate(QOBS):
        sc = cg[:, j].std(-1, ddof=1) / np.sqrt(nB)
        CCT[o] = (PF[o][0][iPF] + cg[:, j].mean(-1), np.sqrt(PF[o][1][iPF] ** 2 + sc ** 2), kish(cg[:, j]), sc)
    # reproduction check against the registered A4 table
    a4f = os.path.join(ev, "REV1/A4/table_g13ci_A4.csv"); prov["REV1/A4/table_g13ci_A4.csv"] = sha(a4f); a4 = pd.read_csv(a4f)
    rep = {"PF-PBME": {"n": 0, "max_abs_dvalue": 0.0, "max_rel_dse": 0.0}, "PF-CCT": {"n": 0, "max_abs_dvalue": 0.0, "max_rel_dse": 0.0, "max_rel_dneff": 0.0}}
    for o in QOBS:
        for k, t in enumerate(tPF):
            r = a4[(a4.method == "PF-PBME") & (a4.obs == o) & (np.abs(a4.t - t) < 1e-9)]
            if len(r):
                rr = rep["PF-PBME"]; rr["n"] += 1; rr["max_abs_dvalue"] = max(rr["max_abs_dvalue"], abs(float(r.value.iloc[0]) - PF[o][0][k]))
                rr["max_rel_dse"] = max(rr["max_rel_dse"], abs(float(r.se.iloc[0]) - PF[o][1][k]) / float(r.se.iloc[0]))
        for k, t in enumerate(tPQ):
            r = a4[(a4.method == "PF-CCT") & (a4.obs == o) & (np.abs(a4.t - t) < 1e-9)]
            if len(r):
                rr = rep["PF-CCT"]; rr["n"] += 1; rr["max_abs_dvalue"] = max(rr["max_abs_dvalue"], abs(float(r.value.iloc[0]) - CCT[o][0][k]))
                rr["max_rel_dse"] = max(rr["max_rel_dse"], abs(float(r.se.iloc[0]) - CCT[o][1][k]) / float(r.se.iloc[0]))
                rr["max_rel_dneff"] = max(rr["max_rel_dneff"], abs(float(r.neff.iloc[0]) - CCT[o][2][k]) / float(r.neff.iloc[0]))
    # extended QCLE reference R_448 (saved grid, every 11 time units)
    qqf = os.path.join(ev, "G13_2DCI_A5_1/table_qcle_vs_qm_saved_grid.csv"); prov["G13_2DCI_A5_1/table_qcle_vs_qm_saved_grid.csv"] = sha(qqf)
    qq = pd.read_csv(qqf); rows = []
    for o in QOBS:
        Q = qq[qq.obs == o]
        for meth, tt, val, s_, ne in (("PF-PBME", tPF, PF[o][0], PF[o][1], None), ("PF-CCT", tPQ, CCT[o][0], CCT[o][1], CCT[o][2])):
            for k, t in enumerate(tt):
                r = Q[np.abs(Q.t - t) < 1e-9]
                if not len(r): continue
                qc, uq = float(r.qcle_448.iloc[0]), float(r.u_qcle_448.iloc[0]); e = float(val[k]) - qc
                x = ne is not None and ne[k] < NEFF_MIN
                rows.append({"method": meth, "obs": o, "t": float(t), "value": float(val[k]), "se": float(s_[k]),
                             "neff": None if ne is None else float(ne[k]), "qcle": qc, "u_qcle": uq, "e_qcle": e,
                             "cat": "X" if x else cat(e, float(s_[k]), uq), "qm": float(r.qm.iloc[0])})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "table_rev4_ci_dense.csv"), index=False)
    res = {"n_PF_trajectories": int(n), "n_orbits": int(nB), "t_PF": tPF.tolist(), "t_PQ": tPQ.tolist(), "reproduction_vs_A4": rep,
           "inputs_sha256": prov, "partial": bool(partial)}
    json.dump(res, open(os.path.join(out, "results_rev4_ci_dense.json"), "w"), indent=1)
    return res, df


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    res, df = main(a[0], a[1], a[2], partial="--partial" in sys.argv)
    print(json.dumps(res["reproduction_vs_A4"], indent=1)); print(res["n_PF_trajectories"], res["n_orbits"])
    d = df[(df.method == "PF-CCT") & (df.obs == "p2")][["t", "value", "se", "neff", "e_qcle", "cat"]]; print(d.to_string())
