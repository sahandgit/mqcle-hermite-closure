"""Analysis of REV4-CI-DENSE part 2 (rev4_ci_cond.py): conditional-line PF-CCT (A6 estimator of clcct_cli.py stage A: PF-PBME mean
from the 10^6 PF trajectories, here the REV4 dense run, plus the cross-fitted control-variate line correction) at t = 418, 440, 462,
484 from units CL_b00..05.  Checks: draws identical to the registered A6 units; per-line corrections at t = 440 against the registered
lines of the same draws; the 6-unit estimate at 440 against the registered 12-unit estimate.
Usage: python rev4_ci_cond_analysis.py <lines_dir> <evidence_root> <out_dir>"""
import sys, os, json, glob, hashlib
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reviewer_pipeline import clcct
OBS, EPS, Z = ("p2", "re", "im"), 0.005, 1.959963984540054


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def cat(e, s, u): return "A" if abs(e) + Z * s + u <= EPS else ("B" if abs(e) - Z * s - u > EPS else "U")


def main(ld, ev, out):
    prov = {}; files = sorted(glob.glob(os.path.join(ld, "CL_b*_d*_k*.json"))); assert len(files) == 96, len(files)
    L = [json.load(open(f)) for f in files]; T = L[0]["T"]; nT = len(T)
    for f in files: prov[os.path.basename(f)] = sha(f)
    F = np.zeros((6, 4, 4, nT, 3)); F0 = np.zeros_like(F); Ymine = {}
    for d in L:
        F[d["unit"], d["draw"], d["phase"]] = d["F"]; F0[d["unit"], d["draw"], d["phase"]] = d["F0"]
        if d["phase"] == 0: Ymine[(d["unit"], d["draw"])] = d["Y"]
    # registered A6 units of the same draws
    chk = {"draws_identical": True, "line_max_abs_dF_440": 0.0}
    for b in range(6):
        reg = json.load(open(os.path.join(ev, f"G13_2DCI_A6/units/CL_b{b:02d}.json"))); z = np.load(os.path.join(ev, f"G13_2DCI_A6/units/CL_b{b:02d}.npz"))
        prov[f"A6/CL_b{b:02d}.npz"] = sha(os.path.join(ev, f"G13_2DCI_A6/units/CL_b{b:02d}.npz"))
        for i in range(4):
            chk["draws_identical"] &= bool(np.allclose(Ymine[(b, i)], reg["Y"][i], rtol=0, atol=1e-14))
        jr = list(z["times"]).index(440.0); jm = T.index(440.0)
        chk["line_max_abs_dF_440"] = max(chk["line_max_abs_dF_440"], float(np.max(np.abs(F[b, :, :, jm] - z["F"][:, :, jr]))))
    G = F.mean(2).reshape(24, nT, 3); G0 = F0.mean(2).reshape(24, nT, 3); folds = np.repeat(np.arange(6) % 2, 4)
    dn = pd.read_csv(os.path.join(ev, "REV4_CI_DENSE/table_rev4_ci_dense.csv")); prov["REV4_CI_DENSE/table_rev4_ci_dense.csv"] = sha(os.path.join(ev, "REV4_CI_DENSE/table_rev4_ci_dense.csv"))
    qq = pd.read_csv(os.path.join(ev, "G13_2DCI_A5_1/table_qcle_vs_qm_saved_grid.csv"))
    reg = pd.read_csv(os.path.join(ev, "G13_2DCI_A6/table_clcct.csv")); prov["G13_2DCI_A6/table_clcct.csv"] = sha(os.path.join(ev, "G13_2DCI_A6/table_clcct.csv"))
    rows = []
    for j, t in enumerate(T):
        for o, name in enumerate(OBS):
            pfr = dn[(dn.method == "PF-PBME") & (dn.obs == name) & (np.abs(dn.t - t) < 1e-9)]; mu0, se0 = float(pfr.value.iloc[0]), float(pfr.se.iloc[0])
            cm, cs, bs = clcct.crossfit_cv(G[:, j, o], G0[:, j, o], mu0, se0, folds); b = float(np.mean(bs))
            res = G[:, j, o] - b * (G0[:, j, o] - mu0); tot = mu0 + cm; tse = float(np.sqrt(res.var(ddof=1) / res.size + (1 + b) ** 2 * se0 ** 2))
            q = qq[(qq.obs == name) & (np.abs(qq.t - t) < 1e-9)]; qc, uq = float(q.qcle_448.iloc[0]), float(q.u_qcle_448.iloc[0]); e = tot - qc
            r = {"method": "PF-CCT (A6)", "obs": name, "t": float(t), "value": tot, "se": tse, "neff": None, "qcle": qc, "u_qcle": uq,
                 "e_qcle": e, "cat": cat(e, tse, uq), "n_draws": 24, "cv_b": b}
            if abs(t - 440.0) < 1e-9:
                g = reg[(reg.obs == name) & (np.abs(reg.t - 440.0) < 1e-9)]
                r["z_vs_registered_440"] = float(abs(tot - g.pfcct_a6.iloc[0]) / np.hypot(tse, g.pfcct_a6_se.iloc[0]))
            rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "table_rev4_ci_cond.csv"), index=False)
    z440 = float(df.z_vs_registered_440.max())
    res = {"T": T, "checks": dict(chk, max_z_vs_registered_440=z440), "inputs_sha256": prov}
    json.dump(res, open(os.path.join(out, "results_rev4_ci_cond.json"), "w"), indent=1)
    return res, df


if __name__ == "__main__":
    res, df = main(*sys.argv[1:4]); print(json.dumps(res["checks"], indent=1))
    print(df[["obs", "t", "value", "se", "e_qcle", "cat"]].to_string())
