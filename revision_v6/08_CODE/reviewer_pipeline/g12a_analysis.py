"""G12-A (S20261116-03) analysis: B, C, D, E, F, G and the predeclared decision.  Reads units only; writes
13_PIPELINE_RESULTS/g12a/{results.json, g12a_gate_summary.json}.  All tests are post-registered (runbook S20261116-03)."""
import json, glob
from pathlib import Path
import numpy as np
from .util import load_unit, atomic_json, TullyReference
from .tully import NAMES, times_for
OBS3 = ["p2", "re_c12", "im_c12"]; EPS = (2.5e-3, 5e-3, 1e-2); EPS0 = 5e-3; NB = 10000; NB_FINAL = 200000   # Dv4
def raw11(raw, P0):
    r = json.loads((Path(raw) / f"11_pbme_projected_P{P0}.json").read_text())["results"]; t = np.array(r["times"])
    g = lambda t0: int(np.argmin(abs(t - t0)))
    return r, g
def provenance(raw):
    """F: 07 (grid; pipeline reference) vs 07g (Gauss-Hermite; manuscript ghPop values) and 07 focused PBME vs 11 projected PBME."""
    import h5py
    out = {}
    for P0 in (30, 40):
        g7 = json.loads((Path(raw) / f"07g_gh_coefficient_propagation_P{P0}.json").read_text())["results"]
        hist = {round(float(e["t"]), 6): e for e in g7["history"]}
        with h5py.File(Path(raw) / f"07_coefficient_propagation_P{P0}.h5", "r") as f:
            qt = f["coef_t"][:]; q = {"p2": f["coef_populations"][:, 1], "re_c12": f["coef_coherence_re"][:], "im_c12": f["coef_coherence_im"][:]}
            fp = f["pbme_populations"][:, 1] if "pbme_populations" in f else None
            st = f["se_t"][:]; sq = {"p2": f["se_populations"][:, 1], "re_c12": f["se_coherence_re"][:], "im_c12": f["se_coherence_im"][:]}
        r11, gi = raw11(raw, P0)
        for t in times_for(P0):
            i = int(np.argmin(abs(qt - t))); e = hist[round(t, 6)]; gv = {"p2": e["populations"][1], "re_c12": e["coherence_re"], "im_c12": e["coherence_im"]}
            out[f"P{P0}|{t:g}"] = {o: {"q07": float(q[o][i]), "q07g": float(gv[o]), "diff": float(q[o][i] - gv[o]), "u_Q": max(abs(float(q[o][i] - gv[o])), 1e-6)} for o in OBS3}
            out[f"P{P0}|{t:g}"]["t_match"] = [float(qt[i]), float(e["t"])]; js = int(np.argmin(abs(st - t)))
            out[f"P{P0}|{t:g}"]["quantum_minus_qcle"] = {o: float(sq[o][js] - q[o][i]) for o in OBS3} if abs(st[js] - t) < 1e-6 else None
            j = gi(t); out[f"P{P0}|{t:g}"]["pbme11_plain_p2"] = [r11["diabatic"]["plain"]["mean"][j][1], r11["diabatic"]["plain"]["sem"][j][1]]
            out[f"P{P0}|{t:g}"]["pbme11_cv_p2"] = [r11["diabatic"]["cv"]["mean"][j][1], r11["diabatic"]["cv"]["sem"][j][1]]
            if fp is not None: out[f"P{P0}|{t:g}"]["pbme07_focused_p2"] = float(fp[i])
    pv = json.loads((Path(raw).parent / "tables" / "paper_values.json").read_text())["macros"]
    out["paper_values_sources"] = {k: [v["value"], v["source"]] for k, v in pv.items() if k.startswith("ghPop") or k.startswith("TTP")}
    return out
def pilot_point(units, P0, t):
    """Sums of the 5 pilot batches -> matched PBME, Delta-bar, their s.e. and covariance (per observable)."""
    us = [load_unit(units, f"P{P0}_t{t:g}_b{b}")[1] for b in range(5)]; A = {k: sum(u[k] for u in us) for k in ("n", "s0", "q0", "sd", "qd", "c0d")}; N = int(A["n"])
    m0, md = A["s0"] / N, A["sd"] / N; v0, vd = A["q0"] / N - m0 ** 2, A["qd"] / N - md ** 2; c = A["c0d"] / N - m0 * md
    bm = np.array([u["sd"] / int(u["n"]) for u in us])
    return {"N": N, "m0": m0, "se0": np.sqrt(v0 / N), "md": md, "sed": np.sqrt(vd / N), "cov": c / N, "batch_md": bm}
def step_error(units, P0, t):
    r = load_unit(units, f"P{P0}_t{t:g}_refine")
    if r is None: return None
    a = r[1]; d = a["w"] * (a["dO_h"] - a["dO_h2"]); return np.abs(d.mean(1)) + 2 * d.std(1, ddof=1) / np.sqrt(d.shape[1])
def boot_point(rng, ref, sem, Q, uQ, dstar, dt=0.0, mstar=None):
    """Parametric/paired bootstrap of CCT (combined), e_P, e_C, D.  dstar: bootstrap draws of Delta-bar."""
    n = dstar.size; rs = ref + sem * rng.standard_normal(n); qs = Q + uQ * rng.uniform(-1, 1, n); sh = dt * rng.uniform(-1, 1, n)
    cct = rs + dstar + sh; eP, eC = np.abs(rs - qs), np.abs(cct - qs); out = {"cct": cct, "eP": eP, "eC": eC, "D": eP - eC}
    if mstar is not None: out["direct"] = mstar + dstar + sh
    return out
def ci(x, lev): a = (1 - lev) / 2; return [float(np.quantile(x, a)), float(np.quantile(x, 1 - a))]
def classify(eP, eC, Dci, eCci, eps):
    if Dci[0] > 0: return "I"
    if eP <= eps and eC <= eps and eCci[0] <= eps: return "E" + ("*" if eCci[1] <= eps else "")
    if Dci[1] < 0 and eC > eps: return "W"
    return "U"
def old_rule_null(eP, UP, seC, dt, n=200000, seed=3):
    """Original T8 statistic if CCT were exact (true CCT = QCLE): P(old 'improved'), P(old 'resolved worse')."""
    g = np.random.default_rng(seed); EC = np.abs(seC * g.standard_normal(n)); UC = seC + dt
    return float(np.mean(EC + UC < eP - UP)), float(np.mean(EC - UC > eP + UP))
def d_arrays(units, nb):
    us = [load_unit(units, f"D_P30_t2000_b{b}") for b in range(nb)]
    if any(u is None for u in us): return None
    w = np.concatenate([u[1]["w"] for u in us]); O = np.concatenate([u[1]["O"] for u in us], 1); dO = np.concatenate([u[1]["dO"] for u in us], 1)
    return w, O, dO
def tails(x):
    """Descriptive tail diagnostics of the per-trajectory contributions x = w dO (no estimator change)."""
    N = x.size; m, s = x.mean(), x.std(ddof=1); a = np.sort(np.abs(x))[::-1]; k = max(int(0.05 * N), 5)
    hill = float(k / np.sum(np.log(a[:k] / a[k]))); order = np.argsort(-np.abs(x)); res = {"kurtosis_excess": float(np.mean((x - m) ** 4) / np.var(x) ** 2 - 3), "hill_alpha_top5pct": hill}
    for r in (1, 5, 10):
        keep = np.ones(N, bool); keep[order[:r]] = False
        res[f"top{r}_share_of_sum"] = float(x[order[:r]].sum() / x.sum()) if x.sum() != 0 else None
        res[f"mean_without_top{r}"] = float(x[keep].mean())
    res["max_abs_over_sd"] = float(a[0] / s); return res
def d_stats(w, O, dO, ref, sem, Q, uQ, dt, seed, nboot=NB):
    """D statistics for one observable row (O, dO 1-D): s.e., batch means, paired bootstrap, CIs, tails."""
    from scipy.stats import t as tdist
    N = w.size; nb = N // 120; wO, wd = w * O, w * dO; g = np.random.default_rng(seed)
    md, sed = wd.mean(), wd.std(ddof=1) / np.sqrt(N); m0, se0 = wO.mean(), wO.std(ddof=1) / np.sqrt(N); cov = np.cov(wO, wd)[0, 1] / N
    bm = wd.reshape(nb, 120).mean(1); bse = bm.std(ddof=1) / np.sqrt(nb); tq = tdist.ppf(0.975, nb - 1)
    ds, ms = np.empty(nboot), np.empty(nboot)
    for c in range(0, nboot, 500):
        idx = g.integers(0, N, (min(500, nboot - c), N)); ds[c:c + idx.shape[0]] = wd[idx].mean(1); ms[c:c + idx.shape[0]] = wO[idx].mean(1)
    b = boot_point(g, ref, sem, Q, uQ, ds, dt, ms); eP, eC = abs(ref - Q), abs(ref + md - Q)
    out = {"N": N, "dO_mean": float(md), "dO_se": float(sed), "dO_batch_se": float(bse), "dO_batch_ci95": [float(md - tq * bse), float(md + tq * bse)],
           "dO_boot_ci95": ci(ds, 0.95), "matched": float(m0), "matched_se": float(se0), "cov_matched_dO": float(cov),
           "direct": float(m0 + md), "direct_se": float(np.sqrt(se0 ** 2 + sed ** 2 + 2 * cov)), "direct_boot_ci95": ci(b["direct"], 0.95),
           "cct": float(ref + md), "cct_se": float(np.sqrt(sem ** 2 + sed ** 2)), "cct_boot_ci95": ci(b["cct"], 0.95),
           "z_direct_vs_combined": float((m0 - ref) / np.sqrt(se0 ** 2 + sem ** 2)), "eP": eP, "eC": eC, "D": eP - eC,
           "eC_ci95": ci(b["eC"], 0.95), "D_ci95": ci(b["D"], 0.95), "eC_ci975": ci(b["eC"], 0.975), "D_ci975": ci(b["D"], 0.975),
           "reduction_of_abs_error_ci95": ci(b["D"], 0.95), "n_boot": nboot, "tails": tails(wd) if sed > 0 else "dO identically 0"}
    return out
def pilot_boot(md, sed, ref, sem, Q, uQ, dt, seed):
    g = np.random.default_rng(seed); b = boot_point(g, ref, sem, Q, uQ, md + sed * g.standard_normal(NB_FINAL), dt)
    eP, eC = abs(ref - Q), abs(ref + md - Q)
    return {"cct": float(ref + md), "eP": eP, "eC": eC, "D": eP - eC, "eC_ci95": ci(b["eC"], 0.95), "D_ci95": ci(b["D"], 0.95),
            "eC_ci975": ci(b["eC"], 0.975), "D_ci975": ci(b["D"], 0.975)}
def c_checks(units):
    """C2 (forward jets vs adjoint, identical GL nodes) and C3 (step/quadrature refinement)."""
    def fj(t, h):
        F = {}
        for f in glob.glob(str(Path(units) / f"C_fj_t{t:g}_h{h:g}_c*.json")):
            r = load_unit(units, Path(f).stem)
            if r: F.update({int(i): r[1]["dO"][:3, j] for j, i in enumerate(r[1]["idx"])})
        return F
    out = {}
    for t, hs in ((1200.0, (1.0, 0.5, 0.25)), (2000.0, (1.0, 0.5))):
        A = {h: load_unit(units, f"C_adjGL_t{t:g}_h{h:g}") for h in hs}; F = {h: fj(t, h) for h in hs}
        if any(a is None for a in A.values()) or any(len(F[h]) < 5 for h in hs): out[f"t{t:g}"] = "incomplete"; continue
        idx = [int(i) for i in A[hs[0]][1]["idx"]]; rows = []
        for j, i in enumerate(idx):
            a = {h: A[h][1]["dO"][:3, j] for h in hs}; f = {h: F[h][i] for h in hs}; ref = a[hs[-1]]
            row = {"traj": i, "dO_adj_finest": ref.tolist(), "absdiff": {f"{h:g}": np.abs(f[h] - a[h]).tolist() for h in hs}}
            if t == 1200.0: row["pass"] = bool(np.all(np.abs(f[0.25] - a[0.25]) <= 1e-7 + 1e-4 * np.abs(ref)))
            else:
                Ra, Rf = (16 * a[0.5] - a[1.0]) / 15, (16 * f[0.5] - f[1.0]) / 15; row["richardson_absdiff"] = np.abs(Rf - Ra).tolist()
                tol = np.maximum(1e-7 + 1e-4 * np.abs(Ra), (np.abs(a[1.0] - a[0.5]) + np.abs(f[1.0] - f[0.5])) / 15)
                row["pass"] = bool(np.all(np.abs(Rf - Ra) <= 1e-7 + 1e-4 * np.abs(Ra)) and np.all(np.abs(f[0.5] - a[0.5]) <= tol))
            rows.append(row)
        out[f"t{t:g}"] = {"rows": rows, "pass": all(r["pass"] for r in rows)}
    S1, GL1 = load_unit(units, "C3_adjS_h1_r0-40"), load_unit(units, "C3_adjGL_h1_r0-40"); S2 = [load_unit(units, f"C3_adjS_h0.5_r{a}-{a + 20}") for a in (0, 20)]
    if S1 and GL1 and all(S2):
        w = S1[1]["w"]; x1 = S1[1]["dO"][:3]; x2 = np.concatenate([s[1]["dO"][:3] for s in S2], 1); g1 = GL1[1]["dO"][:3]; R = (16 * x2 - x1) / 15
        out["C3"] = {"mean_step_error_h1": np.abs((w * (x1 - R)).mean(1)).tolist(), "mean_quadrature_diff_h1": np.abs((w * (x1 - g1)).mean(1)).tolist(),
                     "max_traj_step_error_h1": np.abs(x1 - R).max(1).tolist(), "max_traj_quad_diff_h1": np.abs(x1 - g1).max(1).tolist(),
                     "mean_dO_h1": (w * x1).mean(1).tolist(), "mean_dO_richardson": (w * R).mean(1).tolist()}
    else: out["C3"] = "incomplete"
    return out
def b2_check(units, raw):
    out = {}
    for P0 in (30, 40):
        us = [load_unit(units, f"B2_P{P0}_b{b}") for b in range(8)]
        if any(u is None for u in us): out[f"P{P0}"] = "incomplete"; continue
        N = sum(int(u[1]["n"]) for u in us); s = sum(u[1]["s"] for u in us); q = sum(u[1]["q"] for u in us)
        m = s / N; se = np.sqrt((q / N - m ** 2) / N); T = [float(x) for x in us[0][1]["times"]]; r, gi = raw11(raw, P0); rows = {}
        for i, t in enumerate(T):
            j = gi(t); R = {"p2": (r["diabatic"]["plain"]["mean"][j][1], r["diabatic"]["plain"]["sem"][j][1]),
                            "re_c12": (r["coherence"]["re"]["mean"][j], r["coherence"]["re"]["sem"][j]), "im_c12": (r["coherence"]["im"]["mean"][j], r["coherence"]["im"]["sem"][j])}
            row = {o: {"ours": float(m[i, k]), "se": float(se[i, k]), "ref": float(R[o][0]), "sem": float(R[o][1]), "z": float((m[i, k] - R[o][0]) / np.hypot(se[i, k], R[o][1]))} for k, o in enumerate(OBS3)}
            row["p2"]["z_vs_cv"] = float((m[i, 0] - r["diabatic"]["cv"]["mean"][j][1]) / np.hypot(se[i, 0], r["diabatic"]["cv"]["sem"][j][1]))
            for k, o in ((1, "re_c12"), (2, "im_c12")): row[o]["z_alt_sign"] = float((-m[i, k] - R[o][0]) / np.hypot(se[i, k], R[o][1]))
            row["trace"] = {"ours": float(m[i, 3]), "se": float(se[i, 3]), "z_vs_1": float((m[i, 3] - 1) / se[i, 3])}; rows[f"{t:g}"] = row
        z = [abs(rows[t][o]["z"]) for t in rows for o in OBS3] + [abs(rows[t]["trace"]["z_vs_1"]) for t in rows]
        alt = [abs(rows[t][o]["z_alt_sign"]) for t in rows for o in ("re_c12", "im_c12") if abs(rows[t][o]["ref"]) > 0.02]
        out[f"P{P0}"] = {"N": N, "rows": rows, "max_abs_z": max(z), "alt_sign_min_abs_z": min(alt) if alt else None,
                         "pass": bool(max(z) <= 4 and (not alt or min(alt) > 4)), "absw_range": [float(min(u[1]["absw"][0] for u in us)), float(max(u[1]["absw"][1] for u in us))]}
    return out
def b4_check(units, raw):
    out = {}
    for P0, t in ((30, 1000.0), (30, 2000.0), (40, 750.0), (40, 1500.0)):
        r = load_unit(units, f"P{P0}_t{t:g}_refine")
        if r is None: continue
        a = r[1]; d = a["w"] * (a["O_h"] - a["O_h2"]); ref = TullyReference(raw, P0)
        out[f"P{P0}|{t:g}"] = {o: {"mean_diff": float(d[k].mean()), "max_abs_traj": float(np.abs(a["O_h"][k] - a["O_h2"][k]).max()), "sem_ref": ref.pbme(o, t)[1]} for k, o in enumerate(NAMES) if o in OBS3}
    return out
def g_audit(gunits, punits):
    G = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(Path(gunits) / "G_tm*.json")))]
    X = np.array([[g["t"] / g["h"], g["t"] / g["h"] * g["B"], g["t"] / g["h"] * g["nobs"], g["t"] / g["h"] * g["B"] * g["nobs"]] for g in G]); y = np.array([g["compute_s"] for g in G])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]; P = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(Path(punits) / "P*_b*.json")))]
    tt = np.array([p["t"] for p in P]); ss = np.array([p["seconds"] for p in P]); slope = float(np.sum(tt * ss) / np.sum(tt * tt))
    D = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(Path(gunits) / "D_P30_t2000_b*.json")))]
    return {"single_worker_units": [{k: g[k] for k in ("B", "nobs", "t", "h", "compute_s", "peak_rss_mb")} for g in G],
            "fit_seconds_per_step": {"const": coef[0], "per_traj": coef[1], "per_obs": coef[2], "per_traj_obs": coef[3]},
            "pred_B120_nobs5_t2000_h1_single": float(2000 * (coef[0] + 120 * coef[1] + 5 * coef[2] + 600 * coef[3])),
            "pilot_unit_seconds_per_au_B120_2workers": slope, "pilot_seconds_per_traj_per_au": slope / 120, "pilot_total_unit_seconds": float(ss.sum()),
            "D_unit_seconds_2workers": [min(d["seconds"] for d in D), max(d["seconds"] for d in D)] if D else None,
            "D_unit_peak_rss_mb": max(d["peak_rss_mb"] for d in D) if D else None}
def e_rule(punits, raw, prov, dfin):
    """R2 at every pilot point (p2, Re, Im); P30 t=2000 from the per-trajectory data at the stopping N (dfin), the others
    from the pilot sums.  Old class and the old-rule null probabilities side by side."""
    res = json.loads((Path(punits).parent / "results.json").read_text())["results"]; rows = {}
    dts = {(P0, t): step_error(punits, P0, t) for P0, t in ((30, 1000.0), (30, 2000.0), (40, 750.0), (40, 1500.0))}
    dtmax = np.max([d for d in dts.values() if d is not None], axis=0)
    for P0 in (30, 40):
        ref = TullyReference(raw, P0)
        for t in times_for(P0):
            key = f"P{P0}|{t:g}"; pp = pilot_point(punits, P0, t); dt = dts.get((P0, t)); dt = dtmax if dt is None else dt; rows[key] = {}
            for o in OBS3:
                k = NAMES.index(o); r, s = ref.pbme(o, t); Q = ref.qcle(o, t); uQ = prov[key][o]["u_Q"]
                if key == "P30|2000" and dfin is not None: st = dfin[o]; src = f"per-trajectory, N = {st['N']}"
                else: st = pilot_boot(pp["md"][k], pp["sed"][k], r, s, Q, uQ, dt[k], seed=1000 * P0 + int(t) + k); src = "pilot sums, N = 600"
                c95 = {f"{e:g}": classify(st["eP"], st["eC"], st["D_ci95"], st["eC_ci95"], e) for e in EPS}
                c975 = {f"{e:g}": classify(st["eP"], st["eC"], st["D_ci975"], st["eC_ci975"], e) for e in EPS}
                rep = {e: (c95[e] if (key != "P30|2000" or c95[e].rstrip("*") == c975[e].rstrip("*")) else "U") for e in c95}
                old = res[key][o]; pi, pw = old_rule_null(old["E_pbme"], old["U_pbme"], float(np.hypot(s, pp["sed"][k])), float(old["delta_t"] or 0.0))
                rows[key][o] = {"source": src, "qcle": Q, "u_Q": uQ, "pbme_ref": r, "sem": s, "cct": st["cct"], "eP": st["eP"], "eC": st["eC"], "D": st["D"],
                                "D_ci95": st["D_ci95"], "D_ci975": st["D_ci975"], "eC_ci95": st["eC_ci95"], "class95": c95, "class975": c975, "class": rep,
                                "old_class": old["class"], "old_rule_if_cct_exact": {"P_improved": pi, "P_resolved_worse": pw}}
    return rows
def r2_gate(rows, zmax):
    e0 = f"{EPS0:g}"; p2 = all(v["p2"]["class"][e0].rstrip("*") in ("I", "E") and (v["p2"]["eP"] <= EPS0 or v["p2"]["class"][e0] == "I") for v in rows.values())
    W0 = [f"{k}:{o}" for k, v in rows.items() for o in OBS3 if v[o]["class"][e0] == "W"]
    Wb = [f"{k}:{o}@{e}" for k, v in rows.items() for o in OBS3 for e in v[o]["class"] if v[o]["class"][e] == "W"]
    U = [f"{k}:{o}" for k, v in rows.items() for o in OBS3 if v[o]["class"][e0] == "U"]
    return {"p2_all_I_or_E_and_I_where_PBME_exceeds_eps": p2, "W_at_primary": W0, "W_in_band": Wb, "U_at_primary": U,
            "matched_vs_ref_max_abs_z": zmax, "pass": bool(p2 and not W0 and not Wb and zmax <= 4)}
def main(root="13_PIPELINE_RESULTS", raw="../results/raw"):
    gu, pu = Path(root) / "g12a" / "units", Path(root) / "tully_pilot" / "units"; prov = provenance(raw); ref = TullyReference(raw, 30)
    dt = step_error(pu, 30, 2000.0); nbs = [nb for nb in (5, 10, 20) if d_arrays(gu, nb) is not None]; D = {}
    for nb in nbs:
        w, O, dO = d_arrays(gu, nb); D[str(nb * 120)] = {}
        for o in OBS3 + ["trace", "meanP"]:
            k = NAMES.index(o); r, s = ref.pbme(o, 2000.0) if o in OBS3 else (ref.qcle(o, 2000.0), 0.0); Q = ref.qcle(o, 2000.0)
            D[str(nb * 120)][o] = d_stats(w, O[k], dO[k], r, s, Q, prov["P30|2000"][o]["u_Q"] if o in OBS3 else 1e-6, dt[k], seed=17 + k,
                                          nboot=NB_FINAL if (nb == nbs[-1] and o in OBS3) else NB)
    if nbs and nbs[-1] > 5:
        w, O, dO = d_arrays(gu, nbs[-1]); sl = slice(600, None)
        D["new_only"] = {o: d_stats(w[sl], O[NAMES.index(o), sl], dO[NAMES.index(o), sl], *ref.pbme(o, 2000.0), ref.qcle(o, 2000.0), prov["P30|2000"][o]["u_Q"], dt[NAMES.index(o)], seed=29) for o in OBS3}
    look = None
    for nb in nbs[1:]:
        c975 = classify(D[str(nb * 120)]["im_c12"]["eP"], D[str(nb * 120)]["im_c12"]["eC"], D[str(nb * 120)]["im_c12"]["D_ci975"], D[str(nb * 120)]["im_c12"]["eC_ci975"], EPS0)
        look = {"N": nb * 120, "im_class975": c975}
        if c975 != "U": break
    dfin = D[str(look["N"])] if look else None; rows = e_rule(pu, raw, prov, dfin)
    B = {"B2": b2_check(gu, raw), "B4": b4_check(pu, raw)}
    zp = [abs((pilot_point(pu, P0, t)["m0"][NAMES.index(o)] - TullyReference(raw, P0).pbme(o, t)[0]) / np.hypot(pilot_point(pu, P0, t)["se0"][NAMES.index(o)], TullyReference(raw, P0).pbme(o, t)[1]))
          for P0 in (30, 40) for t in times_for(P0) for o in OBS3]
    zD = [abs(D[n][o]["z_direct_vs_combined"]) for n in D for o in OBS3]; B["B3_max_abs_z"] = {"pilot_points": max(zp), "P30_t2000_D": max(zD)}
    C = c_checks(gu); gate = r2_gate(rows, max(zp + zD)); se_fin = {o: dfin[o]["dO_se"] for o in OBS3} if dfin else None
    defects = []
    for P in ("P30", "P40"):
        if not isinstance(B["B2"].get(P), dict) or not B["B2"][P]["pass"]: defects.append(f"B2 {P}")
    if max(zp + zD) > 4: defects.append("B3 |z| > 4")
    for t in ("t1200", "t2000"):
        if not isinstance(C.get(t), dict) or not C[t]["pass"]: defects.append(f"C2 {t}")
    if isinstance(C.get("C3"), dict) and se_fin:
        for i, o in enumerate(OBS3):
            if max(C["C3"]["mean_step_error_h1"][i], C["C3"]["mean_quadrature_diff_h1"][i]) > 0.1 * se_fin[o]: defects.append(f"C3 {o}")
    else: defects.append("C3 incomplete")
    if defects: label = "G12-A REVISE"
    elif gate["W_at_primary"]: label = "G12-A REVEALS A METHOD FAILURE"
    elif gate["pass"]: label = "G12-A SUPPORTS ADVANCEMENT"
    else: label = "G12-A REVISE"
    bs = Path(root) / "g12a" / "D_bootstrap_sensitivity.json"; v1 = Path(root) / "g12a" / "results_v1_B10k.json"
    out = {"post_registered": True, "bootstrap_sensitivity_Im_P30_t2000": json.loads(bs.read_text()) if bs.exists() else None,
           "first_execution_B10k": {"decision": json.loads(v1.read_text())["decision"], "R2_gate": json.loads(v1.read_text())["E_R2_gate"]} if v1.exists() else None, "runbook": "06_LOCAL_EXECUTION/session_records/S20261116-03_RUNBOOK.md", "original_G12_pilot": "FAIL (unchanged)",
           "F_provenance": prov, "B": B, "C": C, "D": D, "D_stopping": look, "E_R2_rows": rows, "E_R2_gate": gate, "G": g_audit(gu, pu),
           "defects": defects, "decision": label}
    atomic_json(Path(root) / "g12a" / "results.json", out)
    atomic_json(Path(root) / "g12a" / "g12a_gate_summary.json", {"stage": "2a (G12-A diagnostic, post-registered)", "original_G12_pilot_gate": "FAIL",
                "R2_gate": "PASS" if gate["pass"] else "FAIL", "R2_detail": gate, "defects": defects, "D_stopping": look, "decision": label})
    return out
if __name__ == "__main__":
    o = main(); print(o["decision"], o["defects"], o["E_R2_gate"])
