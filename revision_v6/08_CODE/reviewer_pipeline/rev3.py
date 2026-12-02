"""REV3 units and analysis (registration 02_ALGORITHMS/REV3_REGISTRATION.md).  Units: PJ10 (projected PBME chunk at P0 = 10), FO10
(focused PBME slice at P0 = 10), DTC (script 11c, unchanged, REV1 item 4.1), QREF (archived reference records), SENS_A / SENS_B (tangent map
on G13-2D-CI).  Analysis: section 3 (A: P10 PBME; B: DTC; C-E: QREF; D: SENS)."""
import csv, json, math
from pathlib import Path
import numpy as np
from . import rev3_pbme as PB

DTS = (0.5, 0.25, 0.125)
DTAG = {0.5: "d050", 0.25: "d025", 0.125: "d0125"}
GATE_T = (1200.0, 2400.0, 3000.0, 3600.0, 6000.0)
MOMENTA = (10, 20, 30, 40, 70, 100)
SENS_CASES = ("DW", "DW_PBME", "DWshift", "DW0", "HOX")
Z, RATIO_MAX = 1.96, 0.1


def registered_units():
    u = [{"uid": f"PJ10_{DTAG[dt]}_c{c}", "kind": "PJ10", "dt": dt, "ci": c} for dt in DTS for c in range(6)]
    u += [{"uid": f"FO10_{DTAG[dt]}_s{s}", "kind": "FO10", "dt": dt, "s": s} for dt in DTS for s in range(4)]
    u += [{"uid": f"DTC_P{p}", "kind": "DTC", "P0": p, "mode": "paired" if p == 70 else "11c"} for p in (30, 40, 70, 100)]       # A1: P70 paired at T = 857.5
    u += [{"uid": "QREF", "kind": "QREF"}, {"uid": "SENS_A", "kind": "SENSA"}]
    u += [{"uid": f"SENS_B_{c}", "kind": "SENSB", "case": c, "N": 100000} for c in SENS_CASES]
    return u


REGISTERED_UNITS = registered_units()


# ------------------------------------------------------------------------------------------------------------------------- units
def _csv_read(path):
    with open(path, newline="", encoding="utf-8") as fh: rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def _checks(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {c.get("name"): {"passed": c.get("passed"), "value": c.get("value")} for c in d.get("checks", [])}


def run_qref(paper, dac_dir):
    """Section 3.C-E from the archived records only."""
    from scipy.interpolate import CubicSpline
    raw = Path(paper) / "results" / "raw"; rows = []
    obs = ("rho22", "adiab_upper", "re_rho12", "im_rho12")
    for p in MOMENTA:
        sj = raw / ("13_P20_wide_momentum_box.json" if p == 20 else f"07_coefficient_propagation_P{p}.json")
        cs, cg, ck, cq = _checks(sj), _checks(raw / f"07g_gh_coefficient_propagation_P{p}.json"), _checks(raw / f"10b_qcle_grid_crosscheck_P{p}.json"), _checks(raw / f"10_schrodinger_convergence_P{p}.json")
        bmR = float(cs["gateL.boundary_mass_R"]["value"]); bmP = float(cs["gateL.boundary_mass_P"]["value"])
        d = Path(dac_dir) / f"P{p:03d}"; S, G, K = _csv_read(d / "qcle_strang.csv"), _csv_read(d / "qcle_gh_coefficients.csv"), _csv_read(d / "qcle_rk4_crosscheck.csv")
        QF, QS = _csv_read(d / "quantum_finest.csv"), _csv_read(d / "quantum_strang_grid.csv")
        ts, tg = np.round(S["t"], 6), np.round(G["t"], 6); com = np.intersect1d(ts, tg); i_s = np.searchsorted(ts, com); i_g = np.searchsorted(tg, com)
        sg = {o: float(np.max(np.abs(S[o][i_s] - G[o][i_g]))) for o in obs}
        spl = {o: float(np.max(np.abs(CubicSpline(S["t"], S[o])(G["t"]) - G[o]))) for o in obs}
        ks = {o: float(np.max(np.abs(K[o] - S[o]))) for o in obs}
        tq = np.round(QS["t"], 6); tf = np.round(QF["t"], 6); cq_ = np.intersect1d(tq, tf)
        qq = {o: float(np.max(np.abs(QS[o][np.searchsorted(tq, cq_)] - QF[o][np.searchsorted(tf, cq_)]))) for o in ("rho22", "adiab_upper")}
        row = {"P0": p, "strang_source": sj.name, "strang_boundary_mass_R": bmR, "strang_boundary_mass_P": bmP,
               "strang_checks_failed": sorted(k for k, v in cs.items() if v["passed"] is False), "gh_checks_failed": sorted(k for k, v in cg.items() if v["passed"] is False),
               "rk4_checks_failed": sorted(k for k, v in ck.items() if v["passed"] is False), "qm_checks_failed": sorted(k for k, v in cq.items() if v["passed"] is False),
               "rk4_values": {k: v["value"] for k, v in ck.items()}, "gh_values": {k: v["value"] for k, v in cg.items()},
               "n_common_strang_gh": int(com.size), "max_abs_strang_minus_gh": sg, "descriptive_cubic_strang_at_gh_times": spl,
               "max_abs_rk4_minus_strang": ks, "n_common_quantum": int(cq_.size), "max_abs_quantum_strang_grid_minus_finest": qq,
               "u_ref": max(sg["rho22"], sg["adiab_upper"]) + bmR + bmP}
        if p == 10:
            row["p10_07c"] = {k: v for k, v in _checks(raw / "07c_p10_refinement_acceptance.json").items()}
        rows.append(row)
    return rows


def run_unit(cfg, g13cfg, u, ud, paths, log=print):
    paper = paths["paper"]; k = u["kind"]; pb = cfg["p10"]; prod = dict(PB.PROD, **pb.get("prod_overrides", {})); T = pb.get("T_override")
    if k == "PJ10":
        return PB.run_pj_chunk(paper, pb["P0"], u["dt"], u["ci"], prod=prod, T=T)
    if k == "FO10":
        return PB.run_fo_slice(paper, pb["P0"], u["dt"], u["s"], prod=prod, T=T)
    if k == "DTC":
        from . import rev1
        d = cfg["dtc"]; out = Path(ud) / f"{u['uid']}_11c.json"
        if u.get("mode") == "paired":                                    # Amendment A1 (P0 = 70: production T = 857.5)
            rec = PB.run_dtc_paired(paper, u["P0"], float(d.get("T_P70", 857.5)), int(d["n_samples"]), int(d["n_blocks"]))
            out.write_text(json.dumps(rec, indent=1), encoding="utf-8"); rc = 0
        else:
            rc = rev1.dt_tully_run(paper, u["P0"], out, int(d["n_samples"]), int(d["n_blocks"]), Path(ud).parent / "logs" / f"{u['uid']}_11c.log")
        if rc != 0 or not out.exists(): raise RuntimeError(f"11c exit code {rc}")
        ev = rev1.dt_tully_eval(out, Path(paths["dac"]) / f"P{int(u['P0']):03d}" / "pbme_projected.csv", RATIO_MAX)
        return {"ok": np.array(1)}, {"eval": ev, "script_json": out.name, "script_exit": rc, "mode": u.get("mode")}
    if k == "QREF":
        return {"ok": np.array(1)}, {"rows": run_qref(paper, paths["dac"])}
    from . import rev3_sens as SS
    if k == "SENSA":
        return SS.run_sens_a(g13cfg, Path(paths["g13_units"]), log=log)
    if k == "SENSB":
        return SS.run_sens_b(g13cfg, u["case"], int(cfg["sens"].get("N", u["N"])), T=float(cfg["sens"].get("T", 1100.0)), log=log)
    raise ValueError(k)


# ------------------------------------------------------------------------------------------------------------------------- 3.A
def _maxdiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")


def reproduction(res050, foc050, arch11, arch20):
    r = arch11["results"]; out = {}
    for grp, sub in (("diabatic", ("plain", "cv")), ("adiabatic", ("plain", "cv")), ("coherence", ("re", "im"))):
        for s in sub:
            for q in ("mean", "sem"): out[f"{grp}.{s}.{q}"] = _maxdiff(res050[grp][s][q], r[grp][s][q])
    out["times"] = _maxdiff(res050["times"], r["times"])
    for s in ("plain", "cv"):
        out[f"final.{s}.populations"] = _maxdiff(res050["final"][s]["populations"], r["final"][s]["populations"])
        out[f"final.{s}.sem"] = _maxdiff(res050["final"][s]["sem"], r["final"][s]["sem"])
    out["seed_replicates"] = max(_maxdiff(a[k], b[k]) for a, b in zip(res050["seed_replicates"], r["seed_replicates"]) for k in ("final_populations", "sem", "final_populations_cv", "sem_cv"))
    if foc050 is not None:
        t, _, m, _ = foc050
        out["focused.populations"] = _maxdiff(np.stack([m["rho11"], m["rho22"]], 1), r["focused"]["populations"])
        f = arch20["results"]
        out["focused20.adiabatic"] = _maxdiff(np.stack([m["adiab_lower"], m["adiab_upper"]], 1), f["adiabatic_populations"])
        out["focused20.coherence_re"] = _maxdiff(m["re_rho12"], f["coherence_re"]); out["focused20.coherence_im"] = _maxdiff(m["im_rho12"], f["coherence_im"])
    return {"max_abs_diff": out, "reproduced": bool(all(v <= 1e-6 for v in out.values()))}


def _common(ta, tb):
    ra, rb = np.round(np.asarray(ta), 6), np.round(np.asarray(tb), 6); c = np.intersect1d(ra, rb)
    c = c[np.isclose(np.mod(c, 5.0), 0.0) | np.isclose(np.mod(c, 5.0), 5.0)]
    return c, np.searchsorted(ra, c), np.searchsorted(rb, c)


def paired(Ea, ta, Eb, tb):
    """Per-block estimator differences (block axis 1): d = mean, se = SD/sqrt(n_b), on the common 5-a.u. grid."""
    c, ia, ib = _common(ta, tb); D = Ea[ia] - Eb[ib]; n = D.shape[1]
    return c, D.mean(1), D.std(1, ddof=1) / np.sqrt(n)


def order_choice(edr, phat):
    """Registration 3.A.4: p = 2 if both median energy-drift ratios lie in [3.5, 4.5] and (no resolved time or median p^ >= 1.5)."""
    med = {k: float(np.median(v)) for k, v in edr.items()}; ok_e = all(3.5 <= v <= 4.5 for v in med.values())
    ok_p = (len(phat) == 0) or float(np.median(phat)) >= 1.5; p = 2 if (ok_e and ok_p) else 1
    why = "energy-drift ratios in [3.5, 4.5] and " + ("no resolved time" if len(phat) == 0 else f"median p^ {np.median(phat):.2f} >= 1.5") if p == 2 else \
          f"energy-drift medians {med} or median p^ {np.median(phat) if len(phat) else None} outside the rule"
    return p, med, why


def analysis_p10(U, cfg, paths):
    """U: uid -> (meta, arrays).  Returns (results dict, tables dict, csv payloads dict)."""
    pb = cfg["p10"]; prod = dict(PB.PROD, **pb.get("prod_overrides", {})); out = {"complete": {}, "units_missing": []}
    proj, foc, est, fest = {}, {}, {}, {}
    for dt in DTS:
        ch = [U.get(f"PJ10_{DTAG[dt]}_c{c}") for c in range(6)]; sl = [U.get(f"FO10_{DTAG[dt]}_s{s}") for s in range(4)]
        out["complete"][str(dt)] = {"projected": all(x is not None for x in ch), "focused": all(x is not None for x in sl)}
        if all(x is not None for x in ch):
            chunks = [(a, m) for (m, a) in ch]
            res, B, cvB, A, cvA = PB.assemble_projected(chunks, int(prod["n_samples"]), int(prod["n_seeds"]), int(prod["blocks_per_chunk"]))
            proj[dt] = res; est[dt] = (np.array(res["times"]), PB.projected_block_estimators(B, cvB, A, cvA)); proj[dt]["_edrift"] = [m["diag"]["energy_drift"] for (m, a) in ch]
        if all(x is not None for x in sl):
            foc[dt] = PB.assemble_focused([(a, m) for (m, a) in sl]); fest[dt] = (foc[dt][0], foc[dt][1])
    rep = None
    if 0.5 in proj and paths.get("arch11") and Path(paths["arch11"]).exists():
        a11 = json.loads(Path(paths["arch11"]).read_text(encoding="utf-8")); a20 = json.loads(Path(paths["arch20"]).read_text(encoding="utf-8"))
        rep = reproduction(proj[0.5], foc.get(0.5), a11, a20)
    out["reproduction"] = rep
    pairs = ((0.5, 0.25), (0.25, 0.125), (0.5, 0.125)); obs_p = ("rho11", "rho22", "adiab_lower", "adiab_upper", "re_rho12", "im_rho12")
    obs_f = ("rho22", "adiab_upper", "re_rho12", "im_rho12"); PD, FD = {}, {}
    for a, b in pairs:
        if a in est and b in est:
            for o in obs_p: PD[(a, b, o)] = paired(est[a][1][o], est[a][0], est[b][1][o], est[b][0])
        if a in fest and b in fest:
            for o in obs_f: FD[(a, b, o)] = paired(fest[a][1][o], fest[a][0], fest[b][1][o], fest[b][0])
    tables = {"paired": [], "gate": []}
    for (a, b, o), (c, d, se) in sorted(PD.items()):
        for i in range(c.size): tables["paired"].append({"branch": "projected", "pair": f"{a}-{b}", "obs": o, "t": float(c[i]), "d": float(d[i]), "se": float(se[i])})
    for (a, b, o), (c, d, se) in sorted(FD.items()):
        for i in range(c.size): tables["paired"].append({"branch": "focused", "pair": f"{a}-{b}", "obs": o, "t": float(c[i]), "d": float(d[i]), "se": float(se[i])})
    # order
    if all(dt in proj for dt in DTS):
        e = {dt: np.array(proj[dt]["_edrift"]) for dt in DTS}; edr = {"0.5/0.25": e[0.5] / e[0.25], "0.25/0.125": e[0.25] / e[0.125]}
        ph = []
        for o in ("rho22", "adiab_upper"):
            c1, d1, s1 = PD[(0.5, 0.25, o)]; c2, d2, s2 = PD[(0.25, 0.125, o)]; cc, i1, i2 = _common(c1, c2)
            m = (np.abs(d1[i1]) > 3 * s1[i1]) & (np.abs(d2[i2]) > 3 * s2[i2]); ph += list(np.log2(np.abs(d1[i1][m]) / np.abs(d2[i2][m])))
        p, med, why = order_choice(edr, np.array(ph))
        out["order"] = {"energy_drift_ratio_median": med, "energy_drift_ratio_per_chunk": {k: v.tolist() for k, v in edr.items()}, "n_resolved": len(ph),
                        "median_phat": float(np.median(ph)) if ph else None, "p": p, "reason": why}
        fac = 2 ** p - 1
        # C1 (archived production dt = 0.5, REV1 criterion at production size)
        sem05 = {o: np.array(proj[0.5]["diabatic"]["cv"]["sem"])[:, j] for j, o in enumerate(("rho11", "rho22"))}
        c1r = {}
        for o in ("rho11", "rho22"):
            c, d, se = PD[(0.5, 0.25, o)]; ia = np.searchsorted(np.round(est[0.5][0], 6), c); sp = sem05[o][ia]; ok = sp > 0
            ratio = np.where(ok, (np.abs(d) + Z * se) / np.where(ok, sp, 1.0), np.nan); iT = int(np.argmax(c))
            c1r[o] = {"ratio_at_T": float(ratio[iT]), "abs_d_T": float(abs(d[iT])), "se_T": float(se[iT]), "SE_prod_T": float(sp[iT]), "pass_at_T": bool(ratio[iT] <= RATIO_MAX),
                      "max_ratio_all_t": _nanmax(ratio), "frac_t_pass": _nanfrac(ratio, RATIO_MAX)}
        out["C1"] = {"per_obs": c1r, "pass": all(v["pass_at_T"] for v in c1r.values())}
        # C2 (new production dt = 0.125)
        c2r = {}
        sem0125 = {"rho22": np.array(proj[0.125]["diabatic"]["cv"]["sem"])[:, 1], "adiab_upper": np.array(proj[0.125]["adiabatic"]["cv"]["sem"])[:, 1]}
        for o in ("rho22", "adiab_upper"):
            c, d, se = PD[(0.25, 0.125, o)]; ib = np.searchsorted(np.round(est[0.125][0], 6), c); sp = sem0125[o][ib]; ok = sp > 0
            Bt = (np.abs(d) + Z * se) / fac; ratio = np.where(ok, Bt / np.where(ok, sp, 1.0), np.nan)
            g = {}
            for tg in GATE_T:
                j = int(np.argmin(np.abs(c - tg))); g[str(tg)] = {"B": float(Bt[j]), "SE_prod": float(sp[j]), "ratio": float(ratio[j])}
            mr = _nanmax(ratio)
            c2r[o] = {"max_ratio": mr, "t_of_max": float(c[int(np.nanargmax(ratio))]) if mr is not None else None, "frac_t_pass": _nanfrac(ratio, RATIO_MAX),
                      "n_t": int(np.sum(ok)), "max_B": float(np.max(Bt)), "gate": g, "pass": (mr <= RATIO_MAX) if mr is not None else None}
        out["C2"] = {"per_obs": c2r, "factor": fac, "pass": all(v["pass"] is True for v in c2r.values())}
    if all(dt in foc for dt in DTS):
        c3 = {}
        for o in obs_f:
            c, d, se = FD[(0.25, 0.125, o)]; t0125, _, m, sm = foc[0.125]; ib = np.searchsorted(np.round(t0125, 6), c); sp = sm[o][ib]; ok = sp > 0
            fac = 2 ** out.get("order", {}).get("p", 2) - 1; Bt = (np.abs(d) + Z * se) / fac; ratio = np.where(ok, Bt / np.where(ok, sp, 1.0), np.nan)
            mr = _nanmax(ratio); c3[o] = {"max_ratio": mr, "frac_t_pass": _nanfrac(ratio, RATIO_MAX), "max_B": float(np.max(Bt)), "pass": (mr <= RATIO_MAX) if mr is not None else None}
        out["C3_focused"] = c3
    # use at the gate times
    if paths.get("dac") and 0.5 in proj and 0.125 in proj:
        Q = _csv_read(Path(paths["dac"]) / "P010" / "qcle_strang.csv"); arch = _csv_read(Path(paths["dac"]) / "P010" / "pbme_projected.csv")
        for o, col, grp, j in (("rho22", "rho22", "diabatic", 1), ("adiab_upper", "adiab_upper", "adiabatic", 1)):
            for tg in GATE_T:
                q = float(Q[col][int(np.argmin(np.abs(Q["t"] - tg)))]); ka = int(np.argmin(np.abs(arch["t"] - tg)))
                r = {}
                for dt in (0.5, 0.125):
                    tt = np.array(proj[dt]["times"]); k = int(np.argmin(np.abs(tt - tg)))
                    r[dt] = (float(np.array(proj[dt][grp]["cv"]["mean"])[k, j]), float(np.array(proj[dt][grp]["cv"]["sem"])[k, j]))
                c, d, se = PD[(0.5, 0.125, o)]; i = int(np.argmin(np.abs(c - tg)))
                e05 = r[0.5][0] - q
                tables["gate"].append({"obs": o, "t": tg, "qcle": q, "archived_pbme_minus_qcle": float(arch[col][ka] - q), "pbme05_minus_qcle": e05, "se05": r[0.5][1],
                                       "pbme0125_minus_qcle": r[0.125][0] - q, "se0125": r[0.125][1], "shift_05_0125": float(d[i]), "se_shift": float(se[i]),
                                       "shift_resolved": bool(abs(d[i]) > Z * se[i]), "shift_gt_10pct_of_error": bool(abs(d[i]) > 0.1 * abs(e05))})
    # stored series in the 27_TULLY_DAC_ALL_METHODS convention
    series = {}
    for dt, res in proj.items():
        dm, ds = np.array(res["diabatic"]["cv"]["mean"]), np.array(res["diabatic"]["cv"]["sem"]); am, asm = np.array(res["adiabatic"]["cv"]["mean"]), np.array(res["adiabatic"]["cv"]["sem"])
        cr, ci = res["coherence"]["re"], res["coherence"]["im"]
        series[f"pbme_projected_P010_{DTAG[dt]}.csv"] = (["t", "rho11", "rho11_sem", "rho22", "rho22_sem", "adiab_lower", "adiab_lower_sem", "adiab_upper", "adiab_upper_sem",
                                                         "re_rho12", "re_rho12_sem", "im_rho12", "im_rho12_sem"],
                                                        [res["times"], dm[:, 0], ds[:, 0], dm[:, 1], ds[:, 1], am[:, 0], asm[:, 0], am[:, 1], asm[:, 1], cr["mean"], cr["sem"], ci["mean"], ci["sem"]])
    for dt, (t, _, m, sm) in foc.items():
        series[f"pbme_focused_P010_{DTAG[dt]}.csv"] = (["t", "rho11", "rho11_sem", "rho22", "rho22_sem", "adiab_lower", "adiab_lower_sem", "adiab_upper", "adiab_upper_sem",
                                                       "re_rho12", "re_rho12_sem", "im_rho12", "im_rho12_sem"],
                                                      [t] + [x for o in ("rho11", "rho22", "adiab_lower", "adiab_upper", "re_rho12", "im_rho12") for x in (m[o], sm[o])])
    out["final"] = {str(dt): res["final"] for dt, res in proj.items()}
    return out, tables, series


# ------------------------------------------------------------------------------------------------------------------------- 3.D SENS
def _nanmax(x):
    x = np.asarray(x, float); return None if not np.any(np.isfinite(x)) else float(np.nanmax(x))


def _nanfrac(x, lim):
    x = np.asarray(x, float); f = np.isfinite(x); return None if not f.any() else float(np.mean(x[f] <= lim))


def hill(x, k):
    s = np.sort(np.abs(np.asarray(x)))[::-1]; return float(1.0 / np.mean(np.log(s[:k] / s[k])))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])


def analysis_sens_a(a, meta):
    T = list(a["T"]); M, I3, Dw, dO, L2 = a["M"], a["I3"], a["Dw"], a["dO"], a["L2"]; n = dO.shape[-1]; nb = n // 100
    idx = np.array([[[100 * i + 25 * k + j for k in range(4)] for j in range(25)] for i in range(nb)]).reshape(nb * 25, 4)
    rows = []
    for t in T:
        it = T.index(t); row = {"t": float(t)}
        for j, o in enumerate(("p2", "re", "im")):
            x = np.abs(dO[it, j]); la = np.log(x + 1e-300); top = np.argsort(x)[::-1][: max(1, n // 100)]; mt = M[it] >= np.quantile(M[it], 0.95)
            c = dO[it, j][idx].mean(1); mm = M[it][idx].max(1)
            row[o] = {"rho_logdO_M": spearman(la, M[it]), "rho_logdO_I3": spearman(la, I3[it]), "rho_logdO_Dw": spearman(la, Dw[it]),
                      "P_Mtop5_given_dOtop1": float(mt[top].mean()), "hill30_c": hill(c, 30) if t > 0 else None, "hill30_expM": hill(np.exp(mm), 30) if t > 0 else None}
            if t > 0: row[o]["k_eff"] = row[o]["hill30_expM"] / row[o]["hill30_c"]
        rows.append(row)
    def med(lo, hi):
        v = [r[o]["k_eff"] for r in rows if lo <= r["t"] <= hi for o in ("p2", "re", "im") if r[o].get("k_eff") is not None]
        return float(np.median(v)) if v else None
    return {"rows": rows, "k_eff_median_330_880": med(330, 880), "k_eff_median_990_1100": med(990, 1100), "meta": meta}


def analysis_sens_b(a, meta):
    a = {k: (np.asarray(v, float) if k in ("L2", "LF", "G_bt", "G_seam", "Dw_bt", "Dw_seam", "p2") else v) for k, v in a.items()}
    t = a["t"]; rows = []; N = a["L2"].shape[1]; n1 = max(1, N // 100); lam_b = meta.get("lambda_b")
    for i, tt in enumerate(t):
        if tt == 0: continue
        L = a["L2"][i]; J = np.exp(L); J3 = J ** 3; top = np.argsort(L)[::-1][:n1]; Gt = a["LF"][i] - math.log(math.sqrt(7.0))
        rows.append({"t": float(tt), "log10J_q50": float(np.median(L) / math.log(10)), "log10J_q99": float(np.quantile(L, .99) / math.log(10)),
                     "log10J_q999": float(np.quantile(L, .999) / math.log(10)), "log10J_max": float(L.max() / math.log(10)), "hill100": hill(J, 100), "hill200": hill(J, 200),
                     "log10_EJ3": float(np.log10(J3.mean())), "top1pct_share_J3": float(J3[top].sum() / J3.sum()),
                     "top1pct_frac_growth_bt": float(a["G_bt"][i, top].sum() / Gt[top].sum()), "top1pct_frac_growth_seam": float(a["G_seam"][i, top].sum() / Gt[top].sum()),
                     "top1pct_frac_time_bt": float(a["Dw_bt"][i, top].mean() / tt), "all_frac_time_bt": float(a["Dw_bt"][i].mean() / tt),
                     "top1pct_frac_time_seam": float(a["Dw_seam"][i, top].mean() / tt), "rho_logJ_Dwbt": spearman(L, a["Dw_bt"][i]),
                     "p2_sd": float(np.std(a["p2"][i] * a["w"] * N)) , "p2_absmax": float(np.max(np.abs(a["p2"][i])))})
    r = {"rows": rows, "meta": meta}
    def at(tt, k): return next((x[k] for x in rows if abs(x["t"] - tt) < 1e-9), None)
    e1, e2 = at(220.0, "log10_EJ3"), at(660.0, "log10_EJ3")
    r["rate_EJ3_220_660"] = (e2 - e1) * math.log(10) / 440.0 if e1 is not None and e2 is not None else None
    if "ts_LF" in a:
        LF = a["ts_LF"].astype(float); X = a["ts_X"].astype(float); ts = a["ts_t"]; idx = a["ts_idx"]; dw = []
        for rank in (0, 1, 2, 3, 4, 29, 199):
            j = rank; i = np.where(np.abs(X[:, j]) < 0.1)[0]                       # the first ts_n_top stored columns are in rank order
            if i.size < 2: dw.append({"rank": rank + 1, "dwell": 0.0}); continue
            runs = np.split(i, np.where(np.diff(i) != 1)[0] + 1); q = max(runs, key=len)
            dur = float(ts[q[-1]] - ts[q[0]]); rate = float((LF[q[-1], j] - LF[q[0], j]) / dur) if dur > 0 else None
            dw.append({"rank": rank + 1, "t0": float(ts[q[0]]), "t1": float(ts[q[-1]]), "dwell": dur, "rate": rate, "rate_over_lambda_b": (rate / lam_b) if (rate and lam_b) else None,
                       "Ex_over_Vb": float(a["Ex"][idx[j]] / meta["Vb"])})
        r["long_dwells"] = dw
    return r


def hypotheses(sb, sa):
    g = lambda c, t, k: next((x[k] for x in sb[c]["rows"] if abs(x["t"] - t) < 1e-9), None) if c in sb else None
    h1 = all((g("HOX", t, "hill100") or 0) > 4 for t in (660.0, 770.0, 880.0, 990.0, 1100.0)) if "HOX" in sb else None
    h2 = all((g(c, 660.0, "hill100") or 99) <= 2 for c in ("DW", "DW_PBME", "DWshift", "DW0")) if all(c in sb for c in ("DW", "DW_PBME", "DWshift", "DW0")) else None
    h3 = (g("DWshift", 660.0, "top1pct_frac_growth_bt") > g("DWshift", 660.0, "top1pct_frac_growth_seam")) if "DWshift" in sb else None
    k = sa.get("k_eff_median_330_880") if sa else None; h4 = (2.0 <= k <= 3.5) if k is not None else None
    return {"H1_HOX_no_heavy_tail": h1, "H2_barrier_cases_heavy_tail": h2, "H3_DWshift_growth_at_barrier": h3, "H4_k_eff_in_2_3.5": h4, "k_eff_330_880": k}


def sens_figure(path, sb_arrays, sa_arrays):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = {"DW": "#2a78d6", "DW_PBME": "#eb6834", "DWshift": "#1baf7a", "DW0": "#eda100", "HOX": "#e87ba4"}
    LBL = {"DW": "benchmark (PF ring)", "DW_PBME": "benchmark (PBME draws)", "DWshift": "seam moved to x = -0.35", "DW0": "barrier, no coupling", "HOX": "CI, no barrier (HOX)"}
    LS = {"DW": "-", "DW_PBME": (0, (6, 2)), "DWshift": (0, (2, 1.5)), "DW0": (0, (8, 2, 2, 2)), "HOX": "-"}; INK, MUTED = "#2b2b2a", "#8a8984"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6})
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.9), constrained_layout=True)
    if "DW" in sb_arrays and "ts_LF" in sb_arrays["DW"]:
        b = sb_arrays["DW"]; t = b["ts_t"]; X = b["ts_X"]; LF = b["ts_LF"] / np.log(10); a = ax[0]
        a.plot(t, b["ts_LF_median"] / np.log(10), color=MUTED, lw=1.2, label="ensemble median")
        for n, j in enumerate((0, 29, 199)):
            a.plot(t, LF[:, j], color=C["DW"], lw=0.9, label="ranks 1, 30, 200 at t = 1100" if n == 0 else None)
            a.plot(t, np.where(np.abs(X[:, j]) < 0.1, LF[:, j], np.nan), color=C["DW_PBME"], lw=3.0, solid_capstyle="butt", label="while |x| < 0.1 (barrier top = seam)" if n == 0 else None)
        a.set_xlabel("t (a.u.)"); a.set_ylabel(r"$\log_{10}\|\tilde J(t,0)\|_F$"); a.set_title("(a) where the stretching happens", loc="left", color=INK); a.legend(frameon=False, fontsize=7.5, loc="upper left")
    a = ax[1]
    for c in SENS_CASES:
        if c not in sb_arrays: continue
        r = sb_arrays[c]; it = int(np.argmin(abs(r["t"] - 660.0))); J = np.sort(np.exp(np.asarray(r["L2"][it], float))); p = 1.0 - np.arange(J.size) / J.size
        a.loglog(J, p, color=C[c], ls=LS[c], lw=1.4, label=LBL[c])
    jj = np.array([40, 4e3]); a.loglog(jj, 0.0075 * (jj / 40) ** -1.0, color=INK, lw=0.8, ls=":", label=r"slope $-1$ (hyperbolic dwell)")
    a.set_xlabel(r"$j$"); a.set_ylabel(r"$P(\|\tilde J(660,0)\|_2>j)$"); a.set_title("(b) sensitivity tail at t = 660", loc="left", color=INK); a.legend(frameon=False, fontsize=7.2, loc="upper right")
    if sa_arrays is not None:
        A = sa_arrays; T = A["T"]; M = A["M"]; dO = A["dO"]; nb = dO.shape[-1] // 100
        idx = np.array([[[100 * i + 25 * k + j for k in range(4)] for j in range(25)] for i in range(nb)]).reshape(nb * 25, 4)
        ts = [x for x in T if x >= 165]; hj = np.array([hill(np.exp(M[int(np.where(T == x)[0][0])][idx].max(1)), 30) for x in ts]); a = ax[2]
        for o, nm, mk, col in ((0, r"$\rho_{22}$", "o", C["DW"]), (1, r"Re $\rho_{12}$", "s", C["DW_PBME"]), (2, r"Im $\rho_{12}$", "^", C["DWshift"])):
            a.semilogy(ts, [hill(dO[int(np.where(T == x)[0][0]), o][idx].mean(1), 30) for x in ts], ls="none", marker=mk, ms=3.6, mfc="none", mec=col, mew=1.0, label=f"CCT correction, {nm}")
        a.semilogy(ts, hj / 3, color=INK, lw=1.3, label=r"$\alpha_J/3$"); a.semilogy(ts, hj / 2, color=MUTED, lw=1.0, ls="--", label=r"$\alpha_J/2$")
        for y in (1.0, 2.0): a.axhline(y, color=MUTED, lw=0.7, ls=":")
        a.set_xlabel("t (a.u.)"); a.set_ylabel("Hill tail index (k = 30 orbits)"); a.set_title("(c) production PF-CCT draws", loc="left", color=INK); a.legend(frameon=False, fontsize=7.2, loc="upper right")
    fig.savefig(path, dpi=170); plt.close(fig)
