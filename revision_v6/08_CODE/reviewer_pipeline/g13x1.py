"""G13-2D-CI Amendment A5.1 (02_ALGORITHMS/G13CI_AMENDMENT_A5_1.md), analysis.  Pure functions of verified unit arrays; deterministic.
(1) Item 1: D1-ext, the QCLE-vs-QM categories and PBME vs the QCLE reference on the registered saved grid t = 11 j (j = 1..100); the A3
    PBME-vs-QM categories on the saved grid.  The A5 as-run evaluation (the 37 PF analysis times) is reproduced beside them.
(2) Item 3: R^448 = S_448 (dt 1) and u_448 = max over the seven nearest saves of
    max(|S_448 - S_320|, |S_448 - S_256|) + |R^ext - S_256| + |S_y24 - S_y32| + |S_y32 - QS_base| + |QS_ry - QS_base|;
    the window t_c^448 (the A5 rule); gate Y.
(3) Item 4: the tests (a)-(e).
The units QX_y24 and QX_448 are run by the unchanged A5 solver (g13x.run_qx)."""
import numpy as np
from . import g13x, rev1

EOBS, QOBS = g13x.EOBS, g13x.QOBS; OBS5 = EOBS + ("right",); EPS, Z, NEFF_MIN = g13x.EPS, g13x.Z, g13x.NEFF_MIN
HW = 3                                  # item 3: maximum over the saves t_k with |k - j| <= 3
Y_GATE = 1e-3                           # item 2: gate Y
D1_THRESHOLD = 0.05                     # registered D1 rule (A3 G, A5 item 1)
C3A_LIMIT = 1e-4
T_A6 = (242.0, 264.0, 286.0, 308.0, 330.0, 440.0, 550.0)
cat, window = g13x.cat, g13x.window      # the registered category and window rules, unchanged


def wmax(a, h=HW):
    """max over the 2h + 1 nearest saves, truncated at both ends of the saved grid."""
    a = np.asarray(a, float); n = len(a)
    return np.array([a[max(0, j - h):min(n, j + h + 1)].max() for j in range(n)])


def gate_y(Sy24, Sy32, obs=OBS5):
    """Item 2: g_y = max over the saved times and the five observables of |S_y24 - S_y32|."""
    d = {o: float(np.max(np.abs(np.asarray(Sy24[o], float) - np.asarray(Sy32[o], float)))) for o in obs}
    return max(d.values()), d


def ref_ext(X5, G, obs=OBS5):
    """A5 item 4, unchanged: R^ext = (4 S_256(dt 0.5) - S_256(dt 1))/3, u_Q^ext = |S_320 - S_256| + |R^ext - S_256(dt 0.5)| + |S_y32 - QS_base|."""
    S256, S256h, S320, Sy, Sb = X5["QX_256"], X5["QX_256h"], X5["QX_320"], X5["QX_y32"], G["QS_base"]
    R = {o: (4 * S256h[o] - S256[o]) / 3 for o in obs}
    u = {o: np.abs(S320[o] - S256[o]) + np.abs(R[o] - S256h[o]) + np.abs(Sy[o] - Sb[o]) for o in obs}
    return R, u


def ref_448(X51, X5, G, Rext, obs=OBS5):
    """Item 3: R^448 = S_448 (dt 1), its three terms at every save and u_448 (seven-save maximum of their sum)."""
    S448, S320, S256, Sy24, Sy32, Sb, Sry = X51["QX_448"], X5["QX_320"], X5["QX_256"], X51["QX_y24"], X5["QX_y32"], G["QS_base"], G["QS_ry"]
    dx = {o: np.maximum(np.abs(S448[o] - S320[o]), np.abs(S448[o] - S256[o])) for o in obs}
    dt = {o: np.abs(Rext[o] - S256[o]) for o in obs}
    dy = {o: np.abs(Sy24[o] - Sy32[o]) + np.abs(Sy32[o] - Sb[o]) + np.abs(Sry[o] - Sb[o]) for o in obs}
    u = {o: wmax(dx[o] + dt[o] + dy[o]) for o in obs}
    R = {o: np.array(S448[o], float) for o in obs}
    return R, u, {"dx": dx, "dt": dt, "dy": dy}


def ref_a3(G, obs=OBS5):
    """The A3 reference on the base grid: R^A3 = (4 QS_dt2 - QS_base)/3, u_Q^A3 = max over Gc, rx, ry of |S - QS_base| + |R^A3 - QS_dt2|."""
    b0, b2 = G["QS_base"], G["QS_dt2"]; gv = [G[u] for u in ("QS_gc", "QS_rx", "QS_ry")]
    R = {o: (4 * b2[o] - b0[o]) / 3 for o in obs}
    return R, {o: np.max([np.abs(v[o] - b0[o]) for v in gv], 0) + np.abs(R[o] - b2[o]) for o in obs}


def saved_idx(ts, lo, hi):
    """Indices of the saved times t with lo < t <= hi."""
    ts = np.asarray(ts, float); return np.where((ts > lo + 1e-9) & (ts <= hi + 1e-9))[0]


def d1(R, u, qm, uQM, ts, idx, tc, c3a_pass, obs=OBS5):
    """The registered D1 rule over the given saved indices: max of |R - QM| - u - u_QM over them and over the observables."""
    if len(idx) == 0:
        return {"window": [0.0, float(tc)], "n_times": 0, "max_gap_minus_u": None, "qcle_fails": False, "note": "empty window"}
    idx = np.asarray(idx); v = {o: np.abs(R[o][idx] - qm[o][idx]) - u[o][idx] - uQM[o][idx] for o in obs}
    per = {o: float(v[o].max()) for o in obs}; mx = max(per.values()); o_star = next(o for o in obs if per[o] == mx); k = int(np.argmax(v[o_star]))
    ge = [{"obs": o, "t": float(ts[idx[i]]), "value": float(v[o][i])} for o in obs for i in np.where(v[o] >= D1_THRESHOLD)[0]]
    return {"window": [0.0, float(tc)], "n_times": int(len(idx)), "max_gap_minus_u": mx, "argmax": {"obs": o_star, "t": float(ts[idx[k]])},
            "per_obs": per, "max_abs_gap": {o: float(np.abs(R[o][idx] - qm[o][idx]).max()) for o in obs},
            "saves_ge_threshold": ge, "qcle_fails": bool(mx >= D1_THRESHOLD and c3a_pass)}


def qcle_vs_qm(R, u, qm, uQM, ts, idx, obs=EOBS):
    """Registered categories of the QCLE vs QM (no statistical term; u = u_ref + u_QM) at the given saved indices."""
    c = dict.fromkeys("ABU", 0); rows = []
    for o in obs:
        for i in idx:
            e = float(R[o][i] - qm[o][i]); uu = float(u[o][i] + uQM[o][i]); k = cat(e, 0.0, uu); c[k] += 1
            rows.append({"obs": o, "t": float(ts[i]), "qcle": float(R[o][i]), "u_qcle": float(u[o][i]), "qm": float(qm[o][i]),
                         "u_qm": float(uQM[o][i]), "qcle_minus_qm": e, "cat": k})
    return c, rows


def method_estimates(G, p, ts, tk):
    """PBME (projected, pooled as G13) at every save; PF-PBME and PF-CCT (A4 estimator) at the 37 analysis times; the same expressions as
    g13x.analysis.  Values are dicts obs -> (mean, se, n_eff or None)."""
    PB = rev1.pb_stats([G[f"PB_b{i:02d}"] for i in range(6)], rev1.p_up0(p), ts); mom = rev1.Moments()
    for i in range(10): mom.add(G[f"PF_b{i:02d}"]["obs"])
    PF = {o: (mom.m[:, j], mom.se()[:, j], None) for j, o in enumerate(EOBS)}
    cg = np.concatenate([rev1.orbit_means(G[f"PQ_b{i:02d}"]["dO"]) for i in range(40)], -1); nB = cg.shape[-1]; CCT = {}
    for j, o in enumerate(QOBS):
        sc = cg[:, j].std(-1, ddof=1) / np.sqrt(nB); CCT[o] = (PF[o][0] + cg[:, j].mean(-1), np.sqrt(PF[o][1] ** 2 + sc ** 2), rev1.kish(cg[:, j]))
    return {"PBME": {o: v + (None,) for o, v in PB.items()}, "PF-PBME": PF, "PF-CCT": CCT}


def a6_estimates(table_rows):
    """PF-CCT of A6 (CL-CCT) at T_A6 from table_clcct.csv rows: obs -> {t: (value, se)}."""
    out = {o: {} for o in QOBS}
    for r in table_rows:
        out[r["obs"]][float(r["t"])] = (float(r["pfcct_a6"]), float(r["pfcct_a6_se"]))
    miss = [(o, t) for o in QOBS for t in T_A6 if t not in out[o]]
    if miss: raise ValueError(f"A6 table: missing cells {miss}")
    return out


def methods_vs(R, u, ts, tk, est, a6, lo, hi, pbme_times):
    """Registered categories of the methods vs a QCLE reference (R, u on the saved grid) at their registered times in (lo, hi].
    pbme_times: 'saved' (registered) or 'analysis' (the A5 as-run evaluation).  PF-CCT (A4): X where n_eff < 20."""
    ts = np.asarray(ts, float); ik = rev1._idx(ts, tk); counts = {}; rows = []
    def put(name, o, i, m, s, ne):
        x = ne is not None and ne < NEFF_MIN; e = float(m - R[o][i]); k = "X" if x else cat(e, s, u[o][i]); counts[name][k] += 1
        rows.append({"method": name, "obs": o, "t": float(ts[i]), "value": float(m), "se": float(s), "neff": None if ne is None else float(ne),
                     "qcle": float(R[o][i]), "u_qcle": float(u[o][i]), "e_qcle": e, "cat": k})
    sel = lambda i: lo + 1e-9 < ts[i] <= hi + 1e-9
    counts["PBME"] = dict.fromkeys("ABUX", 0); V = est["PBME"]
    for o in V:
        if pbme_times == "saved":
            for i in range(len(ts)):
                if sel(i): put("PBME", o, i, V[o][0][i], V[o][1][i], None)
        else:
            for k, i in enumerate(ik):
                if sel(i): put("PBME", o, i, V[o][0][i], V[o][1][i], None)
    for name in ("PF-PBME", "PF-CCT"):
        counts[name] = dict.fromkeys("ABUX", 0); V = est[name]
        for o in V:
            for k, i in enumerate(ik):
                if sel(i): put(name, o, i, V[o][0][k], V[o][1][k], None if V[o][2] is None else V[o][2][k])
    if a6 is not None:
        counts["PF-CCT (A6)"] = dict.fromkeys("ABUX", 0); i6 = rev1._idx(ts, T_A6)
        for o in QOBS:
            for t, i in zip(T_A6, i6):
                if sel(i): put("PF-CCT (A6)", o, i, a6[o][t][0], a6[o][t][1], None)
    return counts, rows


def a3_pbme_vs_qm(est, qm, uQM, ts, idx):
    """A3 categories of PBME vs QM (u = u_QM) at the given saved indices."""
    c = dict.fromkeys("ABU", 0); rows = []; V = est["PBME"]
    for o in EOBS:
        for i in idx:
            e = float(V[o][0][i] - qm[o][i]); k = cat(e, V[o][1][i], uQM[o][i]); c[k] += 1
            rows.append({"obs": o, "t": float(ts[i]), "pbme": float(V[o][0][i]), "se": float(V[o][1][i]), "qm": float(qm[o][i]),
                         "u_qm": float(uQM[o][i]), "e_qm": e, "cat": k})
    return c, rows


def _same_times(ts, named):
    for nm, a in named:
        if len(a["t"]) != len(ts) or not np.allclose(a["t"], ts, atol=1e-9): raise ValueError(f"{nm}: saved times differ from QM_base")


def analysis(G, X5, X51, p, a6_rows, tc_a3=121.0, a5_res=None, est=None, gate=Y_GATE):
    """G: verified G13 units (dict-like); X5: the A5 QX units; X51: the A5.1 QX units present (QX_y24, QX_448; possibly empty);
    a6_rows: rows of the A6 table; a5_res: the A5 results_g13x.json (for the as-run record); est: method_estimates (computed if None);
    gate: the gate-Y limit applied in stage U (the registered Y_GATE in production; stage 0 enforces it).  Returns (res, tables)."""
    tk = rev1.g13_times(); qm = G["QM_base"]; ts = np.asarray(qm["t"], float); ik = rev1._idx(ts, tk)
    _same_times(ts, [("QS_base", G["QS_base"]), ("QS_ry", G["QS_ry"])] + list(X5.items()) + list(X51.items()))
    qv = [G[u] for u in ("QM_grid2", "QM_dt2", "QM_box15")]; uQM = {o: np.max([np.abs(v[o] - qm[o]) for v in qv], 0) for o in OBS5}
    c3a_37 = float(max(np.max(uQM[o][ik]) for o in EOBS)); c3a_saved = float(max(np.max(uQM[o][1:]) for o in EOBS))
    est = method_estimates(G, p, ts, tk) if est is None else est; a6 = a6_estimates(a6_rows)
    res = {"t_analysis": tk.tolist(), "n_saved": int(len(ts) - 1),
          "C3a": {"u_QM_max_37": c3a_37, "u_QM_max_saved": c3a_saved, "pass": bool(c3a_saved <= C3A_LIMIT)}}
    tables = {}
    # ---- the A5 reference: as run (37 times) and on the registered saved grid
    Rx, ux = ref_ext(X5, G); tcx = window(ts, ux); win37 = tk <= tcx + 1e-9
    asrun = {"t_c_ext": tcx, "D1": d1(Rx, ux, qm, uQM, ts, ik[win37], tcx, c3a_37 <= C3A_LIMIT),
             "categories": qcle_vs_qm(Rx, ux, qm, uQM, ts, ik[win37])[0],
             "methods": methods_vs(Rx, ux, ts, tk, est, None, tc_a3, tcx, "analysis")[0]}
    ix = saved_idx(ts, 0.0, tcx); cx, rx_rows = qcle_vs_qm(Rx, ux, qm, uQM, ts, ix); mx_c, mx_rows = methods_vs(Rx, ux, ts, tk, est, a6, tc_a3, tcx, "saved")
    a5s = {"t_c_ext": tcx, "D1": d1(Rx, ux, qm, uQM, ts, ix, tcx, res["C3a"]["pass"]), "categories": cx, "methods": mx_c}
    res["A5_as_run_recomputed"] = asrun; res["A5_rule_on_saved_grid"] = a5s
    if a5_res is not None:
        res["A5_as_run_record"] = {"t_c_ext": a5_res["t_c_ext"], "D1_max_gap_minus_u": a5_res["D1_ext"]["max_gap_minus_u"],
                                   "categories": a5_res["QCLE_vs_QM_categories"], "methods": a5_res["methods_vs_QCLE_ext_counts_in_extended_part"]}
    # ---- A3 PBME vs QM: as run (37 times) and on the saved grid
    res["A3_PBME_vs_QM"] = {"at_37_times": a3_pbme_vs_qm(est, qm, uQM, ts, ik)[0]}; c3, a3_rows = a3_pbme_vs_qm(est, qm, uQM, ts, np.arange(1, len(ts)))
    res["A3_PBME_vs_QM"]["saved_grid"] = c3; tables["a3_pbme"] = a3_rows
    # ---- the A5.1 reference
    qrows = {(r["obs"], r["t"]): {"obs": r["obs"], "t": r["t"], "qm": r["qm"], "u_qm": r["u_qm"], "qcle_ext": r["qcle"], "u_qcle_ext": r["u_qcle"],
                                    "cat_ext": r["cat"]} for r in rx_rows}
    for o in EOBS:
        for i in range(1, len(ts)):
            qrows.setdefault((o, float(ts[i])), {"obs": o, "t": float(ts[i]), "qm": float(qm[o][i]), "u_qm": float(uQM[o][i]), "qcle_ext": float(Rx[o][i]),
                                                "u_qcle_ext": float(ux[o][i]), "cat_ext": None})
    mrows = [dict(r, reference="R_ext") for r in mx_rows]
    if "QX_y24" in X51:
        g, gd = gate_y(X51["QX_y24"], X5["QX_y32"])
        res["gate_Y"] = {"g_y": g, "per_obs": gd, "limit": float(gate), "registered_limit": Y_GATE, "pass": bool(g <= float(gate))}
    if "QX_448" in X51 and "QX_y24" in X51:
        R4, u4, terms = ref_448(X51, X5, G, Rx); tc4 = window(ts, u4); i4 = saved_idx(ts, 0.0, tc4)
        c4, r4_rows = qcle_vs_qm(R4, u4, qm, uQM, ts, i4); m4, m4_rows = methods_vs(R4, u4, ts, tk, est, a6, tc_a3, tc4, "saved")
        w4 = ts <= tc4 + 1e-9; both = (ts > 0) & w4 & (ts <= tcx + 1e-9)
        exc = [{"obs": o, "t": float(ts[i]), "diff": float(abs(R4[o][i] - Rx[o][i])), "u_sum": float(u4[o][i] + ux[o][i])}
               for o in OBS5 for i in np.where(both & (np.abs(R4[o] - Rx[o]) > u4[o] + ux[o]))[0]]
        Ra3, ua3 = ref_a3(G); w3 = (ts > 0) & (ts <= tc_a3 + 1e-9) & w4
        res["A5_1"] = {"t_c_448": tc4, "u_448_max_in_window": {o: float(u4[o][w4].max()) for o in OBS5},
                       "u_448_terms_max_in_window": {o: {k: float(terms[k][o][w4].max()) for k in ("dx", "dt", "dy")} for o in OBS5},
                       "u_448_first_exceed": {o: (float(ts[np.argmax(u4[o] > EPS)]) if (u4[o] > EPS).any() else None) for o in OBS5},
                       "diff_448_320_max": {o: float(np.max(np.abs(X51["QX_448"][o] - X5["QX_320"][o]))) for o in OBS5},
                       "diff_448_256_max": {o: float(np.max(np.abs(X51["QX_448"][o] - X5["QX_256"][o]))) for o in OBS5},
                       "sentinels_max_all": {u: {k: float(np.max(X51[u][k])) for k in ("bx", "by", "bPx", "bPy")} for u in ("QX_y24", "QX_448")},
                       "trace_drift_max": {u: float(np.max(np.abs(X51[u]["trace"] - X51[u]["trace"][0]))) for u in ("QX_y24", "QX_448")},
                       "herm_max": {u: float(np.max(X51[u]["herm"])) for u in ("QX_y24", "QX_448")},
                       "D1": d1(R4, u4, qm, uQM, ts, i4, tc4, res["C3a"]["pass"]), "categories": c4, "methods": m4,
                       "consistency_with_R_ext": {"n_compared": int(both.sum()) * len(OBS5), "n_exceed": len(exc), "exceedances": exc[:200]},
                       "consistency_with_A3_on_0_121": {o: {"max_abs_diff": float(np.max(np.abs(R4[o] - Ra3[o])[w3])) if w3.any() else None,
                                                            "n_exceed": int(np.sum((np.abs(R4[o] - Ra3[o]) > u4[o] + ua3[o])[w3]))} for o in OBS5}}
        for r in r4_rows: qrows[(r["obs"], r["t"])].update(qcle_448=r["qcle"], u_qcle_448=r["u_qcle"], cat_448=r["cat"])
        for o in EOBS:
            for i in range(1, len(ts)): qrows[(o, float(ts[i]))].setdefault("qcle_448", float(R4[o][i])); qrows[(o, float(ts[i]))].setdefault("u_qcle_448", float(u4[o][i]))
        mrows += [dict(r, reference="R_448") for r in m4_rows]
    keys = ("obs", "t", "qm", "u_qm", "qcle_ext", "u_qcle_ext", "cat_ext", "qcle_448", "u_qcle_448", "cat_448")
    tables["qcle_vs_qm"] = [{k: r.get(k) for k in keys} for r in sorted(qrows.values(), key=lambda r: (EOBS.index(r["obs"]), r["t"]))]
    tables["methods"] = mrows
    return res, tables
