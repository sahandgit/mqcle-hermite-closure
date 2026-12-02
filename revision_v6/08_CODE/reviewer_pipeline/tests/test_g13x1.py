"""Self-tests of G13-2D-CI Amendment A5.1 (stage 1 of g13x1_cli; registration item 5).  Each test returns a small record or raises.
Environment (set by stage 1): G13X_G13_UNITS, G13X_G13_CONFIG, G13X1_A5_DIR, G13X1_A6_TABLE, G13X1_G13_RESULTS, G13X1_CONFIG."""
import csv, json, os, shutil, tempfile
from pathlib import Path
import numpy as np
import yaml
from reviewer_pipeline import g13x, g13x1, rev1
from reviewer_pipeline.g13ci_model import params_from
from reviewer_pipeline.util import load_unit

ROOT = Path(__file__).resolve().parents[3]
_C = {}


def _env(k, default): return Path(os.environ.get(k, str(default)))


class _G(dict):
    """Verified G13 unit arrays (PF units, 118 MB each, are not cached)."""
    def __init__(self, d): super().__init__(); self.d = Path(d)
    def __missing__(self, uid):
        got = load_unit(self.d, uid)
        if got is None: raise KeyError(f"{uid}: missing or failing its hash in {self.d}")
        if uid.startswith("PF_"): return got[1]
        self[uid] = got[1]; return got[1]


def _data():
    if "G" not in _C:
        g13cfg = yaml.safe_load(_env("G13X_G13_CONFIG", ROOT / "configs" / "g13ci_v1.yaml").read_text())
        G = _G(_env("G13X_G13_UNITS", ROOT / "13_PIPELINE_RESULTS" / "G13_2DCI_v1" / "units")); a5 = _env("G13X1_A5_DIR", ROOT / "13_PIPELINE_RESULTS" / "G13_2DCI_A5")
        X5 = {}
        for u in ("QX_y32", "QX_256", "QX_256h", "QX_320"):
            got = load_unit(a5 / "units", u); assert got is not None, f"A5 unit {u} missing or failing its hash"; X5[u] = got[1]
        with open(_env("G13X1_A6_TABLE", ROOT / "13_PIPELINE_RESULTS" / "G13_2DCI_A6" / "table_clcct.csv"), newline="", encoding="utf-8") as f: a6 = list(csv.DictReader(f))
        p = params_from(g13cfg["model"]); ts = np.asarray(G["QM_base"]["t"], float)
        _C.update(G=G, X5=X5, a6=a6, p=p, a5res=json.loads((a5 / "results_g13x.json").read_text()), est=g13x1.method_estimates(G, p, ts, rev1.g13_times()))
    return _C


def _analysis(X51):
    key = ("analysis",) + tuple(sorted(X51))
    if key not in _C: d = _data(); _C[key] = g13x1.analysis(d["G"], d["X5"], X51, d["p"], d["a6"], 121.0, d["a5res"], est=d["est"])
    return _C[key]


def test_registered_constants_and_config():
    """Item 2-4 constants in the code, and the production configuration carries the registered units and gate (stage 0 checks it too)."""
    from reviewer_pipeline.g13x1_cli import REGISTERED_UNITS, est
    assert g13x1.HW == 3 and g13x1.Y_GATE == 1e-3 and g13x1.D1_THRESHOLD == 0.05 and g13x1.C3A_LIMIT == 1e-4
    assert g13x1.T_A6 == (242.0, 264.0, 286.0, 308.0, 330.0, 440.0, 550.0) and g13x1.EPS == 0.005 and g13x1.NEFF_MIN == 20.0
    cfg = yaml.safe_load(_env("G13X1_CONFIG", ROOT / "configs" / "g13x1_v1.yaml").read_text())
    assert not cfg.get("vm_test", False) and [dict(u) for u in cfg["units"]] == REGISTERED_UNITS and float(cfg["gate_y"]) == 1e-3
    g13cfg = yaml.safe_load(_env("G13X_G13_CONFIG", ROOT / "configs" / "g13ci_v1.yaml").read_text())
    h, g = est(cfg, g13cfg, REGISTERED_UNITS[1]); assert g <= float(cfg["resources"]["max_ram_gb"]), g
    assert float(g13cfg["T"]) == 1100.0 and int(g13cfg["n_out"]) == 100
    return {"QX_448_est_h": round(h, 2), "QX_448_est_peak_gb": round(g, 2)}


def test_rules_synthetic():
    """wmax (ends included), the window rule with the windowed u, D1 (max, argmax, list, C3a), categories, gate Y."""
    a = np.array([0, 5, 0, 0, 0, 0, 0, 0, 1.0]); w = g13x1.wmax(a)
    assert np.array_equal(w, [5, 5, 5, 5, 5, 1, 1, 1, 1]), w
    ts = np.arange(0.0, 110.0, 11.0); u = {o: np.full(10, 1e-3) for o in g13x1.EOBS}; u["re"][6] = 0.006
    assert g13x.window(ts, u) == 55.0 and g13x.window(ts, {o: g13x1.wmax(v) for o, v in u.items()}) == 22.0
    n = len(ts); R = {o: np.zeros(n) for o in g13x1.OBS5}; qm = {o: np.zeros(n) for o in g13x1.OBS5}; uu = {o: np.zeros(n) for o in g13x1.OBS5}
    R["right"][5] = 0.07; uu["right"][5] = 0.01; R["im"][7] = 0.055; uQM = {o: np.zeros(n) for o in g13x1.OBS5}
    idx = g13x1.saved_idx(ts, 0.0, 99.0); d = g13x1.d1(R, uu, qm, uQM, ts, idx, 99.0, True)
    assert abs(d["max_gap_minus_u"] - 0.06) < 1e-15 and d["argmax"] == {"obs": "right", "t": 55.0} and d["qcle_fails"]
    assert sorted((x["obs"], x["t"]) for x in d["saves_ge_threshold"]) == [("im", 77.0), ("right", 55.0)]
    assert not g13x1.d1(R, uu, qm, uQM, ts, idx, 99.0, False)["qcle_fails"]
    assert g13x1.d1(R, uu, qm, uQM, ts, g13x1.saved_idx(ts, 0.0, 0.0), 0.0, True)["max_gap_minus_u"] is None
    R2 = {o: np.zeros(4) for o in g13x1.EOBS}; R2["p2"][1:] = [0.001, 0.02, 0.006]; u2 = {o: np.zeros(4) for o in g13x1.EOBS}; u2["p2"][3] = 0.002
    c, _ = g13x1.qcle_vs_qm(R2, u2, {o: np.zeros(4) for o in g13x1.EOBS}, {o: np.zeros(4) for o in g13x1.EOBS}, np.arange(4.0), [1, 2, 3], obs=("p2",))
    assert c == {"A": 1, "B": 1, "U": 1}, c
    g, per = g13x1.gate_y({o: np.arange(3.0) for o in g13x1.OBS5}, {o: np.arange(3.0) + (2e-3 if o == "up" else 0.0) for o in g13x1.OBS5})
    assert abs(g - 2e-3) < 1e-15 and per["p2"] == 0.0
    return {"ok": True}


def test_ref448_terms_synthetic():
    """Item 3 term by term on synthetic units: dx, dt (from S_256 at dt 1, not subtracted), dy (24->32->40->48), u_448, R^448 = S_448."""
    rng = np.random.default_rng(7); n = 12; mk = lambda: {o: rng.normal(size=n) for o in g13x1.OBS5}
    X5 = {k: mk() for k in ("QX_256", "QX_256h", "QX_320", "QX_y32")}; X51 = {k: mk() for k in ("QX_448", "QX_y24")}; G = {k: mk() for k in ("QS_base", "QS_ry")}
    Rext, uext = g13x1.ref_ext(X5, G); R4, u4, T = g13x1.ref_448(X51, X5, G, Rext)
    for o in g13x1.OBS5:
        S = lambda k: X5[k][o] if k in X5 else (X51[k][o] if k in X51 else G[k][o])
        re_ = (4 * S("QX_256h") - S("QX_256")) / 3; assert np.array_equal(Rext[o], re_)
        assert np.array_equal(uext[o], np.abs(S("QX_320") - S("QX_256")) + np.abs(re_ - S("QX_256h")) + np.abs(S("QX_y32") - S("QS_base")))
        dx = np.maximum(np.abs(S("QX_448") - S("QX_320")), np.abs(S("QX_448") - S("QX_256"))); dt = np.abs(re_ - S("QX_256"))
        dy = np.abs(S("QX_y24") - S("QX_y32")) + np.abs(S("QX_y32") - S("QS_base")) + np.abs(S("QS_ry") - S("QS_base")); tot = dx + dt + dy
        exp_u = np.array([tot[max(0, j - 3):j + 4].max() for j in range(n)])
        assert np.array_equal(T["dx"][o], dx) and np.array_equal(T["dt"][o], dt) and np.array_equal(T["dy"][o], dy) and np.array_equal(u4[o], exp_u)
        assert np.array_equal(R4[o], S("QX_448")) and np.all(u4[o] >= tot)
    return {"ok": True}


def test_a5_as_run_reproduced():
    """The A5.1 code reproduces the A5 as-run t_c^ext, D1-ext, QCLE-vs-QM categories and method counts from the A5 units (item 5)."""
    res, _ = _analysis({}); r = _data()["a5res"]; a = res["A5_as_run_recomputed"]
    assert a["t_c_ext"] == r["t_c_ext"] == 1100.0
    assert abs(a["D1"]["max_gap_minus_u"] - r["D1_ext"]["max_gap_minus_u"]) <= 1e-15, (a["D1"]["max_gap_minus_u"], r["D1_ext"]["max_gap_minus_u"])
    assert a["D1"]["qcle_fails"] == r["D1_ext"]["qcle_fails"] is False
    assert a["categories"] == r["QCLE_vs_QM_categories"] == {"A": 119, "B": 28, "U": 1}, a["categories"]
    assert a["methods"] == r["methods_vs_QCLE_ext_counts_in_extended_part"], (a["methods"], r["methods_vs_QCLE_ext_counts_in_extended_part"])
    return {"D1": a["D1"]["max_gap_minus_u"], "categories": a["categories"], "methods": a["methods"]}


def test_saved_grid_matches_independent_computation():
    """D1 and the categories on the registered saved grid with R^ext, against a direct computation (as 14_AUDIT/G13X_VERIFY/d1_saved_grid.py)
    and the post hoc values of registration item 0 (0.0553 at t = 638, right; >= 0.05 at 638, 671, 682; 214/170/16)."""
    res, _ = _analysis({}); d = _data(); G, X5 = d["G"], d["X5"]; s = res["A5_rule_on_saved_grid"]
    qm = G["QM_base"]; ts = qm["t"]; qv = [G[u] for u in ("QM_grid2", "QM_dt2", "QM_box15")]; best = (-1.0, None, None); ge = []; cnt = dict.fromkeys("ABU", 0)
    for o in g13x1.OBS5:
        R = (4 * X5["QX_256h"][o] - X5["QX_256"][o]) / 3
        u = np.abs(X5["QX_320"][o] - X5["QX_256"][o]) + np.abs(R - X5["QX_256h"][o]) + np.abs(X5["QX_y32"][o] - G["QS_base"][o])
        uq = np.max([np.abs(v[o] - qm[o]) for v in qv], 0)
        for i in range(1, len(ts)):
            v = abs(R[i] - qm[o][i]) - u[i] - uq[i]
            if v > best[0]: best = (v, o, ts[i])
            if v >= 0.05: ge.append((o, float(ts[i])))
            if o != "right":
                e = R[i] - qm[o][i]; k = "A" if abs(e) + u[i] + uq[i] <= 0.005 else ("B" if abs(e) - u[i] - uq[i] > 0.005 else "U"); cnt[k] += 1
    assert abs(s["D1"]["max_gap_minus_u"] - best[0]) <= 1e-15 and s["D1"]["argmax"] == {"obs": best[1], "t": float(best[2])}
    assert round(best[0], 4) == 0.0553 and best[1] == "right" and float(best[2]) == 638.0 and s["D1"]["qcle_fails"] is True
    assert sorted((x["obs"], x["t"]) for x in s["D1"]["saves_ge_threshold"]) == sorted(ge) == [("right", 638.0), ("right", 671.0), ("right", 682.0)]
    assert s["categories"] == cnt == {"A": 214, "B": 170, "U": 16}, (s["categories"], cnt)
    return {"D1": best[0], "t": float(best[2]), "categories": cnt}


def test_a3_pbme_37_reproduces_as_run():
    """The A3 PBME-vs-QM categories at the 37 analysis times equal the A3 record (results_g13ci.json, D2_PBME_vs_QM)."""
    res, _ = _analysis({}); rec = json.loads(_env("G13X1_G13_RESULTS", ROOT / "13_PIPELINE_RESULTS" / "G13_2DCI_v1" / "results_g13ci.json").read_text())
    r = rec["decisions"]["D2_PBME_vs_QM"]; a = res["A3_PBME_vs_QM"]["at_37_times"]
    assert a == {k: r[k] for k in "ABU"} and r.get("X", 0) == 0, (a, r)
    sg = res["A3_PBME_vs_QM"]["saved_grid"]; assert sum(sg.values()) == 400
    return {"at_37": a, "saved_grid": sg}


def test_end_to_end_with_stand_ins():
    """The whole A5.1 analysis and summary on stand-ins (QX_448 := QX_320, QX_y24 := QX_y32; not a result): A6 cells, counts, tables."""
    d = _data(); X51 = {"QX_448": d["X5"]["QX_320"], "QX_y24": d["X5"]["QX_y32"]}; res, tab = _analysis(X51); a = res["A5_1"]
    assert res["gate_Y"]["g_y"] == 0.0 and res["gate_Y"]["pass"] and res["gate_Y"]["limit"] == res["gate_Y"]["registered_limit"] == 1e-3
    ts = np.asarray(d["G"]["QM_base"]["t"], float); nw = int(np.sum((ts > 0) & (ts <= a["t_c_448"] + 1e-9)))
    assert sum(a["categories"].values()) == 4 * nw
    ne = int(np.sum((ts > 121 + 1e-9) & (ts <= a["t_c_448"] + 1e-9))); tk = rev1.g13_times(); n37 = int(np.sum((tk > 121 + 1e-9) & (tk <= a["t_c_448"] + 1e-9)))
    assert sum(a["methods"]["PBME"].values()) == 4 * ne and sum(a["methods"]["PF-PBME"].values()) == 4 * n37 and sum(a["methods"]["PF-CCT"].values()) == 3 * n37
    n6 = sum(1 for t in g13x1.T_A6 if t <= a["t_c_448"] + 1e-9); assert sum(a["methods"]["PF-CCT (A6)"].values()) == 3 * n6
    a6 = g13x1.a6_estimates(d["a6"]); rc = {(r["obs"], float(r["t"])): r for r in d["a6"]}
    assert all(a6[o][t] == (float(rc[(o, t)]["pfcct_a6"]), float(rc[(o, t)]["pfcct_a6_se"])) for o in g13x1.QOBS for t in g13x1.T_A6)
    assert len(tab["qcle_vs_qm"]) == 400 and all(r["qcle_448"] is not None for r in tab["qcle_vs_qm"])
    from reviewer_pipeline.g13x1_cli import summary
    tmp = Path(tempfile.mkdtemp()); base = dict(units={}, registration="x", registration_sha256="0" * 64, code_key="test", vm_test=True, native_windows_units=False)
    try:
        summary(dict(res, complete=True, **base), tmp); txt = (tmp / "SUMMARY_G13X1.md").read_text(encoding="utf-8")
        assert "QCLE fails by the D1 rule: " in txt and "VM TEST" in txt and "limit 0.001): PASS" in txt and "another limit" not in txt
        e = dict(a, t_c_448=0.0, D1={"window": [0.0, 0.0], "n_times": 0, "max_gap_minus_u": None, "qcle_fails": False, "note": "empty window"})
        summary(dict(res, A5_1=e, complete=True, **base), tmp); assert "is empty: no D1 value" in (tmp / "SUMMARY_G13X1.md").read_text(encoding="utf-8")
        g = g13x1.analysis(d["G"], d["X5"], {"QX_y24": d["X5"]["QX_y32"]}, d["p"], d["a6"], 121.0, d["a5res"], est=d["est"], gate=10.0)[0]
        assert "A5_1" not in g and g["gate_Y"]["limit"] == 10.0 and g["gate_Y"]["registered_limit"] == 1e-3 and g["gate_Y"]["pass"]
        summary(dict(g, complete=False, **base), tmp); t3 = (tmp / "SUMMARY_G13X1.md").read_text(encoding="utf-8")
        assert "QX_448 not available" in t3 and "registered limit 0.001; this test configuration uses another limit" in t3
    finally: shutil.rmtree(tmp, ignore_errors=True)
    return {"t_c_448_stand_in": a["t_c_448"], "D1_stand_in": a["D1"].get("max_gap_minus_u"), "categories_stand_in": a["categories"]}


ALL = [test_registered_constants_and_config, test_rules_synthetic, test_ref448_terms_synthetic, test_a5_as_run_reproduced,
       test_saved_grid_matches_independent_computation, test_a3_pbme_37_reproduces_as_run, test_end_to_end_with_stand_ins]
