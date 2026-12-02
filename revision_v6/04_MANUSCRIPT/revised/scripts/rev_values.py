#!/usr/bin/env python3
"""Numbers for the revised manuscript.

Reads hashed evidence files and writes ../paper_values_rev.tex (LaTeX macros) and ../paper_values_rev.json (provenance).
Every number in the revised text that is not in the submitted paper_values.tex must come from here.  The script refuses to
run if an input file differs from the hash recorded below (each hash was checked against the member of its registered
result package on the workstation, 2026-12-01).

Usage:  python3 rev_values.py --evidence /path/to/evidence_root
Evidence root layout (relative paths below) mirrors revision_v6/13_PIPELINE_RESULTS.
"""
import argparse, hashlib, json, math, os, re, sys
import pandas as pd

INPUTS = {
    # key: (relative path, sha256, provenance)
    "rev4_json": ("REV4_CI_DENSE/results_rev4_ci_dense.json", None,
                  "REV4-CI-DENSE (registered 2026-12-02): G13 PF and PQ units re-run with output every 11 a.u. to t = 495"),
    "rev4_table": ("REV4_CI_DENSE/table_rev4_ci_dense.csv", None, "REV4-CI-DENSE analysis (rev4_ci_dense_analysis.py)"),
    "rev4_cond_json": ("REV4_CI_DENSE/results_rev4_ci_cond.json", None, "REV4-CI-DENSE part 2: conditional estimator at 418-484 (rev4_ci_cond_analysis.py)"),
    "rev4_cond_table": ("REV4_CI_DENSE/table_rev4_ci_cond.csv", None, "REV4-CI-DENSE part 2: estimates"),
    "g12g": ("g12g/results_g12g.json",
             "ae925fc062087baa06d747f3701301a660a5df701825f8079475177cab06d42a",
             "G12-G (amendments A1, A2), package G12G_results_win32_20261122T131531Z.zip edceccb2cc34459c"),
    "a51_methods": ("G13_2DCI_A5_1/table_methods_vs_qcle_a51.csv",
                    "8caeb43c9dc0d67728b111c9821819bd2e1867571bb41a5edb9d438f5305c7aa",
                    "G13-2D-CI amendment A5.1, package results_g13x1.zip 6b8904dcce7831cb"),
    "a51": ("G13_2DCI_A5_1/results_g13x1.json",
            "dad0715a2b40774c627726f87f0a3c3d3038d570f2aea99293e45749eec4a6e4",
            "G13-2D-CI amendment A5.1, package results_g13x1.zip 6b8904dcce7831cb"),
    "rev2": ("REV2/results_rev2.json",
             "f67ae89cd1911061b56a85f245a8fb9e52bb7581718cd2e751d2f24c713ca365",
             "REV2, package results_rev2.zip 5c33953e778c4aa7"),
    "rev3": ("REV3/results_rev3.json",
             "0dff51f8ac085d357e61aa0e22bbb946e3daab061d3f08ad5edbaf69d7564f48",
             "REV3, package results_rev3.zip 86ebf31011aaf8fc"),
    "g13": ("G13_2DCI_v1/results_g13ci.json",
            "792d80a5adfd7cc5ae6457fe64688f86eea491169bfb381dceb65d32626ef3e0",
            "G13-2D-CI v1 (hash recorded in the A5.1 configuration)"),
    "g13cfg": ("configs/g13ci_v1.yaml",
               "65b9c1ca93fc4d8aa26354bdffb150ac17c1653deed0ce618951fbab9ab6b0f6",
               "G13-2D-CI configuration (hash recorded in the A5.1 configuration)"),
    "a51_qcle_qm": ("G13_2DCI_A5_1/table_qcle_vs_qm_saved_grid.csv", None,
                    "G13-2D-CI amendment A5.1, package results_g13x1.zip 6b8904dcce7831cb"),
    "cost": ("REV1/COST/cost_pipeline_units.csv",
             "8df043cd2bb039a59882ddb9311f209c6d31ae54d79e3510337a17e4927bbd95",
             "REV1, package results_rev1.zip 5f19254ca6e981ea"),
    "foc": ("REV1/FOC/focused_vs_qcle.json", None, "REV1, package results_rev1.zip 5f19254ca6e981ea"),
    "a6": ("G13_2DCI_A6/results_clcct.json", None, "G13-2D-CI amendment A6, package results_clcct.zip 4d56f3fb7cf04b00"),
    "dtp20": ("REV1/DT_P20/dt_tully_P20.json", "2db9ef04d8948293d12824cb279cdbe7643f092b310d9d372d58d7e84e3c285e", "REV1, package results_rev1.zip 5f19254ca6e981ea"),
    "dtci": ("REV1/DT_CI/dt_ci.json", "0f5b7f44f3763cdcd3c013b2d8adb1d88b502c19eb172f7721b57c408e830922", "REV1, package results_rev1.zip 5f19254ca6e981ea"),
    "a4": ("REV1/A4/results_g13ci_A4.json", "d77458f3df02bdb448d5497e1ec80f3139b9a5d5648be3236d2f0e015d28cb3b", "REV1, package results_rev1.zip 5f19254ca6e981ea"),
}


HASHES = {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sci(x, n=2):
    m, e = f"{x:.{n-1}e}".split("e"); return f"{m}\\times10^{{{int(e)}}}"


def load(root, key):
    rel, expected, _ = INPUTS[key]
    path = os.path.join(root, rel)
    if not os.path.exists(path) and rel.startswith("configs/"):
        path = os.path.join(root, "..", rel)          # workstation layout: revision_v6/configs next to 13_PIPELINE_RESULTS
    got = sha256(path)
    if expected is not None and got != expected:
        sys.exit(f"hash mismatch for {rel}: {got} != {expected}")
    HASHES[key] = got
    if rel.endswith(".json"):
        return json.load(open(path))
    if rel.endswith(".yaml"):
        import yaml
        return yaml.safe_load(open(path))
    return pd.read_csv(path)


def sig(x, n=2):
    """Round to n significant figures and return a plain decimal string."""
    if x == 0:
        return "0"
    d = n - 1 - int(math.floor(math.log10(abs(x))))
    d = max(d, 0)
    return f"{round(x, d):.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    a = ap.parse_args()
    macros, prov = {}, {}

    def put(name, value, source, note=""):
        macros[name] = value
        prov[name] = {"value": value, "source": source, "note": note}

    # ---- Tully dual avoided crossing: PF-CCT as the single algorithm (G12-G decision D4), state-2 population ----
    g = load(a.evidence, "g12g")
    s = g["single_algorithm"]["summary"]["p2"]
    src = "g12g:single_algorithm.summary.p2"
    put("revEps", f"{g['constants']['eps']:.3f}", "g12g:constants.eps", "accuracy tolerance of the A/B/U categories (same value registered for the CI)")
    put("revTullyCells", str(s["cells"]), src)
    put("revTullyMaePBME", sig(s["mean_abs_error_paper_pbme"], 2), src, "paper's projected PBME vs QCLE")
    put("revTullyMaeCCT", sig(s["mean_abs_error_pf_cct"], 2), src, "PF-CCT vs QCLE")
    put("revTullyMaxCCT", sig(s["max_abs_error_pf_cct"], 2), src)
    put("revTullyBetter", str(s["improves_on_paper_pbme"]), src, "significantly better than the paper's PBME")
    put("revTullyNotWorse", str(s["not_worse_than_paper_pbme"]), src, "not significantly worse")
    for k in "ABU":
        put("revTullyCat" + k, str(s["categories"].get(k, 0)), src, "eps = 0.005, z = 1.96")

    # ---- 2-D conical intersection: methods vs the QCLE reference R^448 at the PF-CCT analysis times up to t = 440 ----
    t = load(a.evidence, "a51_methods")
    t = t[t.reference == "R_448"]
    cct_times = set(t[t.method.isin(["PF-CCT", "PF-CCT (A6)"])].t)
    t_hi = 440.0
    sel = t[(t.t > 121.0) & (t.t <= t_hi) & t.obs.isin(["p2", "re", "im"]) & t.t.isin(cct_times)]
    src = "a51_methods: reference R_448, obs p2/re/im, t in (121, 440] at PF-CCT (A4) analysis times"
    n_cells = int((sel.method == "PF-CCT").sum())
    put("revCIwindowT", f"{t_hi:.0f}", src)
    put("revCIcells", str(n_cells), src)
    for m, tag in [("PBME", "PBME"), ("PF-PBME", "PFPBME"), ("PF-CCT", "CCT")]:
        c = sel[sel.method == m].cat.value_counts().to_dict()
        if int((sel.method == m).sum()) != n_cells:
            sys.exit(f"cell count mismatch for {m}")
        for k in "ABUX":
            put(f"revCI{tag}Cat{k}", str(c.get(k, 0)), src)
    a6 = sel[(sel.method == "PF-CCT (A6)") & (sel.t == t_hi)]
    put("revCIcctAsixAtWindowU", str(int((a6.cat == "U").sum())), src, "A6 PF-CCT at t = 440: categories U")

    # ---- QCLE vs exact quantum dynamics on the CI (A5.1 primary reference) ----
    r = load(a.evidence, "a51")["A5_1"]
    d1 = r["D1"]
    src = "a51:A5_1.D1"
    put("revCIqcleQmMax", sig(d1["max_abs_gap"]["right"], 2), src, "max |R448 - QM|, right-well population")
    put("revCIqcleQmT", f"{d1['argmax']['t']:.0f}", src)
    put("revCIqcleWindow", f"{r['t_c_448']:.0f}", "a51:A5_1.t_c_448")

    # ---- Barrier-top instability exponent and the first-order horizon ----
    h = load(a.evidence, "rev2")["H"]
    lam = h["x_proxy"]["lambda_b"]
    put("revLambdaB", sig(lam, 3), "rev2:H.x_proxy.lambda_b")
    put("revInvLambdaB", f"{1.0 / lam:.1f}", "rev2:H.x_proxy.inv_lambda_b")
    put("revHorizonValid", f"{lam * 440.0:.1f}", "lambda_b * 440", "last time at which first-order PF-CCT agrees with the QCLE")
    put("revHorizonFail", f"{lam * 550.0:.1f}", "lambda_b * 550", "first time with a certified PF-CCT failure (A6, Re rho12)")


    # ======================================================================== dual avoided crossing: PF-CCT detail
    S = g["single_algorithm"]["summary"]; src = "g12g:single_algorithm.summary"
    for lab in "IEUWX":
        put("revTullyLbl" + lab, str(S["p2"]["labels_vs_pf_pbme"].get(lab, 0)), src + ".p2.labels_vs_pf_pbme")
    put("revTullySpreadPBME", sig(S["p2"]["spread_pbme_mean"], 2), src, "mean |PF - exact density|, P0 >= 30, PBME")
    put("revTullySpreadCCT", sig(S["p2"]["spread_cct_mean"], 2), src, "same for CCT")
    for obs, tag in [("re_c12", "Re"), ("im_c12", "Im"), ("p_up", "Up")]:
        put(f"revTullyMae{tag}CCT", sig(S[obs]["mean_abs_error_pf_cct"], 2), src + "." + obs)
        put(f"revTullyMax{tag}CCT", sig(S[obs]["max_abs_error_pf_cct"], 2), src + "." + obs)
        for k in "ABU":
            put(f"revTully{tag}Cat{k}", str(S[obs]["categories"].get(k, 0)), src + "." + obs)
        if S[obs]["mean_abs_error_paper_pbme"] is not None:
            put(f"revTullyMae{tag}PBME", sig(S[obs]["mean_abs_error_paper_pbme"], 2), src + "." + obs)
            put(f"revTullyBetter{tag}", str(S[obs]["improves_on_paper_pbme"]), src + "." + obs)
    foc = load(a.evidence, "foc")
    put("revTullyMaeUpPBME", sig(foc["mae"]["e_paper_pbme"]["adiab_upper"], 2), "foc:mae.e_paper_pbme.adiab_upper",
        "paper's PBME, upper adiabatic population, same 24 cells")
    rows = [r for r in g["single_algorithm"]["rows"] if r["obs"] == "p2"]
    def cells_text(sel):
        by = {}
        for r in sel:
            by.setdefault(r["P0"], []).append(r["t"])
        parts = []
        for P0 in sorted(by):
            ts = [f"{t:g}" for t in sorted(by[P0])]
            tt = f"$t={ts[0]}$" if len(ts) == 1 else "$t=" + "$, $".join(ts[:-1]) + "$ and $" + ts[-1] + "$"
            parts.append(f"$P_0={P0}$ at {tt}")
        return "; ".join(parts)
    put("revTullyFailCells", cells_text([r for r in rows if r["category"] == "B"]), "g12g rows, category B (p2)")
    put("revTullyUnresCells", cells_text([r for r in rows if r["category"] == "U"]), "g12g rows, category U (p2)")
    w = [r for r in rows if r["label_vs_pf_pbme"] == "W"]
    assert len(w) == 1
    put("revTullyWcell", f"$P_0={w[0]['P0']}$, $t={w[0]['t']:g}$", "g12g rows, label W")
    put("revTullyWpf", f"{w[0]['eP_pf']:+.4f}".replace("+", "+"), "g12g rows, label W: PF-PBME error")
    put("revTullyWcct", f"{w[0]['eC_pf']:+.4f}", "g12g rows, label W: PF-CCT error")
    # replication of the eight registered low-momentum cells by the G12-G orbits
    rep = [r for r in rows if r["P0"] in (10, 20)]
    zmax = max(abs(r["eC_pf"] - r["eC_pf_g12g"]) / math.hypot(r["eC_pf_se"], r["eC_pf_g12g_se"]) for r in rep)
    put("revTullyRepZmax", f"{zmax:.1f}", "g12g rows P10/P20: max |registered - replication| / combined SE")
    # closure bound flags against accuracy over all sixty cells
    d3 = g["interpretation"]["D3_table"]
    put("revTullyFlagged", str(sum(d3["flagged"].values())), "g12g interpretation.D3_table")
    put("revTullyFlaggedA", str(d3["flagged"]["A"]), "g12g interpretation.D3_table")
    put("revTullyUnflaggedBU", str(d3["not_flagged"]["B"] + d3["not_flagged"]["U"]), "g12g interpretation.D3_table")
    put("revTullyAllCells", str(len(g["cells"])), "g12g cells")
    unfl = sorted({c["P0"] for c in g["cells"] if (not c["flag"]) and c["accuracy_p2"] in ("B", "U")})
    put("revTullyUnflaggedPzero", ", ".join(str(x) for x in unfl), "g12g cells: momenta of unflagged B/U cells")
    put("revTullyOrbitsMin", str(min(c["N_draws"] for c in g["cells"])), "g12g cells N_draws")
    put("revTullyOrbitsMax", str(max(c["N_draws"] for c in g["cells"])), "g12g cells N_draws")
    put("revTullyPfN", "10^6", "G12-G design: 10 units x 100000 forward PF-PBME trajectories per momentum")

    # ======================================================================== conical intersection: model and design
    cfg = load(a.evidence, "g13cfg"); mdl = cfg["model"]
    meta = r3_meta = load(a.evidence, "rev3")["D_sens"]["B"]["DW"]["meta"]
    M_, wx, bw, tau, ry, eps_ = mdl["M"], mdl["wx"], mdl["bw"], mdl["tau"], mdl["ry"], mdl["eps"]
    Vb = bw * wx; aa = math.sqrt(8 * Vb / (M_ * wx ** 2)); beta = Vb / aa ** 4; wy = ry * wx; kap = tau * wx / aa
    assert abs(Vb - meta["Vb"]) < 1e-12 and abs(kap - meta["kappa"]) < 1e-12
    sig_y = (2 * M_ * wy) ** -0.5; v = math.sqrt(2 * eps_ * Vb / M_)
    lam_ = math.sqrt(math.log(2) * v * kap / (math.pi * (mdl["ny0"] * sig_y) ** 2))
    assert abs(lam_ - meta["lam"]) < 1e-9, (lam_, meta["lam"])
    put("revCIM", f"{M_:.0f}", "g13cfg:model.M"); put("revCIomegax", f"{wx:g}", "g13cfg:model.wx")
    put("revCIVb", f"{Vb:g}", "bw*wx"); put("revCIa", f"{aa:.3f}", "derived"); put("revCIbeta", f"{beta:g}", "derived")
    put("revCIomegay", f"{wy:g}", "ry*wx"); put("revCIkappa", f"{kap:.4f}", "tau*wx/a"); put("revCIlambda", f"{lam_:.4f}", "LZ design rule; equals REV3 meta")
    put("revCIRxzero", f"{meta['x0']:.3f}", "rev3 SENS meta x0"); put("revCIPxzero", f"{meta['Px0']:.2f}", "rev3 SENS meta Px0")
    put("revCIEfactor", f"{meta['E_over_Vb']:g}", "rev3 SENS meta E/Vb"); put("revCIT", f"{cfg['T']:.0f}", "g13cfg:T")
    qb = cfg["qm"]["variants"]["base"]; put("revCIqmGrid", f"{qb['nx']}\\times{qb['ny']}", "g13cfg:qm.base"); put("revCIqmDt", f"{qb['dt']:g}", "g13cfg:qm.base")
    put("revCIqcleGrid", "448\\times24\\times336\\times24", "A5.1 unit QX_448"); put("revCIqcleDt", "1", "A5.1 unit QX_448")
    gb = cfg["gh"]["variants"]["base"]; put("revCIghGrid", "\\times".join(str(x) for x in gb["grid"]), "g13cfg:gh.base"); put("revCIghT", f"{gb['T']:.0f}", "g13cfg:gh.base")
    put("revCIpbN", f"{cfg['pb']['N']*cfg['pb']['batches']/1e6:.1f}\\times10^6", "g13cfg:pb"); put("revCIpbDt", f"{cfg['pb']['dt']:g}", "g13cfg:pb")
    put("revCIpfN", f"10^{{{int(round(math.log10(cfg['pf']['N']*cfg['pf']['batches'])))}}}", "g13cfg:pf")
    put("revCIorbits", str(cfg["pq"]["B"] * cfg["pq"]["batches"]), "g13cfg:pq")
    g13 = load(a.evidence, "g13")
    put("revCIuQM", sig(g13["gates"]["C3a"]["u_QM_max"], 1).replace("e", "") if False else f"3\\times10^{{-6}}" if round(g13["gates"]["C3a"]["u_QM_max"]*1e6)==3 else "CHECK", "g13:gates.C3a.u_QM_max")
    c2 = g13["gates"]["C2"]["max_abs"]
    put("revCIghQcleMax", sci(max(c2[k] for k in ("p2", "re", "im", "up"))), "g13:gates.C2.max_abs (largest of p2, re, im, up)")
    put("revCIghQcleT", f"{g13['gates']['C2']['t_max']:.0f}", "g13:gates.C2.t_max")
    a51 = r  # A5.1 record loaded above
    put("revCIuWindow", f"{max(a51['u_448_max_in_window'].values()):.3f}".rstrip("0"), "a51:A5_1.u_448_max_in_window")
    # A6 line estimator
    a6 = t0 = load(a.evidence, "a51_methods"); a6 = a6[(a6.reference == "R_448") & (a6.method == "PF-CCT (A6)")]
    ts = sorted(a6.t.unique()); put("revCIlineFirst", f"{ts[0]:.0f}", "a51_methods A6 times"); put("revCIlineLast", f"{ts[-1]:.0f}", "a51_methods A6 times")
    put("revCIlineN", {7: "seven"}.get(len(ts), str(len(ts))), "a51_methods A6 times")
    for obs, tag in [("p2", "Ptwo"), ("re", "Re"), ("im", "Im")]:
        rr = a6[(a6.t == ts[-1]) & (a6.obs == obs)].iloc[0]
        put(f"revCIaSix{tag}E", f"{rr.e_qcle:+.4f}", f"a51_methods A6 t={ts[-1]:g} {obs}"); put(f"revCIaSix{tag}S", f"{rr.se:.4f}", f"a51_methods A6 t={ts[-1]:g} {obs}")
        put(f"revCIaSix{tag}Cat", rr["cat"], f"a51_methods A6 t={ts[-1]:g} {obs}")
    w440 = a6[a6.t == 440.0]; put("revCIaSixMaxE", f"{w440.e_qcle.abs().max():.4f}", "a51_methods A6 t=440 max |e|")
    put("revCIaSixMaxZ", f"{(w440.e_qcle.abs()/w440.se).max():.1f}", "a51_methods A6 t=440 max |e|/se")
    # QCLE vs exact quantum dynamics
    q = load(a.evidence, "a51_qcle_qm")
    if "reference" in q: pass
    cc = q["cat_448"].value_counts().to_dict()
    put("revCIqqA", str(cc.get("A", 0)), "a51_qcle_qm categories"); put("revCIqqB", str(cc.get("B", 0)), "a51_qcle_qm categories"); put("revCIqqU", str(cc.get("U", 0)), "a51_qcle_qm categories")
    for obs, tag in [("im", "Im"), ("re", "Re"), ("p2", "Ptwo")]:
        fb = q[(q.obs == obs) & (q["cat_448"] == "B")].t.min(); put(f"revCIqqFirstB{tag}", f"{fb:.0f}", f"a51_qcle_qm first B for {obs}")
    for obs, tag in [("re", "Re"), ("im", "Im"), ("p2", "Ptwo"), ("up", "Up")]:
        put(f"revCIqqMax{tag}", f"{d1['max_abs_gap'][obs]:.3f}", f"a51:A5_1.D1.max_abs_gap.{obs}")
    # positivity of marginals
    P = load(a.evidence, "rev2")["P"]["qcle"]
    for k, tag in [("N1_x", "OneX"), ("N2_x", "TwoX"), ("N1_Px", "OnePx"), ("N2_Px", "TwoPx")]:
        put(f"revCIneg{tag}", f"{P[k]['max']:.4f}", f"rev2:P.qcle.{k}.max"); put(f"revCIneg{tag}T", f"{P[k]['t_max']:.0f}", f"rev2:P.qcle.{k}.t_max")
        put(f"revCIneg{tag}Res", "yes" if P[k]["resolved_at_max"] else "no", f"rev2:P.qcle.{k}.resolved_at_max")
        put(f"revCIneg{tag}First", f"{P[k]['first_resolved_t']:.0f}" if P[k]["first_resolved_t"] is not None else "-", f"rev2:P.qcle.{k}.first_resolved_t")
    # closure bound on the CI
    L2 = load(a.evidence, "rev2")["L"]["per_obs"]
    for obs, tag in [("p2", "Ptwo"), ("re", "Re"), ("im", "Im")]:
        cl = L2[obs]["classes_at_A4_certified_times"]
        for k in ("reduced", "increased", "inconclusive", "negligible"):
            put(f"revCIbound{tag}{k.capitalize()}", str(cl[k]), f"rev2:L.per_obs.{obs}")
    put("revCIboundN", str(L2["p2"]["n_A4_certified_times"]), "rev2:L.per_obs.p2.n_A4_certified_times")
    # horizon: lean model and sensitivities
    H = load(a.evidence, "rev2")["H"]["lean"]
    for rr in H["rows"]:
        if rr["t"] in (330.0, 440.0, 550.0, 660.0):
            put(f"revLeanRatio{int(rr['t'])}".replace("330", "A").replace("440", "B").replace("550", "C").replace("660", "D"), f"{rr['ratio']:.2f}", f"rev2:H.lean t={rr['t']:g}")
    put("revLeanRate", f"{H['growth_rate_E_abs_f3_330_660']:.4f}", "rev2:H.lean.growth_rate"); put("revTwoLambdaB", f"{H['two_lambda_b']:.4f}", "rev2:H.lean.two_lambda_b")
    B3 = load(a.evidence, "rev3")["D_sens"]["B"]
    for k, tag in [("DW", "DW"), ("DW_PBME", "PB"), ("DWshift", "Shift"), ("DW0", "Zero"), ("HOX", "Hox")]:
        put(f"revSens{tag}Rate", f"{B3[k]['rate_EJ3_220_660']:.4f}", f"rev3:D_sens.B.{k}.rate_EJ3_220_660")
    # cost (REV1) and the QCLE reference unit (A5.1)
    co = load(a.evidence, "cost"); g13c = co[co.pipeline == "G13"].set_index("kind")
    for k, tag in [("QM", "QM"), ("QS", "QS"), ("GH", "GH"), ("PB", "PB"), ("PF", "PF"), ("PQ", "PQ")]:
        put(f"revCost{tag}h", f"{g13c.loc[k,'wall_h']:.2g}" if g13c.loc[k,'wall_h'] < 10 else f"{g13c.loc[k,'wall_h']:.0f}", f"cost:G13 {k} wall_h")
        put(f"revCost{tag}GB", f"{g13c.loc[k,'peak_rss_mb']/1024:.2g}", f"cost:G13 {k} peak_rss_mb")
    qx = r_units = load(a.evidence, "a51")["units"]["QX_448"]
    put("revCostQXh", f"{qx['wall_s']/3600:.0f}" if "wall_s" in qx else "CHECK", "a51:units.QX_448.wall_s")
    a6r = load(a.evidence, "a6"); a6u = a6r["units"]
    put("revCostASixh", f"{sum(v['wall_s'] for v in a6u.values())/3600:.0f}", "a6:units wall_s summed")
    put("revCostASixGB", f"{max(v['peak_rss_mb'] for v in a6u.values())/1024:.2f}", "a6:units peak_rss_mb max")
    put("revCostQXGB", f"{qx['peak_rss_mb']/1024:.1f}", "a51:units.QX_448.peak_rss_mb")



    # ======================================================================== supplementary material
    r3 = load(a.evidence, "rev3")
    qref = {c["P0"]: c for c in r3["CE_qref"]}
    for P0, tag in [(10, "Ten"), (20, "Twenty"), (30, "Thirty"), (40, "Forty"), (70, "Seventy"), (100, "OneHundred")]:
        put(f"revUref{tag}", sci(qref[P0]["u_ref"]), f"rev3:CE_qref[{P0}].u_ref")
    rv = qref[10]["rk4_values"]
    put("revRkTenBR", sci(rv["qcle_grid.boundary_mass_R"]), "rev3:CE_qref[10].rk4_values"); put("revRkTenBP", sci(rv["qcle_grid.boundary_mass_P"]), "rev3:CE_qref[10].rk4_values")
    put("revRkTenEnergy", sci(rv["qcle_grid.energy_conservation"]), "rev3:CE_qref[10].rk4_values"); put("revRkTenSpatial", sci(rv["qcle_grid.spatial_refinement"]), "rev3:CE_qref[10].rk4_values")
    put("revRkTenAgree", sci(rv["qcle_grid.cross_code_population_agreement"]), "rev3:CE_qref[10].rk4_values")
    put("revStrangTenBR", sci(qref[10]["strang_boundary_mass_R"]), "rev3:CE_qref[10]"); put("revStrangTenBP", sci(qref[10]["strang_boundary_mass_P"]), "rev3:CE_qref[10]")
    rv100 = qref[100]["rk4_values"]
    put("revRkHundredOrder", f"{rv100['qcle_grid.rk4_measured_order']:.2f}", "rev3:CE_qref[100].rk4_values")
    put("revRkHundredBmax", sci(max(rv100["qcle_grid.boundary_mass_R"], rv100["qcle_grid.boundary_mass_P"]), 1), "rev3:CE_qref[100].rk4_values")
    A10 = r3["A_p10"]
    c1 = A10["C1"]["per_obs"]["rho22"]; c2 = A10["C2"]["per_obs"]["rho22"]
    put("revPbTenConeRatio", f"{c1['ratio_at_T']:.3f}", "rev3:A_p10.C1.rho22.ratio_at_T"); put("revPbTenConeD", sci(c1["abs_d_T"]), "rev3:A_p10.C1")
    put("revPbTenConeSe", sci(c1["se_T"]), "rev3:A_p10.C1"); put("revPbTenConeSEprod", sci(c1["SE_prod_T"]), "rev3:A_p10.C1")
    put("revPbTenConeFrac", f"{100*c1['frac_t_pass']:.0f}", "rev3:A_p10.C1 frac_t_pass (percent)")
    put("revPbTenCtwoRatio", f"{c2['max_ratio']:.3f}", "rev3:A_p10.C2.rho22.max_ratio"); put("revPbTenCtwoB", sci(c2["max_B"]), "rev3:A_p10.C2.rho22.max_B")
    dtc = {int(d["P0"]): d for d in r3["B_dtc"]}
    for P0, tag in [(30, "Thirty"), (40, "Forty"), (70, "Seventy"), (100, "OneHundred")]:
        put(f"revPbDt{tag}Ratio", f"{dtc[P0]['ratio_max']:.4f}", f"rev3:B_dtc[{P0}].ratio_max"); put(f"revPbDt{tag}D", sci(dtc[P0]["abs_diff_rho11_rho22"][1]), f"rev3:B_dtc[{P0}]")
    d20 = load(a.evidence, "dtp20")
    put("revPbDtTwentyRatio", f"{d20['ratio_max']:.4f}", "dtp20:ratio_max"); put("revPbDtTwentyD", sci(d20["abs_diff_rho11_rho22"][1]), "dtp20:abs_diff_rho11_rho22")
    dci = load(a.evidence, "dtci")
    put("revCIpbDtRatio", f"{dci['ratio_max']:.3f}", "dtci:ratio_max (largest over p2, re, im, up)")
    assert abs(dci["ratio_max"] - max(dci[k]["ratio_max"] for k in ("p2", "re", "im", "up"))) < 1e-12 and dci["pass"]
    a4 = load(a.evidence, "a4")
    put("revCIrefineMax", sci(a4["h_refine"]["max_certified"], 1), "a4:h_refine.max_certified")
    put("revCIrefineAll", f"{a4['h_refine']['max_all']:.0f}", "a4:h_refine.max_all")
    g12 = load(a.evidence, "g12g"); assert all(e["pass"] for e in g12["refine"]) and len(g12["refine"]) == 240
    put("revTullyRefineMax", sci(max(abs(e["mean_dO_h_minus_h2"]) for e in g12["refine"]), 1), "g12g:refine max |mean dO_h - dO_h/2| over 240 cells")
    # CI details for S12
    put("revCIghCtwoPtwo", sci(c2_ := g13["gates"]["C2"]["max_abs"]["p2"]), "g13:gates.C2.max_abs.p2")
    put("revCIghCtwoRe", sci(g13["gates"]["C2"]["max_abs"]["re"]), "g13:gates.C2.max_abs.re"); put("revCIghCtwoIm", sci(g13["gates"]["C2"]["max_abs"]["im"]), "g13:gates.C2.max_abs.im")
    put("revCIghCtwoUp", sci(g13["gates"]["C2"]["max_abs"]["up"]), "g13:gates.C2.max_abs.up")
    gy = load(a.evidence, "a51")["gate_Y"]; assert gy["pass"]
    put("revCIgateY", sci(gy["g_y"]), "a51:gate_Y.g_y"); put("revCIgateYlimit", sci(gy["limit"], 1), "a51:gate_Y.limit")
    put("revCIqmNegWigner", f"{load(a.evidence, 'rev2')['P']['qm']['N1_xPx']['max']:.2f}", "rev2:P.qm.N1_xPx.max")
    put("revCIqcleNegWigner", f"{load(a.evidence, 'rev2')['P']['qcle']['N1_xPx']['max']:.2f}", "rev2:P.qcle.N1_xPx.max")
    put("revCIaSixDraws", str(load(a.evidence, "a6")["L_draws"]), "a6:L_draws"); put("revCIaSixNv", str(load(a.evidence, "a6")["nv"]), "a6:nv")
    H2 = load(a.evidence, "rev2")["H"]
    put("revLeanKoneControl", f"{100*H2['k1_control']['max_abs_rel_diff_eps_min']:.0f}", "rev2:H.k1_control.max_abs_rel_diff_eps_min (percent)")

    # ======================================================================== SI S11: Tully reference bound and categories
    uref = {c["P0"]: float(c["u_ref"]) for c in r3["CE_qref"]}
    eps_t = g12["constants"]["eps"]
    def cat3(e, s_, u):
        return "A" if abs(e) + 1.96 * s_ + u <= eps_t else ("B" if abs(e) - 1.96 * s_ - u > eps_t else "U")
    rows_p2 = [r for r in g12["single_algorithm"]["rows"] if r["obs"] == "p2"]
    assert len(rows_p2) == 24
    assert all(cat3(r["eC_pf"], r["eC_pf_se"], 0.0) == r["category"] for r in rows_p2)
    assert all(cat3(r["eC_pf"], r["eC_pf_se"], uref[r["P0"]]) == r["category"] for r in rows_p2)
    marg = min(min(eps_t - (abs(r["eC_pf"]) + 1.96 * r["eC_pf_se"]), (abs(r["eC_pf"]) - 1.96 * r["eC_pf_se"]) - eps_t, key=abs)
               if r["category"] != "U" else 1.0 for r in rows_p2)
    put("revTullyMarginMin", sci(abs(marg)), "g12g single_algorithm p2: smallest distance of an A or B cell from its category boundary")
    put("revUrefMax", sci(max(uref.values())), "rev3:CE_qref max u_ref")
    # ======================================================================== SI S12: CI references, estimators, design
    A5 = load(a.evidence, "a51")["A5_1"]
    for obs, tag in [("p2", "Ptwo"), ("re", "Re"), ("im", "Im"), ("up", "Up"), ("right", "Right")]:
        put(f"revCIuWin{tag}", sci(A5["u_448_max_in_window"][obs]), f"a51:A5_1.u_448_max_in_window.{obs}")
        put(f"revCIdiffTwoFiveSix{tag}", sci(A5["diff_448_256_max"][obs]), f"a51:A5_1.diff_448_256_max.{obs}")
        put(f"revCIdiffThreeTwenty{tag}", sci(A5["diff_448_320_max"][obs]), f"a51:A5_1.diff_448_320_max.{obs}")
    put("revCIfirstExceedIm", f"{A5['u_448_first_exceed']['im']:.0f}", "a51:A5_1.u_448_first_exceed.im")
    put("revCIsentPxFine", sci(A5["sentinels_max_all"]["QX_448"]["bPx"]), "a51:A5_1.sentinels_max_all.QX_448.bPx")
    put("revCIsentXFine", sci(A5["sentinels_max_all"]["QX_448"]["bx"]), "a51:A5_1.sentinels_max_all.QX_448.bx")
    ce = A5["consistency_with_R_ext"]; assert ce["n_exceed"] == 0
    put("revCIextN", str(ce["n_compared"]), "a51:A5_1.consistency_with_R_ext")
    put("revCIthreeMaxUp", sci(A5["consistency_with_A3_on_0_121"]["up"]["max_abs_diff"]), "a51:A5_1.consistency_with_A3_on_0_121.up")
    put("revCIthreeMaxOther", sci(max(A5["consistency_with_A3_on_0_121"][o]["max_abs_diff"] for o in ("p2", "re", "im", "right")), 1), "a51:A5_1.consistency_with_A3_on_0_121 (p2, re, im, right)")
    put("revCItrace", sci(A5["trace_drift_max"]["QX_448"], 1), "a51:A5_1.trace_drift_max.QX_448")
    gt = g13["gates"]
    put("revCIbaseWindow", f"{gt['C3b']['t_c']:.0f}", "g13:gates.C3b.t_c")
    put("revCIbaseU", sci(max(gt["C3b"]["u_Q_max_in_window"].values())), "g13:gates.C3b.u_Q_max_in_window (largest)")
    put("revCIghGridChange", sci(max(gt["GH_grid_change_in_window"].values())), "g13:gates.GH_grid_change_in_window (largest)")
    put("revCIghSentinel", sci(gt["C0_GH_base"]["sentinel_max"]), "g13:gates.C0_GH_base.sentinel_max")
    put("revCIqmNorm", sci(gt["C0_QM"]["norm_drift"], 1), "g13:gates.C0_QM.norm_drift"); put("revCIqmBmass", sci(gt["C0_QM"]["bmass"], 1), "g13:gates.C0_QM.bmass")
    put("revCIvtwoDy", f"{gt['V2D_QM_base']['max_dy12_over_sigma_y']:.2f}", "g13:gates.V2D_QM_base.max_dy12_over_sigma_y")
    put("revCIvtwoDE", f"{gt['V2D_QM_base']['max_dEy_over_wy']:.2f}", "g13:gates.V2D_QM_base.max_dEy_over_wy")
    put("revCIghRight", sci(gt["C2"]["max_abs"]["right"]), "g13:gates.C2.max_abs.right")
    # Landau-Zener design check of lambda (classical LZ at the seam, kinetic energy E - V at the barrier top)
    mdl = cfg["model"]; Mm = mdl["M"]; wx = mdl["wx"]; Vb = mdl["bw"] * wx; aa = None
    import math as _m
    kap = float(macros["revCIkappa"]); lam = float(macros["revCIlambda"])
    sig_y = (2 * Mm * mdl["ry"] * wx) ** -0.5          # omega_y = ry * omega_x (g13ci_model.CIParams)
    v = (2 * mdl["eps"] * Vb / Mm) ** 0.5
    lam_lz = (kap * v * _m.log(2) / (4 * _m.pi * sig_y ** 2)) ** 0.5
    assert abs(lam_lz / lam - 1) < 0.01, (lam_lz, lam)
    put("revCIlzV", sci(v), "derived: v=(2 eps V/M)^(1/2) from g13cfg model")
    put("revCIsigmaY", f"{sig_y:.4f}", "derived: sigma_y=(2 M omega_y)^(-1/2)")
    put("revCIlzP", "1/2", "g13ci_model.CIParams design rule exp(-pi lam^2 y0^2/(v kappa)) = 1/2 (checked above)")
    put("revCItau", f"{mdl['tau']:g}", "g13cfg:model.tau (kappa a = tau hbar omega_x)")
    assert abs(kap * (8 * mdl["bw"] * wx / (Mm * wx ** 2)) ** 0.5 / (mdl["tau"] * wx) - 1) < 1e-2
    a6x = load(a.evidence, "a6")
    put("revCIaSixQmA", str(a6x["categories_vs_QM"]["A"]), "a6:categories_vs_QM"); put("revCIaSixQmB", str(a6x["categories_vs_QM"]["B"]), "a6:categories_vs_QM"); put("revCIaSixQmU", str(a6x["categories_vs_QM"]["U"]), "a6:categories_vs_QM")
    put("revCIaSixPfQmA", str(a6x["categories_vs_QM_pfpbme"]["A"]), "a6:categories_vs_QM_pfpbme"); put("revCIaSixPfQmB", str(a6x["categories_vs_QM_pfpbme"]["B"]), "a6:categories_vs_QM_pfpbme"); put("revCIaSixPfQmU", str(a6x["categories_vs_QM_pfpbme"]["U"]), "a6:categories_vs_QM_pfpbme")
    put("revCIaSixCells", str(sum(a6x["categories_vs_QM"].values())), "a6:categories_vs_QM total")
    # Transcribed (not recomputed here): exact-density CCT tail diagnostics at low momentum, 14_AUDIT/CCT_MECHANISM/REPORT.md v2 (sha aaa80895)
    for nm, val in [("revExTailTenMin", "0.08"), ("revExTailTenMax", "1.24"), ("revExTailTwenty", "1.01"), ("revExTailPassMin", "2.2"), ("revExTopShare", "99.8")]:
        put(nm, val, "transcribed: 14_AUDIT/CCT_MECHANISM/REPORT.md v2 aaa80895 (Hill index of |w dO_p2|; top-trajectory share of the second moment at P0=10, t=6000)", "TRANSCRIBED")

    # ======================================================================== SI S11: certificates and closure-bound cells (Tully)
    regset = {(r["P0"], r["t"]) for r in rows_p2}
    tl = {(c["P0"], c["t"]): c["obs"]["p2"]["delta_tail"] for c in g12["cells"] if (c["P0"], c["t"]) in regset}
    assert len(tl) == 24
    fails = [k for k, v in tl.items() if not v["pass"]]
    assert len(fails) == 1
    put("revTullyTailPass", str(sum(v["pass"] for v in tl.values())), "g12g cells: delta_tail.pass at the 24 registered cells")
    put("revTullyTailFailCell", f"$P_0={fails[0][0]}$, $t={fails[0][1]:g}$", "g12g cells: delta_tail.pass False")
    put("revTullyTailFailShare", f"{tl[fails[0]]['L1']:.2f}", "g12g cells: delta_tail.L1 of the failing cell")
    rf = [r for r in rows_p2 if (r["P0"], r["t"]) == fails[0]][0]
    assert rf["label_vs_pf_pbme"] == "X" and rf["category"] == "A"
    put("revTullyTailFailCorr", sci(abs(rf["eC_pf"] - rf["eP_pf"]), 1), "g12g rows: |eC - eP| of the failing cell")
    def cell_list(cs):
        out = []
        for P0 in sorted({c[0] for c in cs}):
            ts = sorted(c[1] for c in cs if c[0] == P0)
            out.append(f"$P_0={P0}$ at $t={ts[0]:g}$" + "".join(f", ${t:g}$" for t in ts[1:]))
        return "; ".join(out)
    flg = [(c["P0"], c["t"]) for c in g12["cells"] if c["flag"]]
    unf = [(c["P0"], c["t"]) for c in g12["cells"] if (not c["flag"]) and c["accuracy_p2"] in ("B", "U")]
    put("revTullyFlaggedCells", cell_list(flg), "g12g cells with flag True")
    put("revTullyUnflaggedCells", cell_list(unf), "g12g cells not flagged with accuracy B or U")
    srcs = {}
    for r in rows_p2:
        srcs.setdefault(r["source"], 0); srcs[r["source"]] += 1
    put("revTullySrcEF", str(srcs.get("G12-E", 0) + srcs.get("G12-F", 0)), "g12g rows p2 by source (earlier registered calculations at P0=10, 20)")
    # ======================================================================== SI S12: registered QCLE-vs-QM rule
    D1 = A5["D1"]
    put("revCIdOne", f"{D1['max_gap_minus_u']:.4f}", "a51:A5_1.D1.max_gap_minus_u")
    assert D1["argmax"]["obs"] == "right"
    put("revCIdOneT", f"{D1['argmax']['t']:.0f}", "a51:A5_1.D1.argmax.t")
    m6 = A5["methods"]["PF-CCT (A6)"]
    for c in "ABUX":
        put(f"revCIaSixQcle{c}", str(m6[c]), "a51:A5_1.methods['PF-CCT (A6)']")

    # ======================================================================== stage 2: Table II (DAC at t = T) and Table III (summary)
    import pandas as _pd
    man = open(os.path.join(a.evidence, "27_TULLY_DAC_ALL_METHODS", "MANIFEST.sha256")).read()
    pvt = {}
    for ln in open(os.path.join(a.out, "paper_values.tex")):
        m_ = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", ln.strip())
        if m_: pvt[m_.group(1)] = m_.group(2)
    TAGS = {10: "Ten", 20: "Twenty", 30: "Thirty", 40: "Forty", 70: "Seventy", 100: "OneHundred"}
    def vse(x, se):
        """value(se) with the standard error in units of the last digit (two digits if its leading digit is 1)."""
        d = -int(math.floor(math.log10(se))); lead = int(se * 10 ** d + 1e-9)
        if lead == 1: d += 1
        d = max(d, 0); return f"{x:.{d}f}({int(round(se * 10 ** d))})".replace("-", "$-$") if x < 0 else f"{x:.{d}f}({int(round(se * 10 ** d))})"
    def esci(e, se):
        ex = int(math.floor(math.log10(abs(e)))) if abs(e) >= se else int(math.floor(math.log10(se)))
        m, sm = e / 10 ** ex, se / 10 ** ex
        d = -int(math.floor(math.log10(sm))) if sm < 1 else 0; lead = int(sm * 10 ** d + 1e-9)
        if lead == 1: d += 1
        d = max(d, 0); return f"{m:.{d}f}({int(round(sm * 10 ** d))})\\times10^{{{ex}}}"
    rows2 = []
    for P0, tag in TAGS.items():
        f = os.path.join(a.evidence, "27_TULLY_DAC_ALL_METHODS", f"P{P0:03d}", "pf_cct.csv"); h = sha256(f)
        if h not in man: sys.exit(f"pf_cct.csv P{P0} not in manifest")
        HASHES[f"27_TULLY_DAC_ALL_METHODS/P{P0:03d}/pf_cct.csv"] = h
        d = _pd.read_csv(f).iloc[-1]
        gh = float(pvt[f"ghPopP{tag}"]); assert abs(d.qcle_rho22 - gh) <= uref[P0] + 5e-7, (P0, d.qcle_rho22, gh)  # Strang reference vs rounded GH value
        e_pf, e_cc = abs(d.pf_pbme_rho22 - gh), abs(d.pf_cct_rho22 - gh)
        put(f"revTabPf{tag}", vse(d.pf_pbme_rho22, d.pf_pbme_rho22_se), f"27_DAC P{P0} pf_cct.csv t=T: PF-PBME rho22")
        put(f"revTabCct{tag}", vse(d.pf_cct_rho22, d.pf_cct_rho22_se), f"27_DAC P{P0} pf_cct.csv t=T: PF-CCT rho22")
        put(f"revTabEPf{tag}", esci(e_pf, d.pf_pbme_rho22_se), f"|PF-PBME - QCLE(GH)| at T, P{P0}")
        put(f"revTabECct{tag}", esci(e_cc, d.pf_cct_rho22_se), f"|PF-CCT - QCLE(GH)| at T, P{P0}")
        rows2.append(f"{P0} & $\\qPopP{tag}$ & $\\ghPopP{tag}$ & $\\pbPopTabP{tag}$ & $\\revTabPf{tag}$ & $\\revTabCct{tag}$ & "
                     f"$\\eQcleTabP{tag}$ & $\\ePbmeTabP{tag}$ & $\\revTabEPf{tag}$ & $\\revTabECct{tag}$\\\\")
    t2 = [r"\begin{table*}[t]",
          r"\caption{\label{tab:results}Final population of diabatic state $2$ for the dual avoided crossing and the errors of the",
          r"approximate methods: $E_{\rm QCLE}$ relative to full quantum dynamics, the others relative to the QCLE.  Parentheses:",
          r"one standard error in units of the last digit.}",
          r"\begin{ruledtabular}", r"\begin{tabular}{rlllllllll}",
          r" & \multicolumn{5}{c}{$\rho^{22}(T)$} & \multicolumn{4}{c}{Error} \\", r"\cline{2-6}\cline{7-10}",
          r"$P_0$ & quantum & QCLE & PBME & PF-PBME & PF-CCT & $E_{\rm QCLE}$ & PBME & PF-PBME & PF-CCT\\", r"\colrule"] + rows2 + \
         [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}"]
    open(os.path.join(a.out, "tables", "table_dac_final.tex"), "w").write("\n".join(t2) + "\n")
    # Table III: summary of the trajectory methods on both models
    cel = {(c["P0"], c["t"]): c["obs"]["p2"] for c in g12["cells"]}
    def cat_e(e, s_, u):
        return "A" if abs(e) + 1.96 * s_ + u <= eps_t else ("B" if abs(e) - 1.96 * s_ - u > eps_t else "U")
    dac = {"PBME": [], "PF-PBME": [], "PF-CCT": []}
    for r in rows_p2:
        c = cel[(r["P0"], r["t"])]
        assert abs(c["paper_pbme"][0] - c["qcle"] - r["eP_paper"]) < 1e-9 and abs(c["pbme_ref"]["mean"] - c["qcle"] - r["eP_pf"]) < 1e-9
        dac["PBME"].append((r["eP_paper"], cat_e(r["eP_paper"], c["paper_pbme"][1], c["u_Q"])))
        dac["PF-PBME"].append((r["eP_pf"], cat_e(r["eP_pf"], c["pbme_ref"]["se"], c["u_Q"])))
        dac["PF-CCT"].append((r["eC_pf"], r["category"]))
    sel2 = sel.copy()
    assessed = set(sel2[(sel2.method == "PF-CCT") & (sel2.cat != "X")][["t", "obs"]].itertuples(index=False, name=None))
    cost = _pd.read_csv(os.path.join(a.evidence, "REV1/COST/cost_pipeline_units.csv"))
    pbw = {}
    for P0 in TAGS:
        f = os.path.join(a.evidence, "results_raw", f"11_pbme_projected_P{P0}.json"); HASHES[f"results/raw/11_pbme_projected_P{P0}.json"] = sha256(f)
        pbw[P0] = json.load(open(f))["metadata"]["wall_time_s"] / 3600.0
    g12c = cost[cost.pipeline == "G12G"]
    rng = lambda v: f"{min(v):.1f}--{max(v):.0f}" if max(v) >= 10 else f"{min(v):.1f}--{max(v):.1f}"
    costs_dac = {"PBME": rng(list(pbw.values())), "PF-PBME": rng(list(g12c[g12c.kind == "F"].wall_h)),
                 "PF-CCT": rng(list(g12c[g12c.kind == "Q"].wall_h))}
    costs_ci = {"PBME": macros["revCostPBh"], "PF-PBME": macros["revCostPFh"], "PF-CCT": macros["revCostPQh"]}
    t3 = []
    for m, tag in (("PBME", "PBME"), ("PF-PBME", "PFPBME"), ("PF-CCT", "CCT")):
        es = [abs(e) for e, _ in dac[m]]; cs = [c_ for _, c_ in dac[m]]
        put(f"revSumDacMae{tag}", f"{1e3*sum(es)/len(es):.1f}", f"g12g rows/cells: MAE of rho22 error, 24 registered cells, {m}")
        put(f"revSumDacMax{tag}", f"{1e3*max(es):.1f}", f"g12g rows/cells: max |error|, {m}")
        counts = "/".join(str(cs.count(k)) for k in "ABU")
        put(f"revSumDacCat{tag}", counts, f"categories A/B/U (eps 0.005, z 1.96, u = u_Q), {m}")
        put(f"revSumDacA{tag}", str(cs.count("A")), f"number of accurate estimates (A), {m}")
        cm = sel2[sel2.method == m]
        ce = [abs(v) for v, t_, o_ in zip(cm.e_qcle, cm.t, cm.obs) if (t_, o_) in assessed]
        put(f"revSumCiMae{tag}", f"{1e3*sum(ce)/len(ce):.1f}", f"a51_methods: MAE over the {len(ce)} cells where PF-CCT is assessed, {m}")
        put(f"revSumCiMax{tag}", f"{1e3*max(ce):.1f}", f"a51_methods: max |e| over the same cells, {m}")
        cc_ = cm.cat.value_counts().to_dict(); ccount = "/".join(str(cc_.get(k, 0)) for k in "ABUX")
        put(f"revSumCiCat{tag}", ccount, f"a51_methods categories A/B/U/X, 60 cells, {m}")
        t3.append(f"{m} & $\\revSumDacMae{tag}$ & $\\revSumDacMax{tag}$ & \\revSumDacCat{tag} & {costs_dac[m]} & "
                  f"$\\revSumCiMae{tag}$ & $\\revSumCiMax{tag}$ & \\revSumCiCat{tag} & ${costs_ci[m]}$\\\\")
    put("revSumCiAssessed", str(len(assessed)), "a51_methods: PF-CCT cells with n_eff >= 20 in (121, 440]")
    # ---- REV4-CI-DENSE: denser PF-PBME / PF-CCT orbit outputs for Fig. 7 (reproduction check and the new certified estimates)
    r4 = load(a.evidence, "rev4_json"); d4 = load(a.evidence, "rev4_table")
    rp = r4["reproduction_vs_A4"]; assert not r4["partial"] and r4["n_orbits"] == 1000 and r4["n_PF_trajectories"] == 10 ** 6
    dmax = max(rp["PF-PBME"]["max_abs_dvalue"], rp["PF-CCT"]["max_abs_dvalue"])
    assert dmax <= 1e-10 and rp["PF-PBME"]["max_rel_dse"] <= 1e-8 and rp["PF-CCT"]["max_rel_dse"] <= 1e-8 and rp["PF-CCT"]["max_rel_dneff"] <= 1e-8, rp
    put("revDenseRepro", sci(max(dmax, 1e-16), 1) if dmax > 0 else "10^{-16}", "REV4 vs A4 at shared times: max |delta value| (PF-PBME 93 cells, PF-CCT 6 cells)")
    put("revDenseNcells", str(rp["PF-PBME"]["n"] + rp["PF-CCT"]["n"]), "REV4 vs A4: number of shared (time, observable) cells compared")
    cc4 = d4[(d4.method == "PF-CCT")].sort_values("t")
    last4 = {}                                     # certified without interruption from t = 330 up to this time (the rule of Fig. 7)
    for o in ("p2", "re", "im"):
        x = cc4[cc4.obs == o]; ok = (x.cat != "X").values; k = int(ok.argmin()) if (~ok).any() else len(ok)
        last4[o] = float(x.t.values[k - 1]) if k > 0 else 330.0
    cert4 = pd.concat([cc4[(cc4.obs == o) & (cc4.t > 330 + 1e-9) & (cc4.t <= last4[o] + 1e-9)] for o in last4])
    assert (cert4.cat != "X").all()
    put("revCIorbitCertLast", f"{min(last4.values()):.0f}", f"REV4: orbit estimates certified without interruption up to this time for all three observables {last4}")
    put("revCIorbitCertLastMax", f"{max(last4.values()):.0f}", "REV4: the same for the observable certified longest")
    put("revDenseCctCert", str(len(cert4)), "REV4: certified PF-CCT orbit estimates with 330 < t <= 495 (three observables)")
    for k in "ABU": put(f"revDenseCct{k}", str(int((cert4.cat == k).sum())), f"REV4: certified new PF-CCT estimates in category {k} vs R_448")
    assert int((cert4.cat == "U").sum()) == len(cert4), "text says the certified new PF-CCT estimates are all unresolved"
    pf4 = d4[(d4.method == "PF-PBME") & (d4.t > 330 + 1e-9)]
    put("revDensePfN", str(len(pf4[pf4.obs == "p2"])), "REV4: new PF-PBME output times in (330, 495]")
    c4 = load(a.evidence, "rev4_cond_json"); t4 = load(a.evidence, "rev4_cond_table"); ck = c4["checks"]
    assert ck["draws_identical"] and ck["line_max_abs_dF_440"] <= 1e-3 and ck["max_z_vs_registered_440"] <= 1.96, ck
    put("revCondDraws", str(int(t4.n_draws.iloc[0])), "REV4 part 2: lines (draws) of units CL_b00..05")
    put("revCondLineDiff", sci(ck["line_max_abs_dF_440"], 1), "REV4 part 2: max |F_line(440) - registered F_line(440)| over the 96 lines and 3 observables")
    put("revCondZ", f"{ck['max_z_vs_registered_440']:.1f}", "REV4 part 2: max |6-unit - registered 12-unit| / combined se at t = 440")
    nw = t4[(t4.t - 440.0).abs() > 1e-9]
    put("revCondCells", str(len(nw)), "REV4 part 2: new combinations (t = 418, 462, 484; three observables)")
    for k in "ABU": put(f"revCond{k}", str(int((nw.cat == k).sum())), f"REV4 part 2: new conditional estimates in category {k} vs R_448")
    put("revCondEmax", f"{1e3 * nw.e_qcle.abs().max():.1f}", "REV4 part 2: largest |error| (units 1e-3) of the new conditional estimates vs R_448")
    put("revCondSeMax", f"{1e3 * nw.se.max():.1f}", "REV4 part 2: largest standard error (units 1e-3) of the new conditional estimates")
    put("revPbmeHoursMax", f"{max(pbw.values()):.0f}", "results/raw/11_pbme_projected_P*.json wall_time_s")
    tab3 = [r"\begin{table*}[t]",
            r"\caption{\label{tab:summary}Accuracy and cost of the trajectory methods relative to the QCLE: mean and largest absolute",
            r"errors in units of $10^{-3}$, numbers of estimates that are accurate (A), in error (B), unresolved (U) and not assessed (X),",
            r"and wall time in hours.}",
            r"\begin{ruledtabular}", r"\begin{tabular}{lcccccccc}",
            r" & \multicolumn{4}{c}{Dual avoided crossing} & \multicolumn{4}{c}{Conical intersection} \\", r"\cline{2-5}\cline{6-9}",
            r"Method & mean & largest & A/B/U & cost & mean & largest & A/B/U/X & cost\\", r"\colrule"] + t3 + \
           [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}"]
    open(os.path.join(a.out, "tables", "table_summary.tex"), "w").write("\n".join(tab3) + "\n")

    # ======================================================================== stage 2: CI physics (quantum dynamics, REV2 PQM_base / PQX_320)
    import numpy as _np
    fq = os.path.join(a.evidence, "REV2/units/PQM_base.npz"); fx = os.path.join(a.evidence, "REV2/units/PQX_320.npz")
    for f_, h_ in ((fq, "b2d66b7fcf7455bfe53b6f6c144039cf9aad805a936c7f9187cde2c8505c9973"), (fx, "27c1329a5e5fc795cf6c90a396fcbfa8ec8a8994f800388027c026c752db0e6a")):
        if sha256(f_) != h_: sys.exit(f"hash mismatch {f_}")
        HASHES[os.path.relpath(f_, a.evidence)] = h_
    Qz = _np.load(fq); Xz = _np.load(fx); tq = Qz["t"]; m5 = tq <= 500.0
    ir = int(_np.argmax(_np.where(m5, Qz["right"], -1)))
    put("revCIrightMax", f"{Qz['right'][ir]:.2f}", "PQM_base: max right-well population, t <= 500"); put("revCIrightMaxT", f"{tq[ir]:.0f}", "PQM_base: time of that maximum")
    jr = int(_np.argmin(_np.where(m5 & (tq > tq[ir]), Qz["right"], 9)))
    put("revCIrightMin", f"{Qz['right'][jr]:.2f}", "PQM_base: min right-well population after the maximum, t <= 500"); put("revCIrightMinT", f"{tq[jr]:.0f}", "PQM_base")
    ip = int(_np.argmax(_np.where(m5, Qz["p2"], -1)))
    put("revCIpTwoMax", f"{Qz['p2'][ip]:.2f}", "PQM_base: max population of diabatic state 2, t <= 500"); put("revCIpTwoMaxT", f"{tq[ip]:.0f}", "PQM_base")
    tx_ = Xz["t"]; i440 = int(_np.argmin(abs(tx_ - 440.0)))
    put("revCInegOneXFourForty", sci(Xz["N1_x"][i440], 1), "PQX_320: negative weight of the state-1 R_x marginal at t = 440")

    # ======================================================================== stage 2: applied vs needed correction (Fig. method), DAC
    n_need = n_tow = n_all = 0; max_need = 0.0
    for P0 in TAGS:
        d = _pd.read_csv(os.path.join(a.evidence, "27_TULLY_DAC_ALL_METHODS", f"P{P0:03d}", "pf_cct.csv")); d = d[d.t > 0]
        for key in ("rho22", "adiab_upper", "re_rho12", "im_rho12"):
            need = (d[f"qcle_{key}"] - d[f"pf_pbme_{key}"]).values; got = (d[f"pf_cct_{key}"] - d[f"pf_pbme_{key}"]).values
            msk = abs(need) > 2 * eps_t; n_all += len(need); n_need += int(msk.sum()); max_need = max(max_need, float(abs(need).max()))
            n_tow += int((abs(got - need)[msk] < abs(need)[msk]).sum())
    put("revMethodAll", str(n_all), "27_DAC pf_cct.csv: all (P0, t, observable) points, t > 0")
    put("revMethodNeed", str(n_need), "points where |QCLE - PF-PBME| > 2 eps"); put("revMethodToward", str(n_tow), "of those, points where PF-CCT is closer to the QCLE than PF-PBME")
    put("revMethodMaxNeed", f"{max_need:.3f}", "largest |QCLE - PF-PBME| over all DAC points (Fig. method c)")
    assert 9.0 < max_need / eps_t < 10.0, "text says 'almost ten times the tolerance'"
    # ---- consistency assertions for wording that is written in words in the text
    assert macros["revTullyFlaggedA"] == "0" and macros["revTullyLblW"] == "1" and macros["revTullyLblU"] == "1" and macros["revTullyLblX"] == "1"
    assert macros["revTullyNotWorse"] == macros["revTullyCells"]
    assert macros["revTullyReCatB"] == "0" and macros["revTullyImCatB"] == "0" and macros["revCICCTCatB"] == "0"

    # ---- Table: PF-CCT for the dual avoided crossing (p2, registered cells)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    rows = sorted([r for r in g["single_algorithm"]["rows"] if r["obs"] == "p2"], key=lambda r: (r["P0"], r["t"]))
    Tfin = {}
    for r in rows:
        Tfin[r["P0"]] = max(Tfin.get(r["P0"], 0), r["t"])
    lines = [r"\begin{table}[t]",
             r"\caption{\label{tab:cct-tully}Errors of $\rho^{22}$ relative to the QCLE for the dual avoided crossing at the",
             r"registered combinations of incident momentum $P_0$ and time $t$, in units of $10^{-3}$: projected-density",
             r"PBME, PF-PBME, and PF-CCT with one standard error in parentheses.  Category: A accurate, B in error,",
             r"U unresolved, with the tolerance $\revEps$ of Sec.~\ref{sec:methods-compare}.}",
             r"\begin{ruledtabular}", r"\begin{tabular}{rrrrrc}",
             r"$P_0$ & $t/T$ & PBME & PF-PBME & PF-CCT & \\", r"\colrule"]
    def f3(x): return "0.0" if abs(1e3 * x) < 0.05 else f"{1e3*x:+.1f}".replace("+", "$+$").replace("-", "$-$")
    def f3se(x, se):
        d = 1 if 1e3*se >= 0.1 else 2
        val = f"{1e3*x:+.{d}f}"; sev = f"{1e3*se:.{d}f}"
        digs = sev.split(".")[1] if "." in sev else sev
        return val.replace("+", "$+$").replace("-", "$-$") + "(" + str(int(round(float(sev) * 10**d))) + ")"
    last = None
    for r in rows:
        P0 = r["P0"]; frac = r["t"] / Tfin[P0]
        lines.append(f"{P0 if P0 != last else ''} & {frac:.1f} & {f3(r['eP_paper'])} & {f3(r['eP_pf'])} & {f3se(r['eC_pf'], r['eC_pf_se'])} & {r['category']}\\\\")
        last = P0
    lines += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}"]
    open(os.path.join(a.out, "tables", "table_cct_tully.tex"), "w").write("\n".join(lines) + "\n")

    # ---- SI table: coherences and upper adiabatic population at the same 24 cells
    by = {(r["P0"], r["t"], r["obs"]): r for r in g["single_algorithm"]["rows"]}
    si = [r"\begin{table*}",
          r"\caption{\label{tab:cct-tully-si}Errors of the real and imaginary parts of $\rho^{12}$ and of the upper adiabatic",
          r"population relative to the QCLE for the dual avoided crossing, at the combinations of Table~\Mref{tab:cct-tully},",
          r"in units of $10^{-3}$: PF-PBME, and PF-CCT with one standard error in parentheses.  Category: A accurate,",
          r"B in error, U unresolved, with the tolerance $\revEps$.}",
          r"\begin{ruledtabular}", r"\begin{tabular}{rrrrcrrcrrc}",
          r" & & \multicolumn{3}{c}{$\mathrm{Re}\,\rho^{12}$} & \multicolumn{3}{c}{$\mathrm{Im}\,\rho^{12}$} & \multicolumn{3}{c}{upper adiabatic} \\",
          r"\cline{3-5}\cline{6-8}\cline{9-11}",
          r"$P_0$ & $t/T$ & PF-PBME & PF-CCT & & PF-PBME & PF-CCT & & PF-PBME & PF-CCT & \\", r"\colrule"]
    last = None
    for r in rows:
        P0 = r["P0"]; cells = [f"{P0 if P0 != last else ''}", f"{r['t']/Tfin[P0]:.1f}"]
        for obs in ("re_c12", "im_c12", "p_up"):
            q = by[(P0, r["t"], obs)]
            cells += [f3(q["eP_pf"]), f3se(q["eC_pf"], q["eC_pf_se"]), q["category"]]
        si.append(" & ".join(cells) + r"\\"); last = P0
    si += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}"]
    open(os.path.join(a.out, "tables", "table_cct_tully_si.tex"), "w").write("\n".join(si) + "\n")
    cnt = {o: {c: sum(1 for r in rows if by[(r["P0"], r["t"], o)]["category"] == c) for c in "ABU"} for o in ("re_c12", "im_c12", "p_up")}
    assert (str(cnt["re_c12"]["A"]), str(cnt["re_c12"]["B"])) == (macros["revTullyReCatA"], macros["revTullyReCatB"])
    assert (str(cnt["im_c12"]["A"]), str(cnt["im_c12"]["B"])) == (macros["revTullyImCatA"], macros["revTullyImCatB"])
    assert (str(cnt["p_up"]["A"]), str(cnt["p_up"]["B"])) == (macros["revTullyUpCatA"], macros["revTullyUpCatB"])
    # ---- Table II of the paper at P0 = 10: the values printed from the step-0.5 run are reproduced by the step-0.125 run
    pv = {}
    for ln in open(os.path.join(a.out, "paper_values.tex")):
        m_ = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", ln.strip())
        if m_: pv[m_.group(1)] = m_.group(2)
    fin = r3["A_p10"]["final"]["0.125"]["cv"]; p22, s22 = fin["populations"][1], fin["sem"][1]
    assert pv["pbPopTabPTen"] == f"{p22:.4f}({round(s22*1e4):d})", (pv["pbPopTabPTen"], p22, s22)
    gh10 = float(pv["ghPopPTen"]); q10 = float(pv["qPopPTen"])
    ep = abs(p22 - gh10); eq = abs(gh10 - q10)
    assert pv["ePbmeTabPTen"] == f"{ep*10:.3f}({round(s22*1e4):d})\\times10^{{-1}}", (pv["ePbmeTabPTen"], ep)
    assert pv["ratioPTen"] == f"{ep/eq:.0f}", (pv["ratioPTen"], ep/eq)
    put("revTableTenCheck", "1", "Table II at P0=10 reproduced by REV3 A_p10.final[0.125].cv to the printed precision")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "paper_values_rev.tex"), "w") as f:
        f.write("% Generated by scripts/rev_values.py from hashed evidence files. Do not edit by hand.\n")
        for k in sorted(macros):
            f.write(f"\\newcommand{{\\{k}}}{{{macros[k]}}}\n")
    with open(os.path.join(a.out, "paper_values_rev.json"), "w") as f:
        json.dump({"inputs": {k: {"path": v[0], "sha256": HASHES.get(k, v[1]), "provenance": v[2]} for k, v in INPUTS.items()},
                   "macros": prov}, f, indent=1)
    print(f"{len(macros)} macros written")
    for k in sorted(macros):
        print(f"  {k} = {macros[k]}")


if __name__ == "__main__":
    main()
