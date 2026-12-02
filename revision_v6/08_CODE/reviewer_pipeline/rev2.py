"""REV2 (registration 02_ALGORITHMS/REV2_REGISTRATION.md): registered units, the unit bodies CICB and CIDG, the unit dispatcher and the
stage-A analysis (section 3).  The H unit bodies are in rev2_lean, the P unit bodies in rev2_pos."""
import json, math
from pathlib import Path
import numpy as np

REGISTERED_HEAVY = [
    {"uid": "PQX_256", "kind": "PQX", "grid": [256, 32, 192, 32], "dt": 1.0, "t_end": 880.0, "ref": "QX_256"},
    {"uid": "PQX_320", "kind": "PQX", "grid": [320, 32, 240, 32], "dt": 1.0, "t_end": 880.0, "ref": "QX_320"}]
REGISTERED_LIGHT = [
    {"uid": "CICB", "kind": "CICB"}, {"uid": "CIDG", "kind": "CIDG"}, {"uid": "HSENS", "kind": "HSENS", "m_sobol": 16},
    {"uid": "LADJ", "kind": "LADJ"}, {"uid": "LQM", "kind": "LQM"},
    {"uid": "PQM_base", "kind": "PQM", "variant": "base", "ref": "QM_base"}, {"uid": "PQM_grid2", "kind": "PQM", "variant": "grid2", "ref": "QM_grid2"},
    {"uid": "LFE", "kind": "LFE", "N": 200000}, {"uid": "LMC", "kind": "LMC", "N": 20000},
    {"uid": "LEX_a", "kind": "LEX", "res": [48, 120, 48, 0.5]}, {"uid": "LEX_b", "kind": "LEX", "res": [64, 200, 64, 0.5]},
    {"uid": "LEX_bh", "kind": "LEX", "res": [64, 200, 64, 0.25]}, {"uid": "LEX_c", "kind": "LEX", "res": [96, 320, 96, 0.5]},
    {"uid": "LEX_d", "kind": "LEX", "res": [96, 640, 96, 0.5]}, {"uid": "LEX_e", "kind": "LEX", "res": [128, 960, 128, 0.5]},
    {"uid": "LLC", "kind": "LLC"}, {"uid": "LLV", "kind": "LLV", "R": 3, "NL": 40}]
REGISTERED_UNITS = REGISTERED_HEAVY + REGISTERED_LIGHT
BOOT_KEY, BOOT_MASTER, QOBS = (9, 0, 13, 0, 0), 20261116, ("p2", "re", "im")
CIDG_T = (22, 66, 121, 176, 242, 330, 440, 660, 880, 1100)
FLOOR = 1e-4                                       # section 3 P: a negative volume is resolved when value > max(2u, FLOOR)
P_MIN = 1e-3                                       # section 3 P: D_a(t) is defined where the QM population p_a(t) >= P_MIN
# development outputs reproduced by the H units (stage 0 verifies these hashes; section 3 reports the comparison)
DEV_FILES = {
    "lean1d.py": ("14_AUDIT/A6_LEAN/lean1d.py", "9fa5fd624d5d3e3b1dd2d8111a9ab66f59c35f69d6a7ee3fb3d6bc13e029a15d"),
    "diag1.py": ("14_AUDIT/A6_LEAN/diag1.py", "e87aa67886a05c278c23b01e8a9ca0a456eeef8a635f14a71f4a8ffec79ecf16"),
    "sensitivity.py": ("14_AUDIT/CCT_HORIZON/sensitivity.py", "120109be0d410985025312dfabfc70ecc88681b86462e5ed0adcca9bf2c80b66"),
    "LEX_a": ("14_AUDIT/A6_LEAN/exact_48_120_48_0.5.json", "226c4e4242b4680e31089124227072a9fac69a55ca9e627ba93d1fb82169a4ae"),
    "LEX_b": ("14_AUDIT/A6_LEAN/exact_64_200_64_0.5.json", "f8e6417d8fd4753991f479a3bd165bdfcfdf00830ecca6865916679aa4c031b6"),
    "LEX_bh": ("14_AUDIT/A6_LEAN/exact_64_200_64_0.25.json", "1f90f1ee21ffe23fa15c3d80557632265747339624dbfea70d9c67f1e6441251"),
    "LEX_c": ("14_AUDIT/A6_LEAN/exact_96_320_96_0.5.json", "dae199e4c16bac8e8f9ec4eeb440bdc4adc82cb6f2c38ba6091f63b643c64131"),
    "LQM": ("14_AUDIT/A6_LEAN/qm1d.json", "8b8269eed37442c21bc5f752755c192f379d0fb234adfdf296bd45a1086ba8f7"),
    "LFE": ("14_AUDIT/A6_LEAN/fin_eps.json", "6010bfd8597f24f8d9368d5125b2607b9d4dfb52511e24f0942bd428fe5f9536"),
    "LMC": ("14_AUDIT/A6_LEAN/tails_naive.npz", "22f06f32aeef98228cb094a0eeec26a100dc4f8922977e18536751701598e87d"),
    "LLV": ("14_AUDIT/A6_LEAN/line_rep2.json", "6acdc91dcc2ccb8f6a0c09541b496a1839dd8d3124a2eb3f4b80f37d6874157f"),
    "CIDG": ("14_AUDIT/A6_LEAN/diag1_tails.json", "abccb52dae7ec0b48362f7b2f7944e23551bcab2478b83f644c3249b8f31e544"),
    "HSENS": ("14_AUDIT/CCT_HORIZON/sensitivity.log", "7cd8526f6cc10c87922d4d854dca222702c921b005cd99e1768fdb50fde24fd3")}
# development values of HSENS (sensitivity.log, printed precision): passages, fractions, and per t: median, q99, q99.9, frac>30, E|J|^3 rel, Hill
DEV_HSENS = {"passages": [77.5, 353.8, 620.0, 896.2], "frac_sep": 0.038, "frac_trap": 0.082,
             "rows": [[110, 12.4, 51.4, 75.9, 0.106, 1.0, 2.01], [220, 24.7, 147.1, 192.5, 0.443, 21.9, 2.77], [330, 12.7, 357.8, 630.4, 0.254, 177.1, 1.26],
                      [440, 25.9, 772.2, 2061.0, 0.462, 3696.2, 0.69], [550, 20.2, 503.5, 5743.7, 0.389, 89698.7, 0.29],
                      [660, 27.4, 578.4, 7252.4, 0.475, 1859948.7, 0.42], [770, 28.3, 707.1, 3044.7, 0.486, 63130245.1, 0.54]]}


# ------------------------------------------------------------------------------------------------------------------- unit bodies
def _pq_nodes(units_dir, n_units=40, B=25):
    """X (PF-PBME) and D (correction) on the quarter-turn nodes, shape (37, 3, 4, 40 B), from the node-major PQ columns k*B + j."""
    Xs, Ds = [], []; times = None
    for i in range(n_units):
        with np.load(Path(units_dir) / f"PQ_b{i:02d}.npz") as z:
            O, dO, times = z["O"], z["dO"], z["times"]
        Xs.append(O.reshape(O.shape[0], O.shape[1], 4, B)); Ds.append(dO.reshape(dO.shape[0], dO.shape[1], 4, B))
    return np.asarray(times, float), np.concatenate(Xs, -1), np.concatenate(Ds, -1)


def run_cicb(units_dir, n_units=40, B=25, nboot=None):
    """Rule D.2 of G12-G (g12g.closure, unchanged) for the 2-D CI orbits: X = O (PF-PBME), Y = O + dO (PF-CCT), per observable and t."""
    from . import g12g, seeds, rev1
    times, X, D = _pq_nodes(units_dir, n_units, B); Y = X + D; N = X.shape[-1]; nb = int(nboot or g12g.NBOOT)
    boot = seeds.generator(BOOT_KEY, BOOT_MASTER).integers(0, N, (nb, N)); rows = []
    for k, t in enumerate(times):
        for j, o in enumerate(QOBS):
            r = g12g.closure(X[k, j], Y[k, j], boot); c = D[k, j].mean(0)            # orbit-mean correction per draw (A4 certification)
            rows.append({"t": float(t), "obs": o, **r, "neff_orbit_correction": float(rev1.kish(c)), "certified_A4": bool(rev1.kish(c) >= 20.0)})
    keys = ("beta_pbme", "beta_cct", "Lambda", "neff_pbme", "neff_cct", "neff_orbit_correction")
    arrays = {"t": times, **{k: np.array([[np.nan if r[k] is None else r[k] for r in rows if r["obs"] == o] for o in QOBS], float) for k in keys}}
    return arrays, {"rows": rows, "N_draws": int(N), "n_boot": nb, "boot_key": list(BOOT_KEY), "boot_master": BOOT_MASTER, "tau": g12g.TAU, "neff_min": g12g.NEFF_MIN}


def run_cidg(g13cfg, units_dir):
    """diag1.py on the verified G13 units: PF-PBME precision, PF-CCT orbit-mean tails, PQref h vs h/2, extreme orbits."""
    from . import rev1
    from .g13ci import _seed, pf_times
    from .g13ci_model import params_from
    from .g13ci_drivers import draw
    U = Path(units_dir); p = params_from(g13cfg["model"]); tk = np.array(pf_times(g13cfg)); ld = lambda u: dict(np.load(U / f"{u}.npz"))
    m = rev1.Moments()
    for i in range(10): m.add(ld(f"PF_b{i:02d}")["obs"])
    se = m.se(); sd = np.sqrt(m.var()); pf = {}
    for t in (11, 121, 440, 1100):
        k = int(np.argmin(abs(tk - t))); pf[str(t)] = {"sd": sd[k].tolist(), "se": se[k].tolist()}
    pq = [ld(f"PQ_b{i:02d}") for i in range(40)]; c = np.concatenate([rev1.orbit_means(a["dO"]) for a in pq], -1)
    def hill(x, k):
        a = np.sort(np.abs(x))[::-1]; return 1.0 / np.mean(np.log(a[:k] / a[k]))
    rows = []
    for j, o in enumerate(QOBS):
        for t in CIDG_T:
            k = int(np.argmin(abs(tk - t))); x = c[k, j]; s2 = x ** 2
            rows.append(dict(obs=o, t=t, neff=float(rev1.kish(x)), hill30=float(hill(x, 30)), hill100=float(hill(x, 100)), top1=float(s2.max() / s2.sum()),
                             mean=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(x.size)), med=float(np.median(np.abs(x))), max=float(np.abs(x).max())))
    r = ld("PQref_b00"); a_, b_ = r["dO_h"][:, :3], r["dO_h2"][:, :3]; ref = {}
    for t in (121, 242, 440, 660, 1100):
        k = int(np.argmin(abs(tk - t))); d = np.abs(a_[k] - b_[k]); mag = np.abs(b_[k]); i = np.unravel_index(np.argmax(mag), mag.shape)
        ref[str(t)] = {"max_abs_dO": float(mag.max()), "its_abs_diff": float(d[i]), "its_rel_diff": float(d[i] / mag[i]),
                       "max_rel_diff_over_abs_dO_gt_1e-3": float(np.max(np.where(mag > 1e-3, d / np.maximum(mag, 1e-300), 0))),
                       "median_rel_diff": float(np.median(d / np.maximum(mag, 1e-12)))}
    R, P, TH = [], [], []; th_ok = True
    for i in range(40):
        g, _ = _seed(g13cfg, "PQ", i); Ri, Pi, th = draw(p, g, int(g13cfg["pq"]["B"])); R.append(Ri); P.append(Pi); TH.append(th)
        th_ok &= bool(np.array_equal(th, pq[i]["th0"]))
    R, P, TH = np.concatenate(R, 1), np.concatenate(P, 1), np.concatenate(TH); Ex = P[0] ** 2 / (2 * p.M) + p.Vx(R[0]); ext = {}
    for t in (440, 1100):
        k = int(np.argmin(abs(tk - t))); top = np.argsort(np.abs(c[k, 1]))[::-1][:8]; q = np.abs(c[k, 1])
        ext[str(t)] = {"abs_c_re": q[top].tolist(), "x": R[0, top].tolist(), "Px": P[0, top].tolist(), "y": R[1, top].tolist(), "Py": P[1, top].tolist(),
                       "Ex_over_Vb": (Ex[top] / p.Vb).tolist(), "theta": TH[top].tolist(), "corr_log_abs_c_Ex": float(np.corrcoef(np.log(q + 1e-300), Ex)[0, 1])}
    meta = {"pf_pbme": {"N": int(m.n), "per_t": pf}, "tails": rows, "pqref_h_vs_h2": ref, "extreme_orbits": ext, "draws_regenerated_equal_th0": th_ok,
            "Ex_over_Vb_range": [float(Ex.min() / p.Vb), float(Ex.max() / p.Vb)],
            "model": {"Vb": p.Vb, "a": p.a, "beta": p.beta, "E_over_Vb": p.E / p.Vb, "kappa": p.kappa, "lam": p.lam, "x0": p.x0, "Px0": p.Px0,
                      "sig_x": p.sig_x, "sig_Px": p.sig_Px, "lambda_b": float(np.sqrt(4 * p.beta * p.a ** 2 / p.M))}}
    if not th_ok: raise RuntimeError("CIDG: the regenerated PQ draws do not reproduce the units' th0")
    return {"c_orbit": c, "Ex": Ex, "tk": tk}, meta


def run_unit(cfg, g13cfg, u, out, key, ref_dirs, log=print):
    """Dispatch one unit; returns (arrays, meta).  ref_dirs: {"g13_units": dir, "a5_units": dir}."""
    from . import rev2_lean as RL, rev2_pos as RP
    from .util import load_unit
    from .g13ci_model import params_from
    k = u["kind"]; r = cfg["resources"]
    if k == "PQX":
        ref = None
        if u.get("ref"):
            got = load_unit(ref_dirs["a5_units"], u["ref"])
            if got is None: raise RuntimeError(f"{u['uid']}: reference unit {u['ref']} missing or failing its hash")
            ref = got[1]
        return RP.run_pqx(g13cfg, u, out, key, int(r["fft_workers"]), int(cfg["qx"]["chunk_bytes"]), float(r["checkpoint_minutes"]), ref, log)
    if k == "PQM":
        ref = None
        if u.get("ref"):
            got = load_unit(ref_dirs["g13_units"], u["ref"])
            if got is None: raise RuntimeError(f"{u['uid']}: reference unit {u['ref']} missing or failing its hash")
            ref = got[1]
        qx, qP = {}, {}
        for h in (x for x in cfg["units"] if x["kind"] == "PQX"):
            gq = RP.qcle_grid(g13cfg, h["grid"]); name = h["uid"].split("_", 1)[1]; qx[name] = gq.x; qP[name] = gq.Px
        return RP.run_pqm(g13cfg, u, qx, qP, ref, snapshots=(u["variant"] == "base"), log=log)
    if k == "CICB": return run_cicb(ref_dirs["g13_units"], nboot=u.get("n_boot"))
    if k == "CIDG": return run_cidg(g13cfg, ref_dirs["g13_units"])
    if k == "HSENS": return RL.run_hsens(params_from(g13cfg["model"]), int(u.get("m_sobol", 16)))
    if k == "LADJ": return RL.run_ladj()
    if k == "LQM": return RL.run_lqm()
    if k == "LFE": return RL.run_lfe(N=int(u["N"]))
    if k == "LMC": return RL.run_lmc(N=int(u["N"]))
    if k == "LEX": nx, nv, nf, h = u["res"]; return RL.run_lex(int(nx), int(nv), int(nf), float(h), log=log)
    if k == "LLC": return RL.run_llc(**({"levels_nv_nf": tuple(map(tuple, u["levels"]))} if "levels" in u else {}))
    if k == "LLV": return RL.run_llv(R=int(u["R"]), NL=int(u["NL"]), log=log)
    raise ValueError(f"unknown unit kind {k}")


# ------------------------------------------------------------------------------------------------------------------- stage A
def _f(x): return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


def _idx(ts, t): ts = np.asarray(ts, float); i = int(np.argmin(np.abs(ts - t))); return i if abs(ts[i] - t) < 1e-6 else None


def analysis_h(U, lam_b, dev=None):
    """Section 3 H.  U: uid -> (meta, arrays) of the finished units."""
    res, tabs = {}, {}
    lex = [u for u in ("LEX_a", "LEX_b", "LEX_bh", "LEX_c", "LEX_d", "LEX_e") if u in U]
    if lex and "LQM" in U:
        fin = "LEX_e" if "LEX_e" in U else lex[-1]; A = U[fin][1]; t = A["t"]; qm = U["LQM"][1]
        uq = np.zeros_like(t)
        if "LEX_d" in U and fin == "LEX_e": uq += np.abs(A["Ef3"] - U["LEX_d"][1]["Ef3"])
        if "LEX_b" in U and "LEX_bh" in U: uq += np.abs(U["LEX_bh"][1]["Ef3"] - U["LEX_b"][1]["Ef3"])
        rows = []
        for i, tt in enumerate(t):
            j = _idx(qm["t"], tt); dQ = float(qm["O"][j] - A["EO"][i]) if j is not None else float("nan"); e3 = float(A["Ef3"][i])
            ok = math.isfinite(dQ) and abs(dQ) > 1e-15
            lo, hi = sorted(((e3 - uq[i]) / dQ, (e3 + uq[i]) / dQ)) if ok else (None, None)
            r = {"t": float(tt), "lambda_b_t": float(lam_b * tt), "E_abs_f3": float(A["E_abs_f3"][i]), "Ef3": e3, "u_quad": float(uq[i]),
                 "O_qm": float(qm["O"][j]) if j is not None else None, "O_cl": float(A["EO"][i]), "qm_minus_cl": dQ if ok else None,
                 "ratio": e3 / dQ if ok else None, "ratio_lo": lo, "ratio_hi": hi, "truncation_error": dQ - e3 if ok else None,
                 "cancellation": abs(e3) / float(A["E_abs_f3"][i]), "Ef1": float(A["Ef1"][i])}
            for u in lex: r[f"Ef3_{u}"] = float(U[u][1]["Ef3"][i]); r[f"E_abs_f3_{u}"] = float(U[u][1]["E_abs_f3"][i])
            rows.append(r)
        ea = A["E_abs_f3"]; i330, i660 = _idx(t, 330.0), _idx(t, 660.0)
        res["lean"] = {"finest": fin, "rows": rows, "growth_rate_E_abs_f3_330_660": float(np.log(ea[i660] / ea[i330]) / 330.0) if None not in (i330, i660) else None,
                       "growth_rate_per_110": [float(np.log(ea[i + 1] / ea[i]) / (t[i + 1] - t[i])) for i in range(len(t) - 1)], "two_lambda_b": 2 * lam_b}
        tabs["h_lean"] = rows
        if "LFE" in U:
            F = U["LFE"][1]; lr = []
            for je, eps in enumerate(F["eps"]):
                for i, tt in enumerate(t):
                    j = _idx(F["t"], tt)
                    if j is None: continue
                    fo, ex, se = float(eps * A["Ef1"][i]), float(F["dmean"][je, j]), float(F["dse"][je, j])
                    lr.append({"eps": float(eps), "t": float(tt), "first_order": fo, "finite_eps": ex, "finite_eps_se": se, "rel_diff": (fo - ex) / ex if ex else None})
            res["k1_control"] = {"rows": lr, "max_abs_rel_diff_eps_min": max(abs(r["rel_diff"]) for r in lr if r["eps"] == float(F["eps"][0]) and r["rel_diff"] is not None)}
            tabs["h_lfe"] = lr
        if "LLV" in U:
            L, m = U["LLV"][1], U["LLV"][0]; R_, NL = int(m.get("R", 3)), int(m.get("NL", 40)); vr = []
            for i, tt in enumerate(L["t"]):
                f = np.asarray(L["F"][i]).reshape(R_, NL); mr = f.mean(1); ser = f.std(1, ddof=1) / np.sqrt(NL); k_ = _idx(t, tt)
                ex = float(A["Ef3"][k_]) if k_ is not None else None; pm = float(f.mean()); ps = float(f.std(ddof=1) / np.sqrt(f.size))
                vr.append({"t": float(tt), "replicate_means": mr.tolist(), "replicate_se": ser.tolist(), "replicate_z": ((mr - ex) / ser).tolist() if ex is not None else None,
                           "pooled_mean": pm, "pooled_se": ps, "pooled_z": (pm - ex) / ps if ex is not None else None, "exact": ex,
                           "u_quad": float(uq[k_]) if k_ is not None else None, "sd_per_line": float(f.std(ddof=1))})
            res["line_validation"] = {"rows": vr, "mean_nodes": m.get("mean_nodes"), "lines_with_P_s_not_located_within_1e-3": m.get("lines_with_P_s_not_located_within_1e-3")}
            tabs["h_llv"] = vr
    if "HSENS" in U:
        m, a = U["HSENS"]; t = a["t"]; ej = a["EJ3"]; i330, i660 = _idx(t, 330.0), _idx(t, 660.0)
        res["x_proxy"] = {**{k: m[k] for k in ("lambda_b", "inv_lambda_b", "x_b", "E_s", "mean_E", "passages_rounded", "frac_near_separatrix_0.1Vb", "frac_trapped", "n_sobol")},
                          "rows": [{"t": float(t[i]), "median_J": float(a["median_J"][i]), "q99_J": float(a["q99_J"][i]), "q999_J": float(a["q999_J"][i]),
                                    "frac_J_gt_30": float(a["frac_J_gt_30"][i]), "EJ3_rel": float(a["EJ3_rel"][i]), "hill_J3_top1pct": float(a["hill_J3_top1pct"][i])} for i in range(len(t))],
                          "growth_rate_EJ3_330_660": float(np.log(ej[i660] / ej[i330]) / 330.0) if None not in (i330, i660) else None,
                          "growth_rate_per_110": [float(np.log(ej[i + 1] / ej[i]) / (t[i + 1] - t[i])) for i in range(len(t) - 1)], "two_lambda_b": 2 * lam_b}
    for u in ("LADJ", "LMC", "LLC", "CIDG"):
        if u in U: res[u] = {k: v for k, v in U[u][0].items() if k not in ("uid", "unit", "code_key", "wall_s", "peak_rss_mb", "platform", "platform_long", "npz_sha256", "completed_utc")}
    if dev: res["development_reproduction"] = dev_reproduction(U, dev)
    return res, tabs


def dev_reproduction(U, dev):
    """Section 0 item 1: the H units against the development outputs (max relative or absolute differences).  A unit whose parameters
    differ from the development run (VM test sizes) is reported as not comparable."""
    out = {}
    def rel(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) if a.shape == b.shape else None
    def same(u, **kw): return all(U[u][0].get(k) == v for k, v in kw.items())
    for u in ("LEX_a", "LEX_b", "LEX_bh", "LEX_c"):
        if u in U and u in dev and not same(u, nx=dev[u]["nx"], nv=dev[u]["nv"], nf=dev[u]["nf"], h=dev[u]["h"]): out[u] = "not comparable (other resolution)"
        elif u in U and u in dev:
            r = dev[u]["res"]; a = U[u][1]; d = {}
            for i, t in enumerate(a["t"]):
                key = next((k for k in r if abs(float(k) - t) < 1e-6), None)
                if key is not None:
                    for q in ("Ef1", "Ef3", "EO", "E_abs_f3"): d[q] = max(d.get(q, 0.0), rel(a[q][i], r[key][q]))
            out[u] = {"max_rel_diff": d, "times_compared": int(sum(1 for t in a["t"] if any(abs(float(k) - t) < 1e-6 for k in r)))}
    if "LQM" in U and "LQM" in dev:
        a = U["LQM"][1]; out["LQM"] = {"max_abs_diff_O": float(max(abs(a["O"][i] - dev["LQM"][str(int(t))]["O"]) for i, t in enumerate(a["t"])))}
    if "LFE" in U and "LFE" in dev:
        if not same("LFE", N=200000): out["LFE"] = "not comparable (other N)"
        else:
            a = U["LFE"][1]; out["LFE"] = {"max_abs_diff_mean": float(max(abs(a["dmean"][j, i] - dev["LFE"][str(e)][str(int(t))][0]) for j, e in enumerate(a["eps"]) for i, t in enumerate(a["t"])))}
    if "LMC" in U and "LMC" in dev:
        if not same("LMC", N=20000): out["LMC"] = "not comparable (other N)"
        else:
            a = U["LMC"][1]; z = dev["LMC"]; out["LMC"] = {"max_rel_diff_means": max(rel(a[f"{k}_mean"][i], z[f"{k}_{int(t)}"].mean()) for i, t in enumerate(a["t"]) for k in ("f1", "f3"))}
    if "LLV" in U and "LLV" in dev:
        if not same("LLV", R=3, NL=40): out["LLV"] = "not comparable (other number of lines)"
        else:
            a = U["LLV"][1]; out["LLV"] = {str(int(t)): rel(a["F"][i], dev["LLV"]["F"][str(t)]) for i, t in enumerate(a["t"]) if str(t) in dev["LLV"]["F"]}
    if "CIDG" in U and "CIDG" in dev:
        m = U["CIDG"][0]; d = {(r["obs"], r["t"]): r for r in dev["CIDG"]}; mx = 0.0
        for r in m["tails"]:
            q = d.get((r["obs"], r["t"]))
            if q: mx = max(mx, max(abs(r[k] - q[k]) / max(abs(q[k]), 1e-300) for k in ("neff", "hill30", "hill100", "top1", "mean", "se", "med", "max")))
        out["CIDG"] = {"max_rel_diff_tails": mx}
    if "HSENS" in U:
        m, a = U["HSENS"]; dv = DEV_HSENS; rows = np.array(dv["rows"], float)
        cur = np.stack([a["t"], a["median_J"], a["q99_J"], a["q999_J"], a["frac_J_gt_30"], a["EJ3_rel"], a["hill_J3_top1pct"]], 1)
        out["HSENS"] = {"passages_rounded": m["passages_rounded"], "dev_passages": dv["passages"], "fractions": [round(m["frac_near_separatrix_0.1Vb"], 3), round(m["frac_trapped"], 3)],
                        "dev_fractions": [dv["frac_sep"], dv["frac_trap"]], "n_sobol": m.get("n_sobol"),
                        "max_rel_diff_table_vs_printed": rel(cur[:, 1:], rows[:, 1:]) if (cur.shape == rows.shape and m.get("n_sobol") == 65536) else "not comparable"}
    return out


def analysis_l(U):
    """Section 3 L: the closure classes of the 2-D CI."""
    if "CICB" not in U: return {}
    rows = U["CICB"][0]["rows"]; out = {"N_draws": U["CICB"][0]["N_draws"], "n_boot": U["CICB"][0]["n_boot"], "per_obs": {}}
    for o in QOBS:
        rr = [r for r in rows if r["obs"] == o]; cert = [r for r in rr if r["certified_A4"]]
        cnt = lambda s: {c: sum(1 for r in s if r["class"] == c) for c in ("negligible", "uncertified", "reduced", "increased", "inconclusive")}
        unc = [r["t"] for r in rr if r["class"] == "uncertified"]
        out["per_obs"][o] = {"classes_at_A4_certified_times": cnt(cert), "classes_all_37": cnt(rr), "n_A4_certified_times": len(cert),
                             "first_uncertified_closure_t": (min(unc) if unc else None), "last_A4_certified_t": (max(r["t"] for r in cert) if cert else None)}
    return out


def analysis_p(U, units_cfg):
    """Section 3 P: negative volumes with grid uncertainties, QCLE-QM distribution distances, reproduction status."""
    res = {"reproduction": {}, "qcle": {}, "qm": {}, "distances": {}}; tab = []
    for u in [x["uid"] for x in units_cfg if x["kind"] in ("PQX", "PQM")]:
        if u in U: m = U[u][0]; res["reproduction"][u] = {"reference": m.get("reproduction_reference"), "max_abs_diff": m.get("reproduction_max_abs_diff"),
                                                         "reproduced": (None if m.get("reproduction_max_abs_diff") is None else bool(m["reproduction_max_abs_diff"] <= 1e-10))}
    hv = [x["uid"] for x in units_cfg if x["kind"] == "PQX"]; qv = [x["uid"] for x in units_cfg if x["kind"] == "PQM"]
    fine, coarse = (hv[-1], hv[0]) if len(hv) >= 2 else (hv[0] if hv else None, None)
    qb, q2 = (qv[0], qv[1]) if len(qv) >= 2 else (qv[0] if qv else None, None)
    if fine in U:
        F = U[fine][1]; C = U[coarse][1] if coarse in U else None; t = F["t"]
        for a in (1, 2):
            for k in ("4d", "xPx", "yPy", "xy", "PxPy", "x", "y", "Px", "Py"):
                v = F[f"N{a}_{k}"]; uu = np.abs(v - C[f"N{a}_{k}"][:len(v)]) if C is not None else np.full_like(v, np.nan)
                ok = v > np.maximum(2 * uu, FLOOR); i = int(np.argmax(v))
                res["qcle"][f"N{a}_{k}"] = {"max": float(v[i]), "t_max": float(t[i]), "u_at_max": _f(uu[i]), "resolved_at_max": bool(ok[i]),
                                            "first_resolved_t": (float(t[np.argmax(ok)]) if ok.any() else None), "n_resolved_saves": int(ok.sum()),
                                            "min_rel_at_max": float(F[f"rmin{a}_{k}"][i])}
    if qb in U:
        Q = U[qb][1]; Q2 = U[q2][1] if q2 in U else None; tq = Q["t"]
        for a in (1, 2):
            for k in ("xPx", "yPy"):
                v = Q[f"N{a}_{k}"]; uu = np.abs(v - Q2[f"N{a}_{k}"]) if Q2 is not None else np.full_like(v, np.nan); i = int(np.argmax(v))
                res["qm"][f"N{a}_{k}"] = {"max": float(v[i]), "t_max": float(tq[i]), "u_at_max": _f(uu[i])}
            res["qm"][f"min{a}_xy_min"] = float(np.min(Q[f"min{a}_xy"])); res["qm"][f"min{a}_PxPy_min"] = float(np.min(Q[f"min{a}_PxPy"]))
    if fine in U and qb in U:
        F = U[fine][1]; Q = U[qb][1]; t = F["t"]; nf = fine.split("_", 1)[1]; dPx = float(np.diff(F["grid_Px"][:2])[0]); dx = float(np.diff(F["grid_x"][:2])[0])
        C = U[coarse][1] if coarse in U else None; Q2 = U[q2][1] if q2 in U else None
        def dist(Fq, Qq, gname, a, kind, i, j):
            d_ = float(np.diff(Fq["grid_Px" if kind == "Px" else "grid_x"][:2])[0])
            pa = float(Qq[f"p{a}"][j])
            if pa < P_MIN: return None                                       # normalised distance undefined for a (nearly) empty state
            num = np.sum(np.abs(Fq[f"n{a}_Px" if kind == "Px" else f"rho{a}_x"][i] - Qq[(f"n{a}_Px_at_qcle{gname}" if kind == "Px" else f"rho{a}_x_at_qcle{gname}")][j])) * d_
            return float(num / pa)
        for i, tt in enumerate(t):
            j = _idx(Q["t"], tt)
            if j is None: continue
            row = {"t": float(tt)}
            for a in (1, 2):
                for kind in ("Px", "x"):
                    D0 = dist(F, Q, nf, a, kind, i, j); uD = None
                    if D0 is not None:
                        uD = 0.0
                        if C is not None: uD += abs(dist(C, Q, coarse.split("_", 1)[1], a, kind, i, j) - D0)
                        if Q2 is not None: j2 = _idx(Q2["t"], tt); uD += abs(dist(F, Q2, nf, a, kind, i, j2) - D0)
                    row[f"D{a}_{kind}"] = D0; row[f"uD{a}_{kind}"] = uD
                for k in ("4d", "xPx", "x", "Px", "xy", "PxPy"):
                    row[f"qcle_N{a}_{k}"] = float(F[f"N{a}_{k}"][i]); row[f"qcle_u{a}_{k}"] = (float(abs(F[f"N{a}_{k}"][i] - C[f"N{a}_{k}"][i])) if C is not None else None)
                row[f"qm_N{a}_xPx"] = float(Q[f"N{a}_xPx"][j]); row[f"qm_u{a}_xPx"] = (float(abs(Q[f"N{a}_xPx"][j] - Q2[f"N{a}_xPx"][_idx(Q2["t"], tt)])) if Q2 is not None else None)
                row[f"qcle_p{a}"] = float(F[f"p{a}"][i]); row[f"qm_p{a}"] = float(Q[f"p{a}"][j])
            tab.append(row)
        for a in (1, 2):
            for kind in ("Px", "x"):
                ok = [r for r in tab if r[f"D{a}_{kind}"] is not None]
                if not ok: res["distances"][f"D{a}_{kind}"] = None; continue
                r = max(ok, key=lambda r: r[f"D{a}_{kind}"])
                res["distances"][f"D{a}_{kind}"] = {"max": r[f"D{a}_{kind}"], "t_max": r["t"], "u_at_max": r[f"uD{a}_{kind}"], "defined_saves": len(ok), "p_min": P_MIN}
    return res, tab
