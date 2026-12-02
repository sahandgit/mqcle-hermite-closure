"""Stage 3 (G12-D): registered Tully production (02_ALGORITHMS/G12D_PRODUCTION_REGISTRATION.md).
Unit = one batch of trajectories, all registered output times on the same trajectories (PBME value and CCT
correction paired by construction), stream from seeds.key(...).  Analysis only when every registered unit exists
(single analysis; interim progress is descriptive).  Inference = G12-A rule R2 (boot_point, classify)."""
import csv, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
from . import seeds
from .models import Tully
from .mapping import sample
from .cct import run_batch
from .tully import OBS, NAMES
from .util import save_unit, load_unit, choose_h, peak_rss_mb, atomic_json
from .g12a_analysis import boot_point, ci, classify
OBS3 = ("p2", "re_c12", "im_c12"); EPS = (2.5e-3, 5e-3, 1e-2); EPS0 = 5e-3
REGISTERED = {"P0": [10, 20, 30, 40, 70, 100], "n_batches": 100, "batch": 120, "n_ref": 40, "nboot": 200000, "master_seed": 20261116, "hmax": 1.0}
FINAL_T = {10: 6000.0, 20: 3000.0, 30: 2000.0, 40: 1500.0, 70: 857.5, 100: 600.0}
NUMERIC = ("cct.py", "trajectories.py", "sensitivities.py", "mapping.py", "models.py", "seeds.py", "tully.py")   # + source of run_unit
A_FWD, B_BWD = 4.2e-5, 1.67e-4          # CPU s per trajectory per a.u. (forward, adjoint), native Windows W1 calibration
P70_TIMES = [343.0, 428.75, 514.5, 857.5]   # amendment A1: exact 07g frames 16, 20, 24, 40 of 40
def times_for(P0):
    """Registered rule (B): 10*round(f*t_c/10), f = 0.8, 1.0, 1.2, t_c = 30000/P0, and the final 07 frame; P70: amendment A1."""
    if P0 == 70: return list(P70_TIMES)
    tc = 30000.0 / P0; return [10.0 * round(f * tc / 10.0) for f in (0.8, 1.0, 1.2)] + [FINAL_T[P0]]
def code_fingerprint():
    """Hash of everything that determines a unit's arrays (sampling, propagation, adjoint, quadrature, observables, streams,
    run_unit); analysis/report code is excluded, so editing it cannot invalidate completed units (S20261116-05 T5 finding)."""
    import inspect
    h = hashlib.sha256()
    for m in NUMERIC: h.update((Path(__file__).parent / m).read_bytes())
    h.update(inspect.getsource(run_unit).encode()); return h.hexdigest()[:16]
def registry(sc):
    U = []
    for P0 in sc["P0"]:
        pi = seeds.P0_LIST.index(P0); T = times_for(P0); h = choose_h(T, sc.get("hmax", 1.0)); ms = int(sc["master_seed"])
        for b in range(int(sc["n_batches"])):
            U.append({"uid": f"T1_P{P0}_b{b:03d}", "kind": "main", "P0": P0, "times": T, "h": h, "B": int(sc["batch"]), "batch": b,
                      "master_seed": ms, "spawn_key": list(seeds.key("tully", pi, "production", b, "main"))})
        U.append({"uid": f"T1_P{P0}_refine", "kind": "refine", "P0": P0, "times": T, "h": h, "B": int(sc["n_ref"]), "batch": 0,
                  "master_seed": ms, "spawn_key": list(seeds.key("tully", pi, "production", 0, "refine"))})
    return U
def est_seconds(u):
    return (3.0 if u["kind"] == "refine" else 1.0) * u["B"] * (A_FWD * max(u["times"]) + B_BWD * sum(u["times"]))
def unit_gb(u):
    from .resources import unit_ram_gb
    hh = u["h"] / (2.0 if u["kind"] == "refine" else 1.0); return unit_ram_gb(int(round(max(u["times"]) / hh)) + 1, u["B"], len(u["times"]))
def run_unit(u, out):
    """Worker entry point: sample, propagate, adjoint sweep, save atomically (npz then hash marker)."""
    t0 = time.time(); m = Tully(); g = seeds.generator(u["spawn_key"], u["master_seed"]); P0 = u["P0"]; T = [float(t) for t in u["times"]]
    x0, w = sample(u["B"], g, "signopt", -15.0, P0, 10.0 / P0, P0 / 20.0)
    if u["kind"] == "main":
        r = run_batch(m, OBS, x0, T, u["h"]); arr = {"w": w, "x0": x0, "times": np.array(T), "O": np.stack([r[t][0] for t in T]), "dO": np.stack([r[t][1] for t in T])}
    else:
        a = run_batch(m, OBS, x0, T, u["h"]); b = run_batch(m, OBS, x0, T, u["h"] / 2)
        arr = {"w": w, "times": np.array(T), "O_h": np.stack([a[t][0] for t in T]), "dO_h": np.stack([a[t][1] for t in T]),
               "O_h2": np.stack([b[t][0] for t in T]), "dO_h2": np.stack([b[t][1] for t in T])}
    fin = bool(all(np.isfinite(v).all() for v in arr.values()))
    meta = dict(u, observables=NAMES, sampler="signopt", rng=seeds.describe(u["spawn_key"], u["master_seed"]), finite=fin, code_fingerprint=code_fingerprint(),
                integrator="RK4 (two half steps per interval) + adjoint RK4; composite Simpson", platform=sys.platform, python=sys.version.split()[0],
                numpy=np.__version__, seconds=round(time.time() - t0, 2), peak_rss_mb=peak_rss_mb())
    save_unit(out, u["uid"], arr, meta)
    return {"uid": u["uid"], "status": "done" if fin else "nonfinite", "seconds": meta["seconds"], "peak_rss_mb": meta["peak_rss_mb"]}
def _lag(xs, ys, x):
    return float(sum(ys[i] * np.prod([(x - xs[j]) / (xs[i] - xs[j]) for j in range(len(xs)) if j != i]) for i in range(len(xs))))
class References:
    """Read-only QCLE (07 grid / 13_P20), QCLE (07g Gauss-Hermite), PBME (11 projected), quantum p2."""
    def __init__(self, raw): self.raw = Path(raw); self.c = {}
    def files(self, P0):
        return [self.raw / ("13_P20_wide_momentum_box.h5" if P0 == 20 else f"07_coefficient_propagation_P{P0}.h5"),
                self.raw / f"07g_gh_coefficient_propagation_P{P0}.json", self.raw / f"11_pbme_projected_P{P0}.json"]
    def _l(self, P0):
        if P0 in self.c: return self.c[P0]
        import h5py
        fq, fg, fp = self.files(P0); D = {}
        with h5py.File(fq, "r") as f:
            D["qt"] = f["coef_t"][:]; D["q"] = {"p2": f["coef_populations"][:, 1], "re_c12": f["coef_coherence_re"][:], "im_c12": f["coef_coherence_im"][:],
                                                "trace": f["coef_trace"][:], "meanP": f["coef_mean_P"][:]}
            D["st"], D["sq"] = (f["se_t"][:], f["se_populations"][:, 1]) if "se_populations" in f else (None, None)
        h = json.loads(fg.read_text())["results"]["history"]; D["gt"] = np.array([float(e["t"]) for e in h])
        D["g"] = {"p2": np.array([e["populations"][1] for e in h]), "re_c12": np.array([e["coherence_re"] for e in h]), "im_c12": np.array([e["coherence_im"] for e in h])}
        if all("trace" in e for e in h): D["g"]["trace"] = np.array([float(e["trace"]) for e in h])   # = 07 coef_trace to <= 1e-9 where both exist
        r = json.loads(fp.read_text())["results"]; D["pt"] = np.array(r["times"])
        D["p"] = {"p2": (np.array(r["diabatic"]["cv"]["mean"])[:, 1], np.array(r["diabatic"]["cv"]["sem"])[:, 1]),
                  "re_c12": (np.array(r["coherence"]["re"]["mean"]), np.array(r["coherence"]["re"]["sem"])),
                  "im_c12": (np.array(r["coherence"]["im"]["mean"]), np.array(r["coherence"]["im"]["sem"]))}
        self.c[P0] = D; return D
    @staticmethod
    def _idx(ts, t, what):
        i = int(np.argmin(abs(ts - t)))
        if abs(ts[i] - t) > 1e-6: raise KeyError(f"t = {t} is not a saved {what} frame")
        return i
    @staticmethod
    def _has(ts, t): return bool(np.min(abs(ts - t)) <= 1e-6)
    @staticmethod
    def _interp(ts, vs, t):
        """Cubic Lagrange interpolant on the four nearest frames and |cubic - quadratic (three nearest)|."""
        n = np.argsort(abs(ts - t)); i3, i2 = np.sort(n[:4]), np.sort(n[:3]); I3 = _lag(ts[i3], vs[i3], t); return I3, abs(I3 - _lag(ts[i2], vs[i2], t)), i3
    def _a1(self, P0, t):
        D = self._l(P0); return P0 == 70 and not self._has(D["qt"], t) and self._has(D["gt"], t)
    def qcle(self, P0, o, t):
        D = self._l(P0)
        if self._a1(P0, t) and o in D["g"]: return float(D["g"][o][self._idx(D["gt"], t, "07g")])      # amendment A1
        return float(D["q"][o][self._idx(D["qt"], t, f"QCLE P{P0}")])
    def pbme(self, P0, o, t):
        D = self._l(P0); m, se = D["p"][o]
        if self._a1(P0, t) and not self._has(D["pt"], t):
            I3, _, i3 = self._interp(D["pt"], m, t); return float(I3), float(np.max(se[i3]))                 # amendment A1
        i = self._idx(D["pt"], t, f"11 PBME P{P0}"); return float(m[i]), float(se[i])
    def u_Q(self, P0, o, t):
        """Rule G: |Q07 - Q07g| (floor 1e-6).  Amendment A1 (P70 t1-t3): |Q07g - I3[07]| + |I3 - I2|[07] + |I3 - I2|[11 PBME]."""
        D = self._l(P0)
        if self._a1(P0, t):
            g = self.qcle(P0, o, t); I3, e3, _ = self._interp(D["qt"], D["q"][o], t); _, p3, _ = self._interp(D["pt"], D["p"][o][0], t)
            return max(abs(g - I3) + e3 + (0.0 if self._has(D["pt"], t) else p3), 1e-6), "A1: 07g exact vs cubic 07 + interpolation bounds (07, 11)"
        j = self._idx(D["gt"], t, f"07g P{P0}"); return max(abs(self.qcle(P0, o, t) - float(D["g"][o][j])), 1e-6), "07 vs 07g"
    def quantum_p2(self, P0, t):
        D = self._l(P0)
        if D["st"] is None: return None
        i = int(np.argmin(abs(D["st"] - t))); return float(D["sq"][i]) if abs(D["st"][i] - t) < 1e-6 else None
    def series(self, P0, which, o):
        D = self._l(P0); return (D["qt"], D["q"][o]) if which == "qcle" else (D["pt"], D["p"][o][0])
def point_boot(md, sed, r, s, Q, uQ, dt, key, nb, fam):
    """R2 bootstrap (G12-A boot_point) at the per-point 95 % level and the Bonferroni level 1 - 0.05/fam."""
    g = seeds.generator(key); b = boot_point(g, r, s, Q, uQ, md + sed * g.standard_normal(nb), dt); eP, eC = abs(r - Q), abs(r + md - Q)
    out = {"cct": r + md, "eP": eP, "eC": eC, "D": eP - eC, "level_fw": 1 - 0.05 / fam}
    for nm, lv in (("95", 0.95), ("fw", 1 - 0.05 / fam)):
        Dc, ec = ci(b["D"], lv), ci(b["eC"], lv)
        out.update({f"D_ci_{nm}": Dc, f"eC_ci_{nm}": ec, f"class_{nm}": {f"{e:g}": classify(eP, eC, Dc, ec, e) for e in EPS}, f"resolved_regression_{nm}": bool(Dc[1] < 0)})
    return out
def _se(x): return float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else float("nan")
def load_p0(reg, d, P0):
    mains = [u for u in reg if u["P0"] == P0 and u["kind"] == "main"]; got = [load_unit(d, u["uid"]) for u in mains]
    rf_u = [u for u in reg if u["P0"] == P0 and u["kind"] == "refine"][0]; rf = load_unit(d, rf_u["uid"])
    miss = [u["uid"] for u, g in zip(mains, got) if g is None] + ([] if rf else [rf_u["uid"]])
    return mains, got, rf, miss
def analyze(sc, d, raw, mode="production"):
    reg = registry(sc); refs = References(raw); res = {"mode": mode, "registration": "02_ALGORITHMS/G12D_PRODUCTION_REGISTRATION.md", "rows": {}, "missing": [],
                                                   "nonfinite": [], "code_fingerprints": {}, "platforms": {}, "N": {}}
    loaded = {P0: load_p0(reg, d, P0) for P0 in sc["P0"]}; res["missing"] = [m for P0 in sc["P0"] for m in loaded[P0][3]]
    if res["missing"]: res["gate"] = {"status": "INCOMPLETE", "missing_units": len(res["missing"]), "first_missing": res["missing"][:5]}; return res
    nfam = {"p2": 24, "re_c12": 48, "im_c12": 48}
    for P0 in sc["P0"]:
        mains, got, rf, _ = loaded[P0]; pi = seeds.P0_LIST.index(P0)
        for g in got + [rf]:
            res["code_fingerprints"][g[0]["code_fingerprint"]] = res["code_fingerprints"].get(g[0]["code_fingerprint"], 0) + 1
            res["platforms"][g[0]["platform"]] = res["platforms"].get(g[0]["platform"], 0) + 1
            if not g[0]["finite"]: res["nonfinite"].append(g[0]["uid"])
        if any(not g[0]["finite"] for g in got + [rf]): continue
        w = np.concatenate([g[1]["w"] for g in got]); O = np.concatenate([g[1]["O"] for g in got], 2); dO = np.concatenate([g[1]["dO"] for g in got], 2)
        N = int(w.size); res["N"][P0] = N; nr = rf[1]["w"].size; dd = rf[1]["w"] * (rf[1]["dO_h"] - rf[1]["dO_h2"])
        dts = (16.0 / 15.0) * (np.abs(dd.mean(2)) + 2.0 * dd.std(2, ddof=1) / math.sqrt(nr))
        for i, t in enumerate(times_for(P0)):
            row = {}
            for k, o in enumerate(NAMES):
                x, y = w * dO[i, k], w * O[i, k]; md, sed, m0, se0 = float(x.mean()), _se(x), float(y.mean()), _se(y); cv = float(np.cov(x, y)[0, 1] / N)
                nbt = x.size // int(sc["batch"]); bm = x[:nbt * int(sc["batch"])].reshape(nbt, -1).mean(1)
                e = {"N": N, "dO": md, "dO_se": sed, "dO_se_batchmeans": float(bm.std(ddof=1) / math.sqrt(nbt)) if nbt > 1 else None,
                     "max_traj_influence": float(np.max(np.abs(x - md)) / (N * sed)) if sed > 0 else 0.0, "pbme_matched": m0, "pbme_matched_se": se0,
                     "direct": m0 + md, "direct_se": float(math.sqrt(max(se0 ** 2 + sed ** 2 + 2 * cv, 0.0))), "delta_t": float(dts[i, k])}
                if o in OBS3:
                    r, s = refs.pbme(P0, o, t); Q = refs.qcle(P0, o, t); uQ, how = refs.u_Q(P0, o, t); us = math.hypot(s, sed)
                    st = point_boot(md, sed, r, s, Q, uQ, float(dts[i, k]), seeds.key("analysis", pi, i, k, 0), int(sc["nboot"]), nfam[o])
                    er = Q - r - md; hw = 1.96 * us + uQ + float(dts[i, k])
                    e.update(st, qcle=Q, u_Q=uQ, u_Q_rule=how, pbme_ref=r, pbme_ref_sem=s, U_stat=us, N1=bool(dts[i, k] <= 0.1 * us),
                             z_matched=float((m0 - r) / math.hypot(se0, s)), E_rem=er, E_rem_ci95=[er - hw, er + hw])
                    if o == "p2": e["quantum"] = refs.quantum_p2(P0, t)
                else:                                                    # secondary (no gate): never interpolated; absent if no reference frame
                    try: Q = refs.qcle(P0, o, t); e.update(qcle=Q, direct_minus_qcle=m0 + md - Q)
                    except KeyError as err: e.update(qcle=None, direct_minus_qcle=None, qcle_note=f"no QCLE reference frame for this secondary observable ({err}); not interpolated")
                row[o] = e
            res["rows"][f"P{P0}|{t:g}"] = row
    res["gate"] = gate(res); return res
def gate(res):
    e0 = f"{EPS0:g}"; g = {"missing_units": res["missing"], "nonfinite_units": res["nonfinite"], "code_fingerprints": res["code_fingerprints"]}
    pop = {k: v["p2"] for k, v in res["rows"].items()}
    def r2(lv):
        bad = []
        for k, v in pop.items():
            c = v[f"class_{lv}"]; c0 = c[e0].rstrip("*")
            if c0 not in ("I", "E"): bad.append(f"{k}: class {c[e0]} at eps {e0}")
            elif v["eP"] > EPS0 and c0 != "I": bad.append(f"{k}: e_P = {v['eP']:.2e} > eps but class {c[e0]}")
            if "W" in c.values(): bad.append(f"{k}: W at eps {[e for e, x in c.items() if x == 'W']}")
        return bad
    g.update(N1_fail=[k for k, v in pop.items() if not v["N1"]], consistency_fail=[k for k, v in pop.items() if abs(v["z_matched"]) > 4],
             R2_95_fail=r2("95"), R2_bonferroni_fail=r2("fw"), single_code_fingerprint=len(res["code_fingerprints"]) == 1)
    ok = not (g["N1_fail"] or res["nonfinite"] or g["consistency_fail"] or g["R2_95_fail"]) and g["single_code_fingerprint"]
    g["status"] = "PASS" if ok else "FAIL"; g["status_bonferroni"] = "PASS" if ok and not g["R2_bonferroni_fail"] else "FAIL"
    g["population_classes_95"] = {k: v["class_95"][e0] for k, v in pop.items()}; g["population_classes_bonferroni"] = {k: v["class_fw"][e0] for k, v in pop.items()}
    g["resolved_regressions"] = {lv: [f"{k}:{o}" for k, v in res["rows"].items() for o in OBS3 if v[o][f"resolved_regression_{lv}"]] for lv in ("95", "fw")}
    g["W"] = {lv: [f"{k}:{o}@{e}" for k, v in res["rows"].items() for o in OBS3 for e, c in v[o][f"class_{lv}"].items() if c == "W"] for lv in ("95", "fw")}
    g["coherence_classes_95"] = {f"{k}:{o}": v[o]["class_95"][e0] for k, v in res["rows"].items() for o in ("re_c12", "im_c12")}
    g["coherence_N1_fail"] = [f"{k}:{o}" for k, v in res["rows"].items() for o in ("re_c12", "im_c12") if not v[o]["N1"]]
    if "P30|2000" in res["rows"]:
        g["P30_t2000"] = {o: {x: res["rows"]["P30|2000"][o][x] for x in ("cct", "qcle", "pbme_ref", "eP", "eC", "D", "D_ci_95", "class_95", "class_fw", "E_rem", "E_rem_ci95")} for o in OBS3}
    return g
def infrastructure_failures(res):
    """Checks that are meaningful at any sample size (used to judge smoke/vmtest runs, whose R2 classes are non-inferential)."""
    g = res["gate"]; f = {"non-finite units": res["nonfinite"], "N1 step-size check": g.get("N1_fail", []), "PBME consistency |z| > 4": g.get("consistency_fail", []),
                         "mixed code fingerprints": [] if g.get("single_code_fingerprint", True) else sorted(res["code_fingerprints"])}
    return {k: v for k, v in f.items() if v}
FIELDS = ["P0", "t", "obs", "N", "qcle", "u_Q", "pbme_ref", "pbme_ref_sem", "dO", "dO_se", "delta_t", "cct", "U_stat", "eP", "eC", "D", "D_ci_95", "D_ci_fw",
          "class_95", "class_fw", "E_rem", "E_rem_ci95", "z_matched", "N1", "direct", "direct_se", "quantum"]
def write_outputs(res, d, refs, sc):
    atomic_json(d / "results.json", res)
    if res["gate"]["status"] == "INCOMPLETE": return
    with open(d / "table.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(FIELDS)
        for key, row in res["rows"].items():
            P0, t = key[1:].split("|")
            for o in OBS3: v = row[o]; wr.writerow([P0, t, o] + [json.dumps(v.get(c)) if isinstance(v.get(c), (list, dict)) else v.get(c) for c in FIELDS[3:]])
    g = res["gate"]; e0 = f"{EPS0:g}"
    L = [f"# G12-D Tully production ({res['mode']})", "", f"Population gate (R2, eps = {e0}, per-point 95 %): **{g['status']}**; Bonferroni: {g['status_bonferroni']}.",
         f"N per P0: {res['N']}; code fingerprints {g['code_fingerprints']}; platforms {res['platforms']}.", "",
         "| P0 | t | obs | QCLE | PBME11 | CCT | e_P | e_C | D [95 % CI] | class 95 % (ε 2.5e-3/5e-3/1e-2) | class Bonf. | E_rem [95 % CI] | δ_t | N1 |", "|" + "---|" * 14]
    for key, row in res["rows"].items():
        for o in OBS3:
            v = row[o]; c95 = "/".join(v["class_95"][f"{e:g}"] for e in EPS); cfw = "/".join(v["class_fw"][f"{e:g}"] for e in EPS)
            L.append(f"| {key[1:].split('|')[0]} | {key.split('|')[1]} | {o} | {v['qcle']:.5f} | {v['pbme_ref']:.5f} | {v['cct']:.5f} | {v['eP']:.2e} | {v['eC']:.2e} | "
                     f"{v['D']:+.2e} [{v['D_ci_95'][0]:+.1e}, {v['D_ci_95'][1]:+.1e}] | {c95} | {cfw} | {v['E_rem']:+.2e} [{v['E_rem_ci95'][0]:+.1e}, {v['E_rem_ci95'][1]:+.1e}] | {v['delta_t']:.1e} | {'ok' if v['N1'] else 'FAIL'} |")
    L += ["", f"Resolved regressions (UCB95(D) < 0): {g['resolved_regressions']['95'] or 'none'}; Bonferroni: {g['resolved_regressions']['fw'] or 'none'}.",
          f"W classes: {g['W']['95'] or 'none'}.", f"Gate failures: R2 {g['R2_95_fail'] or 'none'}; N1 {g['N1_fail'] or 'none'}; consistency {g['consistency_fail'] or 'none'}; non-finite {g['nonfinite_units'] or 'none'}.",
          "U means unresolved, not equal. Coherences are mandatory secondary diagnostics and do not enter the population gate."]
    if res["mode"] != "production": L.insert(1, "\n**Non-inferential test run (smoke/VM): sample sizes are not the registered ones.**")
    (d / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    try: figure(res, refs, sc, d / "production_figure.png"); figure_errors(res, sc, d / "production_errors.png")
    except Exception as e: (d / "figure_error.txt").write_text(repr(e))
def figure(res, refs, sc, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    P0s = [P0 for P0 in sc["P0"] if any(k.startswith(f"P{P0}|") for k in res["rows"])];
    lab = {"p2": "p2 = ρ22 estimator", "re_c12": "Re ρ12", "im_c12": "Im ρ12"}
    fig, ax = plt.subplots(3, len(P0s), figsize=(3.2 * len(P0s), 7.8), squeeze=False)
    for j, P0 in enumerate(P0s):
        for i, o in enumerate(OBS3):
            a = ax[i][j]; qt, qv = refs.series(P0, "qcle", o); pt, pv = refs.series(P0, "pbme", o)
            a.plot(qt, qv, color="black", lw=1.1, label="QCLE (07 grid)"); a.plot(pt, pv, color="0.5", lw=0.9, ls="--", label="PBME (11)")
            pts = [(t, res["rows"][f"P{P0}|{t:g}"][o]) for t in times_for(P0) if f"P{P0}|{t:g}" in res["rows"]]
            a.errorbar([t for t, _ in pts], [v["cct"] for _, v in pts], yerr=[1.96 * v["U_stat"] + v["delta_t"] for _, v in pts], fmt="o", ms=4, color="#1f63b5", capsize=2, lw=1, label="CCT ± 95 %")
            if i == 0: a.set_title(f"P0 = {P0}")
            if j == 0: a.set_ylabel(lab[o])
            if i == 2: a.set_xlabel("t (a.u.)")
            a.grid(alpha=0.25, lw=0.5)
    ax[0][0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
def figure_errors(res, sc, path):
    """e_P (PBME 11) and e_C (CCT, 95 % interval of e_C) at every registered point; dashed line: eps = 5e-3."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    P0s = [P0 for P0 in sc["P0"] if any(k.startswith(f"P{P0}|") for k in res["rows"])]; fig, ax = plt.subplots(3, len(P0s), figsize=(3.2 * len(P0s), 7.2), squeeze=False)
    for j, P0 in enumerate(P0s):
        T = [t for t in times_for(P0) if f"P{P0}|{t:g}" in res["rows"]]
        for i, o in enumerate(OBS3):
            a = ax[i][j]; v = [res["rows"][f"P{P0}|{t:g}"][o] for t in T]; x = np.arange(len(T))
            a.plot(x - 0.08, [r["eP"] for r in v], "s", color="0.45", ms=5, label="e_P (PBME 11)")
            a.errorbar(x + 0.08, [r["eC"] for r in v], yerr=[[max(r["eC"] - r["eC_ci_95"][0], 0) for r in v], [max(r["eC_ci_95"][1] - r["eC"], 0) for r in v]], fmt="o", color="#1f63b5", ms=5, capsize=2, lw=1, label="e_C (CCT) 95 %")
            a.axhline(EPS0, color="0.3", ls="--", lw=0.8); a.set_xticks(x); a.set_xticklabels([f"{t:g}" for t in T], fontsize=7); a.grid(alpha=0.25, lw=0.5)
            if i == 0: a.set_title(f"P0 = {P0}")
            if j == 0: a.set_ylabel({"p2": "|error| p2", "re_c12": "|error| Re ρ12", "im_c12": "|error| Im ρ12"}[o])
            if i == 2: a.set_xlabel("t (a.u.)")
    ax[0][0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
class Progress:
    """Streaming (descriptive) progress: per-P0 completed units and running mean/s.e. of the CCT correction for p2 at the final time."""
    def __init__(self, d, reg):
        self.d, self.reg, self.s = Path(d), reg, {}; self.t0 = time.time()
        for u in reg:
            r = load_unit(self.d / "units", u["uid"])
            if r is not None: self.add(u, r[1])
        self.write()
    def add(self, u, arr):
        s = self.s.setdefault(u["P0"], {"units": 0, "n": 0, "sum": 0.0, "sum2": 0.0})
        s["units"] += 1
        if u["kind"] == "main": x = arr["w"] * arr["dO"][-1, 0]; s["n"] += x.size; s["sum"] += float(x.sum()); s["sum2"] += float((x * x).sum())
    def update(self, u, r):
        a = load_unit(self.d / "units", u["uid"])
        if a is not None: self.add(u, a[1]); self.write()
    def write(self):
        tot = {}
        for u in self.reg: tot[u["P0"]] = tot.get(u["P0"], 0) + 1
        out = {"note": "descriptive interim progress only; no classes (registration D)", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "per_P0": {}}
        for P0, n in tot.items():
            s = self.s.get(P0, {"units": 0, "n": 0, "sum": 0.0, "sum2": 0.0}); m = s["sum"] / s["n"] if s["n"] else None
            se = math.sqrt(max(s["sum2"] / s["n"] - m * m, 0) / s["n"]) if s["n"] > 1 else None
            out["per_P0"][str(P0)] = {"units_done": s["units"], "units_total": n, "trajectories": s["n"], "running_dO_p2_final": m, "running_se": se}
        atomic_json(self.d / "progress.json", out)
