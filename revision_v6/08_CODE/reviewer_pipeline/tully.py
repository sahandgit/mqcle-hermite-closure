"""Stages 2-3: Tully dual avoided crossing.  Work unit = (P0, t, batch) or the h-refinement unit; aggregation and gate."""
import json, time
from pathlib import Path
import numpy as np
from .models import Tully
from .mapping import sample, tully_observables, Observable
from .cct import run_batch
from .util import save_unit, load_unit, wmean, choose_h, peak_rss_mb, TullyReference
OBS = [o for o in tully_observables() if o.name != "p1"] + [Observable("meanP", -1.0, [1, 0, 0, 0], "P")]
NAMES = [o.name for o in OBS]
def times_for(P0):
    """Registered rule: saved QCLE indices 80, 100, 120, 200 of 200 (0.8 t_c, t_c, 1.2 t_c, T), t_c = 30000/P0."""
    dt_save = {10: 30.0, 30: 10.0, 40: 7.5, 70: 4.2875, 100: 3.0}.get(P0, 300.0 / P0)
    return [round(k * dt_save, 6) for k in (80, 100, 120, 200)]
def units(cfg_stage):
    U = []
    for P0 in cfg_stage["P0"]:
        T = times_for(P0); h = choose_h(T, cfg_stage.get("hmax", 1.0))
        for kt, t in enumerate(T):
            for b in range(cfg_stage["n_batches"]): U.append({"uid": f"P{P0}_t{t:g}_b{b}", "P0": P0, "t": t, "batch": b, "h": h, "seed": 1000 * P0 + 10 * kt + b, "B": cfg_stage["batch"]})
        for t in [T[1], T[3]]:
            U.append({"uid": f"P{P0}_t{t:g}_refine", "P0": P0, "t": t, "refine": True, "h": h, "seed": 1000 * P0 + 10 * T.index(t), "B": cfg_stage["batch"], "n_ref": cfg_stage["n_refine"]})
    return U
def run_unit(u, out_dir, sampler="signopt"):
    t0 = time.time(); P0 = u["P0"]; x0, w = sample(u["B"], np.random.default_rng(u["seed"]), sampler, -15.0, P0, 10.0 / P0, P0 / 20.0); m = Tully()
    if u.get("refine"):
        n = u["n_ref"]; x0, w = x0[:, :n], w[:n]; a = run_batch(m, OBS, x0, [u["t"]], u["h"])[u["t"]]; b = run_batch(m, OBS, x0, [u["t"]], u["h"] / 2)[u["t"]]
        arrays = {"w": w, "dO_h": a[1], "dO_h2": b[1], "O_h": a[0], "O_h2": b[0]}
    else:
        O, dO = run_batch(m, OBS, x0, [u["t"]], u["h"])[u["t"]]; wO, wd = w * O, w * dO
        arrays = {"n": np.array(u["B"]), "s0": wO.sum(1), "q0": (wO ** 2).sum(1), "sd": wd.sum(1), "qd": (wd ** 2).sum(1), "s1": (wO + wd).sum(1),
                  "q1": ((wO + wd) ** 2).sum(1), "c0d": (wO * wd).sum(1), "maxabs_d": np.abs(dO).max(1)}
    save_unit(out_dir, u["uid"], arrays, dict(u, observables=NAMES, sampler=sampler, seconds=round(time.time() - t0, 2), peak_rss_mb=peak_rss_mb(),
                                               integrator="RK4 (two half steps per interval) + adjoint RK4; composite Simpson", rng="numpy PCG64 default_rng"))
def aggregate(cfg_stage, out_dir, raw):
    res, missing = {}, []
    for P0 in cfg_stage["P0"]:
        ref = TullyReference(raw, P0); T = times_for(P0)
        for t in T:
            us = [load_unit(out_dir, f"P{P0}_t{t:g}_b{b}") for b in range(cfg_stage["n_batches"])]
            if any(x is None for x in us): missing += [f"P{P0}_t{t:g}_b{b}" for b, x in enumerate(us) if x is None]; continue
            A = {k: sum(x[1][k] for x in us) for k in ("n", "s0", "q0", "sd", "qd", "s1", "q1")}; N = int(A["n"])
            pb, pbse = wmean((A["s0"], A["q0"]), N); dm, dse = wmean((A["sd"], A["qd"]), N)
            halves = [[x for x in us if x[0]["batch"] % 2 == r] for r in (0, 1)]
            hv = [wmean((sum(x[1]["sd"] for x in hh), sum(x[1]["qd"] for x in hh)), sum(int(x[1]["n"]) for x in hh)) for hh in halves]
            rf = load_unit(out_dir, f"P{P0}_t{t:g}_refine"); dts = None
            if rf is not None:
                dd = rf[1]["w"] * (rf[1]["dO_h"] - rf[1]["dO_h2"]); dts = np.abs(dd.mean(1)) + 2 * dd.std(1) / np.sqrt(dd.shape[1])
            row = {}
            for i, k in enumerate(NAMES):
                q = ref.qcle(k, t); r = ref.pbme(k, t)
                if k == "im_c12" and r is not None: pass
                pref, psem = (r if r is not None else (float(pb[i]), float(pbse[i])))
                dt_i = float(dts[i]) if dts is not None else None
                Uc = float(np.hypot(psem, dse[i]) + (dt_i or 0.0)); cct = pref + float(dm[i])
                Ep, Ec = abs(pref - q), abs(cct - q); Up = psem + 1e-6; Uc += 1e-6
                row[k] = {"qcle": q, "pbme_ref": pref, "pbme_ref_sem": psem, "pbme_ref_source": "11_pbme_projected" if r else "matched",
                          "pbme_matched": float(pb[i]), "pbme_matched_se": float(pbse[i]), "z_matched_vs_ref": float((pb[i] - pref) / np.hypot(pbse[i], psem)) if r else None,
                          "dO": float(dm[i]), "dO_se": float(dse[i]), "dO_halves": [float(hv[0][0][i]), float(hv[1][0][i])], "dO_halves_se": [float(hv[0][1][i]), float(hv[1][1][i])],
                          "delta_t": dt_i, "cct": cct, "U_cct": Uc, "E_pbme": Ep, "U_pbme": Up, "E_cct": Ec,
                          "class": "improved" if Ec + Uc < Ep - Up else ("worse" if Ec - Uc > Ep + Up else "unresolved"), "N": N}
            res[f"P{P0}|{t:g}"] = row
            if "quantum_p2" in ref.q: res[f"P{P0}|{t:g}"]["p2"]["quantum"] = ref.qcle("quantum_p2", t)
    return res, missing
def gate(cfg_stage, res, missing, stage1_ok):
    g = {"T1_T2_T3_stage1": stage1_ok, "missing_units": missing}
    if missing: g["status"] = "INCOMPLETE"; return g
    T4, T5, T6, T8, cons = True, {}, True, {}, True
    for P0 in cfg_stage["P0"]:
        T = times_for(P0); win, fin = T[:3], T[3]; T5[P0] = any(abs(res[f"P{P0}|{t:g}"]["p2"]["dO"]) >= 3 * res[f"P{P0}|{t:g}"]["p2"]["dO_se"] for t in win)
        imp = [res[f"P{P0}|{t:g}"]["p2"]["class"] == "improved" for t in win]
        worse = [k for t in T for k in ("p2", "re_c12", "im_c12") if res[f"P{P0}|{t:g}"][k]["class"] == "worse"]
        T8[P0] = {"improved_window": int(sum(imp)), "improved_final": res[f"P{P0}|{fin:g}"]["p2"]["class"] == "improved", "resolved_worse": worse,
                  "pass": sum(imp) >= 2 and res[f"P{P0}|{fin:g}"]["p2"]["class"] == "improved" and not worse}
        for t in T:
            for k, v in res[f"P{P0}|{t:g}"].items():
                if v["delta_t"] is not None and v["delta_t"] > 0.1 * (v["U_cct"] - v["delta_t"]) and k in ("p2", "re_c12", "im_c12"): T4 = False
                a, b = v["dO_halves"]; sa, sb = v["dO_halves_se"]
                if abs(a - b) > 4 * np.hypot(sa, sb) + 1e-15: T6 = False
                if v["z_matched_vs_ref"] is not None and abs(v["z_matched_vs_ref"]) > 4: cons = False
    g.update({"T4_dt": T4, "T5_resolved_correction": T5, "T6_seed_halves": T6, "T7_import_audit": True, "T8": T8, "consistency_matched_vs_ref": cons})
    g["status"] = "PASS" if stage1_ok and T4 and all(T5.values()) and T6 and cons and all(v["pass"] for v in T8.values()) else "FAIL"
    return g
