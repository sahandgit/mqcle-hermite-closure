"""Stage 3c (G12-D, optional): C6 mechanism diagnostic at P0 = 30 (registration J).  E_rem = Q - CCT (full remainder
at reference level) at t = 600..2000 (step 100) on N = 4,800 new trajectories; rotating-frame coherence error;
linear-functional uncertainties (paired per trajectory; worst-case PBME-reference correlation; bias bounds);
registered localization rule; W1 and production P30 as independent replicates.  No second-order term is computed."""
import json, math, time
from pathlib import Path
import numpy as np
from . import seeds
from .production import References, run_unit, est_seconds, unit_gb
from .tully import NAMES
from .util import load_unit, atomic_json, choose_h
P0, E0, OBS3 = 30, 0.05, ("p2", "re_c12", "im_c12")
def times(sc=None):
    """Registered C6 times; a times_override is accepted only in smoke/vmtest configs (stage 0 rejects it in production)."""
    return [float(t) for t in sc["times_override"]] if sc and sc.get("times_override") else [600.0 + 100.0 * k for k in range(15)]
def registry(sc):
    ms, pi, T = int(sc["master_seed"]), seeds.P0_LIST.index(P0), times(sc); h = choose_h(T, 1.0)
    U = [{"uid": f"C6_P30_b{b:03d}", "kind": "main", "P0": P0, "times": T, "h": h, "B": int(sc["batch"]), "batch": b, "master_seed": ms,
          "spawn_key": list(seeds.key("tully", pi, "c6", b, "main"))} for b in range(int(sc["n_batches"]))]
    U.append({"uid": "C6_P30_refine", "kind": "refine", "P0": P0, "times": T, "h": h, "B": int(sc["n_ref"]), "batch": 0, "master_seed": ms,
              "spawn_key": list(seeds.key("tully", pi, "c6", 0, "refine"))})
    return U
def comb(terms):
    out = {}
    for cf, d in terms:
        for q, c in (d or {}).items(): out[q] = out.get(q, 0.0) + cf * c
    return out
def linfunc(base, c):
    """L = sum_q c_q E_q.  Paired per-trajectory sd of the CCT-correction part, worst-case (sum |c| s) PBME-reference sd,
    linear bias bounds for the QCLE reference (u_Q) and discretization (delta_t); CI95 = L +- (1.96 hypot + bounds)."""
    est = sum(cf * base[q]["E"] for q, cf in c.items()); y = -sum(cf * base[q]["x"] for q, cf in c.items()); N = y.size
    sd = float(np.std(y, ddof=1) / math.sqrt(N)); sr = sum(abs(cf) * base[q]["s"] for q, cf in c.items())
    bq = sum(abs(cf) * base[q]["uQ"] for q, cf in c.items()); bn = sum(abs(cf) * base[q]["dt"] for q, cf in c.items()); hw = 1.96 * math.hypot(sd, sr) + bq + bn
    return {"est": float(est), "sd_dO": sd, "sd_pbme_ref": sr, "bound_qcle_ref": bq, "bound_numerical": bn, "ci95": [float(est - hw), float(est + hw)], "resolved": bool(abs(est) > hw)}
def analyze(sc, d, raw, w1_dir=None, prod=None, mode="production"):
    reg = registry(sc); got = [load_unit(d, u["uid"]) for u in reg]; miss = [u["uid"] for u, g in zip(reg, got) if g is None]
    if miss: return {"status": "INCOMPLETE", "missing_units": len(miss), "first_missing": miss[:5]}
    bad = [g[0]["uid"] for g in got if not g[0]["finite"]]
    if bad: return {"status": "FAIL", "nonfinite_units": bad}
    mains, rf = got[:-1], got[-1]; T = times(sc); refs = References(raw)
    w = np.concatenate([g[1]["w"] for g in mains]); dO = np.concatenate([g[1]["dO"] for g in mains], 2); N = int(w.size)
    dd = rf[1]["w"] * (rf[1]["dO_h"] - rf[1]["dO_h2"]); dts = (16.0 / 15.0) * (np.abs(dd.mean(2)) + 2.0 * dd.std(2, ddof=1) / math.sqrt(dd.shape[2]))
    base = {}
    for k, t in enumerate(T):
        for o in OBS3:
            j = NAMES.index(o); x = w * dO[k, j]; r, s = refs.pbme(P0, o, t); Q = refs.qcle(P0, o, t); uQ, _ = refs.u_Q(P0, o, t)
            base[(o, k)] = {"x": x, "E": Q - r - float(x.mean()), "s": s, "uQ": uQ, "dt": float(dts[k, j]), "Q": Q, "r": r, "dO": float(x.mean()), "dO_se": float(x.std(ddof=1) / math.sqrt(N))}
    lin = lambda c: linfunc(base, c)
    def rot(k):
        th = E0 * T[k]; c, s = math.cos(th), math.sin(th)
        return {("re_c12", k): c, ("im_c12", k): s}, {("re_c12", k): -s, ("im_c12", k): c}
    def localize(X):
        diff = lambda a, b: (comb([(1, X[a][0]), (-1, X[b][0])]), comb([(1, X[a][1]), (-1, X[b][1])]) if X[a][1] else None)
        tot = diff(len(T) - 1, 0); eR = lin(tot[0])["est"]; eI = lin(tot[1])["est"] if tot[1] else 0.0; mag = math.hypot(eR, eI)
        u = (eR / mag, eI / mag) if mag > 0 else (1.0, 0.0); proj = lambda dd: comb([(u[0], dd[0])] + ([(u[1], dd[1])] if dd[1] else []))
        out = {"total_projected": lin(proj(tot)), "total_components": [eR, eI], "direction": list(u), "windows": []}
        for m in (1, 2):
            for k in range(len(T) - m):
                S = lin(proj(diff(k + m, k))); out["windows"].append({"t0": T[k], "t1": T[k + m], "m": m, "proj": S, "fraction": S["est"] / mag if mag > 0 else None})
        W = out["windows"]
        if not out["total_projected"]["resolved"]: v = "UNDETERMINED (total change not resolved)"
        else:
            c = sorted([x for x in W if x["fraction"] >= 0.5 and x["proj"]["resolved"]], key=lambda x: (x["m"], x["t0"]))
            v = f"LOCALIZED in [{c[0]['t0']:g}, {c[0]['t1']:g}]" if c else ("GRADUAL" if not any(x["fraction"] >= 0.5 for x in W) else "UNDETERMINED (window >= 50 % not resolved)")
        out["verdict"] = v; return out
    per_t = []
    for k, t in enumerate(T):
        R, I = rot(k); lr, li = lin(R), lin(I)
        per_t.append({"t": t, **{f"E_{o}": lin({(o, k): 1.0}) for o in OBS3}, "dO": {o: base[(o, k)]["dO"] for o in OBS3}, "dO_se": {o: base[(o, k)]["dO_se"] for o in OBS3},
                      "qcle": {o: base[(o, k)]["Q"] for o in OBS3}, "pbme_ref": {o: base[(o, k)]["r"] for o in OBS3}, "rot_re": lr, "rot_im": li,
                      "rot_abs": math.hypot(lr["est"], li["est"]), "rot_arg_deg": math.degrees(math.atan2(li["est"], lr["est"]))})
    res = {"mode": mode, "N": N, "times": T, "per_time": per_t, "localization": {"p2": localize([({("p2", k): 1.0}, None) for k in range(len(T))]),
                                                                                  "rho12_rotating": localize([rot(k) for k in range(len(T))])}, "replicates": {}}
    if w1_dir and Path(w1_dir).exists():
        W1 = [load_unit(w1_dir, f"W1_b{b}") for b in range(20)]; W1 = [x[1] for x in W1 if x]
        if W1:
            ww = np.concatenate([x["w"] for x in W1]); wd = np.concatenate([x["dO"] for x in W1], 2); rows = {}
            for i, t in enumerate(W1[0]["times"]):
                if float(t) not in T: continue
                k = T.index(float(t)); rows[f"{t:g}"] = {}
                for o in OBS3:
                    x = ww * wd[i, NAMES.index(o)]; m1, s1 = float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size)); b = base[(o, k)]
                    rows[f"{t:g}"][o] = {"W1": m1, "W1_se": s1, "C6": b["dO"], "C6_se": b["dO_se"], "z": (b["dO"] - m1) / math.hypot(s1, b["dO_se"])}
            res["replicates"]["W1_legacy_N" + str(ww.size)] = rows
    if prod and prod.get("rows"):
        rows = {}
        for t in (800.0, 1000.0, 1200.0, 2000.0):
            p = prod["rows"].get(f"P30|{t:g}")
            if p and t in T: rows[f"{t:g}"] = {o: {"production": p[o]["dO"], "production_se": p[o]["dO_se"], "C6": base[(o, T.index(t))]["dO"], "C6_se": base[(o, T.index(t))]["dO_se"],
                                        "z": (base[(o, T.index(t))]["dO"] - p[o]["dO"]) / math.hypot(p[o]["dO_se"], base[(o, T.index(t))]["dO_se"])} for o in OBS3}
        res["replicates"]["production_P30"] = rows
    zs = [abs(v["z"]) for r in res["replicates"].values() for row in r.values() for v in row.values()]
    res["replicate_max_abs_z"] = max(zs) if zs else None
    res["status"] = f"DIAGNOSTIC: p2 {res['localization']['p2']['verdict']}; rho12 {res['localization']['rho12_rotating']['verdict']}"
    return res
def write_outputs(res, d):
    atomic_json(d / "c6_results.json", res)
    if not res.get("per_time"): return
    L = [f"# G12-D C6 mechanism diagnostic, P0 = 30 ({res['mode']}), N = {res['N']}", "", f"Verdicts (registered rule J): p2 — **{res['localization']['p2']['verdict']}**; "
         f"ρ12 (rotating frame e^(−iE0 t)) — **{res['localization']['rho12_rotating']['verdict']}**.", "",
         "| t | E_rem p2 [95 % CI] | E_rem Re ρ12 [95 % CI] | E_rem Im ρ12 [95 % CI] | abs(δ̃) | arg δ̃ (deg) |", "|---|---|---|---|---|---|"]
    f = lambda q: f"{q['est']:+.2e} [{q['ci95'][0]:+.1e}, {q['ci95'][1]:+.1e}]"
    for r in res["per_time"]: L.append(f"| {r['t']:g} | {f(r['E_p2'])} | {f(r['E_re_c12'])} | {f(r['E_im_c12'])} | {r['rot_abs']:.2e} | {r['rot_arg_deg']:+.0f} |")
    L += ["", f"Replicate consistency max |z| = {res['replicate_max_abs_z']}.", "CI = estimate ± (1.96·sqrt(sd_dO² + sd_ref²) + u_Q + δ_t); components in c6_results.json.",
          "E_rem is the full remainder QCLE − CCT (all orders ≥ 2 plus reference and sampling error), not a second-order Dyson term."]
    if res["mode"] != "production": L.insert(1, "\n**Non-inferential test run (smoke/VM).**")
    (d / "c6_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        T = [r["t"] for r in res["per_time"]]; fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
        for a, (key, lab) in zip(ax, (("E_p2", "E_rem p2"), ("E_re_c12", "E_rem Re ρ12"), ("E_im_c12", "E_rem Im ρ12"), ("rot", "rotating-frame δ̃"))):
            if key == "rot":
                for c, mk, nm in (("rot_re", "o", "Re δ̃"), ("rot_im", "s", "Im δ̃")):
                    v = [r[c] for r in res["per_time"]]; a.errorbar(T, [x["est"] for x in v], yerr=[(x["ci95"][1] - x["ci95"][0]) / 2 for x in v], fmt=mk + "-", ms=3, lw=0.8, capsize=2, label=nm, color="black" if c == "rot_re" else "#1f63b5")
                a.legend(fontsize=7, frameon=False)
            else:
                v = [r[key] for r in res["per_time"]]; a.errorbar(T, [x["est"] for x in v], yerr=[(x["ci95"][1] - x["ci95"][0]) / 2 for x in v], fmt="o-", ms=3, lw=0.8, capsize=2, color="#1f63b5")
            a.axhline(0, color="0.6", lw=0.6); a.set_title(lab); a.set_xlabel("t (a.u.)"); a.grid(alpha=0.25, lw=0.5)
        fig.tight_layout(); fig.savefig(d / "c6_figure.png", dpi=150); plt.close(fig)
    except Exception as e: (d / "figure_error.txt").write_text(repr(e))
