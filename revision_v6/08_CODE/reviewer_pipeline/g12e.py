"""G12-E (registration 02_ALGORITHMS/G12E_REGISTRATION.md; derivation 02_ALGORITHMS/G12E_PF_DERIVATION.md).
Units: E (PF-CCT production, three shells on common random numbers), Eref (h vs h/2), S1 (forward PBME stability to 4T at
grid steps 1, 1/2, 1/4), S2pf / S2ex (CCT at T and 2T, h vs h/2).  analyze() applies rules E.1-E.8 and reports the
registered interpretation F (never an automatic adoption)."""
import collections, hashlib, inspect, json, math, sys, time
from pathlib import Path
import numpy as np
from . import seeds, pf
from .models import Tully
from .mapping import sample
from .tully import OBS as OBS_EX, NAMES as NAMES_EX
from .cct import run_batch
from .g12a import rhs_lean
from .production import times_for, FINAL_T, References, A_FWD, B_BWD, NUMERIC as NUMERIC_G12D
from .util import save_unit, load_unit, peak_rss_mb, choose_h
SHELLS = (1.25, 1.5, 2.0); PRIMARY = 1.5; PAIR = (1.25, 2.0); OBS3 = ("p2", "re_c12", "im_c12"); P0_ALL = (10, 20, 30, 40, 70, 100)
OUT_E, OUT_S1, OUT_S2 = 2, 3, 4; CAL = 2.5; S1_COST = 0.75e-6; EPS = 5e-3; DP_FD = 1e-7
R95 = math.sqrt(-2 * math.log(0.05)); RBON = math.sqrt(-2 * math.log(0.05 / 24))
def _htag(h): return f"h{h:g}".replace(".", "p")
# ---------------------------------------------------------------- registry
def registry(sc):
    ms = int(sc.get("master_seed", 20261116)); ts = float(sc.get("time_scale", 1.0)); U = []; E, S1, S2 = sc["E"], sc["S1"], sc["S2"]
    key = lambda i, o, b, r: list(seeds.key("tully", i, o, b, r))
    for P0 in E["P0"]:
        i = seeds.P0_LIST.index(P0); T = [t * ts for t in times_for(P0)]; h = choose_h(T, 1.0)
        for b in range(int(E["batches"][P0])):
            U.append({"uid": f"E_P{P0}_b{b:03d}", "kind": "E", "P0": P0, "times": T, "h": h, "B": int(E["batch"]), "batch": b, "master_seed": ms, "spawn_key": key(i, OUT_E, b, 0)})
        U.append({"uid": f"E_P{P0}_refine", "kind": "Eref", "P0": P0, "times": T, "h": h, "B": int(E["n_ref"]), "batch": 0, "master_seed": ms, "spawn_key": key(i, OUT_E, 0, 1)})
    for P0 in S1["P0"]:
        i = seeds.P0_LIST.index(P0); cps = [FINAL_T[P0] * ts * f for f in S1["checkpoints"]]
        U.append({"uid": f"S1_P{P0}", "kind": "S1", "P0": P0, "N": int(S1["N"]), "hs": [float(x) for x in S1["h"]], "checkpoints": cps, "times": cps, "B": 4 * int(S1["N"]),
                  "master_seed": ms, "spawn_key": key(i, OUT_S1, 0, 0), "spawn_key_ex": key(i, OUT_S1, 0, 2)})
    for P0 in S2["P0"]:
        i = seeds.P0_LIST.index(P0); T = [FINAL_T[P0] * ts, 2 * FINAL_T[P0] * ts]; h = choose_h(T, 1.0)
        for b in range(int(S2["pf_batches"])):
            U.append({"uid": f"S2_P{P0}_pf_b{b}", "kind": "S2pf", "P0": P0, "times": T, "h": h, "B": int(S2["pf_batch"]), "batch": b, "master_seed": ms, "spawn_key": key(i, OUT_S2, b, 0)})
        if P0 in S2["ex_P0"]:
            for b in range(int(S2["ex_batches"])):
                U.append({"uid": f"S2_P{P0}_ex_b{b}", "kind": "S2ex", "P0": P0, "times": T, "h": h, "B": int(S2["ex_batch"]), "batch": b, "master_seed": ms, "spawn_key": key(i, OUT_S2, b, 2)})
    return U
def check_registry(U, ms=20261116):
    r = seeds.check_registry(U, ms); ex = [tuple(u["spawn_key_ex"]) for u in U if "spawn_key_ex" in u]
    r["duplicates"] += [("ex_key", k) for k in ex if ex.count(k) > 1 or k in {tuple(u["spawn_key"]) for u in U}]; return r
def est_seconds(u):
    k = u["kind"]
    if k == "S1": return S1_COST * 4 * u["N"] * max(u["checkpoints"]) * sum((2.0 if abs(h - 0.5) < 1e-12 else 1.0) / h for h in u["hs"])
    cols = {"E": 3, "Eref": 3, "S2pf": 2, "S2ex": 1}[k] * u["B"]
    return CAL * (1.0 if k == "E" else 3.0) * cols * (A_FWD * max(u["times"]) + B_BWD * sum(u["times"]))
def unit_gb(u):
    from .resources import unit_ram_gb
    k = u["kind"]
    if k == "S1": return 0.35
    cols = {"E": 3, "Eref": 3, "S2pf": 2, "S2ex": 1}[k] * u["B"]; hh = u["h"] / (1.0 if k == "E" else 2.0)
    return unit_ram_gb(int(round(max(u["times"]) / hh)) + 1, cols, len(u["times"]))
# ---------------------------------------------------------------- units
def _gen(u, k="spawn_key"): return seeds.generator(u[k], u["master_seed"])
def _unit_e(u):
    m = Tully(); B = int(u["B"]); T = [float(t) for t in u["times"]]; R, P, th = pf.draw(_gen(u), B, u["P0"])
    x0 = np.concatenate([pf.ring(n, R, P, th) for n in SHELLS], 1); nc = np.repeat([pf.norm(n) for n in SHELLS], B)
    st = lambda r, k: np.stack([r[t][k] / nc for t in T]); base = {"times": np.array(T), "shell": np.repeat(SHELLS, B)}
    if u["kind"] == "E":
        r = pf.run_batch_pf(m, x0, T, u["h"]); return dict(base, x0=x0, O=st(r, 0), dO=st(r, 1))
    a = pf.run_batch_pf(m, x0, T, u["h"]); b = pf.run_batch_pf(m, x0, T, u["h"] / 2)
    return dict(base, O_h=st(a, 0), dO_h=st(a, 1), O_h2=st(b, 0), dO_h2=st(b, 1))
def energy(m, x):
    """PBME Hamiltonian in reduced variables (Tully, traceless): P^2/2M + V_b(R) + b(R).S."""
    R = x[4]; eB, eD = np.exp(-m.B * R * R), np.exp(-m.D * R * R)
    return x[5] ** 2 / (2 * m.M[0]) + 0.5 * (m.E0 - m.A * eB) + m.C * eD * x[1] + (0.5 * m.A * eB - 0.5 * m.E0) * x[3]
def _unit_s1(u):
    m = Tully(); N = int(u["N"]); P0 = u["P0"]; R, P, th = pf.draw(_gen(u), N, P0)
    xe, we = sample(N, _gen(u, "spawn_key_ex"), "signopt", -15.0, P0, 10.0 / P0, P0 / 20.0)
    x0 = np.concatenate([pf.ring(n, R, P, th) for n in SHELLS] + [xe], 1); n = x0.shape[1]; cps = [float(c) for c in u["checkpoints"]]
    out = {"w": np.concatenate([np.ones(3 * N), we]), "grp": np.repeat([0, 1, 2, 3], N), "checkpoints": np.array(cps), "x0": x0, "E0": energy(m, x0)}
    def step(y, hh):
        k1 = rhs_lean(m, y); k2 = rhs_lean(m, y + hh / 2 * k1); k3 = rhs_lean(m, y + hh / 2 * k2); k4 = rhs_lean(m, y + hh * k3)
        return y + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    for hh in u["hs"]:
        part = abs(hh - 0.5) < 1e-12; X = np.concatenate([x0, x0 + np.array([[0], [0], [0], [0], [0], [DP_FD]])], 1) if part else x0.copy()
        ks = {int(round(c / hh)): j for j, c in enumerate(cps)}; Xs = np.empty((len(cps), 6, n)); En = np.empty((len(cps), n))
        sens = np.empty((len(cps), n)); dws = np.empty((len(cps), n)); dwell = np.zeros(n)
        for s in range(1, max(ks) + 1):
            X = step(step(X, hh / 2), hh / 2)
            if part: dwell += hh * (np.abs(X[4, :n]) < 6.0)
            if s in ks:
                j = ks[s]; Xs[j] = X[:, :n]; En[j] = energy(m, X[:, :n])
                if part: sens[j] = np.max(np.abs(X[:, n:] - X[:, :n]), 0) / DP_FD; dws[j] = dwell
        out[f"X_{_htag(hh)}"] = Xs; out[f"E_{_htag(hh)}"] = En
        if part: out["sens"] = sens; out["dwell"] = dws
    return out
def _unit_s2(u):
    m = Tully(); B = int(u["B"]); T = [float(t) for t in u["times"]]; g = _gen(u)
    if u["kind"] == "S2pf":
        R, P, th = pf.draw(g, B, u["P0"]); x0 = np.concatenate([pf.ring(n, R, P, th) for n in PAIR], 1); nc = np.repeat([pf.norm(n) for n in PAIR], B)
        a = pf.run_batch_pf(m, x0, T, u["h"]); b = pf.run_batch_pf(m, x0, T, u["h"] / 2); extra = {"shell": np.repeat(PAIR, B)}
    else:
        x0, w = sample(B, g, "signopt", -15.0, u["P0"], 10.0 / u["P0"], u["P0"] / 20.0); nc = 1.0
        a = run_batch(m, OBS_EX, x0, T, u["h"]); b = run_batch(m, OBS_EX, x0, T, u["h"] / 2); extra = {"w": w}
    st = lambda r, k: np.stack([r[t][k] / nc for t in T])
    return dict(extra, times=np.array(T), O_h=st(a, 0), dO_h=st(a, 1), O_h2=st(b, 0), dO_h2=st(b, 1))
def run_unit(u, out):
    """Worker entry point: compute, then save atomically (npz first, then the hash marker)."""
    t0 = time.time(); k = u["kind"]; arr = _unit_e(u) if k in ("E", "Eref") else (_unit_s1(u) if k == "S1" else _unit_s2(u))
    fin = bool(all(np.isfinite(v).all() for v in arr.values()))
    meta = dict(u, finite=fin, code_fingerprint=code_fingerprint(), rng=seeds.describe(u["spawn_key"], u["master_seed"]), platform=sys.platform,
                python=sys.version.split()[0], numpy=np.__version__, seconds=round(time.time() - t0, 2), peak_rss_mb=peak_rss_mb(),
                representation=("exact density (sign-optimal)" if k == "S2ex" else "PF rings n1* in " + str(PAIR if k == "S2pf" else SHELLS) + ", n2 = 1/4, projected observables"),
                integrator="RK4 (two half steps per interval) + adjoint RK4; composite Simpson" if k != "S1" else "RK4 (two half steps per interval), rhs_lean")
    save_unit(out, u["uid"], arr, meta)
    return {"uid": u["uid"], "status": "done" if fin else "nonfinite", "seconds": meta["seconds"], "peak_rss_mb": meta["peak_rss_mb"]}
def code_fingerprint():
    d = Path(__file__).parent; h = hashlib.sha256()
    for f in sorted(set(NUMERIC_G12D) | {"pf.py", "g12a.py"}): h.update(f.encode()); h.update((d / f).read_bytes())
    for fn in (run_unit, _unit_e, _unit_s1, _unit_s2, energy, registry): h.update(inspect.getsource(fn).encode())
    return h.hexdigest()[:16]
# ---------------------------------------------------------------- statistics (rules E.2-E.4)
def tail(X):
    a = np.abs(np.asarray(X, float)).ravel(); N = a.size; s = np.sort(a)[::-1]; a2 = s * s; tot = float(a2.sum())
    if tot == 0.0: return {"L1": 0.0, "n99": N, "n99_frac": 1.0, "hill": None, "pass": True}
    cs = np.cumsum(a2) / tot; n99 = int(np.searchsorted(cs, 0.99) + 1); k = max(10, N // 100)
    hill = float(k / np.sum(np.log(s[:k] / s[k]))) if (k < N and s[k] > 0) else None
    return {"L1": float(a2[0] / tot), "n99": n99, "n99_frac": n99 / N, "hill": hill, "pass": bool(a2[0] / tot <= 0.10 and n99 >= 0.05 * N)}
def classify(th, S, uQ, r, eps=EPS, spread=False):
    """Rule E.3 (spread=False) / E.4 (spread=True): joint region {(x - th)^T S^-1 (x - th) <= r^2} widened by the reference bound."""
    eP, eC = th; sPP, sCC, sPC = S[0][0], S[1][1], S[0][1]
    m1 = abs(eC - eP) <= r * math.sqrt(max(sPP + sCC - 2 * sPC, 0.0)); m2 = abs(eC + eP) <= r * math.sqrt(max(sPP + sCC + 2 * sPC, 0.0)) + 2 * uQ
    if not (m1 or m2): return ("R" if spread else "I") if abs(eC) < abs(eP) else ("G" if spread else "W")
    if not spread and abs(eC) + r * math.sqrt(max(sCC, 0.0)) + uQ <= eps: return "E"
    return "U"
def pair(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); C = np.cov(np.stack([a, b]), ddof=1) / a.size
    return float(a.mean()), float(b.mean()), [[float(C[0, 0]), float(C[0, 1])], [float(C[1, 0]), float(C[1, 1])]]
def _q(refs, P0, o, t):
    try: Q = refs.qcle(P0, o, t)
    except KeyError: return None, None, "no QCLE frame"
    try: uQ, how = refs.u_Q(P0, o, t)
    except KeyError as e: return Q, None, f"no u_Q ({e})"
    return Q, float(uQ), how
def _load(d, units, kind, P0=None):
    sel = [u for u in units if u["kind"] == kind and (P0 is None or u["P0"] == P0)]; got = [(u, load_unit(d, u["uid"])) for u in sel]
    return [g for _, g in got if g is not None], len(sel)
# ---------------------------------------------------------------- analysis
def analyze(sc, d, root):
    d = Path(d); U = registry(sc); raw = (root / sc["paths"]["raw_references"]).resolve(); refs = References(raw); smoke = sc.get("mode") == "smoke"
    res = {"mode": sc.get("mode", "production"), "registration": "02_ALGORITHMS/G12E_REGISTRATION.md", "non_inferential": smoke, "units_registered": len(U)}
    metas = [load_unit(d, u["uid"]) for u in U]; done = [m for m in metas if m is not None]
    res["infrastructure"] = inf = {"units_complete": len(done), "missing": [u["uid"] for u, m in zip(U, metas) if m is None],
                                   "nonfinite": [m[0]["uid"] for m in done if not m[0]["finite"]], "fingerprints": dict(collections.Counter(m[0]["code_fingerprint"] for m in done)),
                                   "platforms": dict(collections.Counter(m[0]["platform"] for m in done)), "trace_violations": []}
    cells, spreads, refine = [], [], []
    se_cell = {}
    for P0 in sc["E"]["P0"]:
        got, n_reg = _load(d, U, "E", P0)
        if not got: continue
        O = np.concatenate([g[1]["O"] for g in got], 2); dO = np.concatenate([g[1]["dO"] for g in got], 2); sh = np.concatenate([g[1]["shell"] for g in got]); T = got[0][1]["times"]
        bad = int(np.sum(dO[:, 4, :] != 0.0)) + int(np.sum(np.abs(O[:, 4, :] - 1.0) > 1e-12))
        if bad: inf["trace_violations"].append({"P0": P0, "count": bad})
        for it, t in enumerate(T):
            t = float(t)
            for o in OBS3:
                io = pf.NAMES.index(o); Q, uQ, how = _q(refs, P0, o, t); per = {}
                for n in SHELLS:
                    s = sh == n; a = O[it, io, s]; c = a + dO[it, io, s]; mP, mC, C = pair(a, c); N = int(s.sum())
                    row = {"P0": P0, "t": t, "obs": o, "shell": n, "primary": n == PRIMARY, "N": N, "batches": f"{len(got)}/{n_reg}", "pbme": mP, "pbme_se": math.sqrt(C[0][0]),
                           "dO": float(dO[it, io, s].mean()), "dO_se": float(dO[it, io, s].std(ddof=1) / math.sqrt(N)) if N > 1 else None, "cct": mC, "cct_se": math.sqrt(C[1][1]),
                           "cov": C, "qcle": Q, "u_Q": uQ, "u_Q_rule": how, "tail": tail(dO[it, io, s])}
                    if Q is not None and uQ is not None:
                        row["eP"], row["eC"] = mP - Q, mC - Q
                        row["label95"] = "X" if not row["tail"]["pass"] else classify((mP - Q, mC - Q), C, uQ, R95)
                        row["label_bonf"] = "X" if not row["tail"]["pass"] else classify((mP - Q, mC - Q), C, uQ, RBON)
                    cells.append(row); per[n] = (a, c); se_cell[(P0, t, o, n)] = row["cct_se"]
                a1, c1 = per[PAIR[0]]; a2, c2 = per[PAIR[1]]; dP, dC, C2 = pair(a1 - a2, c1 - c2)
                spreads.append({"P0": P0, "t": t, "obs": o, "dP": dP, "dC": dC, "cov": C2, "label95": classify((dP, dC), C2, 0.0, R95, spread=True),
                                "label_bonf": classify((dP, dC), C2, 0.0, RBON, spread=True)})
        rg, _ = _load(d, U, "Eref", P0)
        for meta, A in rg:
            for it, t in enumerate(A["times"]):
                for o in OBS3:
                    io = pf.NAMES.index(o)
                    for n in SHELLS:
                        s = A["shell"] == n; md = float(np.mean(A["dO_h"][it, io, s] - A["dO_h2"][it, io, s])); mo = float(np.mean(A["O_h"][it, io, s] - A["O_h2"][it, io, s]))
                        thr = max(1e-4, 0.25 * (se_cell.get((P0, float(t), o, n)) or 0.0))
                        refine.append({"P0": P0, "t": float(t), "obs": o, "shell": n, "N": int(s.sum()), "mean_dO_h_minus_h2": md, "mean_O_h_minus_h2": mo, "threshold": thr,
                                       "max_abs_traj_dO": float(np.max(np.abs(A["dO_h"][it, io, s] - A["dO_h2"][it, io, s]))), "pass": bool(abs(md) <= thr and abs(mo) <= thr)})
    res["E_cells"], res["spread"], res["refine"] = cells, spreads, refine
    res["S1"] = s1_summary(d, U); res["S2"] = s2_summary(d, U, se_cell)
    inf["pass"] = bool(not inf["missing"] and not inf["nonfinite"] and len(inf["fingerprints"]) <= 1 and not inf["trace_violations"])
    if sc.get("analysis", {}).get("g12d_reanalysis", True): res["G12D_posthoc"] = g12d_reanalysis(root, sc, refs)
    if sc.get("analysis", {}).get("references", True): res["references"] = reference_compilation(refs, raw)
    res["interpretation"] = interpret(res); return res
def _p2_est(X, grp, g):
    if g < 3: n = SHELLS[g]; return ((X[0] - X[3]) / 2 - 0.25) / pf.norm(n)
    return (X[0] - X[3]) / 2 - 0.5
def s1_summary(d, U):
    out = []
    for meta, A in _load(d, U, "S1")[0]:
        cps = A["checkpoints"]; hs = meta["hs"]; tags = [_htag(h) for h in hs]
        for g, name in enumerate(["PF n1*=1.25", "PF n1*=1.5", "PF n1*=2", "EX sign-optimal"]):
            s = A["grp"] == g; w = A["w"][s]; rec = {"P0": meta["P0"], "ensemble": name, "N": int(s.sum()), "checkpoints": cps.tolist(), "p2": {}, "dp2": {}, "state_diff": {}, "order_median": [],
                                                      "energy_drift_max": {}, "energy_drift_q99": {}, "casimir_max": None}
            for tg in tags: rec["p2"][tg] = [float(np.mean(w * _p2_est(A[f"X_{tg}"][j][:, s], None, g))) for j in range(len(cps))]
            for a, b in zip(tags[:-1], tags[1:]):
                rec["dp2"][f"{a}-{b}"] = [abs(x - y) for x, y in zip(rec["p2"][a], rec["p2"][b])]
                rec["state_diff"][f"{a}-{b}"] = [np.quantile(np.max(np.abs(A[f"X_{a}"][j][:, s] - A[f"X_{b}"][j][:, s]), 0), [0.5, 0.99, 1.0]).tolist() for j in range(len(cps))]
            if len(tags) >= 3:
                for j in range(len(cps)):
                    d1 = np.max(np.abs(A[f"X_{tags[0]}"][j][:, s] - A[f"X_{tags[1]}"][j][:, s]), 0); d2 = np.max(np.abs(A[f"X_{tags[1]}"][j][:, s] - A[f"X_{tags[2]}"][j][:, s]), 0)
                    ok = (d2 > 0) & (d1 > 0); rec["order_median"].append(float(np.median(np.log2(d1[ok] / d2[ok]))) if ok.any() else None)
            for tg in tags:
                dE = np.abs(A[f"E_{tg}"][:, s] - A["E0"][s][None, :]); rec["energy_drift_max"][tg] = dE.max(1).tolist(); rec["energy_drift_q99"][tg] = np.quantile(dE, 0.99, 1).tolist()
            Xl = A[f"X_{tags[0]}"][-1][:, s]; rec["casimir_max"] = float(np.max(np.abs(Xl[1] ** 2 + Xl[2] ** 2 + Xl[3] ** 2 - Xl[0] ** 2)))
            if "sens" in A:
                rec["sens_q50_q99_max"] = [np.quantile(A["sens"][j][s], [0.5, 0.99, 1.0]).tolist() for j in range(len(cps))]
                rec["dwell_q50_q999_max"] = np.quantile(A["dwell"][-1][s], [0.5, 0.999, 1.0]).tolist()
            rec["max_dp2"] = max(max(v) for v in rec["dp2"].values()) if rec["dp2"] else None
            rec["pass"] = bool(rec["max_dp2"] is not None and rec["max_dp2"] <= 1e-4); rec["required"] = g < 3; out.append(rec)
    return out
def s2_summary(d, U, se_cell):
    out = []
    for kind in ("S2pf", "S2ex"):
        for P0 in sorted({u["P0"] for u in U if u["kind"] == kind}):
            got = _load(d, U, kind, P0)[0]
            if not got: continue
            A = {k: np.concatenate([g[1][k] for g in got], -1) for k in ("O_h", "dO_h", "O_h2", "dO_h2")}; T = got[0][1]["times"]
            groups = [(f"PF n1*={n}", np.concatenate([g[1]["shell"] for g in got]) == n, None, n) for n in PAIR] if kind == "S2pf" else [("EX sign-optimal", slice(None), np.concatenate([g[1]["w"] for g in got]), None)]
            for name, s, w, n in groups:
                for it, t in enumerate(T):
                    for o in OBS3:
                        io = pf.NAMES.index(o) if kind == "S2pf" else NAMES_EX.index(o); ww = 1.0 if w is None else w
                        x1 = ww * A["dO_h"][it, io, s]; x2 = ww * A["dO_h2"][it, io, s]; dd = x1 - x2; N = x1.size
                        thr = max(1e-3, 0.25 * (se_cell.get((P0, float(T[0]), o, n)) or 0.0)) if n is not None else None
                        out.append({"P0": P0, "group": name, "t": float(t), "obs": o, "N": N, "mean_dO_h": float(x1.mean()), "sd_dO_h": float(x1.std(ddof=1)) if N > 1 else None,
                                    "mean_diff_h_h2": float(dd.mean()), "se_diff": float(dd.std(ddof=1) / math.sqrt(N)) if N > 1 else None, "max_abs_traj_diff": float(np.max(np.abs(dd))),
                                    "tail": tail(x1), "threshold": thr, "pass": (bool(abs(dd.mean()) <= thr) if thr is not None else None)})
    return out
def g12d_reanalysis(root, sc, refs):
    """Rule E.7 (post hoc, descriptive): G12-D definitions CCT = r11 + mean(w dO); original R2 labels shown unchanged."""
    d = root / sc["paths"]["g12d_units"]; rows = json.loads((root / sc["paths"]["g12d_results"]).read_text())["rows"]; out = []
    for P0 in P0_ALL:
        got = [load_unit(d, f"T1_P{P0}_b{b:03d}") for b in range(100)]; got = [g for g in got if g]
        if not got: continue
        w = np.concatenate([g[1]["w"] for g in got]); dO = np.concatenate([g[1]["dO"] for g in got], 2); T = got[0][1]["times"]
        for it, t in enumerate(T):
            for o in OBS3:
                X = w * dO[it, NAMES_EX.index(o)]; N = X.size; Db = float(X.mean()); sD = float(X.std(ddof=1) / math.sqrt(N)); Q, uQ, how = _q(refs, P0, o, float(t))
                try: r11, sr = refs.pbme(P0, o, float(t))
                except KeyError: r11, sr = None, None
                orig = rows.get(f"P{P0}|{float(t):g}", {}).get(o, {}); row = {"P0": P0, "t": float(t), "obs": o, "N": N, "tail": tail(X), "dO": Db, "dO_se": sD, "r11": r11, "r11_sem": sr, "qcle": Q, "u_Q": uQ,
                                                                             "original_R2_class_95_eps0.005": orig.get("class_95", {}).get("0.005")}
                if None not in (Q, uQ, r11):
                    S = [[sr * sr, sr * sr], [sr * sr, sr * sr + sD * sD]]; th = (r11 - Q, r11 + Db - Q); row.update(eP=th[0], eC=th[1], cct=r11 + Db)
                    row["label95"] = "X" if not row["tail"]["pass"] else classify(th, S, uQ, R95); row["label_bonf"] = "X" if not row["tail"]["pass"] else classify(th, S, uQ, RBON)
                out.append(row)
    return out
def reference_compilation(refs, raw):
    import h5py
    out = {"cells": [], "10b": [], "07c_p10": None}
    for P0 in P0_ALL:
        try: D = refs._l(P0)
        except Exception as e: out["cells"].append({"P0": P0, "error": repr(e)}); continue
        for t in times_for(P0):
            for o in OBS3:
                Q, uQ, how = _q(refs, P0, o, t); g = float(D["g"][o][int(np.argmin(abs(D["gt"] - t)))]) if refs._has(D["gt"], t) else None
                row = {"P0": P0, "t": t, "obs": o, "qcle": Q, "q07g": g, "abs_07_minus_07g": (abs(Q - g) if None not in (Q, g) else None), "u_Q": uQ, "u_Q_rule": how}
                if o == "p2":
                    qp = refs.quantum_p2(P0, t); row.update(quantum_p2=qp, qcle_minus_quantum=(Q - qp if None not in (Q, qp) else None))
                out["cells"].append(row)
    for P0 in (10, 100):
        f = raw / f"10b_qcle_grid_crosscheck_P{P0}.h5"
        if not f.exists(): continue
        try:
            with h5py.File(f, "r") as h:
                keys = set(h.keys()); tk = "grid_t" if "grid_t" in keys else ("coefficient_t" if "coefficient_t" in keys else None)
                if tk is None or "grid_populations" not in keys: out["10b"].append({"P0": P0, "note": "grid_t/grid_populations not archived", "keys": sorted(keys)[:40]}); continue
                tt = h[tk][:]; gp = h["grid_populations"][:, 1]; cp = h["grid_coarse_populations"][:, 1] if "grid_coarse_populations" in keys else None
                for t in times_for(P0):
                    i = int(np.argmin(abs(tt - t)))
                    if abs(tt[i] - t) > 1e-6: continue
                    Q = refs.qcle(P0, "p2", t); out["10b"].append({"P0": P0, "t": t, "q07": Q, "q10b_grid": float(gp[i]), "abs_07_minus_10b": abs(Q - float(gp[i])),
                                                                   "q10b_coarse": (float(cp[i]) if cp is not None else None)})
        except Exception as e: out["10b"].append({"P0": P0, "error": repr(e)})
    j = raw / "07c_p10_refinement_acceptance.json"
    if j.exists():
        J = json.loads(j.read_text()); out["07c_p10"] = {"all_passed": J.get("all_passed"), "population_error_budget": J.get("results", {}).get("population_error_budget")}
    return out
def interpret(res):
    """Registration F, evaluated mechanically on population (p2) cells; the researcher decides."""
    pop = [c for c in res["E_cells"] if c["primary"] and c["obs"] == "p2" and c["P0"] in (10, 20)]
    if not pop: return {"outcome": "not evaluable (no primary P10/P20 cells)"}
    e1 = res["infrastructure"].get("pass", False); e2 = all(c["tail"]["pass"] for c in pop); labs = [c.get("label95") for c in pop]
    g = any(s["label95"] == "G" for s in res["spread"] if s["obs"] == "p2" and s["P0"] in (10, 20))
    e5 = all(r["pass"] for r in res["refine"] if r["obs"] == "p2"); e6 = all(r["pass"] for r in res["S1"] if r["required"]) and all(r["pass"] for r in res["S2"] if r["pass"] is not None and r["obs"] == "p2")
    if not e2: out = "D3: PF does not cure the estimator (tail certificate fails for the primary at P10/P20)"
    elif e1 and all(l in ("I", "E") for l in labs) and not g and e5 and e6: out = "D1: PF-CCT supported at low momentum"
    elif any(l == "W" for l in labs) or g: out = "D2: estimator cured, first-order term insufficient at low momentum"
    else: out = "undetermined: no W/G, but some primary label U or a stability/infrastructure check failed"
    hi = [c for c in res["E_cells"] if c["primary"] and c["obs"] == "p2" and c["P0"] >= 30 and c.get("label95") == "W"]
    g12d = {(r["P0"], r["t"]): r.get("label95") for r in res.get("G12D_posthoc", []) if r["obs"] == "p2"}
    return {"outcome": out, "E1_infrastructure": e1, "E2_tail_primary_P10_P20": e2, "E3_primary_labels_P10_P20": labs, "E4_any_growth_P10_P20": g, "E5_refine": e5, "E6_stability": e6,
            "high_momentum_PF_regressions": [{"P0": c["P0"], "t": c["t"], "G12D_posthoc_label": g12d.get((c["P0"], c["t"]))} for c in hi],
            "note": "registered interpretation (G12-E registration F); not an automatic adoption"}
