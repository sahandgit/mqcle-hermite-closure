"""G12-G (registration 02_ALGORITHMS/G12G_REGISTRATION.md): closure harmonic selection for PF-CCT.
Quarter-turn phase orbits of the PF ring n1* = 3/2 (kind Q, h/h2 refinement Qref) give, per nuclear draw and output time, the
PF-PBME values X and first-order corrections D on the nodes theta0 + k pi/2 (k = 0..3).  Under the exact MQCLE the projected
observable on the ring has relative-phase harmonics m in {0, +-1} only, so b2 = (f0 - f1 + f2 - f3)/4 vanishes identically and
beta^2 = E[b2^2] is a certified lower bound on the mean-square trajectory-level error of any approximate propagator.
Outputs: closure bounds for PF-PBME and PF-CCT, their ratio and class, orbit efficiency of the correction, CCT = P_F + mean
correction vs QCLE (P_F from forward-only PF-PBME units, kind F), and the reliability flag.  No physical equation, propagator,
kernel or representation is changed; fresh random streams (output sets 7, 8).
A2: ten output times kT/10 per momentum (curves for the revised figures; the gate cells are among them) and the upper adiabatic
population p_up = Tr[(1 + b.sigma/|b|)/2 rho] (raw: trace/2 + (S1/2) bx(R) + (S3/2) bz(R)); Q units carry p2, Re, Im, ad_x, ad_z
(p1 = 1 - p2 and the trace are exact identities; the trace correction is checked on the Qref units)."""
import collections, hashlib, inspect, json, math, sys, time
from pathlib import Path
import numpy as np
from . import seeds, pf, mapping
from .models import Tully
from .g12a import rhs_lean
from .g12e import tail, _q, R95
from .g12f import label as g12f_label, N1S, CAL, FWD_COST, MEM_REF
from .production import References, A_FWD, B_BWD, NUMERIC as NUMERIC_G12D
from .util import save_unit, load_unit, peak_rss_mb, choose_h, sha
from .cct import uniform_grid
OUT_Q, OUT_F = 7, 8; M = 4; OBS = {1: "p2", 2: "re_c12", 3: "im_c12"}
QNAMES = ("p2", "re_c12", "im_c12", "ad_x", "ad_z"); QREF_NAMES = QNAMES + ("trace",); AOBS = ("p2", "re_c12", "im_c12", "p_up"); FLAG_OBS = ("p2", "re_c12", "im_c12")


def _register_bhat():
    """A2: unit vector of b(R) for the Tully model, bx = b1/|b|, bz = b3/|b| (b2 = 0), with derivatives to third order, registered as
    observable factors of R (mapping.Observable with j = -1 reads x[4] = R for d = 1).  sympy-exact derivatives."""
    if "bx" in mapping.PHI: return
    import sympy as sp
    m = Tully(); R = sp.symbols("R", real=True); b1 = m.C * sp.exp(-m.D * R ** 2); b3 = (m.A * sp.exp(-m.B * R ** 2) - m.E0) / 2; nb = sp.sqrt(b1 ** 2 + b3 ** 2)
    for name, e in (("bx", b1 / nb), ("bz", b3 / nb)):
        fs = [sp.lambdify(R, sp.diff(e, R, k), "numpy") for k in range(4)]
        mapping.PHI[name] = (lambda fs: (lambda x, k: np.asarray(fs[k](x), float) * np.ones_like(x)))(fs)


def q_observables(with_trace=False):
    """Q-unit observables in QNAMES order (raw gamma = 1/4 coefficients; callers divide by norm(n1*))."""
    _register_bhat(); C = pf.COEF
    obs = [mapping.Observable(k, C[k][0], C[k][1]) for k in ("p2", "re_c12", "im_c12")] + [
        mapping.Observable("ad_x", 0.0, (0.0, 0.5, 0.0, 0.0), "bx", -1), mapping.Observable("ad_z", 0.0, (0.0, 0.0, 0.0, 0.5), "bz", -1)]
    return obs + ([mapping.Observable("trace", C["trace"][0], C["trace"][1])] if with_trace else [])
EPS = 0.005; Z95 = 1.959963984540054; TAU = 1e-6; NEFF_MIN = 20.0; NBOOT = 2000; BOOT_KEY = (9, 0, 7, 0, 0)


def registry(sc):
    ms = int(sc.get("master_seed", 20261116)); U = []
    for g in sc["Q"]["groups"]:
        i = seeds.P0_LIST.index(g["P0"]); T = [float(t) for t in g["times"]]; h = choose_h(T, 1.0)
        for b in range(int(g["units"])):
            U.append({"uid": f"Q_P{g['P0']}_b{b:03d}", "kind": "Q", "P0": g["P0"], "times": T, "h": h, "B": int(g["draws"]), "batch": b,
                      "master_seed": ms, "spawn_key": list(seeds.key("tully", i, OUT_Q, b, 0))})
        U.append({"uid": f"Q_P{g['P0']}_refine", "kind": "Qref", "P0": g["P0"], "times": T, "h": h, "B": int(sc["Q"]["n_ref"]), "batch": 0,
                  "master_seed": ms, "spawn_key": list(seeds.key("tully", i, OUT_Q, 0, 100))})
        for b in range(int(sc["F"]["units"])):
            U.append({"uid": f"F_P{g['P0']}_b{b:03d}", "kind": "F", "P0": g["P0"], "times": T, "B": int(sc["F"]["N_per_unit"]), "batch": b,
                      "master_seed": ms, "spawn_key": list(seeds.key("tully", i, OUT_F, b, 0))})
    return U


def est_seconds(u):
    if u["kind"] == "F": return FWD_COST * u["B"] * max(u["times"])
    return CAL * (1.0 if u["kind"] == "Q" else 3.0) * M * u["B"] * (A_FWD * max(u["times"]) + B_BWD * sum(u["times"]))


def unit_gb(u):
    """G12-F measured-peak model (388 MB for 360 columns x 6,001 steps, safety 1.3); columns = 4 x draws."""
    if u["kind"] == "F": return 0.1 + u["B"] * 6 * 8 * 12 / 2 ** 30
    hh = u["h"] / (1.0 if u["kind"] == "Q" else 2.0); steps = int(round(max(u["times"]) / hh)) + 1
    return 0.1 + 1.3 * MEM_REF[0] * M * u["B"] * steps / MEM_REF[1]


def _gen(u): return seeds.generator(u["spawn_key"], u["master_seed"])


def orbit_initial(u):
    """Draw B nuclear points and base phases; nodes theta0 + k pi/2, node-major columns (k*B + j)."""
    B = int(u["B"]); R, P, th = pf.draw(_gen(u), B, u["P0"]); thk = (th[None, :] + 0.5 * np.pi * np.arange(M)[:, None]).ravel()
    return R, P, th, pf.ring(N1S, np.tile(R, M), np.tile(P, M), thk)


def _unit_q(u):
    m = Tully(); T = [float(t) for t in u["times"]]; R, P, th, x0 = orbit_initial(u); nc = pf.norm(N1S)
    st = lambda r, k: np.stack([r[t][k] / nc for t in T])
    if u["kind"] == "Q":
        r = pf.run_batch_pf(m, x0, T, u["h"], obs=q_observables()); return {"times": np.array(T), "th0": th, "O": st(r, 0), "dO": st(r, 1)}
    ob = q_observables(True); a = pf.run_batch_pf(m, x0, T, u["h"], obs=ob); b = pf.run_batch_pf(m, x0, T, u["h"] / 2, obs=ob)
    return {"times": np.array(T), "th0": th, "O_h": st(a, 0), "dO_h": st(a, 1), "O_h2": st(b, 0), "dO_h2": st(b, 1)}


def _unit_f(u):
    """Forward-only PF-PBME, independent phases: rhs_lean RK4 on the CCT grid of forward() (h = choose_h(times, 1), two half steps of
    (grid[k+1] - grid[k])/2 per interval), so non-integer gate times (P70) are hit exactly; for h = 1 this is the G12-F R unit."""
    m = Tully(); N = int(u["B"]); T = [float(t) for t in u["times"]]; R, P, th = pf.draw(_gen(u), N, u["P0"]); x = pf.ring(N1S, R, P, th); nc = pf.norm(N1S)
    def step(y, hh):
        k1 = rhs_lean(m, y); k2 = rhs_lean(m, y + hh / 2 * k1); k3 = rhs_lean(m, y + hh / 2 * k2); k4 = rhs_lean(m, y + hh * k3)
        return y + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    grid, ks = uniform_grid(T, choose_h(T, 1.0)); idx = {int(k): j for j, k in enumerate(ks)}; out = np.empty((len(T), 4, N)); _register_bhat()
    for k in range(len(grid) - 1):
        hk = grid[k + 1] - grid[k]; x = step(step(x, hk / 2), hk / 2)
        if k + 1 in idx:
            j = idx[k + 1]; out[j, 0] = ((x[0] - x[3]) / 2 - 0.25) / nc; out[j, 1] = x[1] / (2 * nc); out[j, 2] = -x[2] / (2 * nc)
            out[j, 3] = 0.5 + (mapping.PHI["bx"](x[4], 0) * x[1] + mapping.PHI["bz"](x[4], 0) * x[3]) / (2 * nc)
    return {"times": np.array(T), "obs": out}


def run_unit(u, out):
    t0 = time.time(); arr = _unit_f(u) if u["kind"] == "F" else _unit_q(u); fin = bool(all(np.isfinite(v).all() for v in arr.values()))
    meta = dict(u, finite=fin, code_fingerprint=code_fingerprint(), rng=seeds.describe(u["spawn_key"], u["master_seed"]), platform=sys.platform, python=sys.version.split()[0],
                numpy=np.__version__, seconds=round(time.time() - t0, 2), peak_rss_mb=peak_rss_mb(),
                representation="PF ring n1* = 3/2, n2 = 1/4, projected observables" + ("" if u["kind"] == "F" else "; quarter-turn phase orbits (4 nodes per draw)"),
                integrator="RK4 (two half steps per interval)" + ("" if u["kind"] == "F" else " + adjoint RK4; composite Simpson"))
    save_unit(out, u["uid"], arr, meta)
    return {"uid": u["uid"], "status": "done" if fin else "nonfinite", "seconds": meta["seconds"], "peak_rss_mb": meta["peak_rss_mb"]}


def code_fingerprint():
    d = Path(__file__).parent; h = hashlib.sha256()
    for f in sorted(set(NUMERIC_G12D) | {"pf.py", "g12a.py", "g12f.py"}): h.update(f.encode()); h.update((d / f).read_bytes())
    for fn in (run_unit, _unit_q, _unit_f, orbit_initial, registry, q_observables, _register_bhat): h.update(inspect.getsource(fn).encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- statistics (registration D)
def b2(V):
    """Nyquist bin of the 4-node orbit, V: (4, N) -> (N,).  Zero for every function with phase harmonics |m| <= 1."""
    return (V[0] - V[1] + V[2] - V[3]) / 4


def neff(w):
    w = np.asarray(w, float); s2 = float(np.sum(w * w))
    return float(w.size) if s2 == 0.0 else float(np.sum(w) ** 2 / s2)


def gains(V):
    """Per-trajectory efficiency of the M = 4 orbit and of its antithetic sub-design M = 2 relative to independent phases."""
    tot = V.var(ddof=1); m4 = V.mean(0).var(ddof=1); m2 = 0.5 * (0.5 * (V[0] + V[2])).var(ddof=1) + 0.5 * (0.5 * (V[1] + V[3])).var(ddof=1)
    return (float(tot / (4 * m4)) if m4 > 0 else None), (float(tot / (2 * m2)) if m2 > 0 else None)


def _q95(a):
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
    return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))] if a.size else [None, None]


def closure(X, Y, boot):
    """Rule D.2: beta = RMS b2 for PF-PBME (X) and PF-CCT (Y), Lambda = beta_Y^2 / beta_X^2 with bootstrap CI, class."""
    wX, wY = b2(X) ** 2, b2(Y) ** 2; sX, sY = float(wX.mean()), float(wY.mean()); nX, nY = neff(wX), neff(wY)
    bX, bY = wX[boot].mean(1), wY[boot].mean(1)
    out = {"beta_pbme": math.sqrt(sX), "beta_cct": math.sqrt(sY), "beta_pbme_ci": [math.sqrt(v) for v in _q95(bX)], "beta_cct_ci": [math.sqrt(v) for v in _q95(bY)],
           "neff_pbme": nX, "neff_cct": nY, "Lambda": None, "Lambda_ci": [None, None]}
    if max(out["beta_pbme"], out["beta_cct"]) < TAU: out["class"] = "negligible"; return out
    if nX < NEFF_MIN or nY < NEFF_MIN: cert = False
    else: cert = True
    if sX > 0:
        out["Lambda"] = sY / sX; out["Lambda_ci"] = _q95(bY / np.maximum(bX, 1e-300))
    lo, hi = out["Lambda_ci"]
    if not cert: out["class"] = "uncertified"
    elif sX == 0.0 or lo > 1.0: out["class"] = "increased"
    elif hi < 1.0: out["class"] = "reduced"
    else: out["class"] = "inconclusive"
    return out


def category(e, s, uQ, eps=EPS):
    """Rule D.4: A accurate (|e| + 1.96 s + uQ <= eps), B inaccurate (|e| - 1.96 s - uQ > eps), U undetermined."""
    if None in (e, s, uQ): return None
    if abs(e) + Z95 * s + uQ <= eps: return "A"
    if abs(e) - Z95 * s - uQ > eps: return "B"
    return "U"


def truth(sc, root, cells_p0, keep=None):
    """Registered p2 accuracy categories (rule D.4) from the hash-verified G12-F (its five cells) and G12-E (other PF cells) results;
    restricted to the registered cells `keep` (A1: G12-E high-momentum PF values are paired estimates and are not used as truth)."""
    out, ver = {}, {}
    for k in ("g12e_results", "g12f_results"):
        p = root / sc["paths"][k]; ver[k] = bool(p.exists() and sha(p) == sc.get("truth_sha256", {}).get(k))
    if not all(ver.values()): return out, ver
    E = json.loads((root / sc["paths"]["g12e_results"]).read_text()); F = json.loads((root / sc["paths"]["g12f_results"]).read_text())
    for c in E["E_cells"]:
        if c.get("primary") and c["obs"] == "p2" and c["P0"] in cells_p0 and c.get("eC") is not None:
            out[(c["P0"], float(c["t"]))] = {"source": "G12-E", "eC": c["eC"], "se": c["cct_se"], "u_Q": c["u_Q"], "label95": c.get("label95")}
    for c in F["cells"]:
        if c.get("eC") is not None: out[(c["P0"], float(c["t"]))] = {"source": "G12-F", "eC": c["eC"], "se": c["cct_se"], "u_Q": c["u_Q"], "label95": c.get("label95")}
    if keep is not None: out = {k: v for k, v in out.items() if k in keep}
    for v in out.values(): v["category"] = category(v["eC"], v["se"], v["u_Q"])
    return out, ver


def _nodes(A):
    """(nT, K, 4B) node-major columns -> (nT, K, 4, B)."""
    return A.reshape(A.shape[0], A.shape[1], M, A.shape[2] // M)


class RefsG(References):
    """A2: the G12-D reference reader plus the upper adiabatic population (07/13 Strang grid, 07g Gauss-Hermite, 11 projected PBME;
    index 1 = upper adiabatic state, verified: 1.8e-13 at t = 0, P100)."""
    def _l(self, P0):
        if P0 in self.c: return self.c[P0]
        D = super()._l(P0); fq, fg, fp = self.files(P0)
        import h5py
        with h5py.File(fq, "r") as f: D["q"]["p_up"] = f["coef_adiabatic_populations"][:, 1]
        D["g"]["p_up"] = np.array([e["adiabatic_populations"][1] for e in json.loads(fg.read_text())["results"]["history"]])
        r = json.loads(fp.read_text())["results"]["adiabatic"]["cv"]; D["p"]["p_up"] = (np.array(r["mean"])[:, 1], np.array(r["sem"])[:, 1])
        return D


def node_obs(O, dO, names):
    """{analysis observable: (X, D)} node arrays (..., 4, N) from unit arrays in `names` order; p_up = 1/2 + ad_x + ad_z (trace = 1)."""
    ix = {n: names.index(n) for n in names}; out = {o: (O[:, ix[o]], dO[:, ix[o]]) for o in ("p2", "re_c12", "im_c12")}
    out["p_up"] = (0.5 + O[:, ix["ad_x"]] + O[:, ix["ad_z"]], dO[:, ix["ad_x"]] + dO[:, ix["ad_z"]])
    return out


def analyze(sc, d, root):
    d = Path(d); U = registry(sc); refs = RefsG((root / sc["paths"]["raw_references"]).resolve())
    got = {u["uid"]: load_unit(d, u["uid"]) for u in U}; done = {k: v for k, v in got.items() if v is not None}
    inf = {"units_complete": len(done), "units_registered": len(U), "missing": [k for k, v in got.items() if v is None],
           "nonfinite": [k for k, v in done.items() if not v[0]["finite"]], "fingerprints": dict(collections.Counter(v[0]["code_fingerprint"] for v in done.values())),
           "platforms": dict(collections.Counter(v[0]["platform"] for v in done.values())), "trace_violations": 0}
    P0s = [g["P0"] for g in sc["Q"]["groups"]]; reg = {(int(k), float(t)) for k, ts in sc["registered_cells"].items() for t in ts}
    TR, tver = truth(sc, root, P0s, reg); inf["truth_files_verified"] = tver
    PF = {}
    for P0 in P0s:
        fs = [done[u["uid"]][1] for u in U if u["kind"] == "F" and u["P0"] == P0 and u["uid"] in done]
        if fs:
            A = np.concatenate([a["obs"] for a in fs], 2)
            for j, t in enumerate(fs[0]["times"]):
                for k, o in enumerate(AOBS):
                    x = A[j, k]; PF[(P0, float(t), o)] = {"mean": float(x.mean()), "se": float(x.std(ddof=1) / math.sqrt(x.size)), "N": int(x.size)}
    g = seeds.generator(BOOT_KEY, int(sc.get("master_seed", 20261116))); cells, refine = [], []
    for grp in sc["Q"]["groups"]:
        P0 = grp["P0"]; qs = [done[u["uid"]][1] for u in U if u["kind"] == "Q" and u["P0"] == P0 and u["uid"] in done]
        if not qs: continue
        V = node_obs(np.concatenate([_nodes(a["O"]) for a in qs], -1), np.concatenate([_nodes(a["dO"]) for a in qs], -1), QNAMES)
        N = V["p2"][0].shape[-1]; boot = g.integers(0, N, (NBOOT, N))
        for j, t in enumerate(qs[0]["times"]):
            t = float(t); row = {"P0": P0, "t": t, "N_draws": N, "N_traj": M * N, "obs": {}}
            for o in AOBS:
                X, D = V[o][0][j], V[o][1][j]; Y = X + D; Dm = D.mean(0); Db = float(Dm.mean()); sD = float(Dm.std(ddof=1) / math.sqrt(N)); tl = tail(Dm)
                gD, gY = gains(D), gains(Y); bs = [gains(D[:, b]) for b in boot]
                r = {"closure": closure(X, Y, boot), "delta": Db, "delta_se": sD, "delta_tail": tl, "pbme_paired": float(X.mean()),
                     "g4_D": gD[0], "g2_D": gD[1], "g4_D_ci": _q95([x[0] for x in bs]), "g2_D_ci": _q95([x[1] for x in bs]), "g4_Y": gY[0], "g2_Y": gY[1]}
                Q, uQ, how = _q(refs, P0, o, t); ref = PF.get((P0, t, o)); r.update(qcle=Q, u_Q=uQ, pbme_ref=ref)
                try: r["paper_pbme"] = refs.pbme(P0, o, t)
                except Exception: r["paper_pbme"] = None
                if ref and Q is not None and uQ is not None:
                    sP = ref["se"]; eP = ref["mean"] - Q; eC = eP + Db; sC = math.sqrt(sP * sP + sD * sD); S = [[sP * sP, sP * sP], [sP * sP, sP * sP + sD * sD]]
                    r.update(eP=eP, eC=eC, cct=ref["mean"] + Db, cct_se=sC, category=category(eC, sC, uQ), label95=g12f_label(eP, eC, S, uQ, R95, Db, sD, tl["pass"]))
                row["obs"][o] = r
            row["flag"] = any(row["obs"][o]["closure"]["class"] == "increased" for o in FLAG_OBS)
            row["uncertified"] = [o for o in FLAG_OBS if row["obs"][o]["closure"]["class"] == "uncertified"]
            tr = TR.get((P0, t)); row["truth_p2"] = tr; row["accuracy_p2"] = tr["category"] if tr else row["obs"]["p2"].get("category")
            row["accuracy_source"] = tr["source"] if tr else "G12-G"; cells.append(row)
        for u in [u for u in U if u["kind"] == "Qref" and u["P0"] == P0 and u["uid"] in done]:
            A = done[u["uid"]][1]; it = QREF_NAMES.index("trace")
            inf["trace_violations"] += int(np.sum(A["dO_h"][:, it] != 0.0) + np.sum(A["dO_h2"][:, it] != 0.0))
            Vh, Vh2 = node_obs(_nodes(A["O_h"]), _nodes(A["dO_h"]), QREF_NAMES), node_obs(_nodes(A["O_h2"]), _nodes(A["dO_h2"]), QREF_NAMES)
            for j, t in enumerate(A["times"]):
                for o in AOBS:
                    Xh, Xh2 = Vh[o][0][j], Vh2[o][0][j]; Yh, Yh2 = Xh + Vh[o][1][j], Xh2 + Vh2[o][1][j]
                    bt = {k: math.sqrt(float(np.mean(b2(W) ** 2))) for k, W in (("X_h", Xh), ("X_h2", Xh2), ("Y_h", Yh), ("Y_h2", Yh2))}
                    md = float(np.mean(Vh[o][1][j] - Vh2[o][1][j]))
                    sD = next((c["obs"][o]["delta_se"] for c in cells if c["P0"] == P0 and c["t"] == float(t)), 0.0)
                    okb = all(abs(bt[a + "_h"] - bt[a + "_h2"]) <= max(TAU, 0.05 * bt[a + "_h2"]) for a in ("X", "Y")); okd = abs(md) <= max(1e-4, 0.25 * sD)
                    refine.append({"P0": P0, "t": float(t), "obs": o, **bt, "mean_dO_h_minus_h2": md, "pass": bool(okb and okd)})
    inf["pass"] = bool(not inf["missing"] and not inf["nonfinite"] and len(inf["fingerprints"]) <= 1 and inf["trace_violations"] == 0)
    res = {"mode": sc.get("mode", "production"), "registration": "02_ALGORITHMS/G12G_REGISTRATION.md", "non_inferential": sc.get("mode") == "smoke",
           "infrastructure": inf, "constants": {"M": M, "eps": EPS, "tau": TAU, "neff_min": NEFF_MIN, "n_boot": NBOOT, "boot_key": list(BOOT_KEY)},
           "pbme_reference": [{"P0": k[0], "t": k[1], "obs": k[2], **v} for k, v in PF.items()], "cells": cells, "refine": refine}
    inf["registered_cells"] = len(reg)
    res["interpretation"] = interpret(cells, refine, reg)
    allc = {(int(k), float(t)) for k, ts in sc.get("single_algorithm_cells", {}).items() for t in ts}
    EX, inf["ex_reference_verified"] = ex_reference(sc, root)
    res["single_algorithm"] = single_algorithm(cells, TR, EX, allc)
    return res


def ex_reference(sc, root):
    """Amendment A1: G12-D exact-density PBME (the submitted paper's estimator) and CCT errors, from the hash-verified G12-E results."""
    p = root / sc["paths"]["g12e_results"]
    if not (p.exists() and sha(p) == sc.get("truth_sha256", {}).get("g12e_results")): return {}, False
    return ({(r["P0"], float(r["t"]), r["obs"]): {"eP_paper": r["eP"], "se_paper": r.get("r11_sem"), "eC_ex": r["eC"], "se_ex": r.get("dO_se"), "label_ex": r.get("label95")}
             for r in json.loads(p.read_text())["G12D_posthoc"]}, True)


def single_algorithm(cells, TR, EX, allc):
    """Amendment A1, rule D4: PF-CCT (n1* = 3/2) as the single algorithm.  Per cell and observable: PF-CCT error (G12-G; for p2 at the
    G12-E/F cells also the registered value, which is the primary estimate there), PF-PBME error (same representation), the submitted
    paper's PBME error (exact density, G12-D), exact-density CCT error, accuracy category, label against PF-PBME, significant
    improvement over the paper's PBME, and the representation spreads |PF - EX| of PBME and of CCT."""
    rows = []
    for c in cells:
        if (c["P0"], c["t"]) not in allc: continue
        for o, v in c["obs"].items():
            ex = EX.get((c["P0"], c["t"], o), {}); tr = TR.get((c["P0"], c["t"])) if o == "p2" else None
            eC, sC = (tr["eC"], tr["se"]) if tr else (v.get("eC"), v.get("cct_se")); eP, eX = v.get("eP"), ex.get("eP_paper")
            r = {"P0": c["P0"], "t": c["t"], "obs": o, "source": tr["source"] if tr else "G12-G", "eC_pf": eC, "eC_pf_se": sC, "eC_pf_g12g": v.get("eC"),
                 "eC_pf_g12g_se": v.get("cct_se"), "category": category(eC, sC, v.get("u_Q") or 0.0) if eC is not None else None,
                 "label_vs_pf_pbme": tr["label95"] if tr else v.get("label95"), "eP_pf": eP, "eP_paper": eX, "eC_ex": ex.get("eC_ex"), "label_ex": ex.get("label_ex")}
            if None not in (eC, sC, eX):
                sX = ex.get("se_paper") or 0.0; r["improves_on_paper_pbme"] = bool(abs(eX) - abs(eC) > Z95 * math.hypot(sC, sX))
                r["not_worse_than_paper_pbme"] = bool(abs(eC) - abs(eX) <= Z95 * math.hypot(sC, sX) or abs(eC) + Z95 * sC <= EPS)
            if None not in (eP, eX) and ex.get("eC_ex") is not None and eC is not None and c["P0"] >= 30:
                r["spread_pbme"] = abs(eP - eX); r["spread_cct"] = abs(v.get("eC") - ex["eC_ex"])
            rows.append(r)
    summ = {}
    for o in AOBS:
        R = [r for r in rows if r["obs"] == o and r["eC_pf"] is not None]
        if not R: continue
        a = np.array([abs(r["eC_pf"]) for r in R]); sp = [(r["spread_pbme"], r["spread_cct"]) for r in R if "spread_pbme" in r]
        summ[o] = {"cells": len(R), "mean_abs_error_pf_cct": float(a.mean()), "max_abs_error_pf_cct": float(a.max()),
                   "categories": dict(collections.Counter(r["category"] for r in R)), "labels_vs_pf_pbme": dict(collections.Counter(r["label_vs_pf_pbme"] for r in R)),
                   "improves_on_paper_pbme": sum(bool(r.get("improves_on_paper_pbme")) for r in R), "not_worse_than_paper_pbme": sum(bool(r.get("not_worse_than_paper_pbme")) for r in R),
                   "mean_abs_error_paper_pbme": (float(np.mean([abs(r["eP_paper"]) for r in R if r["eP_paper"] is not None])) if any(r["eP_paper"] is not None for r in R) else None),
                   "spread_pbme_mean": (float(np.mean([x[0] for x in sp])) if sp else None), "spread_cct_mean": (float(np.mean([x[1] for x in sp])) if sp else None)}
    return {"rows": rows, "summary": summ, "note": "D4: PF-CCT is the single algorithm (decided on principle before G12-G data); all outcomes are reported"}


def interpret(cells, refine, reg_cells):
    """Registration E: D1 orbit design (registered cells), D2 closure classes, D3 flag x accuracy table (registered cells)."""
    rc = [c for c in cells if (c["P0"], c["t"]) in reg_cells]
    lo = [c["obs"]["p2"]["g4_D_ci"][0] for c in rc if c["obs"]["p2"]["g4_D_ci"][0] is not None]
    g4 = [c["obs"]["p2"]["g4_D"] for c in rc if c["obs"]["p2"]["g4_D"] is not None]
    tab = {f: {a: 0 for a in ("A", "B", "U", "none")} for f in ("flagged", "not_flagged")}
    for c in cells: tab["flagged" if c["flag"] else "not_flagged"][c["accuracy_p2"] or "none"] += 1
    reg = [c for c in rc if c["truth_p2"]]
    cons = (not any(c["flag"] for c in reg if c["truth_p2"]["category"] == "A") and all(c["flag"] for c in reg if c["truth_p2"]["category"] == "B")) if len(reg) == len(reg_cells) else None
    return {"D1_orbit_design": {"cells": len(rc), "min_lo95_g4_D_p2": (min(lo) if lo else None), "range_g4_D_p2": ([min(g4), max(g4)] if g4 else None),
                                "pass": (bool(lo) and len(lo) == len(reg_cells) and min(lo) >= 1.0)},
            "D2_classes": {f"P{c['P0']} t={c['t']:g}": {o: v["closure"]["class"] for o, v in c["obs"].items()} for c in cells},
            "flags": {f"P{c['P0']} t={c['t']:g}": c["flag"] for c in cells},
            "D3_table": tab, "D3_consistent_on_registered_cells": cons, "D3_registered_cells": len(reg), "refine_pass": all(r["pass"] for r in refine),
            "note": "flag = some projected observable has a certified closure-bound increase (CCT vs PBME); accuracy A/B/U for p2 (registered G12-E/F where available)"}
