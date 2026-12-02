"""G12-A (S20261116-03): post-registered diagnosis of the G12 Tully pilot.  Pipeline stage '2a'; separately authorised;
never unblocks stage 3.  Work units (all <= 120 s, 2 workers):
  D  cct_pt  per-trajectory CCT at P30 t=2000 (pilot b0-b4 re-evaluated; new b5-b19 from SeedSequence([612,P0,t,b]))
  C  fj / adj  forward jets (G09-P run_cct_general + TullyG) vs adjoint on identical GL panels; adjoint Simpson; h refinement
  B2 pbme  forward-only matched PBME (N = 600k per P0) at the registered times
  G  tm  timing of the adjoint CCT unit vs B, n_obs, t, h"""
import json, time, argparse
from pathlib import Path
import numpy as np
from .models import Tully
from .mapping import sample
from .cct import run_batch
from .tully import OBS, NAMES, times_for
from .trajectories import rhs
from .util import save_unit, load_unit, peak_rss_mb, atomic_json
P30T = 2000.0; HMAX_GL, NGL = 25.0, 12
def rng(stream, P0, t, b):
    if stream == "pilot": return np.random.default_rng(1000 * P0 + 10 * times_for(P0).index(t) + b)
    if stream == "new": return np.random.default_rng(np.random.SeedSequence([612, P0, int(round(t)), b]))
    if stream == "pbme": return np.random.default_rng(np.random.SeedSequence([612, P0, 0, 1000 + b]))
    if stream == "tm": return np.random.default_rng(np.random.SeedSequence([612, P0, 0, 5000 + b]))
    raise ValueError(stream)
def rhs_lean(m, x):
    """Tully PBME characteristics (d = 1, h0 = 0) with only b, b', V' evaluated: the equations of trajectories.rhs
    (Tully.derivs evaluates every derivative order, ~5x redundantly, which made B2 units exceed 120 s)."""
    R, S = x[4], x[1:4]; eB, eD = np.exp(-m.B * R * R), np.exp(-m.D * R * R); bx, bz = m.C * eD, 0.5 * m.A * eB - 0.5 * m.E0
    f = np.zeros_like(x); f[1] = -2 * bz * S[1]; f[2] = 2 * (bz * S[0] - bx * S[2]); f[3] = 2 * bx * S[1]; f[4] = x[5] / m.M[0]
    f[5] = -m.A * m.B * R * eB + 2 * m.D * R * bx * S[0] + m.A * m.B * R * eB * S[2]
    return f
def draw(P0, g, B): return sample(B, g, "signopt", -15.0, P0, 10.0 / P0, P0 / 20.0)
def gl_nodes(t):
    from hgcp.g09o_cct import panels_for
    bnd = panels_for([t], HMAX_GL); xg, wg = np.polynomial.legendre.leggauss(NGL)
    return (np.concatenate([a + (b - a) * (xg + 1) / 2 for a, b in zip(bnd[:-1], bnd[1:])]), np.concatenate([(b - a) * wg / 2 for a, b in zip(bnd[:-1], bnd[1:])]))
def selected(out):
    """C2 registered selection from pilot b0 at P30 t=2000: 0, 1, 2, argmax|w dIm|, argmax|w dp2| (next largest if equal)."""
    r = load_unit(out, "D_P30_t2000_b0")
    if r is None: return None
    w, dO = r[1]["w"], r[1]["dO"]; idx = [0, 1, 2]
    for k in (NAMES.index("im_c12"), NAMES.index("p2")):
        for i in np.argsort(-np.abs(w * dO[k])):
            if int(i) not in idx: idx.append(int(i)); break
    return idx
def registry():
    U = [dict(uid=f"D_P30_t2000_b{b}", kind="cct_pt", group="D0" if b < 5 else ("D1" if b < 10 else "D2"), stream="pilot" if b < 5 else "new",
              P0=30, t=P30T, batch=b, B=120, h=1.0, est=95.0) for b in range(20)]
    C2 = {1200.0: {1.0: ([[0, 1, 2, 3, 4]], 60), 0.5: ([[0, 1, 2], [3, 4]], 75), 0.25: ([[0], [1], [2], [3], [4]], 80)},
          2000.0: {1.0: ([[0, 1], [2, 3], [4]], 78), 0.5: ([[0], [1], [2], [3], [4]], 90)}}          # Dv1: no h = 0.25 at t = 2000
    GLe = {(1200.0, 1.0): 30, (1200.0, 0.5): 40, (1200.0, 0.25): 60, (2000.0, 1.0): 40, (2000.0, 0.5): 60}
    for t, plan in C2.items():
        for h, (chunks, est) in plan.items():
            U.append(dict(uid=f"C_adjGL_t{t:g}_h{h:g}", kind="adjGL", group="C", P0=30, t=t, h=h, sel=[0, 1, 2, 3, 4], est=GLe[(t, h)]))
            for j, ch in enumerate(chunks):
                U.append(dict(uid=f"C_fj_t{t:g}_h{h:g}_c{j}", kind="fj", group="C", P0=30, t=t, h=h, sel=ch, est=est))
    for kind, h, rows, est in (("adjS", 1.0, [0, 40], 50), ("adjS", 0.5, [0, 20], 70), ("adjS", 0.5, [20, 40], 70), ("adjGL", 1.0, [0, 40], 65)):
        U.append(dict(uid=f"C3_{kind}_h{h:g}_r{rows[0]}-{rows[1]}", kind=kind, group="C3", P0=30, t=P30T, h=h, rows=rows, est=est))
    for P0 in (30, 40):
        for b in range(8): U.append(dict(uid=f"B2_P{P0}_b{b}", kind="pbme", group="B2", P0=P0, batch=b, B=12500, h=1.0, est=40.0 if P0 == 30 else 32.0))   # Dv3
    tms = [(30, 1, 500.0, 1.0), (60, 1, 500.0, 1.0), (120, 1, 500.0, 1.0), (240, 1, 500.0, 1.0), (120, 5, 500.0, 1.0), (120, 3, 500.0, 1.0),
           (120, 1, 250.0, 1.0), (120, 1, 1000.0, 1.0), (120, 1, 500.0, 0.5)]
    for i, (B, nobs, t, h) in enumerate(tms):
        U.append(dict(uid=f"G_tm{i}_B{B}_o{nobs}_t{t:g}_h{h:g}", kind="tm", group="G", P0=30, B=B, nobs=nobs, t=t, h=h, batch=i, est=round(10.0 * t / h / 500 * max(1.0, B / 120) + 3.0, 1)))
    return U
def run_unit(u, out):
    t0 = time.time(); k = u["kind"]; m = Tully(); meta = dict(u, observables=NAMES, rng="numpy PCG64 default_rng",
                                                             integrator="RK4 (two half steps per interval) + adjoint RK4")
    if k == "cct_pt":
        x0, w = draw(u["P0"], rng(u["stream"], u["P0"], u["t"], u["batch"]), u["B"])
        O, dO = run_batch(m, OBS, x0, [u["t"]], u["h"])[u["t"]]; arrays = {"w": w, "O": O, "dO": dO, "x0": x0}
    elif k in ("fj", "adjGL", "adjS"):
        x0, w = draw(30, rng("pilot", 30, P30T, 0), 120)
        if "sel" in u:
            idx = selected(out)
            if idx is None: return "blocked"
            idx = [idx[i] for i in u["sel"]]
        else: idx = list(range(*u["rows"]))
        x0, w = x0[:, idx], w[idx]; nodes = gl_nodes(u["t"]); arrays = {"idx": np.array(idx), "w": w}
        if k == "fj":
            from hgcp.g09p_cct import run_cct_general
            from .g12a_fwdjet import TullyG
            res, info = run_cct_general(TullyG(), x0, [u["t"]], u["h"], hmax=HMAX_GL, ngl=NGL, obs=[("Sz", "1"), ("Sx", "1"), ("Sy", "1"), ("psi0", "1")])
            assert np.allclose(info["nodes"], nodes[0], rtol=0, atol=1e-12) and np.allclose(info["weights"], nodes[1], rtol=0, atol=1e-12)
            r = res[u["t"]]
            for key in ("O", "dO"):
                Sz, Sx, Sy, ps = r[key]; arrays[key] = np.stack([0.5 * ps - 0.5 * Sz, 0.5 * Sx, -0.5 * Sy, ps])   # p2, re, im, trace
            meta["steps"] = info["steps"]
        else:
            O, dO = run_batch(m, OBS, x0, [u["t"]], u["h"], nodes=nodes if k == "adjGL" else None)[u["t"]]; arrays.update(O=O, dO=dO)
    elif k == "pbme":
        P0 = u["P0"]; T = times_for(P0); x, w = draw(P0, rng("pbme", P0, 0, u["batch"]), u["B"]); h = u["h"]; kk = {int(round(t / h)): t for t in T}
        xc = draw(P0, np.random.default_rng(99), 2000)[0]; xc[4] = np.random.default_rng(98).uniform(-8, 8, 2000)
        meta["lean_rhs_max_rel_diff"] = float(np.max(np.abs(rhs_lean(m, xc) - rhs(m, xc))) / np.max(np.abs(rhs(m, xc))))
        assert meta["lean_rhs_max_rel_diff"] <= 1e-14
        step = lambda x, hh: (lambda k1: (lambda k2: (lambda k3: (lambda k4: x + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4))(rhs_lean(m, x + hh * k3)))(rhs_lean(m, x + hh / 2 * k2)))(rhs_lean(m, x + hh / 2 * k1)))(rhs_lean(m, x))
        s, q = np.zeros((len(T), 4)), np.zeros((len(T), 4))
        for n in range(1, max(kk) + 1):
            x = step(step(x, h / 2), h / 2)
            if n in kk:
                i = T.index(kk[n]); v = w * np.stack([o.value(x, 1) for o in OBS[:4]]); s[i], q[i] = v.sum(1), (v * v).sum(1)
        arrays = {"n": np.array(u["B"]), "times": np.array(T), "s": s, "q": q, "absw": np.array([np.min(np.abs(w)), np.max(np.abs(w))])}
        meta["observables"] = NAMES[:4]
    elif k == "tm":
        x0, w = draw(30, rng("tm", 30, 0, u["batch"]), u["B"]); t1 = time.time()
        run_batch(m, OBS[:u["nobs"]] if u["nobs"] < 5 else OBS, x0, [u["t"]], u["h"]); meta["compute_s"] = round(time.time() - t1, 3); arrays = {"B": np.array(u["B"])}
    meta.update(seconds=round(time.time() - t0, 2), peak_rss_mb=peak_rss_mb()); save_unit(out, u["uid"], arrays, meta); return "done"
def main(argv=None):
    ap = argparse.ArgumentParser(prog="reviewer_pipeline.g12a")
    ap.add_argument("--out", default="13_PIPELINE_RESULTS/g12a/units"); ap.add_argument("--groups", default="G")
    ap.add_argument("--max-seconds", type=float, default=100.0); ap.add_argument("--worker", default="0/1")
    a = ap.parse_args(argv); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); wi, wn = map(int, a.worker.split("/"))
    t_start = time.time(); groups = a.groups.split(",")
    todo = [u for i, u in enumerate([u for u in registry() if u["group"] in groups]) if i % wn == wi]
    skipped = []
    for u in todo:
        if load_unit(out, u["uid"]) is not None: continue
        left = a.max_seconds - (time.time() - t_start)
        if u["est"] > left: skipped.append(u["uid"]); continue
        print(f"{u['uid']}: {run_unit(u, out)} in {time.time() - t_start:.1f} s", flush=True)
    if skipped: print(f"budget: skipped {len(skipped)} (first {skipped[0]}, {a.max_seconds - (time.time() - t_start):.0f} s left)", flush=True)
    pend = [u["uid"] for u in registry() if u["group"] in groups and load_unit(out, u["uid"]) is None]
    print(f"pending in {a.groups}: {len(pend)}", flush=True); return 0 if not pend else 3
if __name__ == "__main__":
    raise SystemExit(main())
