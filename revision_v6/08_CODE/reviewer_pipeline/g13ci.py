"""G13-2D-CI production units (registration 02_ALGORITHMS/G13CI_REGISTRATION.md D-H, Amendment L).  One unit = one solver call with
fixed inputs.  Units run one at a time, each in its own process (python -m reviewer_pipeline.g13ci unit UID --config CFG), so that every
unit's peak memory is measured and released.  Long grid units (QS, GH) checkpoint their state at save points (sha256-verified) and resume
from the last verified checkpoint; a finished unit (npz + json marker with its hash) is never repeated."""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
from .util import save_unit, load_unit, atomic_bytes, atomic_json, sha, peak_rss_mb
from .g13ci_model import CIParams, params_from

KIND_ID = {"QM": 0, "QS": 1, "GH": 2, "PB": 3, "PF": 4, "PQ": 5, "PQref": 6}
ORDER = ("QM", "QS", "GH", "PB", "PF", "PQ", "PQref")     # researcher priority: QM, QCLE, GH, then mapping statistics


def times_k(T): return [round(k * float(T) / 10, 9) for k in range(1, 11)]


def pf_times(cfg):
    """PF-PBME / PF-CCT output times (Amendment A3 item 5): the early window {w j, j = 1..n} and t_k = kT/10."""
    w, n = cfg["pq"].get("window", [0.0, 0]); return sorted({round(float(w) * j, 9) for j in range(1, int(n) + 1)} | set(times_k(cfg["T"])))


def load_cfg(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())


def registry(cfg):
    """Ordered list of units {uid, kind, ...}; the order is the run order."""
    u = []; T = float(cfg["T"]); qs, gh = cfg["qs"], cfg["gh"]
    for name, v in cfg["qm"]["variants"].items(): u.append({"uid": f"QM_{name}", "kind": "QM", **v})
    for name, v in qs["variants"].items():
        if v.get("stage", 1) == 1: u.append({"uid": f"QS_{name}", "kind": "QS", **v})
    for name, v in gh["variants"].items(): u.append({"uid": f"GH_{name}", "kind": "GH", **v})
    for name, v in qs["variants"].items():
        if v.get("stage", 1) == 2: u.append({"uid": f"QS_{name}", "kind": "QS", **v})
    for b in range(cfg["pb"]["batches"]): u.append({"uid": f"PB_b{b:02d}", "kind": "PB", "batch": b})
    for b in range(cfg["pf"]["batches"]): u.append({"uid": f"PF_b{b:02d}", "kind": "PF", "batch": b})
    for b in range(cfg["pq"]["batches"]): u.append({"uid": f"PQ_b{b:02d}", "kind": "PQ", "batch": b})
    u.append({"uid": "PQref_b00", "kind": "PQref", "batch": 0}); return u


def _seed(cfg, kind, batch):
    ss = np.random.SeedSequence(int(cfg["master_seed"]), spawn_key=(4, KIND_ID[kind], int(batch)))
    return np.random.Generator(np.random.PCG64DXSM(ss)), int(ss.generate_state(1)[0])


def est(cfg, u):
    """(CPU-hours, GB) estimates; coefficients from the cloud benchmarks of Amendment L (scaled by resources.speed_factor)."""
    c = cfg["estimates"]; T = float(cfg["T"]); f = float(cfg["resources"].get("speed_factor", 1.0)); k = u["kind"]
    if k == "QM": n = u["nx"] * u["ny"]; return f * c["qm_s_per_pt_step"] * n * T / u["dt"] / 3600, 0.3 + 40 * n * 16 / 2**30
    if k == "QS": n = math.prod(u["grid"]); return f * c["qs_s_per_pt_step"] * n * T / u["dt"] / 3600, 0.4 + c["qs_bytes_per_pt"] * n / 2**30
    if k == "GH":
        n = math.prod(u["grid"]); steps = float(u.get("T", T)) / gh_dt(cfg, u); return f * c["gh_s_per_pt_rhs"] * n * 4 * steps / 3600, 0.4 + c["gh_bytes_per_pt"] * n / 2**30
    if k == "PB": p = cfg["pb"]; return f * c["pb_s_per_traj_step"] * p["N"] * T / p["dt"] / 3600, 0.4 + p["N"] * 2.0e-6
    if k == "PF": p = cfg["pf"]; return f * c["pf_s_per_traj_au"] * p["N"] * T / 3600, 0.4 + p["N"] * 1.0e-6
    p = cfg["pq"]; m = 3 if k == "PQref" else 1; B = p["refine"] if k == "PQref" else p["B"]
    return f * m * c["pq_s_per_traj_au"] * 4 * B * sum(pf_times(cfg)) / 3600, 0.5 + c["pq_gb_per_traj"] * 4 * B


def gh_dt(cfg, u):
    """RK4 step: T / ceil(T / (safety * 2.83 / rho_bar)), rho_bar from the grid (GH4D.spectral_radius_bound, cached in the config)."""
    T = float(u.get("T", cfg["T"])); return T / math.ceil(T / (float(cfg["gh"]["safety"]) * 2.83 / float(u["rho_bar"])))


def _boxes(cfg):
    b = cfg["box"]; return (-b["x"], b["x"]), (-b["y"], b["y"]), (-b["Px"], b["Px"]), (-b["Py"], b["Py"])


# ---------------------------------------------------------------------------------------------------------------- checkpoints
def _ck_dir(out): d = Path(out) / "ckpt"; d.mkdir(parents=True, exist_ok=True); return d


def _retire(f):
    """Remove a superseded working-state file; where deletion is not permitted (e.g. a mounted folder), rename it instead."""
    try: f.unlink()
    except OSError:
        try: os.replace(f, f.with_name(f.name + ".superseded"))
        except OSError: pass


def _ck_save(out, uid, state, step, rec, key):
    """State file first (step in its name), then the sidecar naming it with its hash; the superseded state file is removed last.
    An interruption at any point leaves a sidecar whose file and hash agree, or a sidecar that fails verification (restart from 0)."""
    d = _ck_dir(out); a = d / f"{uid}.s{int(step):05d}.npy"; tmp = d / (a.name + ".tmp.npy"); np.save(tmp, state); os.replace(tmp, a)
    j = d / f"{uid}.ckpt.json"; old = json.loads(j.read_text()).get("file") if j.exists() else None
    atomic_json(j, {"uid": uid, "step": int(step), "rec": rec, "file": a.name, "state_sha256": sha(a), "shape": list(state.shape),
                    "dtype": np.dtype(state.dtype).str, "code_key": key, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    if old and old != a.name and (d / old).exists(): _retire(d / old)


def _ck_load(out, uid, key, shape, dtype):
    d = _ck_dir(out); j = d / f"{uid}.ckpt.json"
    if not j.exists(): return None
    m = json.loads(j.read_text()); a = d / str(m.get("file"))
    ok = (a.exists() and m.get("code_key") == key and m.get("state_sha256") == sha(a) and m.get("shape") == list(shape)
          and m.get("dtype") == np.dtype(dtype).str)
    if not ok:                                         # kept for the audit trail; the unit restarts from t = 0
        stamp = time.strftime("%Y%m%dT%H%M%S"); os.replace(j, j.with_name(j.name + f".bad{stamp}"))
        if a.exists(): os.replace(a, a.with_name(a.name + f".bad{stamp}"))
        return None
    return m["step"], m["rec"], np.load(a)


# ---------------------------------------------------------------------------------------------------------------- unit bodies
def _rec(out_rec, o, t):
    o = dict(o); o["t"] = t
    for k, v in o.items(): out_rec.setdefault(k, []).append(float(v))


def run_unit(cfg, u, out, key, log=print):
    from .g13ci_qm import run_qm
    from .g13ci_qcle import Grid4D, Strang4D, initial_field, observables as qobs
    from .g13ci_gh import GH4D
    from .g13ci_drivers import run_pb, run_pf_forward, run_pf_orbit
    p = params_from(cfg["model"]); T = float(cfg["T"]); n_out = int(cfg["n_out"]); w = int(cfg["resources"]["fft_workers"]); k = u["kind"]
    ck_s = 60.0 * float(cfg["resources"].get("checkpoint_minutes", 20)); t0 = time.time()
    if k == "QM":
        bx, by = u.get("box_x", cfg["qm"]["box_x"]), u.get("box_y", cfg["qm"]["box_y"]); B = _boxes(cfg)
        r = run_qm(p, (-bx, bx), u["nx"], (-by, by), u["ny"], u["dt"], T, n_out, workers=w, boxes=(B[0], B[2][1], B[1][1], B[3][1]))
        return {k_: np.asarray(v) for k_, v in r.items()}, {}
    if k in ("QS", "GH"):
        bx, by, bPx, bPy = _boxes(cfg); g = Grid4D(bx, u["grid"][0], by, u["grid"][1], bPx, u["grid"][2], bPy, u["grid"][3])
        if k == "QS":
            prop = Strang4D(p, g, u["dt"], w); n = int(round(T / u["dt"])); every = n // n_out; init = lambda: initial_field(g, p)
            adv = lambda s, m: prop.advance(s, m); obs = lambda s: qobs(p, g, s); shape, dtype = (4,) + g.shape, np.complex128; extra = {}
        else:
            T, n_out = float(u.get("T", T)), int(u.get("n_out", n_out))       # GH may stop earlier (Amendment A3 item 4)
            G = GH4D(p, g, workers=w); rb = G.spectral_radius_bound()
            if float(u["rho_bar"]) < rb * (1 - 1e-9): raise ValueError(f"registered rho_bar {u['rho_bar']} < generator bound {rb}: RK4 step unsafe")
            dt = gh_dt(cfg, u); n = int(round(T / dt)); every = n // n_out if n % n_out == 0 else None
            if every is None:                          # RK4 steps per save must be integral: round the step count up
                n = n_out * math.ceil(n / n_out); dt = T / n; every = n // n_out
            regs = (np.empty((G.M,) + g.shape), np.empty((G.M,) + g.shape), np.empty((G.M,) + g.shape))
            init = G.initial; adv = lambda s, m: G.rk4(s, dt, m, regs); obs = G.observables; shape, dtype = (G.M,) + g.shape, np.float64
            extra = {"dt": dt, "n_steps": n, "rho_bar_runtime": rb, "rho_bar_registered": float(u["rho_bar"])}
        rk = key + f"|{k}|{u['uid']}"; got = _ck_load(out, u["uid"], rk, shape, dtype)
        if got: s0, rec, state = got; log(f"    resume {u['uid']} at save {s0}/{n_out}")
        else: s0, rec, state = 0, {}, init(); _rec(rec, obs(state), 0.0)
        last = time.time()
        for s in range(s0, n_out):
            state = adv(state, every); _rec(rec, obs(state), (s + 1) * every * (T / n))
            if s + 1 < n_out and time.time() - last >= ck_s: _ck_save(out, u["uid"], state, s + 1, rec, rk); last = time.time()
        return {k_: np.asarray(v) for k_, v in rec.items()}, dict(extra, resumed_from_save=s0)
    g, seed = _seed(cfg, k, u["batch"]); tk = pf_times(cfg)
    if k == "PB": c = cfg["pb"]; return run_pb(p, c["N"], c["dt"], T, n_out, c["n_blocks"], g, seed), {"seed": seed}
    if k == "PF": return run_pf_forward(p, cfg["pf"]["N"], tk, g), {"seed": seed}
    if k == "PQ": return run_pf_orbit(p, cfg["pq"]["B"], tk, g, cfg["pq"]["h"]), {"seed": seed}
    return run_pf_orbit(p, cfg["pq"]["refine"], tk, g, cfg["pq"]["h"], refine=True), {"seed": seed}


def unit_main(argv=None):
    a = argparse.ArgumentParser(); a.add_argument("uid"); a.add_argument("--config", required=True); a.add_argument("--key", required=True)
    a = a.parse_args(argv); cfg = load_cfg(a.config); out = Path(__file__).resolve().parents[2] / cfg["out_dir"] / "units"; out.mkdir(parents=True, exist_ok=True)
    u = next(x for x in registry(cfg) if x["uid"] == a.uid); t0 = time.time()
    arrays, meta = run_unit(cfg, u, out, a.key)
    meta = dict(meta, uid=u["uid"], unit=u, code_key=a.key, wall_s=time.time() - t0, peak_rss_mb=peak_rss_mb(), platform=sys.platform)
    save_unit(out, u["uid"], arrays, meta)
    d = _ck_dir(out); js = d / f"{u['uid']}.ckpt.json"                 # the verified unit output supersedes its working checkpoint:
    if js.exists():                                                      # the sidecar is kept (.done); its state file is removed unless
        f = d / str(json.loads(js.read_text()).get("file"))              # resources.keep_checkpoints (failed or bad ones always stay)
        if f.exists():
            if cfg["resources"].get("keep_checkpoints", False): os.replace(f, f.with_name(f.name + ".done"))
            else: _retire(f)
        os.replace(js, js.with_name(js.name + ".done"))
    print(json.dumps({"uid": u["uid"], "wall_s": meta["wall_s"], "peak_rss_mb": meta["peak_rss_mb"]}))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "unit": unit_main(sys.argv[2:])
    else: raise SystemExit("usage: python -m reviewer_pipeline.g13ci unit UID --config CFG --key KEY")
