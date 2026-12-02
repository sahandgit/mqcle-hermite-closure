"""G13-DW orchestration (registration 02_ALGORITHMS/G13DW_REGISTRATION.md; sizes in Amendment L): unit registry, execution, cost and
memory models, analysis (gates C1-C3, decisions D1-D3).  Models DW (double well) and HO (harmonic control)."""
import hashlib, inspect, math, sys, time
from pathlib import Path
import numpy as np
from . import seeds, g13dw_drivers as D
from .g13dw_model import params_from, SRC, SCRIPTS
from .util import save_unit, load_unit, peak_rss_mb, choose_h
MODELS = ("DW", "HO"); KIND_ID = {"QM": 0, "QS": 1, "GH": 2, "PB": 3, "PF": 4, "PQ": 5, "PQref": 6}
OBS = ("p2", "re", "im", "up"); EPS = 0.005; Z95 = 1.959963984540054


def times_k(T): return [round(k * float(T) / 10, 9) for k in range(1, 11)]


def registry(cfg):
    ms, T, mp = int(cfg["master_seed"]), float(cfg["T"]), dict(cfg["model"]); U = []; tk = times_k(T); hq = choose_h(tk, float(cfg["pf"]["hmax"]))
    def add(uid, kind, mi, batch, rep=0, **kw):
        U.append(dict(uid=uid, kind=kind, model=MODELS[mi], model_params=mp, T=T, master_seed=ms, spawn_key=[3, mi, KIND_ID[kind], batch, rep], **kw))
    for mi, m in enumerate(MODELS):
        for b, (v, o) in enumerate(cfg["qm"]["variants"].items()):
            c = dict(cfg["qm"]["base"], **(o or {})); add(f"QM_{m}_{v}", "QM", mi, b, variant=v, R_factor=c["R_factor"], n_R=c["n_R"], dt=c["dt"], n_out=int(cfg["n_out"]))
        qsc = cfg.get(f"qs_{m}", cfg["qs"])                                # Amendment L: model-specific QCLE grids (HO is harmonic)
        for b, (v, o) in enumerate(qsc["variants"].items()):
            c = dict(qsc["base"], **(o or {})); add(f"QS_{m}_{v}", "QS", mi, b, variant=v, R_factor=c["R_factor"], P_half=c["P_half"], n_R=c["n_R"], n_P=c["n_P"],
                                                          dt=c["dt"], n_out=int(c.get("n_out", cfg["n_out"])))
        g = cfg["gh"]; add(f"GH_{m}", "GH", mi, 0, R_factor=g["R_factor"], P_half=g["P_half"], n_R=g["n_R"], n_P=g["n_P"], n_out=int(g["n_out"]), krylov_m=int(g["krylov_m"]),
                           tol=float(g["tol"]))
        for b in range(int(cfg["pb"]["units"])):
            add(f"PB_{m}_b{b:02d}", "PB", mi, b, N=int(cfg["pb"]["N_per_unit"]), dt=float(cfg["pb"]["dt"]), n_out=int(cfg["n_out"]), blocks=int(cfg["pb"]["blocks_per_unit"]))
        for b in range(int(cfg["pf"]["F_units"])): add(f"PF_{m}_b{b:02d}", "PF", mi, b, N=int(cfg["pf"]["F_N"]), times=tk)
        for b in range(int(cfg["pf"]["Q_units"])): add(f"PQ_{m}_b{b:03d}", "PQ", mi, b, B=int(cfg["pf"]["Q_draws"]), times=tk, h=hq)
        add(f"PQ_{m}_refine", "PQref", mi, 0, 100, B=int(cfg["pf"]["refine_draws"]), times=tk, h=hq)
    return U


def _gen(u): return seeds.generator(u["spawn_key"], u["master_seed"])


def src_hash():
    """Hash of the submitted solver code actually imported (../src/mqcle and scripts/07g)."""
    h = hashlib.sha256()
    rel = lambda f: str(f.relative_to(SRC.parent)).replace("\\", "/")                     # platform-independent order and names
    for f in sorted([*(SRC / "mqcle").rglob("*.py"), SCRIPTS / "07g_gh_coefficient_propagation.py"], key=rel):
        h.update(rel(f).encode()); h.update(f.read_bytes())
    return h.hexdigest()[:16]


def code_fingerprint():
    d = Path(__file__).parent; h = hashlib.sha256()
    for f in ("g13dw_model.py", "g13dw_drivers.py", "pf.py", "cct.py", "sensitivities.py", "trajectories.py", "mapping.py", "models.py", "util.py", "seeds.py"):
        h.update(f.encode()); h.update((d / f).read_bytes())
    h.update(inspect.getsource(run_unit).encode()); return h.hexdigest()[:16]


def run_unit(u, out):
    t0 = time.time(); p = params_from(u["model_params"], u["model"]); T = float(u["T"]); k = u["kind"]; L = float(u.get("R_factor", 2.5)) * p.a
    if k == "QM": arr = D.run_qm(p, (-L, L), u["n_R"], u["dt"], T, u["n_out"])
    elif k == "QS": arr = D.run_qs(p, (-L, L), u["n_R"], (-u["P_half"], u["P_half"]), u["n_P"], u["dt"], T, u["n_out"])
    elif k == "GH": arr = D.run_gh(p, (-L, L), u["n_R"], (-u["P_half"], u["P_half"]), u["n_P"], T, u["n_out"], u["krylov_m"], u["tol"], threads=1)
    elif k == "PB": arr = D.run_pb(p, u["N"], u["dt"], T, u["n_out"], u["blocks"], _gen(u), int(seeds.fingerprint(u["spawn_key"], u["master_seed"])[0] % 2 ** 31))
    elif k == "PF": arr = D.run_pf_forward(p, u["N"], u["times"], _gen(u))
    else: arr = D.run_pf_orbit(p, u["B"], u["times"], _gen(u), u["h"], refine=(k == "PQref"))
    fin = bool(all(np.isfinite(v).all() for v in arr.values()))
    meta = dict(u, finite=fin, code_fingerprint=code_fingerprint(), src_sha=src_hash(), rng=seeds.describe(u["spawn_key"], u["master_seed"]), platform=sys.platform,
                python=sys.version.split()[0], numpy=np.__version__, seconds=round(time.time() - t0, 2), peak_rss_mb=peak_rss_mb(), model_resolved=p.as_dict())
    save_unit(out, u["uid"], arr, meta)
    return {"uid": u["uid"], "status": "done" if fin else "nonfinite", "seconds": meta["seconds"], "peak_rss_mb": meta["peak_rss_mb"]}


# ------------------------------------------------------------------ cost and memory (VM measurements of S20261122-03, x1.3 safety)
def est_seconds(u):
    T, k = float(u["T"]), u["kind"]
    if k == "QM": return 1.3 * (2.0 + 1.2e-6 * u["n_R"] * T / u["dt"])
    if k == "QS": return 1.3 * (5.0 + 3.5e-7 * u["n_R"] * u["n_P"] * T / u["dt"])
    if k == "GH": return 1.3 * (10.0 + 6.5e-7 * u["n_R"] * u["n_P"] * (0.103 * u["n_P"] + 0.014 * u["n_R"]) * T)     # VM: 30 / 56 Arnoldi applications per a.u.
    if k == "PB": return 1.3 * 1.1e-6 * u["N"] * T / u["dt"]
    if k == "PF": return 1.3 * 6.5e-7 * u["N"] * T
    return (3.0 if k == "PQref" else 1.0) * 1.3 * 4 * u["B"] * (4.2e-5 * max(u["times"]) + 1.67e-4 * sum(u["times"]))


def unit_gb(u):
    k = u["kind"]
    if k == "QM": return 0.3
    if k == "QS": return 0.3 + 7 * u["n_R"] * u["n_P"] * 4 * 16 / 2 ** 30                    # VM: peak 1003 MB for a 128 MB field
    if k == "GH": return 0.4 + (u["krylov_m"] + 5) * 11 * u["n_R"] * u["n_P"] * 8 / 2 ** 30
    if k == "PB": return 0.3 + u["N"] * 96 * 8 / 2 ** 30
    if k == "PF": return 0.1 + u["N"] * 6 * 8 * 12 / 2 ** 30
    hh = u["h"] / (1.0 if k == "PQ" else 2.0); steps = int(round(max(u["times"]) / hh)) + 1
    return 0.1 + 1.3 * 0.388 * 4 * u["B"] * steps / (360 * 6001)
