"""REV4-CI-DENSE: denser output times for Fig. 7 (conical-intersection model) from the frozen G13 PF-PBME and PF-CCT orbit runs.

Same model, configuration, seeds (master_seed, kind, batch) and integrators as the registered G13 units PF_b00..09 (PF-PBME, N = 10^5
per batch) and PQ_b00..39 (PF-CCT quarter-turn orbits, B = 25 per batch, h = 1); only the list of output times differs.  Because the
trajectories do not depend on the output list (integer grid, h = 1), values at times shared with G13 must agree to round-off; this is
the acceptance test (run_check in rev4_ci_dense_analysis.py).  Outputs per unit: PF -> per-time mean and M2 over the batch;
PQ -> O and dO arrays (times, 3, 4B).  Usage: python rev4_ci_dense.py <out_dir> <n_proc>"""
import os, sys, json, time, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
CFG = "/home/claude/rev2dev/evidence_root/configs/g13ci_v1.yaml"
T_PF = [11.0 * j for j in range(1, 46)] + [440.0]          # 11 .. 495 (overlap 11 .. 330 and 440 with G13)
T_PQ = [11.0 * j for j in range(30, 46)]                   # 330 .. 495 (overlap 330 and 440 with G13)
T_PF = sorted(set(T_PF)); T_PQ = sorted(set(T_PQ))


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def unit(args):
    kind, b, out = args
    import yaml
    from reviewer_pipeline.g13ci_model import params_from
    from reviewer_pipeline.g13ci_drivers import run_pf_orbit, run_pf_forward
    from reviewer_pipeline import g13ci
    f = os.path.join(out, f"{kind}_b{b:02d}.npz")
    if os.path.exists(f): return f, 0.0
    cfg = yaml.safe_load(open(CFG)); p = params_from(cfg["model"]); g, seed = g13ci._seed(cfg, kind, b); t0 = time.time()
    if kind == "PF":
        r = run_pf_forward(p, cfg["pf"]["N"], T_PF, g); x = r["obs"]; m = x.mean(-1); M2 = ((x - m[..., None]) ** 2).sum(-1)
        np.savez(f + ".tmp.npz", t=np.array(T_PF), mean=m, M2=M2, n=x.shape[-1], seed=seed, s0_drift=r["s0_drift"])
    else:
        r = run_pf_orbit(p, cfg["pq"]["B"], T_PQ, g, cfg["pq"]["h"])
        np.savez(f + ".tmp.npz", t=np.array(T_PQ), O=r["O"], dO=r["dO"], th0=r["th0"], seed=seed)
    os.replace(f + ".tmp.npz", f); return f, time.time() - t0


if __name__ == "__main__":
    out, npr = sys.argv[1], int(sys.argv[2]); os.makedirs(out, exist_ok=True)
    code = {r: sha(os.path.join(HERE, "reviewer_pipeline", r)) for r in ("g13ci_drivers.py", "g13ci_model.py", "g13ci.py", "pf.py", "cct.py", "sensitivities.py", "trajectories.py")}
    json.dump({"script_sha256": sha(os.path.abspath(__file__)), "code_sha256": code, "config_sha256": sha(CFG), "T_PF": T_PF, "T_PQ": T_PQ,
               "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(os.path.join(out, "run_meta.json"), "w"), indent=1)
    jobs = [("PF", b, out) for b in range(10)] + [("PQ", b, out) for b in range(40)]
    from multiprocessing import Pool
    with Pool(npr) as pool:
        for f, dt in pool.imap_unordered(unit, jobs):
            print(time.strftime("%H:%M:%S"), os.path.basename(f), f"{dt:.0f} s", flush=True)
    print("DONE", flush=True)
