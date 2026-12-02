"""REV4-CI-DENSE, part 2: the conditional-line PF-CCT estimator of Amendment A6 (clcct.py, frozen) at the additional times
T = 418, 440, 462, 484 for Fig. 7.  Units CL_b00..CL_b05 of the registered A6 design (master_seed 20261122, kind_id 7, 4 draws x 4
quarter-turn phases each, nv = 60, rho = 2.0, the A6 outlier rule); only the time list differs (440 is repeated as a check against
the registered A6 units).  One JSON per line.  Usage: python rev4_ci_cond.py <out_dir> <n_proc>"""
import os, sys, json, time, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
CFG = "/home/claude/rev2dev/evidence_root/configs/g13ci_v1.yaml"
T = [418.0, 440.0, 462.0, 484.0]; UNITS = range(6); NV, RHO, KIND = 60, 2.0, 7


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def line(args):
    b, i, k, out = args
    f = os.path.join(out, f"CL_b{b:02d}_d{i:02d}_k{k}.json")
    if os.path.exists(f): return f, 0.0
    import yaml
    from reviewer_pipeline.g13ci_model import params_from
    from reviewer_pipeline import clcct
    cfg = yaml.safe_load(open(CFG)); p = params_from(cfg["model"]); L = clcct.Line(p)
    Ys, seed = clcct.draw_Y(p, cfg["master_seed"], KIND, b, 4); Y = Ys[i]; Yk = (Y[0], Y[1], Y[2], Y[3] + 0.5 * np.pi * k)
    t0 = time.time(); d = clcct.line_with_outlier_rule(L, Yk, NV, RHO, T); d.update(unit=b, draw=i, phase=k, seed=seed, T=T)
    json.dump(d, open(f + ".tmp", "w")); os.replace(f + ".tmp", f); return f, time.time() - t0


if __name__ == "__main__":
    out, npr = sys.argv[1], int(sys.argv[2]); os.makedirs(out, exist_ok=True)
    code = {r: sha(os.path.join(HERE, "reviewer_pipeline", r)) for r in ("clcct.py", "g13ci_drivers.py", "g13ci_model.py", "pf.py", "cct.py", "sensitivities.py", "trajectories.py")}
    json.dump({"script_sha256": sha(os.path.abspath(__file__)), "code_sha256": code, "config_sha256": sha(CFG), "T": T, "units": list(UNITS),
               "nv": NV, "rho": RHO, "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(os.path.join(out, "run_meta.json"), "w"), indent=1)
    jobs = [(b, i, k, out) for b in UNITS for i in range(4) for k in range(4)]
    from multiprocessing import Pool
    with Pool(npr) as pool:
        for f, dt in pool.imap_unordered(line, jobs):
            print(time.strftime("%H:%M:%S"), os.path.basename(f), f"{dt:.0f} s", flush=True)
    print("DONE", flush=True)
