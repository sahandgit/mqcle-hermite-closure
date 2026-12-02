"""G12-A smoke test (S20261116-03) for native Windows: recompute a small CCT unit and a forward-jet/adjoint pair and compare
with the VM reference configs/g12a_smoke_reference.json.  usage: python -m reviewer_pipeline.g12a_smoke [--make-reference]
Exit 0 = PASS, 1 = FAIL.  Writes 13_PIPELINE_RESULTS/g12a/smoke_<platform>.json.  Does not touch any pipeline unit."""
import json, sys, time, platform
from pathlib import Path
import numpy as np
from .models import Tully
from .cct import run_batch
from .tully import OBS
from .g12a import draw, rng, gl_nodes, P30T
from .g12a_fwdjet import TullyG, check_adapter
ROOT = Path(__file__).resolve().parents[2]; REF = ROOT / "configs" / "g12a_smoke_reference.json"
def compute():
    x0, w = draw(30, rng("pilot", 30, P30T, 0), 120); x0 = x0[:, :4]; t0 = time.time()
    O, dO = run_batch(Tully(), OBS, x0, [1000.0], 1.0)[1000.0]
    from hgcp.g09p_cct import run_cct_general
    r, _ = run_cct_general(TullyG(), x0[:, 3:4].copy(), [1000.0], 1.0, hmax=25.0, ngl=12, obs=[("Sz", "1"), ("Sx", "1"), ("Sy", "1"), ("psi0", "1")])
    Sz, Sx, Sy, ps = r[1000.0]["dO"]; fj = np.stack([0.5 * ps - 0.5 * Sz, 0.5 * Sx, -0.5 * Sy])[:, 0]
    a = run_batch(Tully(), OBS, x0[:, 3:4], [1000.0], 1.0, nodes=gl_nodes(1000.0))[1000.0][1][:3, 0]
    return {"w": w[:4].tolist(), "O": O.tolist(), "dO": dO.tolist(), "fj_dO": fj.tolist(), "adjGL_dO": a.tolist(), "c1": check_adapter(200), "seconds": round(time.time() - t0, 2)}
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv; c = compute(); env = {"platform": sys.platform, "python": platform.python_version(), "numpy": np.__version__}
    if "--make-reference" in argv:
        REF.write_text(json.dumps(dict(c, environment=env, note="VM reference, S20261116-03"), indent=1) + "\n"); print("reference written", REF); return 0
    R = json.loads(REF.read_text()); dev = {k: float(np.max(np.abs(np.array(c[k]) - np.array(R[k])))) for k in ("w", "O", "dO", "fj_dO", "adjGL_dO")}
    fa = float(np.max(np.abs(np.array(c["fj_dO"]) - np.array(c["adjGL_dO"])))); ok = max(dev.values()) <= 1e-9 and max(c["c1"].values()) <= 1e-12 and fa <= 1e-6
    rep = {"status": "PASS" if ok else "FAIL", "max_abs_dev_vs_reference": dev, "c1_max_rel": c["c1"], "fj_minus_adjGL": fa, "environment": env, "reference_environment": R.get("environment"), "seconds": c["seconds"]}
    out = ROOT / "13_PIPELINE_RESULTS" / "g12a"; out.mkdir(parents=True, exist_ok=True); (out / f"smoke_{sys.platform}.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(f"G12-A smoke test {rep['status']}: max deviation from VM reference {max(dev.values()):.2e}; forward-jet vs adjoint {fa:.2e}; C1 {max(c['c1'].values()):.1e}")
    return 0 if ok else 1
if __name__ == "__main__":
    raise SystemExit(main())
