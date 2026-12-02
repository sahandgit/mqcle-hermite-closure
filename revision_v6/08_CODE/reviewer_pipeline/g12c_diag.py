"""G12-C diagnostic W1 (prepared for native Windows; NOT run on the VM beyond a smoke test).  Time-resolved CCT corrections at
P0 = 30 for t = 1300, 1400, ..., 2000 on the same 2,400 samples as G12-A stage D (paired seeds), to locate where the Im rho12
first-order error emerges.  Resumable units 13_PIPELINE_RESULTS/g12c/units/W1_b<b>.npz (hash-checked).
usage: python -m reviewer_pipeline.g12c_diag run [--first 0 --last 19] | report | smoke"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
from .models import Tully
from .cct import run_batch
from .tully import OBS, NAMES
from .g12a import draw, rng, P30T
from .util import save_unit, load_unit, atomic_json, TullyReference
ROOT = Path(__file__).resolve().parents[2]; TIMES = [1300.0 + 100.0 * k for k in range(8)]
def unit(out, b, smoke=False):
    uid = f"{'SMOKE' if smoke else 'W1'}_b{b}"
    if load_unit(out, uid) is not None: return f"{uid}: present"
    t0 = time.time(); x0, w = draw(30, rng("pilot" if b < 5 else "new", 30, P30T, b), 120); ts = [200.0, 300.0] if smoke else TIMES
    if smoke: x0, w = x0[:, :2], w[:2]
    r = run_batch(Tully(), OBS, x0, ts, 1.0); arr = {"w": w, "times": np.array(ts), "O": np.stack([r[t][0] for t in ts]), "dO": np.stack([r[t][1] for t in ts])}
    save_unit(out, uid, arr, {"uid": uid, "batch": b, "observables": NAMES, "seconds": round(time.time() - t0, 1), "platform": sys.platform}); return f"{uid}: done in {time.time() - t0:.0f} s"
def report(out, raw):
    U = [load_unit(out, f"W1_b{b}") for b in range(20)]; U = [u[1] for u in U if u]
    if not U: return {"error": "no W1 units"}
    w = np.concatenate([u["w"] for u in U]); dO = np.concatenate([u["dO"] for u in U], 2); ref = TullyReference(raw, 30); rows = {}
    for i, t in enumerate(U[0]["times"]):
        rows[f"{t:g}"] = {}
        for o in ("p2", "re_c12", "im_c12"):
            k = NAMES.index(o); x = w * dO[i, k]; m, se = float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size)); r0, sem = ref.pbme(o, float(t)); q = ref.qcle(o, float(t))
            rows[f"{t:g}"][o] = {"dO": m, "se": se, "ideal": q - r0, "cct_minus_qcle": r0 + m - q, "z": (r0 + m - q) / math.hypot(se, sem), "pbme_minus_qcle": r0 - q}
    rep = {"N": int(w.size), "rows": rows}; atomic_json(out.parent / "W1_report.json", rep); return rep
def main(argv=None):
    ap = argparse.ArgumentParser(prog="reviewer_pipeline.g12c_diag"); ap.add_argument("cmd", choices=("run", "report", "smoke"))
    ap.add_argument("--first", type=int, default=0); ap.add_argument("--last", type=int, default=19); a = ap.parse_args(argv)
    out = ROOT / "13_PIPELINE_RESULTS" / "g12c" / ("smoke" if a.cmd == "smoke" else "units"); out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "smoke": print(unit(out, 0, smoke=True)); return 0
    if a.cmd == "run":
        for b in range(a.first, a.last + 1): print(unit(out, b), flush=True)
        return 0
    rep = report(out, (ROOT.parent / "results" / "raw").resolve())
    if "error" in rep: print(rep["error"]); return 1
    print(f"W1 report (N = {rep['N']}); full JSON: 13_PIPELINE_RESULTS/g12c/W1_report.json")          # S20261116-05: no truncation
    print("     t  obs       dO          ideal       CCT-QCLE     z")
    for t, row in rep["rows"].items():
        for o, v in row.items(): print(f"{float(t):6.0f}  {o:8s} {v['dO']:+.4e} {v['ideal']:+.4e} {v['cct_minus_qcle']:+.4e} {v['z']:+6.2f}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
