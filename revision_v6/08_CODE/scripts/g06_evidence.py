#!/usr/bin/env python3
"""Run every G06 acceptance check and write g06_evidence.json; exit 1 if any check fails.

Usage: python 08_CODE/scripts/g06_evidence.py --out RUN_DIR --source-root D:/Paper_SNN_MQCLE
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
CODE = HERE.parents[1]
sys.path.insert(0, str(CODE))

from hgcp import g06_checks as C  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--source-root", required=True, help="root of the submitted repository (contains src/mqcle)")
    ap.add_argument("--skip-symbolic", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import numpy, scipy
    rec = {"gate": "V6-G06", "python": sys.version.split()[0], "numpy": numpy.__version__,
           "scipy": scipy.__version__, "platform": platform.platform(),
           "code_sha256": {str(p.relative_to(CODE)): sha(p) for p in sorted((CODE / "hgcp").glob("*.py"))},
           "source_sha256": {str(p.relative_to(Path(a.source_root))): sha(p) for p in
                             [Path(a.source_root) / "src/mqcle/hermite/operator.py",
                              Path(a.source_root) / "src/mqcle/hermite/frame.py",
                              Path(a.source_root) / "src/mqcle/constants.py"]},
           "checks": {}}
    plan = [("two_scale", C.check_two_scale, ()), ("skew", C.check_skew, ()),
            ("negative_control", C.check_negative_control, ()), ("consistency", C.check_consistency, ()),
            ("galerkin", C.check_galerkin, ()), ("chebyshev", C.check_chebyshev, ()),
            ("locality", C.check_locality, ()), ("trace", C.check_trace, ()),
            ("sector", C.check_sector, (a.source_root,)), ("noncommuting", C.check_noncommuting, ())]
    if not a.skip_symbolic:
        plan.insert(4, ("symbolic", C.check_symbolic, ()))
    ok = True
    for name, fn, args in plan:
        t0 = time.perf_counter()
        r = fn(*args)
        r["seconds"] = round(time.perf_counter() - t0, 3)
        rec["checks"][name] = r
        ok &= bool(r["pass"])
        print(f"{name:18s} pass={r['pass']}  ({r['seconds']} s)", flush=True)
    rec["all_pass"] = bool(ok)
    (out / "g06_evidence.json").write_text(json.dumps(rec, indent=2, default=float))
    print("ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
