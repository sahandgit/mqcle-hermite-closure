#!/usr/bin/env python3
"""Run G07 Test A checks and write g07_testA.json (exit 1 on failure)."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hgcp import g07_checks as C  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rec, ok = {}, True
for name, fn in (("transfer_identities", C.check_transfer_identities),
                 ("adapted_operators", C.check_adapted_operators),
                 ("periodic_patch_locality", C.check_periodic_patch_locality)):
    t0 = time.perf_counter()
    r = fn()
    r["seconds"] = round(time.perf_counter() - t0, 2)
    rec[name] = r
    ok &= bool(r["pass"])
    print(name, r["pass"], r["seconds"], flush=True)
rec["all_pass"] = bool(ok)
(out / "g07_testA.json").write_text(json.dumps(rec, indent=1, default=float))
sys.exit(0 if ok else 1)
