r"""G09-J Task 3, post-hoc supplementary diagnostic (Amendment 2): co-moving characteristic-adapted polar ranks.

Hypothesis declared before this run: the growth of the scaled-polar ranks with 1/eps seen in run
`S20261114-03_G09J_T3_adapted` is caused by the scalar-force translation phase e^{i t c.k} (the ring centre moves to
P = c t, off the polar origin).  Removing it (co-moving frame, c = 0) should make the polar ranks eps-independent within
+-20 % over eps in {1/4, 1/8, 1/16, 1/32}.  The Cartesian ranks are translation invariant (the phase is separable), which
is checked on the same states (c = 0 against c = TILT on the FFT grid).  Not part of gate G-T3 or of the decision rules.
Usage: g09j_T3_comoving.py RUN_DIR
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from hgcp.g09j_rank import T_END, adapted_polar, analyse, family, grid_for, initial_hat, propagate, regime, to_P  # noqa: E402


def main():
    run = Path(sys.argv[1])
    run.mkdir(parents=True, exist_ok=True)
    out = {"spec": "G09-J Task 3 post-hoc co-moving diagnostic (Amendment 2)", "host": platform.node(),
           "numpy": np.__version__, "polar": [], "cartesian": [], "complete": False}
    path = run / "g09j_T3_comoving.json"
    b, F, c = regime("NC")
    zero = np.zeros(2)
    for eps in (0.25, 0.125, 0.0625, 0.03125):
        fam = family("gauss", eps)
        for label, cc in (("lab", c), ("comoving", zero)):
            t0 = time.perf_counter()
            rec = adapted_polar(b, F, cc, fam, T_END)
            rec.update({"eps": eps, "frame": label, "elapsed_s": time.perf_counter() - t0})
            out["polar"].append(rec)
            path.write_text(json.dumps(out))
            print("polar", eps, label, rec["rank_hosvd"], flush=True)
    for eps in (0.25, 0.0625):
        fam = family("gauss", eps)
        N, L = grid_for(fam)
        fh = initial_hat(fam, N, L)
        for label, cc in (("lab", c), ("comoving", zero)):
            uh = propagate(b, F, cc, fh, fam["w"], T_END, N, L)
            u = np.ascontiguousarray(to_P(uh, N, L).real)
            rec = analyse(u, uh, N, L)
            rec.pop("spectra_log10")
            rec.update({"eps": eps, "frame": label, "N": N, "L": L})
            out["cartesian"].append(rec)
            path.write_text(json.dumps(out))
            print("cartesian", eps, label, rec["rank_hosvd"], flush=True)
    out["complete"] = True
    path.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
