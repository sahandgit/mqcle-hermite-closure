#!/usr/bin/env python3
"""G07 diagnostic A: per-leaf error distribution of a saved adaptive state and spectral tail of the data.

    python3 g07_local_error.py --run-json RUN.json --state FINAL.npz --out OUT.json

e_dyn,K = ||U_K - (Pi u)_K|| (exact: Pi u is the closed-form projection of the exact Fourier solution);
e_proj,K is the LOWER BOUND ||Pi_{p+4} u - Pi_p u||_K (nested projections on the same leaf).
Leaves are classed by (level, p), by hanging-face adjacency (h- or p-nonconforming face) and by the
G07 marking region (distance to the significant set: core <= r_buf, band <= r_buf2, outer).
The spectral tail is the fraction of initial energy with |k| > k_c in the reference data.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hgcp.adaptive import dist_to_set  # noqa: E402
from hgcp.dg import DGSpace  # noqa: E402
from hgcp.g07_experiment import Reference, bump, gaussian  # noqa: E402
from hgcp.mesh import Leaf, QuadMesh  # noqa: E402


def load_state(fn):
    Z = np.load(fn)
    box = tuple(float(x) for x in Z["box"])
    mesh = QuadMesh(box, tuple(int(x) for x in Z["base"]), [Leaf(*map(int, r)) for r in Z["leaves"]],
                    (True, True), int(Z["max_level"]))
    return mesh, Z["U"], float(Z["t"])


def leaf_sums(space, X):
    """sum of squares per leaf of X (ncomp, ndof)."""
    sq = np.sum(np.atleast_2d(X) ** 2, axis=0)
    return np.add.reduceat(sq, space.offsets[:-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-json", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = json.loads(pathlib.Path(a.run_json).read_text())
    args = R["args"]
    prof = {"bump": bump, "gauss": gaussian}[args["profile"]]
    mesh, U, t = load_state(a.state)
    space = DGSpace(mesh)
    ref = Reference(mesh.box, args["nref"], prof, R["center"], R["weights"], R["F"], R["scalar_gradient"])
    Ut = ref.at(t)
    n2 = ref.norm2(Ut)
    c, _ = ref.project(space, Ut)
    rich = DGSpace(mesh.with_degrees(lambda lf, b: lf.p + 4))
    cr, _ = ref.project(rich, Ut)
    ed2 = leaf_sums(space, U - c)
    ep2 = np.maximum(leaf_sums(rich, cr) - leaf_sums(space, c), 0.0)
    g = space.geo
    lev, p = g["level"], g["p"]
    hang_h = np.zeros(space.ncell, bool)
    hang_p = np.zeros(space.ncell, bool)
    for f in mesh.faces():
        if f.plus >= 0:
            if lev[f.minus] != lev[f.plus]:
                hang_h[[f.minus, f.plus]] = True
            if p[f.minus] != p[f.plus]:
                hang_p[[f.minus, f.plus]] = True
    E = leaf_sums(space, U)
    S = np.nonzero(E >= args["sig"] * E.sum())[0]
    d = dist_to_set(space, S)
    region = np.where(d <= args["rbuf"], "core", np.where(d <= args["rbuf2"], "band", "outer"))
    area = g["hx"] * g["hy"]

    def frac(mask):
        return {"leaves": int(mask.sum()), "e_dyn2_frac": float(ed2[mask].sum() / ed2.sum()),
                "e_proj2_frac": float(ep2[mask].sum() / max(ep2.sum(), 1e-300)),
                "energy_frac": float(E[mask].sum() / E.sum())}
    classes = {}
    for L in np.unique(lev):
        for q in np.unique(p):
            m = (lev == L) & (p == q)
            if m.any():
                classes[f"level{L}_p{q}"] = frac(m)
    classes["hanging_h"] = frac(hang_h)
    classes["hanging_p_only"] = frac(hang_p & ~hang_h)
    classes["conforming"] = frac(~hang_h & ~hang_p)
    for r in ("core", "band", "outer"):
        classes["region_" + r] = frac(region == r)
    dens = ed2 / area
    top = np.argsort(ed2)[::-1][:10]
    xs = np.fft.fftfreq(ref.N, d=ref.dx) * 2 * np.pi
    KX, KY = np.meshgrid(xs, xs, indexing="ij")
    kk = np.sqrt(KX ** 2 + KY ** 2)
    P0 = np.sum(np.abs(ref.U0) ** 2, axis=0)
    tails = {f"k>{kc}": float(P0[kk > kc].sum() / P0.sum()) for kc in (4, 8, 16, 32, 64)}
    res = {"state": a.state, "t": t, "profile": args["profile"], "Lmax": args["Lmax"],
           "e_dyn_rel": float(np.sqrt(ed2.sum() / n2)), "e_proj_lower_rel": float(np.sqrt(ep2.sum() / n2)),
           "classes": classes,
           "dyn_density_quantiles": {q: float(np.quantile(dens, q)) for q in (0.5, 0.9, 0.99, 1.0)},
           "top10": [{"leaf": int(k), "level": int(lev[k]), "p": int(p[k]), "hanging_h": bool(hang_h[k]),
                      "region": str(region[k]), "xc": float(g["xc"][k]), "yc": float(g["yc"][k]),
                      "e_dyn2_frac": float(ed2[k] / ed2.sum())} for k in top],
           "initial_spectral_tail_energy_frac": tails}
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("profile", "Lmax", "e_dyn_rel", "e_proj_lower_rel")}))


if __name__ == "__main__":
    main()
