#!/usr/bin/env python3
r"""G07 experiment runner: adaptive h/p DG force-only propagation vs the exact torus solution.

Writes <out>/g07_<tag>.json with the per-step error ledger, checkpoint errors against
the exact continuum Fourier solution, timings and peak memory.  Resource guard:
aborts (exit 3) if the elapsed time exceeds --max-seconds or peak RSS exceeds --max-rss-mb.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))

from hgcp.adaptive import AdaptConfig, AdaptivePropagator, dist_to_set, leaf_energies  # noqa: E402
from hgcp.dg import pauli_force_matrices  # noqa: E402
from hgcp.g07_experiment import (Reference, bump, edge_energy, errors_vs_reference,  # noqa: E402
                                 gaussian, initial_mesh)
from hgcp.transfer import leaf_integrals  # noqa: E402

FORCES = {
    "ci": (np.array([[0.0, 0.8], [0.0, 0.0], [1.0, 0.0]]), None),
}


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--profile", choices=["bump", "gauss"], default="bump")
    ap.add_argument("--force", choices=["ci", "generic"], default="ci")
    ap.add_argument("--scalar", default="1.5,-1.0", help="scalar force gradient a = grad V_b")
    ap.add_argument("--weights", default="1.0,0.4,-0.3,0.2", help="Pauli weights (u0,ux,uy,uz) of the profile")
    ap.add_argument("--center", default="0.75,-0.5")
    ap.add_argument("--box", type=float, default=6.0, help="half-width of the periodic box")
    ap.add_argument("--root", type=float, default=1.0, help="root cell size")
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--Lmin", type=int, default=0)
    ap.add_argument("--Lmax", type=int, default=2)
    ap.add_argument("--plo", type=int, default=2)
    ap.add_argument("--phi", type=int, default=4)
    ap.add_argument("--sig", type=float, default=1e-8)
    ap.add_argument("--rbuf", type=float, default=0.4)
    ap.add_argument("--rbuf2", type=float, default=0.8)
    ap.add_argument("--off", type=float, default=1e-22)
    ap.add_argument("--eps-proj", type=float, default=1e-5)
    ap.add_argument("--eps-deact", type=float, default=1e-6)
    ap.add_argument("--eps-int", type=float, default=1e-9)
    ap.add_argument("--cheb-tol", type=float, default=1e-12)
    ap.add_argument("--no-trace-exact", action="store_true")
    ap.add_argument("--est-every", type=int, default=0)
    ap.add_argument("--est-allow", type=float, default=None)
    ap.add_argument("--verify-every", type=int, default=0)
    ap.add_argument("--adapt-every", type=int, default=1)
    ap.add_argument("--checkpoints", default="10,20,30,40,50")
    ap.add_argument("--nref", type=int, default=512)
    ap.add_argument("--sector-root", default=None)
    ap.add_argument("--analysis-steps", default="", help="steps at which to run the Test E local error analysis")
    ap.add_argument("--closed", action="store_true", help="closed (zero-exterior) box instead of a torus")
    ap.add_argument("--stop-bdry-tol", type=float, default=1e-10,
                    help="closed box: stop when the boundary certificate exceeds tol * ||v||")
    ap.add_argument("--max-seconds", type=float, default=120.0)
    ap.add_argument("--max-rss-mb", type=float, default=2048.0)
    a = ap.parse_args()
    t_start = time.perf_counter()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261112)
    if a.force == "generic":
        F = rng.normal(size=(3, 2))
    else:
        F = FORCES["ci"][0]
    g = np.array([float(x) for x in a.scalar.split(",")])
    w = [float(x) for x in a.weights.split(",")]
    c0 = tuple(float(x) for x in a.center.split(","))
    box = (-a.box, a.box, -a.box, a.box)
    nroot = int(round(2 * a.box / a.root))
    base = (nroot, nroot)
    prof = (lambda X, Y: bump(X, Y, 0.35, 1.0)) if a.profile == "bump" else (lambda X, Y: gaussian(X, Y, 0.3))
    cfg = AdaptConfig(L_min=a.Lmin, L_max=a.Lmax, p_lo=a.plo, p_hi=a.phi, sig_frac=a.sig, r_buf=a.rbuf,
                      r_buf2=a.rbuf2, off_frac=a.off, eps_proj=a.eps_proj, eps_deact=a.eps_deact,
                      eps_integral=a.eps_int, cheb_tol=a.cheb_tol, trace_exact=not a.no_trace_exact,
                      estimator_every=a.est_every, est_allowance=a.est_allow, verify_every=a.verify_every,
                      adapt_every=a.adapt_every)
    ref = Reference(box, a.nref, prof, c0, w, F, g)
    ref_half = Reference(box, a.nref // 2, prof, c0, w, F, g)
    mesh0, space0, U0, its = initial_mesh(box, base, 12, cfg, ref, dist_to_set, periodic=not a.closed)
    sector = GH = None
    if a.sector_root:
        from hgcp.hermite_lift import PhysicalSector
        sector = PhysicalSector(a.sector_root)
        GH = sector.G_H(F, g, None, "traceless").real
    G = pauli_force_matrices(F, g)
    prop = AdaptivePropagator(mesh0, U0, G, a.tau, a.T, cfg, GH=GH, sector=sector)
    e0 = errors_vs_reference(space0, U0, ref, 0.0)
    nsteps = int(round(a.T / a.tau))
    cps = sorted(set(int(x) for x in a.checkpoints.split(",") if x and int(x) <= nsteps) | {nsteps})
    res = {"tag": a.tag, "args": vars(a), "F": F.tolist(), "scalar_gradient": g.tolist(), "weights": w,
           "center": c0, "initial_mesh": {"leaves": space0.ncell, "ndof": space0.ndof, "iterations": its},
           "initial_error": e0, "ref_N": a.nref, "checkpoints": [], "ledger": [], "status": "RUNNING"}
    I0 = leaf_integrals(space0, U0).sum(axis=1)
    res["integral_initial"] = I0.tolist()
    res["norm_initial"] = float(np.linalg.norm(U0))
    aborted = None
    stopped = None
    an_steps = {int(x) for x in a.analysis_steps.split(",") if x}
    res["analysis"] = []
    from hgcp.g07_experiment import local_error_analysis

    def make_hook(n):
        def hook(space, v, Unew, rec):
            t0 = time.perf_counter()
            r = local_error_analysis(space, v, Unew, G, a.tau)
            # same discrepancy measured on the projected EXACT solution at t_n (verification only):
            # isolates the consistency part from the scheme's own non-smooth error components
            cex, _ = ref.project(space, ref.at(prop.t))
            from hgcp.g07_experiment import local_error_analysis as lea
            from hgcp.chebyshev import cheb_expm_skew, choose_degree
            from hgcp.dg import ForceOperator
            S = space.assemble_cached()
            op = ForceOperator.on_space(space, S, G)
            lam = op.certified_lambda()
            z = a.tau * lam
            mdeg, _ = choose_degree(z, 1e-13)
            Wex = cheb_expm_skew(lambda X: op.apply(X) / lam, cex, z, mdeg, trace_exact=True)
            r2 = lea(space, cex, Wex, G, a.tau)
            r["on_exact_projection"] = {"actual_one_step": r2["actual_one_step"],
                                        "estimate_one_step": r2["estimate_one_step"],
                                        "effectivity": r2["effectivity"]}
            r["n"] = n
            r["seconds"] = time.perf_counter() - t0
            res["analysis"].append(r)
            print(f"  analysis step {n}: actual {r['actual_one_step']:.3e} estimate {r['estimate_one_step']:.3e} "
                  f"eff {r['effectivity']:.3f}", flush=True)
        return hook

    for n in range(1, nsteps + 1):
        rec = prop.step(hook=make_hook(n) if n in an_steps else None)
        if a.closed:
            vn = rec["norm_after_adapt"]
            if not (rec.get("eta_bdry_bound", np.inf) <= a.stop_bdry_tol * vn):
                stopped = {"step": n, "boundary_hops": rec.get("boundary_hops"),
                           "eta_bdry_bound": rec.get("eta_bdry_bound"),
                           "trace_change_this_step": float(rec["integral_post"][0] - rec["integral_after_adapt"][0])}
        res["ledger"].append({k: v for k, v in rec.items()})
        if n in cps:
            e = errors_vs_reference(prop.space, prop.U, ref, prop.t)
            eh = errors_vs_reference(prop.space, prop.U, ref_half, prop.t)
            e["ref_halfN_change_in_e_tot"] = abs(eh["e_tot"] - e["e_tot"])
            e["n"] = n
            e["edge_energy_fraction"] = edge_energy(prop.space, prop.U, a.root)
            e["leaves"] = prop.space.ncell
            e["ndof"] = prop.space.ndof
            res["checkpoints"].append(e)
            print(f"step {n:3d} t={prop.t:.3f} leaves {prop.space.ncell} ndof {prop.space.ndof} "
                  f"e_tot {e['e_tot']:.3e} (dyn {e['e_dyn']:.2e} proj {e['e_proj']:.2e}) "
                  f"cum cheb {prop.cum['cheb']:.1e} proj {prop.cum['proj']:.1e} deact {prop.cum['deact']:.1e} "
                  f"t {time.perf_counter() - t_start:.1f}s rss {rss_mb():.0f}MB", flush=True)
        el = time.perf_counter() - t_start
        if el > a.max_seconds or rss_mb() > a.max_rss_mb:
            aborted = {"step": n, "elapsed_s": el, "rss_mb": rss_mb()}
            break
        if stopped:
            break
    res["status"] = ("ABORTED_RESOURCE_LIMIT" if aborted else
                     ("STOPPED_BOUNDARY_CONTACT" if stopped else "DONE"))
    res["stopped"] = stopped
    res["aborted"] = aborted
    res["applies_total"] = prop.applies
    res["wall_s"] = time.perf_counter() - t_start
    res["peak_rss_mb"] = rss_mb()
    res["cumulative"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in prop.cum.items()}
    leaves = np.array([(lf.level, lf.i, lf.j, lf.p) for lf in prop.space.mesh.leaves], dtype=np.int64)
    np.savez_compressed(out / f"g07_{a.tag}_final.npz", leaves=leaves, U=prop.U, t=prop.t,
                        box=np.array(box), base=np.array(base), max_level=prop.space.mesh.max_level)
    fn = out / f"g07_{a.tag}.json"
    fn.write_text(json.dumps(res, indent=1, default=float))
    print("written", fn, res["status"], f"{res['wall_s']:.1f}s", f"{res['peak_rss_mb']:.0f}MB")
    return 3 if aborted else 0


if __name__ == "__main__":
    sys.exit(main())
