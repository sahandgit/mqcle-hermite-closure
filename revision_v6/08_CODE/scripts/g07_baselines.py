#!/usr/bin/env python3
r"""G07 baselines on the same torus problem: uniform DG (fixed mesh) and central differences.

uniform DG: uniform level L, degree p over the whole periodic box; Chebyshev over the
            full interval in `nsteps` equal steps (1 = one large step); error vs the exact
            torus solution by L2 projection (Pythagoras) at t = T.
CD:         periodic central differences (the V6 prototype stencil generalized to
            G_j = a_j I + A_j), certified Lambda = sum_j ||G_j||_2 / dx, one Chebyshev step;
            error = discrete L2 distance to the exact solution at the grid points (the exact
            trigonometric reference evaluated by spectral zero-padding / subsampling).
Resource guard as in g07_run.py.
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

from hgcp.chebyshev import cheb_expm_skew, choose_degree  # noqa: E402
from hgcp.dg import DGSpace, ForceOperator, pauli_force_matrices  # noqa: E402
from hgcp.g07_experiment import Reference, bump, edge_energy, errors_vs_reference, gaussian  # noqa: E402
from hgcp.mesh import QuadMesh  # noqa: E402


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def cd_apply(U, G, dx):
    """sum_j G_j D_j U with periodic central differences, U shape (4, N, N)."""
    out = np.zeros_like(U)
    for ax, Gj in ((1, G[0]), (2, G[1])):
        D = (np.roll(U, -1, axis=ax) - np.roll(U, 1, axis=ax)) / (2 * dx)
        out += np.einsum("ab,bxy->axy", Gj, D, optimize=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--kind", choices=["uniform", "cd"], required=True)
    ap.add_argument("--profile", choices=["bump", "gauss"], default="bump")
    ap.add_argument("--scalar", default="1.5,-1.0")
    ap.add_argument("--weights", default="1.0,0.4,-0.3,0.2")
    ap.add_argument("--center", default="0.75,-0.5")
    ap.add_argument("--box", type=float, default=6.0)
    ap.add_argument("--root", type=float, default=1.0)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--p", type=int, default=4)
    ap.add_argument("--nsteps", type=int, default=1)
    ap.add_argument("--N", type=int, default=512)
    ap.add_argument("--nref", type=int, default=512)
    ap.add_argument("--cheb-tol", type=float, default=1e-12)
    ap.add_argument("--max-seconds", type=float, default=120.0)
    ap.add_argument("--max-rss-mb", type=float, default=2048.0)
    a = ap.parse_args()
    t0 = time.perf_counter()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    F = np.array([[0.0, 0.8], [0.0, 0.0], [1.0, 0.0]])
    g = np.array([float(x) for x in a.scalar.split(",")])
    w = [float(x) for x in a.weights.split(",")]
    c0 = tuple(float(x) for x in a.center.split(","))
    box = (-a.box, a.box, -a.box, a.box)
    prof = (lambda X, Y: bump(X, Y, 0.35, 1.0)) if a.profile == "bump" else (lambda X, Y: gaussian(X, Y, 0.3))
    ref = Reference(box, a.nref, prof, c0, w, F, g)
    G = pauli_force_matrices(F, g)
    res = {"tag": a.tag, "args": vars(a), "status": "RUNNING"}
    if a.kind == "uniform":
        nroot = int(round(2 * a.box / a.root))
        m = QuadMesh.uniform(box, (nroot, nroot), a.level, p=a.p, periodic=(True, True))
        s = DGSpace(m)
        ta = time.perf_counter()
        S = s.assemble_cached()
        t_asm = time.perf_counter() - ta
        op = ForceOperator.on_space(s, S, G)
        lam = op.certified_lambda()
        U, _ = ref.project(s, ref.U0)
        tau = a.T / a.nsteps
        z = tau * lam
        mdeg, tail = choose_degree(z, a.cheb_tol)
        tc = time.perf_counter()
        aborted = None
        for k in range(a.nsteps):
            U = cheb_expm_skew(lambda V: op.apply(V) / lam, U, z, mdeg, trace_exact=True)
            if time.perf_counter() - t0 > a.max_seconds or rss_mb() > a.max_rss_mb:
                aborted = {"step": k + 1, "elapsed_s": time.perf_counter() - t0, "rss_mb": rss_mb()}
                break
        t_cheb = time.perf_counter() - tc
        if not aborted:
            e = errors_vs_reference(s, U, ref, a.T)
            res.update({"error": e, "edge_energy_fraction": edge_energy(s, U, a.root)})
        res.update({"ndof": s.ndof, "leaves": s.ncell, "Lambda": lam, "z": z, "cheb_degree": mdeg,
                    "tail": tail, "applies": mdeg * a.nsteps, "nnz": int(S[0].nnz + S[1].nnz),
                    "t_assemble_s": t_asm, "t_cheb_s": t_cheb, "aborted": aborted,
                    "coeffs_sha_stub": float(np.sum(U[:, ::97]))})
        if not aborted:
            np.save(out / f"uniform_{a.tag}_U.npy", U)
    else:
        N = a.N
        L = 2 * a.box
        dx = L / N
        x = box[0] + dx * np.arange(N)
        # exact reference at the CD grid points (trig polynomial of the reference)
        Uh0 = ref.U0
        UhT = ref.at(a.T)

        def on_grid(Uh):
            Nr = ref.N
            if N >= Nr:
                pad = np.zeros((4, N, N), dtype=complex)
                h = Nr // 2
                idx = np.r_[0:h, N - h:N]
                src = np.r_[0:h, Nr - h:Nr]
                pad[:, idx[:, None], idx[None, :]] = Uh[:, src[:, None], src[None, :]]
                return np.real(np.fft.ifft2(pad, axes=(1, 2))) * (N * N) / (Nr * Nr)
            step = Nr // N
            full = np.real(np.fft.ifft2(Uh, axes=(1, 2)))
            return full[:, ::step, ::step]

        U = on_grid(Uh0)
        ex = on_grid(UhT)
        lam = float(sum(np.linalg.norm(Gj, 2) for Gj in G) / dx)
        z = a.T * lam
        mdeg, tail = choose_degree(z, a.cheb_tol)
        tc = time.perf_counter()
        count = [0]

        def X(V):
            count[0] += 1
            if count[0] % 20 == 0 and (time.perf_counter() - t0 > a.max_seconds or rss_mb() > a.max_rss_mb):
                raise TimeoutError
            return cd_apply(V, G, dx) / lam
        aborted = None
        try:
            W = cheb_expm_skew(X, U, z, mdeg, trace_exact=True)
            err = float(np.sqrt(np.sum((W - ex) ** 2)) / np.sqrt(np.sum(ex ** 2)))
            res["error"] = {"e_tot_discrete": err}
        except TimeoutError:
            aborted = {"applies_done": count[0], "elapsed_s": time.perf_counter() - t0, "rss_mb": rss_mb()}
        res.update({"N": N, "dx": dx, "ndof": 4 * N * N, "Lambda": lam, "z": z, "cheb_degree": mdeg,
                    "tail": tail, "applies": count[0], "t_cheb_s": time.perf_counter() - tc, "aborted": aborted})
    res["wall_s"] = time.perf_counter() - t0
    res["peak_rss_mb"] = rss_mb()
    res["status"] = "ABORTED_RESOURCE_LIMIT" if res.get("aborted") else "DONE"
    fn = out / f"g07_baseline_{a.tag}.json"
    fn.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("tag", "status", "wall_s", "peak_rss_mb")}), res.get("error"))
    return 3 if res.get("aborted") else 0


if __name__ == "__main__":
    sys.exit(main())
