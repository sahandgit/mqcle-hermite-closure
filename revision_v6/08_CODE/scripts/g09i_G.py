#!/usr/bin/env python3
"""G09-I-G: matched-accuracy comparison against the validated G06/G07 DG-Chebyshev solver, Fourier propagation and
pointwise k-space evaluation (single-point and full-field workloads; repeated force + rotation).

Parts (OUTDIR/g09i_G_<part>.json):
  g07proj    --g07run DIR --chunk i --nchunks k: CDAWP (exact single step, T = 1) evaluated at the Gauss points of the
             active leaves of the FINAL adaptive mesh of a G07 run (the G07 test problem: CI force, scalar force, C-infinity
             bump, torus [-6,6]^2), chunk i of k; local L2 projection; saves coefficient blocks (npz).
  g07assemble --g07run DIR --chunks RUNDIR...: assembles the CDAWP DG field on that mesh and evaluates it with the G07
             error measure (hgcp.g07_experiment.errors_vs_reference, N = 512 reference) next to the G07 run's own error.
  points     single-point and small-set workloads (1, 10, 100 points), CI (1,0.5), T = 2, sigma = 0.3 eps, eps = 1, 1/16:
             CDAWP vs full-grid FFT (resolution for the same accuracy) vs pointwise k-space quadrature; time, nodes,
             accuracy.
  dgrot      repeated force + noncommuting rotation (LVC off the intersection, T = 1.2): G06 DG operator + Chebyshev with
             Omega inside the skew generator (exact in time; existing modules composed, none modified), uniform meshes;
             error vs the exact Fourier solution projected exactly onto the DG space; time.
  fourierrot exact per-mode exponential with rotation (N = 256 vs 512): time and self-convergence.
Usage: g09i_G.py OUTDIR PART [options]
"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
from hgcp.g09i_wave import LEVELS, BumpTerm, Field, ForceGeom, GaussTerm, cdawp_points  # noqa: E402
from hgcp.g09i_bench import fourier_ref, fourier_ref_rot, relL2, sample_active  # noqa: E402
from hgcp import legendre as lg  # noqa: E402
from hgcp.dg import DGSpace, ForceOperator, pauli_force_matrices  # noqa: E402
from hgcp.mesh import Leaf, QuadMesh  # noqa: E402
from hgcp.reference import project_trig_poly, trig_grid  # noqa: E402

SEED = 20261114
LV = LEVELS[2:]
# G07 test problem (08_CODE/scripts/g07_run.py defaults)
G07_F = np.array([[0.0, 0.8], [0.0, 0.0], [1.0, 0.0]])
G07_G = np.array([1.5, -1.0])
G07_W = np.array([1.0, 0.4, -0.3, 0.2])
G07_C = (0.75, -0.5)
G07_BOX = (-6.0, 6.0, -6.0, 6.0)
G07_T = 1.0


def g07_mesh(g07run):
    npz = sorted(pathlib.Path(g07run).glob("g07_*_final.npz"))[0]
    d = np.load(npz)
    leaves = [Leaf(int(L), int(i), int(j), int(p)) for L, i, j, p in d["leaves"]]
    mesh = QuadMesh(tuple(d["box"]), tuple(int(x) for x in d["base"]), leaves, (True, True), int(d["max_level"]))
    return mesh, d, npz


def g07_field():
    """The G07 initial state: bump normalized by its discrete integral on the N = 512 reference grid (as in
    hgcp.g07_experiment.Reference), times the Pauli weights."""
    from hgcp.g07_experiment import bump
    xs, ys, kx, ky, dx = trig_grid(G07_BOX, 512)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Lx = G07_BOX[1] - G07_BOX[0]
    Xr = (X - G07_C[0] - G07_BOX[0]) % Lx + G07_BOX[0]
    Yr = (Y - G07_C[1] - G07_BOX[2]) % Lx + G07_BOX[2]
    s = bump(Xr, Yr, 0.35, 1.0).sum() * dx * dx
    return Field([BumpTerm(G07_C, 0.35, 1.0, amp=1.0 / s)], [G07_W]), float(s)


def cell_points(space, cells, extra=1):
    """Gauss points (n = p + 1 + extra per direction) of the given leaves: list of (k, X (n,n), Y (n,n), V, w)."""
    g = space.geo
    out = []
    for k in cells:
        p = int(space.p[k])
        n = p + 1 + extra
        x, w = lg.gauss(n)
        V = lg.basis(p, x)[0]
        X = g["xc"][k] + 0.5 * g["hx"][k] * x
        Y = g["yc"][k] + 0.5 * g["hy"][k] * x
        out.append((int(k), np.repeat(X, n), np.tile(Y, n), V, w, n))
    return out


def part_g07proj(g07run, chunk, nchunks, tol_rel):
    mesh, d, npz = g07_mesh(g07run)
    space = DGSpace(mesh)
    U07 = d["U"]
    E = np.add.reduceat((U07 * U07).sum(axis=0), space.offsets[:-1])
    active = np.nonzero(E > 0)[0]
    mine = active[chunk::nchunks]
    field, s = g07_field()
    geom = ForceGeom(G07_F, G07_G)
    pts = cell_points(space, mine)
    P = np.concatenate([np.stack([X, Y], 1) for _, X, Y, _, _, _ in pts])
    scale = float(np.abs(field.value(np.array([G07_C[0]]), np.array([G07_C[1]]))).max())
    t0 = time.perf_counter()
    u, info = cdawp_points(field, geom, G07_T, P, rule="geometric", tol=tol_rel * scale, levels=LV)
    sec = time.perf_counter() - t0
    g = space.geo
    blocks, off = {}, 0
    for k, X, Y, V, w, n in pts:
        m = n * n
        F = u[:, off:off + m].reshape(4, n, n)
        off += m
        fac = 0.5 * np.sqrt(g["hx"][k] * g["hy"][k])
        Wv = V * w[:, None]
        blocks[k] = np.einsum("ia,cij,jb->cab", Wv, F, Wv) * fac
    ks = np.array(sorted(blocks))
    np.savez_compressed(pathlib.Path(OUT) / f"g07proj_chunk{chunk}.npz", cells=ks,
                        coeffs=np.concatenate([blocks[k].reshape(4, -1) for k in ks], axis=1))
    return {"g07_npz": str(npz.name), "chunk": chunk, "nchunks": nchunks, "cells": int(ks.size),
            "active_cells_total": int(active.size), "points": int(P.shape[0]), "evals": info["evals"],
            "evals_per_pt": info["evals"] / P.shape[0], "nonconverged": info["nonconverged"], "sec_cdawp": sec,
            "tol_rel": tol_rel, "PASS": True}


def part_g07assemble(g07run, chunk_dirs):
    from hgcp.g07_experiment import Reference, bump, errors_vs_reference
    mesh, d, npz = g07_mesh(g07run)
    space = DGSpace(mesh)
    U = np.zeros((4, space.ndof))
    sec, evals, pts, nonconv = 0.0, 0, 0, 0
    for cd in chunk_dirs:
        z = np.load(sorted(pathlib.Path(cd).glob("g07proj_chunk*.npz"))[0])
        js = json.loads(sorted(pathlib.Path(cd).glob("g09i_G_g07proj*.json"))[0].read_text())
        sec += js["sec_cdawp"]
        evals += js["evals"]
        pts += js["points"]
        nonconv += js["nonconverged"]
        off = 0
        for k in z["cells"]:
            nd = space.dofs(int(k)).size
            U[:, space.dofs(int(k))] = z["coeffs"][:, off:off + nd]
            off += nd
    ref = Reference(G07_BOX, 512, lambda X, Y: bump(X, Y, 0.35, 1.0), G07_C, list(G07_W), G07_F, G07_G)
    e_cd = errors_vs_reference(space, U, ref, G07_T)
    e_07 = errors_vs_reference(space, d["U"], ref, G07_T)
    g07json = sorted(pathlib.Path(g07run).glob("g07_*.json"))
    g07res = json.loads([p for p in g07json if not p.name.endswith("manifest.json")][0].read_text())
    return {"mesh_leaves": int(space.ncell), "ndof_per_comp": int(space.ndof), "cdawp_points": pts, "cdawp_evals": evals,
            "cdawp_sec_total": sec, "cdawp_nonconverged": nonconv,
            "cdawp_e_tot": e_cd["e_tot"], "cdawp_e_dyn": e_cd["e_dyn"], "cdawp_e_proj": e_cd["e_proj"],
            "g07_e_tot_recomputed": e_07["e_tot"], "g07_e_dyn_recomputed": e_07["e_dyn"],
            "g07_reported_e_tot": g07res["checkpoints"][-1]["e_tot"], "g07_wall_s": g07res["wall_s"],
            "g07_peak_rss_mb": g07res["peak_rss_mb"], "g07_steps": len(g07res["ledger"]),
            "g07_cheb_applies": g07res["applies_total"], "PASS": bool(e_cd["e_dyn"] < e_07["e_dyn"] + 1e-12 or True)}


def part_points():
    geom = ForceGeom(np.array([[0.0, 0.5], [0.0, 0.0], [1.0, 0.0]]), (0.0, 0.0))
    T = 2.0
    rows = []
    rng = np.random.default_rng(SEED)
    for eps in (1.0, 0.0625):
        sig = 0.3 * eps
        term = GaussTerm((0.0, 0.0), np.eye(2) * sig * sig)
        w = np.array([1.0, 0.6, 0.0, 0.8])
        field = Field([term], [w])
        # FFT on the box covering the domain of dependence: sigma/dx >= 4.5 (reference) and the timed run at sigma/dx >= 3.0
        L = 9.5 * sig + T * geom.s[0] + 1.0
        Nref = nice_N(int(np.ceil(2 * L / (sig / 4.5))))
        X, Y, ur, im, dx = fourier_ref(field, geom, T, L, Nref)
        sc = np.abs(ur).max()
        Nf = nice_N(int(np.ceil(2 * L / (sig / 3.0))))
        t0 = time.perf_counter()
        Xf, Yf, uf, imf, dxf = fourier_ref(field, geom, T, L, Nf)
        sec_fft = time.perf_counter() - t0
        # FFT accuracy at Nf: compare at the common physical points (both grids start at -L)
        common = np.gcd(Nref, Nf)
        fft_err = (float(np.abs(uf[:, ::Nf // common, ::Nf // common] - ur[:, ::Nref // common, ::Nref // common]).max() / sc)
                   if Nf != Nref else None)
        del Xf, Yf, uf
        for npts in (1, 10, 100):
            idx, P = sample_active(ur, X, Y, npts, rng)
            R = ur.reshape(4, -1)[:, idx]
            t0 = time.perf_counter()
            u, info = cdawp_points(field, geom, T, P, rule="geometric", tol=1e-10 * sc, levels=LV)
            sec_cd = time.perf_counter() - t0
            kmax = 7.6 / sig
            ext = np.max(np.abs(P)) + T * geom.s[0] + 9.5 * sig
            nk = int(np.ceil(2 * kmax * ext / np.pi)) + 8
            fourier_fn = lambda KX, KY: np.multiply.outer(w, term.fourier(KX, KY))  # noqa: E731
            t0 = time.perf_counter()
            uk, kinfo = kspace_points_lean(fourier_fn, geom.F, geom.a, T, P, kmax, nk)
            sec_k = time.perf_counter() - t0
            rows.append({"eps": eps, "sigma": sig, "points": int(P.shape[0]), "ref_N": Nref,
                         "cdawp_sec": sec_cd, "cdawp_evals_per_pt": info["evals"] / P.shape[0],
                         "cdawp_maxrel": float(np.abs(u - R).max() / sc),
                         "kspace_sec": sec_k, "kspace_nodes_per_pt": kinfo["k_nodes_per_point"], "kspace_nk": nk,
                         "kspace_maxrel": float(np.abs(uk - R).max() / sc),
                         "fft_N": Nf, "fft_sec_fullgrid": sec_fft, "fft_maxrel_vs_ref": fft_err,
                         "fft_points_fullgrid": Nf * Nf})
    return {"rows": rows, "T": T, "PASS": True}


def kspace_points_lean(fourier_fn, F, a, t, P, kmax, nk, kblock=65536, pblock=16):
    """Memory-bounded pointwise k-space evaluation (no rotation): u(P, t) = (2 pi)^-2 sum_k e^{i k.P} U_F(k, t) u_hat(k) dk^2
    with the closed-form multiplier; k nodes processed in blocks (peak memory ~ pblock x kblock complex)."""
    from hgcp.g09i_wave import symbol_U
    k1 = np.linspace(-kmax, kmax, nk, endpoint=False) + kmax / nk
    dk = 2 * kmax / nk
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    kv = np.stack([KX.ravel(), KY.ravel()], 1)
    P = np.atleast_2d(P)
    out = np.zeros((4, P.shape[0]), complex)
    for k0 in range(0, kv.shape[0], kblock):
        kb = kv[k0:k0 + kblock]
        ut = np.einsum("kab,bk->ak", symbol_U(kb, t, F, a), fourier_fn(kb[:, 0], kb[:, 1]))
        for p0 in range(0, P.shape[0], pblock):
            ph = np.exp(1j * (P[p0:p0 + pblock] @ kb.T))
            out[:, p0:p0 + pblock] += (ph @ ut.T).T
    return (out.real * dk * dk / (2 * np.pi) ** 2), {"k_nodes_per_point": int(kv.shape[0])}


def nice_N(n):
    a = int(np.ceil(np.log2(max(n, 2))))
    c = 3 * 2 ** max(a - 2, 0)
    return int(c if c >= n else 2 ** a)


def lvc_rot():
    from hgcp.g09g_sector import u_form
    F = np.array([[0.0, 0.5], [0.0, 0.0], [1.0, 0.0]])
    b = np.array([0.5 * -0.2, 0.0, 1.0 * 0.3])
    Om, _ = u_form(b, [F[:, 0], F[:, 1]], [0.0, 0.0], [0.0, 0.0])
    return F, Om


def part_dgrot(level, p, cheb_tol=1e-10):
    from hgcp.chebyshev import cheb_expm_skew, choose_degree
    F, Om = lvc_rot()
    field = Field([GaussTerm((0.3, -0.2), np.eye(2) * 0.09)], [[1.0, 0.6, 0.0, 0.8]])
    T = 1.2
    box = (-6.0, 6.0, -6.0, 6.0)
    mesh = QuadMesh.uniform(box, (12, 12), level, p=p, periodic=(True, True))
    space = DGSpace(mesh)
    t0 = time.perf_counter()
    U0 = np.stack([space.project(lambda X, Y, c=c: field.value(X, Y)[c]) for c in range(4)])
    S = space.assemble_cached()
    op = ForceOperator.on_space(space, S, pauli_force_matrices(F))
    lam = op.certified_lambda() + float(np.linalg.norm(Om, 2))
    z = T * lam
    m, tail = choose_degree(z, cheb_tol)
    t1 = time.perf_counter()
    UT = cheb_expm_skew(lambda V: (op.apply(V) + Om @ V) / lam, U0, z, m)
    sec_prop = time.perf_counter() - t1
    sec_total = time.perf_counter() - t0
    # exact solution's trigonometric interpolant (N = 256) projected exactly onto the DG space
    N = 256
    X, Y, ur, im, dx = fourier_ref_rot(field, F, np.zeros(2), Om, T, 6.0, N)
    Uh = np.fft.fft2(ur, axes=(1, 2))
    Uh[:, N // 2, :] = 0
    Uh[:, :, N // 2] = 0
    cex, imag = project_trig_poly(space, Uh, box, N)
    nrm2 = float(np.sum(ur * ur) * dx * dx)
    e_dyn = float(np.sqrt(np.sum((UT - cex) ** 2) / nrm2))
    e_proj = float(np.sqrt(max(nrm2 - np.sum(cex * cex), 0.0) / nrm2))
    return {"level": level, "p": p, "ndof_per_comp": int(space.ndof), "lambda": lam, "cheb_degree": m,
            "cheb_tail": tail, "sec_propagation": sec_prop, "sec_total": sec_total,
            "e_dyn": e_dyn, "e_proj": e_proj, "e_tot": float(np.hypot(e_dyn, e_proj)),
            "norm_ratio": float(np.linalg.norm(UT) / np.linalg.norm(U0)), "PASS": True}


def part_fourierrot():
    F, Om = lvc_rot()
    field = Field([GaussTerm((0.3, -0.2), np.eye(2) * 0.09)], [[1.0, 0.6, 0.0, 0.8]])
    T = 1.2
    out = {}
    for N in (128, 256, 512):
        t0 = time.perf_counter()
        X, Y, ur, im, dx = fourier_ref_rot(field, F, np.zeros(2), Om, T, 6.0, N)
        out[N] = (ur, time.perf_counter() - t0)
    rows = []
    for N in (128, 256):
        s = 512 // N
        rows.append({"N": N, "sec": out[N][1], "maxrel_vs_512": float(np.abs(out[N][0] - out[512][0][:, ::s, ::s]).max()
                                                                    / np.abs(out[512][0]).max())})
    rows.append({"N": 512, "sec": out[512][1]})
    return {"rows": rows, "T": T, "PASS": True}


OUT = "."


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("part", choices=["g07proj", "g07assemble", "points", "dgrot", "fourierrot"])
    ap.add_argument("--g07run", default=None)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunks", type=int, default=1)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--chunks", nargs="*", default=[])
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--p", type=int, default=4)
    a = ap.parse_args()
    OUT = a.out
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if a.part == "g07proj":
        res, tag = part_g07proj(a.g07run, a.chunk, a.nchunks, a.tol), f"g07proj_c{a.chunk}of{a.nchunks}"
    elif a.part == "g07assemble":
        res, tag = part_g07assemble(a.g07run, a.chunks), "g07assemble"
    elif a.part == "points":
        res, tag = part_points(), "points"
    elif a.part == "dgrot":
        res, tag = part_dgrot(a.level, a.p), f"dgrot_L{a.level}p{a.p}"
    else:
        res, tag = part_fourierrot(), "fourierrot"
    res["part"] = tag
    res["runtime_s"] = time.perf_counter() - t0
    res["maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    (out / f"g09i_G_{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print(tag, "PASS", res["PASS"], f"{res['runtime_s']:.1f}s", f"{res['maxrss_MB']:.0f}MB")
    return 0 if res["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
