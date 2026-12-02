#!/usr/bin/env python3
r"""G06 spatial-accuracy study of the DG combined-force operator against the continuum.

Force substep at frozen R, d_t u = sum_j G_j d_{P_j} u, with the exact continuum
solution from the Fourier multiplier (hgcp.reference).  Every error reported here
is a *spatial* (semi-discrete) error: the Chebyshev polynomial error is certified
below 1e-12 and listed separately; nothing is a full-QCLE accuracy statement.

Errors (relative to ||u_ref||_{L2}):
  e_dyn  = ||c_DG(tau) - P_h u_ref(tau)||      (DG dynamics error inside the DG space)
  e_proj = ||(I - P_h) u_ref(tau)||           (best-approximation error, Pythagoras)
  e_tot  = sqrt(e_dyn^2 + e_proj^2)            (L2 distance to the continuum solution)
The DG initial state is P_h u_ref(0), i.e. the same function as the reference.
e_proj below ~1e-7 is not resolvable (it is a difference of squared norms).

Central differences (the verified V6 prototype operator) are evaluated with the
prototype's own metric: grid values against the exact continuum evolution of the
same grid data (discrete L2).  DOF are counted inside the same momentum box.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "verified_prototype"))

from hgcp.chebyshev import cheb_expm_skew, choose_degree          # noqa: E402
from hgcp.dg import DGSpace, ForceOperator, pauli_force_matrices, prolongation  # noqa: E402
from hgcp.mesh import QuadMesh                                    # noqa: E402
from hgcp.reference import exact_force_fourier, project_trig_poly, trig_grid  # noqa: E402


def bump(X, Y, sigma=0.16, Rc=0.5):
    r2 = X * X + Y * Y
    out = np.zeros(np.broadcast(X, Y).shape)
    m = r2 < Rc * Rc
    rr = np.broadcast_to(r2, out.shape)[m]
    out[m] = np.exp(-rr / (2 * sigma ** 2)) * np.exp(1 - 1 / (1 - rr / Rc ** 2))
    return out


def gaussian(X, Y, sigma=0.16):
    return np.exp(-(X * X + Y * Y) / (2 * sigma ** 2)) + 0 * X * Y


def reference(init, F, g, tau, N, box_ref, normalize=True):
    xs, ys, kx, ky, dx = trig_grid(box_ref, N)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    f0 = init(X, Y)
    if normalize:
        f0 = f0 / (f0.sum() * dx * dx)
    U0 = np.zeros((4, N, N), dtype=complex)
    U0[0] = np.fft.fft2(f0)
    U0[:, N // 2, :] = 0
    U0[:, :, N // 2] = 0
    Ut = exact_force_fourier(U0, kx, ky, F, g, tau)
    norm2 = float(np.sum(np.abs(Ut) ** 2) * dx * dx / (N * N))     # Parseval
    return U0, Ut, norm2


def dg_case(mesh, U0hat, Uthat, norm2, F, g, tau, box_ref, N, tol=1e-12):
    sp_ = DGSpace(mesh)
    t0 = time.perf_counter()
    S = sp_.assemble()
    t_asm = time.perf_counter() - t0
    G = pauli_force_matrices(F, g)
    op = ForceOperator.on_space(sp_, S, G)
    c0, im0 = project_trig_poly(sp_, U0hat, box_ref, N)
    ct, imt = project_trig_poly(sp_, Uthat, box_ref, N)
    lam = op.certified_lambda()
    z = tau * lam
    m, tail = choose_degree(z, tol)
    t0 = time.perf_counter()
    W = cheb_expm_skew(lambda V: op.apply(V) / lam, c0, z, m)
    t_cheb = time.perf_counter() - t0
    e_dyn2 = float(np.sum((W - ct) ** 2))
    e_proj2 = max(norm2 - float(np.sum(ct ** 2)), 0.0)
    nnz = sum(int(Sj.nnz) for Sj in S)
    g_ = sp_.geo
    return W, sp_, {"leaves": sp_.ncell, "p": sorted(set(int(x) for x in g_["p"])),
            "h_min": float(min(g_["hx"].min(), g_["hy"].min())), "ndof_scalar": sp_.ndof,
            "ndof_total": 4 * sp_.ndof, "Lambda_cert": lam, "z": z, "cheb_degree": m,
            "cheb_tail": tail, "nnz_scalar_S": nnz,
            "work_proxy_flops": float(m * (2 * nnz * 4 + 32 * sp_.ndof)),
            "t_assemble_s": t_asm, "t_cheb_s": t_cheb,
            "e_dyn": np.sqrt(e_dyn2 / norm2), "e_proj": np.sqrt(e_proj2 / norm2),
            "e_tot": np.sqrt((e_dyn2 + e_proj2) / norm2),
            "imag_residue_projection": max(im0, imt),
            "norm_ratio_minus_1": float(np.linalg.norm(W) / np.linalg.norm(c0) - 1)}


def cd_case(N, F, tau, box_ref, init, tol=1e-12, dg_box=None):
    """Prototype central-difference operator (CI only: F = [[0,lam],[0,0],[kappa,0]])."""
    from local_wave_prototype import cheb_local_wave, exact_fourier_initial_trace
    kappa, lam = F[2, 0], F[0, 1]
    if not (F[1].any() == 0 and F[0, 0] == 0 and F[2, 1] == 0):
        raise ValueError("cd_case supports the CI force only")
    x0, x1 = box_ref[0], box_ref[1]
    dx = (x1 - x0) / N
    x = x0 + dx * np.arange(N)
    X, Y = np.meshgrid(x, x, indexing="ij")
    f0 = init(X, Y)
    f0 = f0 / (f0.sum() * dx * dx)
    u0 = np.zeros((4, N, N))
    u0[0] = f0
    t0 = time.perf_counter()
    num, m, tail = cheb_local_wave(u0, dx, kappa, lam, tau, atol=tol)
    t_cheb = time.perf_counter() - t0
    exact_c = exact_fourier_initial_trace(f0, dx, kappa, lam, tau, semidiscrete=False)
    err = float(np.sqrt(np.sum((num - exact_c) ** 2)) / np.sqrt(np.sum(exact_c ** 2)))
    n_in = N * N
    if dg_box is not None:
        inside = (X >= dg_box[0]) & (X < dg_box[1]) & (Y >= dg_box[2]) & (Y < dg_box[3])
        n_in = int(inside.sum())
    return {"N": N, "dx": dx, "ndof_total_in_box": 4 * n_in, "cheb_degree": m, "cheb_tail": tail,
            "work_proxy_flops": float(m * 4 * n_in * 6), "t_cheb_full_grid_s": t_cheb, "e_tot_discrete": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--problem", default="all", choices=["all", "bump_CI", "gauss_CI", "gauss_generic"])
    ap.add_argument("--levels", default="1,2,3,4")
    ap.add_argument("--degrees", default="1,2,3,4")
    ap.add_argument("--nref", type=int, default=1024)
    ap.add_argument("--cd", default="64,128,256,512,1024", help="central-difference N list ('' to skip)")
    ap.add_argument("--no-adaptive", action="store_true")
    ap.add_argument("--max-dof", type=int, default=300_000)
    ap.add_argument("--quick", action="store_true", help="small smoke-test settings")
    a = ap.parse_args()
    if a.quick:
        a.levels, a.nref, a.cd, a.max_dof = "1,2,3", 512, "64,128,256", 120_000
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    box_ref = (-4.0, 4.0, -4.0, 4.0)
    dg_box = (-1.5, 1.5, -1.5, 1.5)
    tau = 0.08
    F_ci = np.array([[0.0, 0.8], [0.0, 0.0], [1.0, 0.0]])
    rng = np.random.default_rng(20261112)
    F_gen = rng.normal(size=(3, 2))
    g_gen = rng.normal(size=2)
    Nref = a.nref
    levels = [int(x) for x in a.levels.split(",") if x]
    degrees = [int(x) for x in a.degrees.split(",") if x]
    cdN = [int(x) for x in a.cd.split(",") if x]
    results = {"tau": tau, "box_ref": box_ref, "dg_box": dg_box, "N_ref": Nref, "problems": {},
               "settings": vars(a)}
    problems = {
        "bump_CI": (bump, F_ci, np.zeros(2)),
        "gauss_CI": (gaussian, F_ci, np.zeros(2)),
        "gauss_generic": (gaussian, F_gen, g_gen),
    }
    if a.problem != "all":
        problems = {a.problem: problems[a.problem]}
    for name, (init, F, g) in problems.items():
        U0, Ut, n2 = reference(init, F, g, tau, Nref, box_ref)
        U0h, Uth, n2h = reference(init, F, g, tau, Nref // 2, box_ref)
        rec = {"F": F.tolist(), "scalar_gradient": g.tolist(), "ref_norm2": n2,
               "ref_norm2_halfN": n2h, "dg": [], "dg_adaptive": [], "cd": []}
        mfine = QuadMesh.uniform(dg_box, (6, 6), 2, p=4)
        spf = DGSpace(mfine)
        cA, _ = project_trig_poly(spf, Ut, box_ref, Nref)
        cB, _ = project_trig_poly(spf, Uth, box_ref, Nref // 2)
        rec["reference_halfN_vs_N_rel"] = float(np.linalg.norm(cA - cB) / np.linalg.norm(cA))
        sols = {}
        for p in degrees:
            for lev in levels:
                mesh = QuadMesh.uniform(dg_box, (6, 6), lev, p=p)
                if 4 * len(mesh.leaves) * (p + 1) ** 2 > a.max_dof:
                    continue
                W, spc, r = dg_case(mesh, U0, Ut, n2, F, g, tau, box_ref, Nref)
                r["mesh"] = f"uniform_level{lev}_p{p}"
                r["level"] = lev
                rec["dg"].append(r)
                sols[(lev, p)] = (W, spc, r)
                print(name, r["mesh"], "dof", r["ndof_total"], "e_tot %.3e e_dyn %.3e e_proj %.3e m %d"
                      % (r["e_tot"], r["e_dyn"], r["e_proj"], r["cheb_degree"]), flush=True)
        rec["p_enrichment"] = []
        for (lev, p), (W, spc, r) in sorted(sols.items()):
            if (lev, p + 1) not in sols:
                continue
            W1, sp1, r1 = sols[(lev, p + 1)]
            P = prolongation(spc, sp1)
            est = float(np.sqrt(np.sum((W @ P.T - W1) ** 2) / n2))
            rec["p_enrichment"].append({"level": lev, "p": p, "estimate": est, "true_e_tot": r["e_tot"],
                                        "effectivity": est / r["e_tot"]})
        sols.clear()
        if not a.no_adaptive:
            base = QuadMesh.uniform(dg_box, (6, 6), 1, p=3)
            for label in ("left_half_refined", "disk_refined_2lev"):
                if label == "left_half_refined":
                    mesh = base.refine(lambda lf, b: b[1] <= 0.0)
                else:
                    mesh = base.refine(lambda lf, b: max(abs(b[0]), abs(b[1])) <= 1.0 and max(abs(b[2]), abs(b[3])) <= 1.0)
                    mesh = mesh.refine(lambda lf, b: lf.level == 2 and max(abs(b[0]), abs(b[1])) <= 0.75
                                       and max(abs(b[2]), abs(b[3])) <= 0.75)
                _, _, r = dg_case(mesh, U0, Ut, n2, F, g, tau, box_ref, Nref)
                r["mesh"] = label
                rec["dg_adaptive"].append(r)
                print(name, label, "dof", r["ndof_total"], "e_tot %.3e" % r["e_tot"], flush=True)
            mesh = base.refine(lambda lf, b: max(abs(b[0]), abs(b[1])) <= 1.0 and max(abs(b[2]), abs(b[3])) <= 1.0)
            mesh = mesh.with_degrees(lambda lf, b: 4 if max(abs(b[0]), abs(b[1]), abs(b[2]), abs(b[3])) <= 0.75 else 2)
            _, _, r = dg_case(mesh, U0, Ut, n2, F, g, tau, box_ref, Nref)
            r["mesh"] = "hp_disk_p4_inner_p2_outer"
            rec["dg_adaptive"].append(r)
            print(name, r["mesh"], "dof", r["ndof_total"], "e_tot %.3e" % r["e_tot"], flush=True)
        if name.endswith("_CI"):
            for N in cdN:
                r = cd_case(N, F, tau, box_ref, init, dg_box=dg_box)
                rec["cd"].append(r)
                print(name, "CD N", N, "dof_in_box", r["ndof_total_in_box"], "e %.3e" % r["e_tot_discrete"], flush=True)
        results["problems"][name] = rec
    tag = a.problem if a.problem != "all" else "all"
    fn = out / f"g06_convergence_{tag}.json"
    fn.write_text(json.dumps(results, indent=2, default=float))
    print("written", fn)


if __name__ == "__main__":
    main()
