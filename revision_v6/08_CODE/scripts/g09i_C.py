#!/usr/bin/env python3
"""G09-I-C: full electronic-vector propagation and rank transitions (single exact step, frozen R, no rotation).

Parts (OUTDIR/g09i_C_<part>.json):
  vector   mixed initial data (two diabatic populations with different anisotropic profiles + an oscillatory coherence),
           generic rank-two F with a scalar force; t = 0.7, 1.6 (one run each).  CDAWP on a subgrid of the reference grid over the active
           region: relative L2 per component, populations and coherence, integrated trace and norm (CDAWP field vs initial),
           the n = f1 x f2 component (pure translation), reality.
  reverse  evaluation tree: U(-t) U(t) u0 and U(t/2) U(t/2) u0 vs U(t) u0 at five points (uniform rules, counted nodes).
  rank     F_s = U diag(1, s2) V^T, s2 = 1 ... 1e-6, 0 (no switching): CDAWP error vs Fourier, cost per point, distance
           to the exact rank-one channel solution of the truncated F1 (hgcp.translation.channels_for), the continuum
           rank-truncation bound sqrt(sum_k min(4, t^2 |(F - F1) k|^2) |u_hat|^2) (G08 E4 per mode, G09 certificate form)
           against the measured ||U_F u - U_F1 u|| (Fourier); CDAWP run with F1 = the optional approximate rank reduction.
  rank0    F = 0: CDAWP reduces to the scalar translation u(P + t a, 0).
Usage: g09i_C.py OUTDIR PART [--t T]  (vector is run once per final time; subgrid h ~ 0.12, tol 1e-9 relative)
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
from hgcp.g09i_wave import Field, ForceGeom, GaussTerm, cdawp_points  # noqa: E402
from hgcp.g09i_bench import box_for, fourier_ref, metrics, relL2, sample_active  # noqa: E402
from hgcp.g09i_compose import LeafCounter, TreeStep  # noqa: E402
from hgcp.translation import channels_for  # noqa: E402
from hgcp.reference import exact_force_fourier, trig_grid  # noqa: E402

SEED = 20261114


def generic_geom():
    rng = np.random.default_rng(SEED)
    F = rng.normal(size=(3, 2)) * 0.8
    return ForceGeom(F, np.array([0.4, -0.25]))


def mixed_field():
    return Field([GaussTerm((0.4, -0.2), np.diag([0.09, 0.05])),
                  GaussTerm((-0.3, 0.5), np.array([[0.06, 0.01], [0.01, 0.08]])),
                  GaussTerm((0.1, 0.1), np.eye(2) * 0.07, k0=(3.0, -2.0), phase=0.3)],
                 [[1.0, 0.0, 0.0, 1.0], [0.5, 0.0, 0.0, -0.5], [0.0, 0.6, -0.4, 0.0]])


def part_vector(t_list=(0.7, 1.6), h_target=0.12, tol_rel=1e-9):
    geom = generic_geom()
    field = mixed_field()
    rows = []
    for t in t_list:
        L, N = box_for(field, geom, t)
        X, Y, ur, im, dx = fourier_ref(field, geom, t, L, N)
        # subgrid (every s-th point) restricted to the active region; trapezoid sums remain spectrally accurate
        s = max(1, int(round(h_target / dx)))
        Xs, Ys, Us = X[::s, ::s], Y[::s, ::s], ur[:, ::s, ::s]
        hs = dx * s
        A = np.abs(Us).max(axis=0)
        act = A > 1e-10 * A.max()
        P = np.stack([Xs[act], Ys[act]], 1)
        t0 = time.perf_counter()
        u, info = cdawp_points(field, geom, t, P, rule="geometric", tol=tol_rel * np.abs(ur).max())
        sec = time.perf_counter() - t0
        full = np.zeros_like(Us)
        full[:, act] = u
        m_cd, m_ref = metrics(full, hs), metrics(Us, hs)
        u0grid = field.value(Xs, Ys)
        m0 = metrics(u0grid, hs)
        nrm = geom.normal / np.linalg.norm(geom.normal)
        # n.u(P, t) = n.u(P + t a, 0)
        nu_t = np.einsum("i,ink->nk", nrm, full[1:])[act]
        nu_0 = np.einsum("i,in->n", nrm, field.value(P[:, 0] + t * geom.a[0], P[:, 1] + t * geom.a[1])[1:])
        r11, r22 = 0.5 * (full[0] + full[3]), 0.5 * (full[0] - full[3])
        rr11, rr22 = 0.5 * (Us[0] + Us[3]), 0.5 * (Us[0] - Us[3])
        rows.append({"t": t, "ref_N": N, "ref_L": L, "subgrid_h": hs, "points": int(act.sum()),
                     "evals_per_pt": info["evals"] / max(1, act.sum()), "sec": sec, "nonconverged": info["nonconverged"],
                     "relL2_all": relL2(full, Us), "relL2_comp": [relL2(full[c], Us[c]) for c in range(4)],
                     "relL2_rho11": relL2(r11, rr11), "relL2_rho22": relL2(r22, rr22),
                     "relL2_coh": relL2(full[1:3], Us[1:3]), "maxabs_err": float(np.abs(full - Us).max()),
                     "trace_initial": m0["trace"], "trace_cdawp": m_cd["trace"], "trace_ref": m_ref["trace"],
                     "norm2_initial": m0["norm2"], "norm2_cdawp": m_cd["norm2"], "norm2_ref": m_ref["norm2"],
                     "n_dot_u_translation_maxabs": float(np.abs(nu_t - nu_0).max()), "metrics_cdawp": m_cd,
                     "metrics_ref": m_ref})
    ok = all(r["relL2_all"] < 1e-8 and abs(r["trace_cdawp"] - r["trace_initial"]) < 1e-8 * abs(r["trace_initial"]) +
             1e-12 and abs(r["norm2_cdawp"] / r["norm2_initial"] - 1) < 1e-8 and r["n_dot_u_translation_maxabs"] < 1e-12
             for r in rows)
    return {"rows": rows, "PASS": bool(ok)}


def part_reverse():
    geom = generic_geom()
    field = mixed_field()
    rng = np.random.default_rng(SEED + 1)
    P = rng.normal(size=(5, 2)) * 0.5
    t = 0.6
    rows = []
    for n in (24, 32):
        leaf = LeafCounter(field)
        fwd = TreeStep(leaf, geom, t, n, n)
        back = TreeStep(fwd, geom, -t, n, n)
        t0 = time.perf_counter()
        rv = back.derivs(P[:, 0], P[:, 1], 0)[(0, 0)]
        sec_r = time.perf_counter() - t0
        e_rev = float(np.abs(rv - field.value(P[:, 0], P[:, 1])).max())
        leaf2 = LeafCounter(field)
        half = TreeStep(TreeStep(leaf2, geom, t / 2, n, n), geom, t / 2, n, n)
        t0 = time.perf_counter()
        hv = half.derivs(P[:, 0], P[:, 1], 0)[(0, 0)]
        sec_h = time.perf_counter() - t0
        direct, _ = cdawp_points(field, geom, t, P, rule="geometric", tol=1e-13)
        rows.append({"n": n, "reversibility_maxabs": e_rev, "semigroup_maxabs": float(np.abs(hv - direct).max()),
                     "leaf_points_reverse": leaf.points, "leaf_points_semigroup": leaf2.points,
                     "sec_reverse": sec_r, "sec_semigroup": sec_h, "scale": float(np.abs(direct).max())})
    ok = rows[-1]["reversibility_maxabs"] < 1e-8 and rows[-1]["semigroup_maxabs"] < 1e-8
    return {"rows": rows, "t": t, "PASS": bool(ok)}


def fourier_field(field, KX, KY):
    return sum(np.multiply.outer(w, T.fourier(KX, KY)) for T, w in zip(field.terms, field.W))


def part_rank():
    rng = np.random.default_rng(SEED + 2)
    U, _, Vt = np.linalg.svd(rng.normal(size=(3, 2)), full_matrices=False)
    a = np.array([0.3, -0.2])
    field = Field([GaussTerm((0.2, -0.1), np.array([[0.09, 0.02], [0.02, 0.05]]))], [[1.0, 0.6, -0.2, 0.8]])
    t = 2.0
    rows = []
    F1 = np.outer(U[:, 0], Vt[0])
    for s2 in (1.0, 0.3, 0.1, 0.03, 0.01, 1e-3, 1e-4, 1e-6, 0.0):
        F = (U * np.array([1.0, s2])) @ Vt
        geom = ForceGeom(F, a)
        L, N = box_for(field, geom, t)
        X, Y, ur, im, dx = fourier_ref(field, geom, t, L, N)
        idx, P = sample_active(ur, X, Y, 300, rng)
        R = ur.reshape(4, -1)[:, idx]
        sc = np.abs(ur).max()
        t0 = time.perf_counter()
        u, info = cdawp_points(field, geom, t, P, rule="geometric", tol=1e-11 * sc)
        sec = time.perf_counter() - t0
        # exact rank-one channels of the truncated F1 (validated G09 moving-channel operator, continuum form)
        ch = channels_for(F1, a)
        uch = sum(Pi @ field.value(P[:, 0] + t * g[0], P[:, 1] + t * g[1]) for Pi, g, _ in ch)
        # CDAWP with the approximate rank reduction F -> F1
        u1, info1 = cdawp_points(field, ForceGeom(F1, a), t, P, rule="geometric", tol=1e-11 * sc)
        # continuum truncation bound and measured difference (Fourier, discrete Parseval on the reference grid)
        xs, ys, kx, ky, _ = trig_grid((-L, L, -L, L), N)
        Xg, Yg = np.meshgrid(xs, ys, indexing="ij")
        U0 = np.fft.fft2(field.value(Xg, Yg), axes=(1, 2))
        U0[:, N // 2, :] = 0
        U0[:, :, N // 2] = 0
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        D = F - F1
        Dk = np.sqrt(np.sum((D[:, 0][:, None, None] * KX + D[:, 1][:, None, None] * KY) ** 2, axis=0))
        w = np.sum(np.abs(U0) ** 2, axis=0)
        bound = float(np.sqrt(np.sum(np.minimum(4.0, (t * Dk) ** 2) * w) / np.sum(w)))
        diff = exact_force_fourier(U0, kx, ky, F, a, t) - exact_force_fourier(U0, kx, ky, F1, a, t)
        meas = float(np.sqrt(np.sum(np.abs(diff) ** 2) / np.sum(w)))
        rows.append({"s2": s2, "cdawp_maxrel_vs_fourier": float(np.abs(u - R).max() / sc),
                     "evals_per_pt": info["evals"] / P.shape[0], "nonconverged": info["nonconverged"], "sec": sec,
                     "maxrel_cdawp_vs_rank1_channels": float(np.abs(u - uch).max() / sc),
                     "maxrel_cdawpF1_vs_channels": float(np.abs(u1 - uch).max() / sc),
                     "evals_per_pt_F1": info1["evals"] / P.shape[0],
                     "rank_bound_rel": bound, "rank_measured_rel": meas, "ref_N": N})
    ok = all(r["cdawp_maxrel_vs_fourier"] < 1e-9 and r["rank_measured_rel"] <= r["rank_bound_rel"] + 1e-12
             and r["maxrel_cdawpF1_vs_channels"] < 1e-9 for r in rows)
    return {"rows": rows, "t": t, "PASS": bool(ok)}


def part_rank0():
    a = np.array([0.7, -0.4])
    geom = ForceGeom(np.zeros((3, 2)), a)
    field = mixed_field()
    rng = np.random.default_rng(SEED + 3)
    P = rng.normal(size=(200, 2))
    out = {}
    for t in (0.5, -1.3, 4.0):
        u, info = cdawp_points(field, geom, t, P, rule="geometric", tol=1e-13)
        ex = field.value(P[:, 0] + t * a[0], P[:, 1] + t * a[1])
        out[str(t)] = {"maxabs": float(np.abs(u - ex).max()), "evals": info["evals"]}
    return {"rows": out, "PASS": bool(max(v["maxabs"] for v in out.values()) < 1e-14)}


PARTS = {"vector": part_vector, "reverse": part_reverse, "rank": part_rank, "rank0": part_rank0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("part", choices=sorted(PARTS))
    ap.add_argument("--t", type=float, default=None, help="vector only: one final time")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    res = PARTS[a.part]((a.t,)) if (a.part == "vector" and a.t is not None) else PARTS[a.part]()
    res["part"] = a.part
    res["t_arg"] = a.t
    res["runtime_s"] = time.perf_counter() - t0
    res["maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    tag = a.part + (f"_t{a.t:g}" if a.t is not None else "")
    (out / f"g09i_C_{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print(a.part, "PASS", res["PASS"], f"{res['runtime_s']:.1f}s", f"{res['maxrss_MB']:.0f}MB")
    return 0 if res["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
