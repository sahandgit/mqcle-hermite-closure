#!/usr/bin/env python3
"""G09-I-B: minimal smooth-source wave-kernel quadrature (CDAWP single step) against the exact Fourier reference.

Parts (OUTDIR/g09i_B_<part>.json):
  conv     fixed-order convergence of the full four-component output, uniform vs geometric rule, three force geometries
           (isotropic, rotated anisotropic, near-singular), t = 0.5, 2 (n <= 128) and 8 (n <= 384; uniform n <= 256);
           max relative error and source evaluations per point.
  ladder   adaptive refinement with eta_Q, joint ladder (iso) and directional (aniso): achieved error vs tolerance
           (1e-4 ... 1e-12), cost per point, reliability of eta_Q (fraction of targets whose true error exceeds the
           tolerance; ratio true error / eta_Q).
  indep    independent adaptive QUADPACK (scipy dblquad) on the original disc integrals (kernel 1/sqrt(t^2-|z|^2) and
           arccosh(t/|z|), polar coordinates centred at the target) vs CDAWP vs Fourier at five points.
  forms    C_t gradient form vs Hessian form; I_t (arccosh weight) vs int_0^t S_s ds (Gauss-Legendre in s).
  batch    single-point vs collection queries: wall time and evaluations per point for 1, 10, 100, 1000 targets.
  tscale   cost per point vs propagation time t = 1, 4, 16 at fixed accuracy (geometric vs uniform).
  bump     compact-support C^infinity bump (G07 profile): Gauss-Legendre vs tanh-sinh panels; Fourier reference N-convergence.
Usage: g09i_B.py OUTDIR PART [--geom iso|aniso_rot30|near_singular]  (conv is run once per geometry)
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
from hgcp.g09i_wave import (BumpTerm, Field, ForceGeom, GaussTerm, LEVELS, cdawp_points, kernel_apply)  # noqa: E402
from hgcp.g09i_bench import box_for, fourier_ref, sample_active  # noqa: E402

SEED = 20261114
W4 = [1.0, 0.6, -0.2, 0.8]


def rot(phi):
    return np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])


def geoms():
    return {"iso": ForceGeom(np.array([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]), (0.3, -0.2)),
            "aniso_rot30": ForceGeom(np.array([[0.0, 0.5], [0.0, 0.0], [1.0, 0.0]]) @ rot(np.pi / 6), (0.0, 0.0)),
            "near_singular": ForceGeom(np.array([[0.0, 1e-3], [0.0, 0.0], [1.0, 0.0]]) @ rot(0.4), (0.2, 0.1))}


def gauss_field():
    return Field([GaussTerm((0.2, -0.1), np.array([[0.09, 0.02], [0.02, 0.05]]))], [W4])


def part_conv(only=None):
    rows = []
    rng = np.random.default_rng(SEED)
    field = gauss_field()
    for gname, geom in geoms().items():
        if only and gname != only:
            continue
        for t in (0.5, 2.0, 8.0):
            L, N = box_for(field, geom, t)
            X, Y, ur, im, dx = fourier_ref(field, geom, t, L, N)
            idx, P = sample_active(ur, X, Y, 200, rng)
            R = ur.reshape(4, -1)[:, idx]
            sc = np.abs(ur).max()
            nlist = (8, 12, 16, 24, 32, 48, 64, 96, 128) if t <= 2.0 else (16, 32, 64, 128, 256, 384)
            for rule in ("uniform", "geometric"):
                for n in nlist:
                    if rule == "uniform" and n > 256:
                        continue
                    t0 = time.perf_counter()
                    u, info = cdawp_points(field, geom, t, P, rule=rule, fixed=(n, n))
                    rows.append({"geom": gname, "t": t, "rule": rule, "n": n, "maxrel": float(np.abs(u - R).max() / sc),
                                 "evals_per_pt": info["evals"] / P.shape[0], "sec": time.perf_counter() - t0,
                                 "ref_N": N, "ref_L": L, "ref_imag": im})
    # PASS: geometric reaches 1e-11 at some n <= 128 in every case
    ok = all(min(r["maxrel"] for r in rows if r["geom"] == g and r["t"] == t and r["rule"] == "geometric") < 1e-11
             for g in geoms() if (not only or g == only) for t in (0.5, 2.0, 8.0))
    return {"rows": rows, "PASS": bool(ok)}


def part_ladder():
    rows = []
    rng = np.random.default_rng(SEED + 1)
    field = gauss_field()
    for gname, geom in geoms().items():
        t = 2.0
        L, N = box_for(field, geom, t)
        X, Y, ur, im, dx = fourier_ref(field, geom, t, L, N)
        idx, P = sample_active(ur, X, Y, 300, rng)
        R = ur.reshape(4, -1)[:, idx]
        sc = np.abs(ur).max()
        for tol, mode in [(x, m) for m in ("iso", "aniso") for x in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)]:
            t0 = time.perf_counter()
            u, info = cdawp_points(field, geom, t, P, rule="geometric", tol=tol * sc, mode=mode)
            err = np.abs(u - R).max(axis=0) / sc
            eta = info["eta"] / sc
            rows.append({"geom": gname, "tol": tol, "mode": mode, "max_err": float(err.max()), "median_err": float(np.median(err)),
                         "frac_err_gt_tol": float(np.mean(err > tol)), "evals_per_pt": info["evals"] / P.shape[0],
                         "ratio_err_over_eta_max": float(np.max(err / np.maximum(eta, 1e-300))),
                         "ratio_err_over_eta_median": float(np.median(err / np.maximum(eta, 1e-300))),
                         "nonconverged": info["nonconverged"], "sec": time.perf_counter() - t0})
    ok = all(r["max_err"] <= 10 * r["tol"] for r in rows)
    return {"rows": rows, "PASS": bool(ok)}  # eta_Q is empirical; PASS = achieved error within 10x the tolerance


def part_indep():
    from scipy.integrate import dblquad
    geom = geoms()["aniso_rot30"]
    term = GaussTerm((0.2, -0.1), np.array([[0.09, 0.02], [0.02, 0.05]]))
    field = Field([term], [W4])
    t = 2.0
    L, N = box_for(field, geom, t)
    X, Y, ur, im, dx = fourier_ref(field, geom, t, L, N)
    rng = np.random.default_rng(SEED + 2)
    idx, P = sample_active(ur, X, Y, 5, rng)
    M = geom.M
    rows = []
    for p in P:
        def f_at(r, th, key):
            x = p + r * (M @ np.array([np.cos(th), np.sin(th)]))
            return float(term.derivs(np.array(x[0]), np.array(x[1]), 2)[key])
        # S_t d_x g: (1/2pi) int_0^2pi int_0^t r f / sqrt(t^2 - r^2) dr dth  (QUADPACK handles the 1/sqrt endpoint)
        t0 = time.perf_counter()
        Sx = dblquad(lambda r, th: r * f_at(r, th, (1, 0)) / np.sqrt(t * t - r * r), 0, 2 * np.pi, 0, t,
                     epsabs=1e-12, epsrel=1e-12)[0] / (2 * np.pi)
        Ixx = dblquad(lambda r, th: r * np.arccosh(t / r) * f_at(r, th, (2, 0)) if r > 0 else 0.0, 0, 2 * np.pi, 0, t,
                      epsabs=1e-12, epsrel=1e-12)[0] / (2 * np.pi)
        tq = time.perf_counter() - t0
        t0 = time.perf_counter()
        q = kernel_apply(term, p[None], t, geom, 128, 128, "geometric")
        tc = time.perf_counter() - t0
        rows.append({"P": p.tolist(), "Sx_quadpack": Sx, "Sx_cdawp": float(q["Sx"][0]), "Ixx_quadpack": Ixx,
                     "Ixx_cdawp": float(q["Ixx"][0]), "dSx": abs(Sx - float(q["Sx"][0])),
                     "dIxx": abs(Ixx - float(q["Ixx"][0])), "sec_quadpack": tq, "sec_cdawp": tc})
    # Fourier check of the same S_t d_x g values (multiplier i kx sin(t w)/w applied to g)
    KX, KY = np.meshgrid(*[2 * np.pi * np.fft.fftfreq(N, d=dx)] * 2, indexing="ij")
    w = np.sqrt(np.sum((geom.F @ np.stack([KX.ravel(), KY.ravel()])) ** 2, axis=0)).reshape(N, N)
    gh = np.fft.fft2(term.derivs(X, Y, 0)[(0, 0)])
    Sxf = np.fft.ifft2(1j * KX * t * np.sinc(t * w / np.pi) * gh).real.ravel()[idx]
    for r, v in zip(rows, Sxf):
        r["Sx_fourier"] = float(v)
        r["dSx_fourier_cdawp"] = abs(float(v) - r["Sx_cdawp"])
    ok = all(r["dSx"] < 1e-9 and r["dIxx"] < 1e-8 and r["dSx_fourier_cdawp"] < 1e-10 for r in rows)
    return {"rows": rows, "PASS": bool(ok)}


def part_forms():
    geom = geoms()["aniso_rot30"]
    term = GaussTerm((0.2, -0.1), np.array([[0.09, 0.02], [0.02, 0.05]]))
    rng = np.random.default_rng(SEED + 3)
    P = rng.normal(size=(20, 2)) * 1.0
    rows = []
    for t in (0.3, 1.5, 4.0):
        q = kernel_apply(term, P, t, geom, 128, 128, "geometric", extra=True)
        # I_t f = int_0^t S_s f ds by Gauss-Legendre in s (each S_s by the geometric rule)
        xs, ws = np.polynomial.legendre.leggauss(48)
        s_nodes, s_w = 0.5 * t * (xs + 1), 0.5 * t * ws
        Is = sum(w * kernel_apply(term, P, s, geom, 96, 96, "geometric", extra=True)["S"] for s, w in zip(s_nodes, s_w))
        rows.append({"t": t, "C_grad_vs_hess": float(np.abs(q["Cgrad"] - q["Chess"]).max()),
                     "I_arccosh_vs_timeint": float(np.abs(q["I"] - Is).max()), "scale": float(np.abs(q["S"]).max())})
    ok = all(r["C_grad_vs_hess"] < 1e-10 and r["I_arccosh_vs_timeint"] < 1e-10 for r in rows)
    return {"rows": rows, "PASS": bool(ok)}


def part_batch():
    geom = geoms()["aniso_rot30"]
    field = gauss_field()
    t = 2.0
    L, N = box_for(field, geom, t)
    X, Y, ur, im, dx = fourier_ref(field, geom, t, L, N)
    rng = np.random.default_rng(SEED + 4)
    sc = np.abs(ur).max()
    rows = []
    for n in (1, 10, 100, 1000):
        idx, P = sample_active(ur, X, Y, n, rng)
        t0 = time.perf_counter()
        u, info = cdawp_points(field, geom, t, P, rule="geometric", tol=1e-10 * sc)
        sec = time.perf_counter() - t0
        rows.append({"n_targets": int(P.shape[0]), "sec": sec, "sec_per_pt": sec / P.shape[0],
                     "evals_per_pt": info["evals"] / P.shape[0],
                     "max_err": float(np.abs(u - ur.reshape(4, -1)[:, idx]).max() / sc)})
    return {"rows": rows, "PASS": bool(all(r["max_err"] < 1e-9 for r in rows))}


def part_tscale():
    geom = ForceGeom(np.array([[0.0, 0.5], [0.0, 0.0], [1.0, 0.0]]), (0.0, 0.0))
    field = Field([GaussTerm((0.0, 0.0), np.eye(2) * 0.09)], [[1.0, 0.3, 0.0, 0.8]])
    rows = []
    rng = np.random.default_rng(SEED + 5)
    lv = LEVELS + (192, 256)
    for t in (1.0, 4.0, 16.0):
        L, N = box_for(field, geom, t)
        X, Y, ur, im, dx = fourier_ref(field, geom, t, L, N)
        idx, P = sample_active(ur, X, Y, 100, rng)
        sc = np.abs(ur).max()
        for rule in ("geometric", "uniform"):
            t0 = time.perf_counter()
            u, info = cdawp_points(field, geom, t, P, rule=rule, tol=1e-10 * sc, levels=lv)
            rows.append({"t": t, "rule": rule, "max_err": float(np.abs(u - ur.reshape(4, -1)[:, idx]).max() / sc),
                         "evals_per_pt": info["evals"] / P.shape[0], "nonconverged": info["nonconverged"],
                         "sec": time.perf_counter() - t0, "ref_N": N})
    ok = all(r["max_err"] < 1e-9 for r in rows if r["rule"] == "geometric")
    return {"rows": rows, "PASS": bool(ok)}


def part_bump():
    geom = ForceGeom(np.array([[0.0, 0.8], [0.0, 0.0], [1.0, 0.0]]), (1.5, -1.0))
    field = Field([BumpTerm((0.75, -0.5), 0.35, 1.0)], [[1.0, 0.4, -0.3, 0.2]])
    t = 1.0
    L = 9.0
    refs = {}
    for N in (384, 768, 1536):
        X, Y, u, im, dx = fourier_ref(field, geom, t, L, N)
        s = N // 384
        refs[N] = (X[::s, ::s], Y[::s, ::s], u[:, ::s, ::s])
    X, Y, R = refs[1536]
    sc = np.abs(R).max()
    ref_conv = {"384_vs_1536": float(np.abs(refs[384][2] - R).max() / sc),
                "768_vs_1536": float(np.abs(refs[768][2] - R).max() / sc)}
    rng = np.random.default_rng(SEED + 6)
    idx, P = sample_active(R, X, Y, 200, rng, frac=1e-4)
    Rv = R.reshape(4, -1)[:, idx]
    rows = []
    for rule in ("geometric", "geometric-de"):
        for n in (16, 24, 32, 48, 64, 96, 128, 192):
            t0 = time.perf_counter()
            u, info = cdawp_points(field, geom, t, P, rule=rule, fixed=(n, n))
            rows.append({"rule": rule, "n": n, "maxrel_vs_ref1536": float(np.abs(u - Rv).max() / sc),
                         "evals_per_pt": info["evals"] / P.shape[0], "sec": time.perf_counter() - t0})
    best = min(r["maxrel_vs_ref1536"] for r in rows)
    return {"ref_convergence": ref_conv, "rows": rows, "PASS": bool(best < 1e-6)}


PARTS = {"conv": part_conv, "ladder": part_ladder, "indep": part_indep, "forms": part_forms, "batch": part_batch,
         "tscale": part_tscale, "bump": part_bump}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("part", choices=sorted(PARTS))
    ap.add_argument("--geom", default=None, help="conv only: restrict to one force geometry")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    res = PARTS[a.part](a.geom) if a.part == "conv" else PARTS[a.part]()
    res["part"] = a.part
    res["geom_arg"] = a.geom
    res["runtime_s"] = time.perf_counter() - t0
    res["maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    tag = a.part + (f"_{a.geom}" if a.geom else "")
    (out / f"g09i_B_{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print(a.part, "PASS", res["PASS"], f"{res['runtime_s']:.1f}s", f"{res['maxrss_MB']:.0f}MB")
    return 0 if res["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
