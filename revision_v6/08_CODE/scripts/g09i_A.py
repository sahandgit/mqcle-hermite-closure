#!/usr/bin/env python3
"""G09-I-A: exact derivation of the frozen-R force wave equation from the Gaussian-Hermite closure and verified identities.

Parts (all written to OUTDIR/g09i_A.json):
  A1 symbolic   QCLE force term 1/2 sum_j {d_j h, d_{P_j} rho_W} -> D_t u0 = div(F^T u), D_t u = F grad u0 (sympy, general F, a);
                D_t^2 u0 = div(Gamma grad u0); symbol of K = -div(Gamma grad) is k^T Gamma k; rotation -i[h, rho] -> 2 b x u.
  A2 hermite    submitted generator (mqcle.hermite, imported read-only): G_H,j B_u = B_u G_j and R_H B_u = B_u Omega (both
                trace conventions, many force configurations); exp(i k.G_H) B_u = B_u exp(i k.G); physical-sector spectrum.
  A3 operator   Gamma >= 0, ellipticity constant for rank two; K symbol against FFT on an analytic Gaussian (Hessians).
  A4 symbol     closed form U_F(k, t) against scipy expm (ranks 0, 1, 2, near-singular; small |k|; negative t) and against
                hgcp.reference.exact_force_fourier (the validated G07 Fourier propagator).
  A5 recon      vector reconstruction u(t) = u + F grad[S_t u0 + K^-1 (I - C_t) div F^T u] (symbol level), the unified form
                I + S_t calA + I_t calA^2, zero-frequency limits and the cancellation-free (sinc) evaluation.
  A6 poisson    Poisson/spherical-mean kernels: constants (S_t 1 = t, I_t 1 = t^2/2, C_t 1 = 1), plane waves for several
                Gamma (isotropic, anisotropic, rotated, near-singular, rank one), the Bessel identity, Gaussian vs FFT.
  A7 invariants unitarity, reality (Hermiticity), reversibility, semigroup, conserved k = 0 block (trace and integral of u).
  A8 transverse n = f1 x f2 component and in-range modes orthogonal to F k are pure translations.
  A9 taylor     U(t) - sum_{m<=3} (t calA)^m/m! = O(t^4).
  A10 rank      rank 0 (translation), rank 1 (three channels, hgcp.translation.channels_for), ||U_F - U_F1|| <= t|(F-F1)k|.
  A11 compose   U_F2(t2) U_F1(t1) has a non-symmetric u-u block; every single exp(i t A(v)) has a symmetric one.
Usage: g09i_A.py OUTDIR [--src SUBMITTED_ROOT]
"""
import sys
sys.dont_write_bytecode = True          # never write caches into the submitted package
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
from hgcp.g09i_wave import (A_of, ForceGeom, Field, GaussTerm, PlaneWaveTerm, kernel_apply, rule_nodes,  # noqa: E402
                            symbol_U)
from hgcp.g09g_sector import u_form  # noqa: E402
from hgcp.reference import exact_force_fourier, trig_grid  # noqa: E402
from hgcp.translation import channels_for  # noqa: E402


def src_mtime(src_root):
    return max(os.path.getmtime(os.path.join(r, f)) for r, _, fs in os.walk(pathlib.Path(src_root) / "src") for f in fs)


def rot(phi):
    return np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])


def configs():
    """Force matrices F (3 x 2) and scalar gradients a used throughout."""
    rng = np.random.default_rng(20261114)
    out = {}
    for kap, lam in ((1.0, 1.0), (1.0, 0.5), (1.0, 0.1)):
        out[f"lvc_{kap:g}_{lam:g}"] = (np.array([[0.0, lam], [0.0, 0.0], [kap, 0.0]]), np.zeros(2))
        out[f"lvc_{kap:g}_{lam:g}_rot30"] = (np.array([[0.0, lam], [0.0, 0.0], [kap, 0.0]]) @ rot(np.pi / 6), np.zeros(2))
    out["g07_ci"] = (np.array([[0.0, 0.8], [0.0, 0.0], [1.0, 0.0]]), np.array([1.5, -1.0]))
    out["generic"] = (rng.normal(size=(3, 2)), rng.normal(size=2))
    U, _, Vt = np.linalg.svd(rng.normal(size=(3, 2)), full_matrices=False)
    for s2 in (1e-3, 1e-8):
        out[f"near_singular_{s2:g}"] = ((U * np.array([1.0, s2])) @ Vt, np.array([0.3, -0.2]))
    out["rank1"] = (np.outer(U[:, 0], Vt[0]) * 0.9, np.array([0.3, -0.2]))
    out["rank0"] = (np.zeros((3, 2)), np.array([0.3, -0.2]))
    return out


# ---------------------------------------------------------------------------------------------------- A1
def part_symbolic():
    import sympy as sp
    P1, P2, t = sp.symbols("P1 P2 t", real=True)
    a = sp.symbols("a1 a2", real=True)
    f = sp.Matrix(3, 2, lambda i, j: sp.Symbol(f"f{i}{j}", real=True))
    u0 = sp.Function("u0")(P1, P2)
    uv = [sp.Function(n)(P1, P2) for n in ("ux", "uy", "uz")]
    I2 = sp.eye(2)
    sx, sy, sz = sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])
    sig = (sx, sy, sz)
    rho = (u0 * I2 + sum((uv[i] * sig[i] for i in range(3)), sp.zeros(2))) / 2
    Ps = (P1, P2)
    T = sp.zeros(2)
    for j in range(2):
        dh = a[j] * I2 + sum((f[i, j] * sig[i] for i in range(3)), sp.zeros(2))
        dr = rho.diff(Ps[j])
        T += (dh * dr + dr * dh) / 2
    du0 = sp.simplify((T.trace()).expand())
    du = [sp.simplify(((sig[i] * T).trace()).expand()) for i in range(3)]
    grad = lambda g: [g.diff(P1), g.diff(P2)]  # noqa: E731
    # claimed: d_t u0 = a.grad u0 + div(F^T u),  d_t u_i = a.grad u_i + (F grad u0)_i
    divFTu = sum(sum(f[i, j] * uv[i] for i in range(3)).diff(Ps[j]) for j in range(2))
    r0 = sp.simplify(du0 - (a[0] * u0.diff(P1) + a[1] * u0.diff(P2) + divFTu))
    ri = [sp.simplify(du[i] - (a[0] * uv[i].diff(P1) + a[1] * uv[i].diff(P2) + sum(f[i, j] * grad(u0)[j] for j in range(2))))
          for i in range(3)]
    # wave equation: apply D_t twice using the system (moving frame): D_t u0 = div F^T u, D_t u = F grad u0
    Dtu = [sum(f[i, j] * grad(u0)[j] for j in range(2)) for i in range(3)]
    Dt2u0 = sum(sum(f[i, j] * Dtu[i] for i in range(3)).diff(Ps[j]) for j in range(2))
    Gam = f.T * f
    divGgrad = sum(sum(Gam[j, l] * u0.diff(Ps[l]) for l in range(2)).diff(Ps[j]) for j in range(2))
    rw = sp.simplify((Dt2u0 - divGgrad).expand())
    # symbol: -div(Gamma grad) e^{i k.P} = (k^T Gamma k) e^{i k.P}
    k1, k2 = sp.symbols("k1 k2", real=True)
    e = sp.exp(sp.I * (k1 * P1 + k2 * P2))
    Ke = -sum(sum(Gam[j, l] * e.diff(Ps[l]) for l in range(2)).diff(Ps[j]) for j in range(2))
    kv = sp.Matrix([k1, k2])
    rs = sp.simplify(Ke / e - (kv.T * Gam * kv)[0])
    # rotation: -i [h, rho] with h = Vb I + b.sigma  ->  d_t u = 2 b x u
    b = sp.symbols("b1 b2 b3", real=True)
    h = sp.Symbol("Vb", real=True) * I2 + sum((b[i] * sig[i] for i in range(3)), sp.zeros(2))
    Rt = -sp.I * (h * rho - rho * h)
    du_rot = [sp.simplify(((sig[i] * Rt).trace()).expand()) for i in range(3)]
    bxu = sp.Matrix(b).cross(sp.Matrix(uv))
    rr = [sp.simplify(du_rot[i] - 2 * bxu[i]) for i in range(3)]
    rr0 = sp.simplify(Rt.trace())
    ok = all(x == 0 for x in [r0, *ri, rw, rs, *rr, rr0])
    return {"force_u0_residual": str(r0), "force_u_residuals": [str(x) for x in ri], "wave_residual": str(rw),
            "symbol_residual": str(rs), "rotation_residuals": [str(x) for x in rr], "rotation_trace": str(rr0),
            "PASS": bool(ok)}


# ---------------------------------------------------------------------------------------------------- A2
def part_hermite(src_root):
    from hgcp.g09g_sector import Sector
    m0 = src_mtime(src_root)
    sec = Sector(src_root)
    rng = np.random.default_rng(7)
    rows, worst = [], 0.0
    for name, (F, a) in configs().items():
        for conv in ("full", "traceless"):
            for trial in range(2):
                b = rng.normal(size=3) if trial else np.zeros(3)
                tr_ = rng.normal(size=2) * 0.3 if trial else np.zeros(2)
                f_list = [F[:, 0], F[:, 1]]
                RH, GH = sec.hermite(b, f_list, list(a), list(tr_), tr=0.0, convention=conv)
                Om, Gu = u_form(b, f_list, list(a), list(tr_))
                eG = max(float(np.abs(GH[j] @ sec.Bu - sec.Bu @ Gu[j]).max()) for j in range(2))
                eR = float(np.abs(RH @ sec.Bu - sec.Bu @ Om).max())
                k = rng.normal(size=2) * 2
                X = 1j * np.einsum("j,jab->ab", k, GH)
                Xu = 1j * np.einsum("j,jab->ab", k, Gu)
                eE = float(np.abs(expm(X) @ sec.Bu - sec.Bu @ expm(Xu)).max())
                # spectrum of the physical-sector symbol: k.a + k.t +/- |F k|, k.a + k.t (twice)
                ev = np.sort(np.linalg.eigvalsh(np.einsum("j,jab->ab", k, Gu)))
                w = np.linalg.norm(F @ k)
                s0 = k @ (a + tr_)
                eS = float(np.abs(ev - np.sort([s0 - w, s0, s0, s0 + w])).max())
                worst = max(worst, eG, eR, eE, eS)
                rows.append({"config": name, "convention": conv, "rotation": bool(trial), "GH_Bu_minus_Bu_G": eG,
                             "RH_Bu_minus_Bu_Omega": eR, "exp_intertwining": eE, "phys_spectrum": eS})
    m1 = src_mtime(src_root)
    return {"rows": rows, "worst": worst, "src_mtime_before": m0, "src_mtime_after": m1, "modes": len(sec.modes),
            "PASS": bool(worst < 1e-12 and m0 == m1)}


# ---------------------------------------------------------------------------------------------------- A3
def part_operator():
    out = []
    for name, (F, a) in configs().items():
        G = F.T @ F
        lam = np.linalg.eigvalsh(G)
        sv = np.linalg.svd(F, compute_uv=False)
        out.append({"config": name, "Gamma": G.tolist(), "eig_Gamma": lam.tolist(), "singular_values": sv.tolist(),
                    "rank2_elliptic": bool(lam[0] > 1e-12 * max(lam[1], 1e-300)),
                    "eig_vs_sv2": float(np.abs(np.sort(lam) - np.sort(sv ** 2)).max())})
    # symbol check against the analytic Hessian of an anisotropic Gaussian: -div(Gamma grad g) vs ifft(k^T Gamma k g_hat)
    F, _ = configs()["lvc_1_0.5_rot30"]
    G = F.T @ F
    g = GaussTerm((0.2, -0.1), np.array([[0.09, 0.02], [0.02, 0.05]]))
    L, N = 6.0, 256
    xs, ys, kx, ky, dx = trig_grid((-L, L, -L, L), N)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    D = g.derivs(X, Y, 2)
    Kg = -(G[0, 0] * D[(2, 0)] + 2 * G[0, 1] * D[(1, 1)] + G[1, 1] * D[(0, 2)])
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    sym = G[0, 0] * KX ** 2 + 2 * G[0, 1] * KX * KY + G[1, 1] * KY ** 2
    Kf = np.fft.ifft2(sym * np.fft.fft2(D[(0, 0)])).real
    err = float(np.abs(Kf - Kg).max() / np.abs(Kg).max())
    return {"configs": out, "symbol_vs_fft_relmax": err, "PASS": bool(err < 1e-10)}


# ---------------------------------------------------------------------------------------------------- A4
def part_symbol():
    rng = np.random.default_rng(11)
    worst, rows = 0.0, []
    for name, (F, a) in configs().items():
        ks = np.concatenate([rng.normal(size=(20, 2)) * 3, rng.normal(size=(5, 2)) * 1e-9, np.zeros((1, 2))])
        e = 0.0
        for t in (0.37, 2.0, -1.3, 7.5):
            U = symbol_U(ks, t, F, a)
            for i, k in enumerate(ks):
                X = 1j * t * ((k @ a) * np.eye(4) + A_of(F @ k))
                e = max(e, float(np.abs(U[i] - expm(X)).max()))
        # same multiplier as the validated G07 Fourier propagator
        L, N = 5.0, 32
        xs, ys, kx, ky, dx = trig_grid((-L, L, -L, L), N)
        Uh = rng.normal(size=(4, N, N)) + 1j * rng.normal(size=(4, N, N))
        R = exact_force_fourier(Uh, kx, ky, F, a, 1.7)
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        Us = symbol_U(np.stack([KX.ravel(), KY.ravel()], 1), 1.7, F, a)
        mine = np.einsum("kab,bk->ak", Us, Uh.reshape(4, -1)).reshape(4, N, N)
        eref = float(np.abs(mine - R).max() / np.abs(R).max())
        worst = max(worst, e, eref)
        rows.append({"config": name, "vs_expm": e, "vs_reference_py": eref})
    return {"rows": rows, "worst": worst, "PASS": bool(worst < 1e-12)}


# ---------------------------------------------------------------------------------------------------- A5
def part_recon():
    rng = np.random.default_rng(13)
    worst = 0.0
    for name, (F, a) in configs().items():
        for _ in range(20):
            k = rng.normal(size=2) * rng.choice([1e-9, 1e-4, 1.0, 5.0])
            t = rng.uniform(-3, 3)
            v = F @ k
            w = np.linalg.norm(v)
            S = t * np.sinc(t * w / np.pi)
            Ic = 0.5 * t * t * np.sinc(t * w / (2 * np.pi)) ** 2          # (1 - cos t w)/w^2
            Cc = np.cos(t * w)
            u = rng.normal(size=4) + 1j * rng.normal(size=4)
            # moving frame (drop e^{i t a.k}); formulas of the specification
            u0t = Cc * u[0] + S * (1j * v @ u[1:])
            ut = u[1:] + 1j * v * (S * u[0] + Ic * (1j * v @ u[1:]))
            ex = expm(1j * t * A_of(v)) @ u
            # unified form I + S calA + I calA^2 with calA <-> i A(v)
            Av = 1j * A_of(v)
            uni = u + S * (Av @ u) + Ic * (Av @ Av @ u)
            worst = max(worst, float(np.abs(np.r_[u0t, ut] - ex).max()), float(np.abs(uni - ex).max()))
    # zero-frequency limits and cancellation: S -> t, (1 - cos t w)/w^2 -> t^2/2
    t = 1.3
    lim = []
    for w in (1e-2, 1e-5, 1e-8, 1e-12, 0.0):
        S = t * np.sinc(t * w / np.pi)
        Ic = 0.5 * t * t * np.sinc(t * w / (2 * np.pi)) ** 2
        naive = (1 - np.cos(t * w)) / w ** 2 if w > 0 else float("nan")
        exact_S = t - w * w * t ** 3 / 6 + w ** 4 * t ** 5 / 120
        exact_I = t * t / 2 - w * w * t ** 4 / 24 + w ** 4 * t ** 6 / 720
        lim.append({"w": w, "S_minus_series": abs(S - exact_S), "I_minus_series": abs(Ic - exact_I),
                    "naive_I_relerr": (abs(naive - exact_I) / exact_I) if w > 0 else None})
    ok_lim = all(r["S_minus_series"] < 1e-12 and r["I_minus_series"] < 1e-12 for r in lim)
    return {"worst_symbol_identity": worst, "limits": lim, "PASS": bool(worst < 1e-12 and ok_lim)}


# ---------------------------------------------------------------------------------------------------- A6
def part_poisson():
    from scipy.integrate import quad
    from scipy.special import j0
    out = {"constants": [], "plane_waves": [], "bessel": [], "gauss": []}
    cfg = configs()
    sel = ["lvc_1_1", "lvc_1_0.1", "lvc_1_0.5_rot30", "generic", "near_singular_1e-08", "rank1"]
    n = 96
    P = np.array([[0.3, -0.7], [1.1, 0.4]])
    worst = 0.0
    for name in sel:
        F, a = cfg[name]
        geom = ForceGeom(F, None)
        for t in (0.1, 1.0, 3.0):
            X, Y, WS, WI, WG, D = rule_nodes(P, t, geom, n, n, "uniform")
            cS = float(np.abs(WS.sum(axis=(1, 2)) - t).max())
            cI = float(np.abs(WI.sum(axis=(1, 2)) - t * t / 2).max())
            cC = float(np.abs(WS.sum(axis=(1, 2)) / t - 1.0).max())
            out["constants"].append({"config": name, "t": t, "S1": cS, "I1": cI, "C1": cC})
            worst = max(worst, cS / t, cI / t ** 2, cC)
            for kv in ((1.0, 0.0), (0.0, 2.5), (3.0, -2.0), (6.0, 4.0)):
                term = PlaneWaveTerm(kv, 0.4)
                q = kernel_apply(term, P, t, geom, n, n, "uniform", extra=True)
                w = np.linalg.norm(F @ np.array(kv))
                f0 = np.cos(P @ np.array(kv) + 0.4)
                S_ex = (np.sin(w * t) / w if w > 0 else t) * f0
                I_ex = ((1 - np.cos(w * t)) / w ** 2 if w > 1e-6 else t * t / 2) * f0
                C_ex = np.cos(w * t) * f0
                e = {"S": float(np.abs(q["S"] - S_ex).max()), "I": float(np.abs(q["I"] - I_ex).max()),
                     "Cgrad": float(np.abs(q["Cgrad"] - C_ex).max()), "Chess": float(np.abs(q["Chess"] - C_ex).max())}
                out["plane_waves"].append({"config": name, "t": t, "k": kv, "omega_t": w * t, **e})
                worst = max(worst, max(e.values()) / max(1.0, t * t))
    for x in (0.1, 1.0, 10.0, 50.0):
        val = quad(lambda p: j0(x * np.sin(p)) * np.sin(p), 0, np.pi / 2, limit=400, epsabs=1e-14, epsrel=1e-13)[0]
        out["bessel"].append({"x": x, "error": abs(val - np.sin(x) / x)})
    # Gaussian: S_t g, I_t g, C_t g against FFT multipliers on a grid (rotated anisotropic Gamma)
    F, a = cfg["lvc_1_0.5_rot30"]
    geom = ForceGeom(F, None)
    g = GaussTerm((0.2, -0.1), np.array([[0.09, 0.02], [0.02, 0.05]]))
    L, N = 8.0, 256
    xs, ys, kx, ky, dx = trig_grid((-L, L, -L, L), N)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    w = np.sqrt(np.sum((F @ np.stack([KX.ravel(), KY.ravel()])) ** 2, axis=0)).reshape(N, N)
    gh = np.fft.fft2(g.derivs(X, Y, 0)[(0, 0)])
    rng = np.random.default_rng(5)
    idx = rng.choice(N * N, 300, replace=False)
    Pq = np.stack([X.ravel()[idx], Y.ravel()[idx]], 1)
    for t in (0.5, 2.0):
        mS = t * np.sinc(t * w / np.pi)
        mI = 0.5 * t * t * np.sinc(t * w / (2 * np.pi)) ** 2
        mC = np.cos(t * w)
        refs = {k: np.fft.ifft2(m * gh).real.ravel()[idx] for k, m in (("S", mS), ("I", mI), ("C", mC))}
        q = kernel_apply(g, Pq, t, geom, 128, 128, "geometric", extra=True)
        e = {"S": float(np.abs(q["S"] - refs["S"]).max()), "I": float(np.abs(q["I"] - refs["I"]).max()),
             "Cgrad": float(np.abs(q["Cgrad"] - refs["C"]).max()), "Chess": float(np.abs(q["Chess"] - refs["C"]).max())}
        out["gauss"].append({"t": t, **e})
        worst = max(worst, max(e.values()))
    out["worst_scaled"] = worst
    out["bessel_worst"] = max(r["error"] for r in out["bessel"])
    out["PASS"] = bool(worst < 1e-10 and out["bessel_worst"] < 1e-12)
    return out


# ---------------------------------------------------------------------------------------------------- A7-A11
def part_invariants():
    rng = np.random.default_rng(17)
    res = {"unitarity": 0.0, "reality": 0.0, "reversibility": 0.0, "semigroup": 0.0, "k0_block": 0.0}
    for name, (F, a) in configs().items():
        ks = rng.normal(size=(30, 2)) * 3
        for t1, t2 in ((0.7, 1.9), (-1.1, 2.4)):
            U1, U2, U12 = symbol_U(ks, t1, F, a), symbol_U(ks, t2, F, a), symbol_U(ks, t1 + t2, F, a)
            sv = np.linalg.svd(U1, compute_uv=False)
            res["unitarity"] = max(res["unitarity"], float(np.abs(sv - 1).max()))
            res["reality"] = max(res["reality"], float(np.abs(symbol_U(-ks, t1, F, a) - U1.conj()).max()))
            res["reversibility"] = max(res["reversibility"],
                                       float(np.abs(np.einsum("kab,kbc->kac", symbol_U(ks, -t1, F, a), U1) - np.eye(4)).max()))
            res["semigroup"] = max(res["semigroup"], float(np.abs(np.einsum("kab,kbc->kac", U2, U1) - U12).max()))
            res["k0_block"] = max(res["k0_block"], float(np.abs(symbol_U(np.zeros((1, 2)), t1, F, a)[0] - np.eye(4)).max()))
    return {**res, "PASS": bool(max(res.values()) < 1e-12)}


def part_transverse():
    rng = np.random.default_rng(19)
    worst_n, worst_w = 0.0, 0.0
    for name, (F, a) in configs().items():
        if np.linalg.matrix_rank(F, tol=1e-6) < 2:
            continue
        nrm = np.cross(F[:, 0], F[:, 1])
        nrm = nrm / np.linalg.norm(nrm)
        ks = rng.normal(size=(30, 2)) * 3
        for t in (0.8, 3.1):
            U = symbol_U(ks, t, F, a)
            ph = np.exp(1j * t * (ks @ a))
            e_n = np.r_[0.0, nrm]
            worst_n = max(worst_n, float(np.abs(np.einsum("kab,b->ka", U, e_n) - ph[:, None] * e_n[None]).max()))
            for i, k in enumerate(ks):
                v = F @ k
                wv = np.cross(nrm, v)               # in range(F), orthogonal to F k
                wv = np.r_[0.0, wv / np.linalg.norm(wv)]
                worst_w = max(worst_w, float(np.abs(U[i] @ wv - ph[i] * wv).max()))
    return {"normal_component": worst_n, "in_range_transverse": worst_w, "PASS": bool(max(worst_n, worst_w) < 1e-12)}


def part_taylor():
    F, a = configs()["generic"]
    k = np.array([[0.9, -1.4]])
    X = 1j * ((k[0] @ a) * np.eye(4) + A_of(F @ k[0]))
    rows = []
    for t in (0.2, 0.1, 0.05, 0.025, 0.0125):
        U = symbol_U(k, t, F, a)[0]
        T3 = np.eye(4) + t * X + (t * X) @ (t * X) / 2 + (t * X) @ (t * X) @ (t * X) / 6
        rows.append({"t": t, "err": float(np.abs(U - T3).max())})
    sl = [np.log(rows[i]["err"] / rows[i + 1]["err"]) / np.log(2) for i in range(len(rows) - 1)]
    return {"rows": rows, "observed_orders": sl, "PASS": bool(abs(np.mean(sl[1:]) - 4.0) < 0.1)}


def part_rank():
    cfg = configs()
    rng = np.random.default_rng(23)
    ks = rng.normal(size=(40, 2)) * 3
    out = {}
    F, a = cfg["rank0"]
    out["rank0"] = float(np.abs(symbol_U(ks, 1.7, F, a) - np.exp(1j * 1.7 * (ks @ a))[:, None, None] * np.eye(4)).max())
    F, a = cfg["rank1"]
    ch = channels_for(F, a)
    e1 = 0.0
    for t in (0.6, 2.2):
        U = symbol_U(ks, t, F, a)
        Uc = sum(np.exp(1j * t * (ks @ g))[:, None, None] * Pi[None] for Pi, g, _ in ch)
        e1 = max(e1, float(np.abs(U - Uc).max()))
    out["rank1_channels"] = e1
    rows = []
    for name in ("near_singular_0.001", "near_singular_1e-08", "lvc_1_0.1"):
        F, a = cfg[name]
        U_, s, Wt = np.linalg.svd(F, full_matrices=False)
        F1 = s[0] * np.outer(U_[:, 0], Wt[0])
        viol = 0.0
        ratio = []
        for t in (0.5, 3.0):
            d = np.linalg.norm(symbol_U(ks, t, F, a) - symbol_U(ks, t, F1, a), ord=2, axis=(1, 2))
            bnd = t * np.linalg.norm((F - F1) @ ks.T, axis=0)
            viol = max(viol, float(np.max(d - bnd)))
            ratio.append(float(np.max(d / np.maximum(bnd, 1e-300))))
        rows.append({"config": name, "s2": float(s[1]), "max(diff - bound)": viol, "max diff/bound": max(ratio)})
    out["rank_reduction_E4"] = rows
    out["PASS"] = bool(out["rank0"] < 1e-13 and e1 < 1e-12 and all(r["max(diff - bound)"] <= 1e-12 for r in rows))
    return out


def part_compose():
    rng = np.random.default_rng(29)
    F1 = np.array([[0.0, 0.5], [0.0, 0.0], [1.0, 0.0]])
    F2 = np.array([[0.0, 0.5], [0.0, 0.0], [1.0, 0.0]]) @ rot(0.9) + np.array([[0, 0], [0.4, -0.3], [0, 0]])
    ks = rng.normal(size=(50, 2)) * 2
    P = np.einsum("kab,kbc->kac", symbol_U(ks, 1.3, F2), symbol_U(ks, 0.8, F1))
    B = P[:, 1:, 1:]
    asym_prod = float(np.abs(B - np.transpose(B, (0, 2, 1))).max())
    # every single-ellipse propagator exp(i t A(v)) has a symmetric u-u block
    single = symbol_U(ks, 2.1, F2)[:, 1:, 1:]
    asym_single = float(np.abs(single - np.transpose(single, (0, 2, 1))).max())
    comm = float(np.abs(A_of(F1 @ ks[0]) @ A_of(F2 @ ks[0]) - A_of(F2 @ ks[0]) @ A_of(F1 @ ks[0])).max())
    return {"product_uu_antisymmetric_max": asym_prod, "single_uu_antisymmetric_max": asym_single,
            "commutator_norm_example": comm, "PASS": bool(asym_prod > 1e-2 and asym_single < 1e-13)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--src", default=str(ROOT.parent))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    res = {}
    for name, fn in (("A1_symbolic", part_symbolic), ("A2_hermite", lambda: part_hermite(a.src)),
                     ("A3_operator", part_operator), ("A4_symbol", part_symbol), ("A5_recon", part_recon),
                     ("A6_poisson", part_poisson), ("A7_invariants", part_invariants),
                     ("A8_transverse", part_transverse), ("A9_taylor", part_taylor), ("A10_rank", part_rank),
                     ("A11_compose", part_compose)):
        t1 = time.perf_counter()
        res[name] = fn()
        res[name]["seconds"] = time.perf_counter() - t1
        print(f"{name}: PASS={res[name]['PASS']} ({res[name]['seconds']:.1f}s)", flush=True)
    res["ALL_PASS"] = all(v["PASS"] for v in res.values() if isinstance(v, dict))
    res["runtime_s"] = time.perf_counter() - t0
    res["maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    (out / "g09i_A.json").write_text(json.dumps(res, indent=1, default=float))
    print("ALL_PASS", res["ALL_PASS"], f"{res['runtime_s']:.1f}s", f"{res['maxrss_MB']:.0f}MB")
    return 0 if res["ALL_PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
