r"""G09-K Stage K5: trajectory (Monte Carlo) estimates of the weak PBME Hermite moments, the HCDC sources and the
corrected readout.  Definitions and gates: S20261114-04_RUNBOOK.md (K5 and Amendment 2).

Samples z ~ N(0, I_4), P_0 ~ g_sigma, signed weight w = z1^2 + z3^2 - 1, exact PBME characteristics
P_s = P_0 - s a(z).  Weak moments with the test function psi(P) = exp(-i k.P):
    m_n(k, s) = (1/N) sum_i h_n(z_i) exp(-i k.P_s,i),   h_n = w He_n / n!,
for the 46 even modes of order <= 4 (11 physical, 35 order-4) at the 40 Gauss-Legendre nodes of each t and at the four
endpoint times.  The same samples give the PBME baseline g_P(t), the sources Sin g_P(s) + S4 g_4(s), the Duhamel
correction (exact 11 x 11 propagators) and the D_G readout.  No stochastic Hermite re-projection of the ensemble is
performed; each sample is used once per (k, s) through its exact characteristic.

Telescoping check (Amendment 2): the empirical measure transported by exact characteristics solves the PBME Hermite
hierarchy exactly, and P A Q_{>=6} = 0, so  g_P^MC(t) + delta[S^MC](t) = e^{t L_P} P m^MC(0)  for every sample; the
residual of this identity is recorded per batch (W-norm on the 11 physical coefficients and D_G readout).

Usage: g09k_K5.py RUN_DIR --src SOURCE_ROOT --N N --b0 B0 --b1 B1     (batches B0 .. B1-1)
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import resource
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

from g09k_K34 import K_SET, NGL, SIGMA, T_SET, Setup  # noqa: E402
from hgcp.g09k_hcdc import a_of_z, mode_factorial, moments_wick, physical_u0, u_exact  # noqa: E402

ENTROPY = 2026111404          # SeedSequence entropy; spawn_key = (N index, batch index)
N_INDEX = {1000: 0, 10000: 1, 100000: 2}
CHUNK = 20000


def he1(n, x):
    if n == 0:
        return np.ones_like(x)
    if n == 1:
        return x
    if n == 2:
        return x * x - 1.0
    if n == 3:
        return x ** 3 - 3.0 * x
    if n == 4:
        return x ** 4 - 6.0 * x * x + 3.0
    raise ValueError(n)


def weights(z, modes):
    w = z[:, 0] ** 2 + z[:, 2] ** 2 - 1.0
    H = np.empty((z.shape[0], len(modes)))
    for j, n in enumerate(modes):
        h = w / mode_factorial(n)
        for a in range(4):
            if n[a]:
                h = h * he1(n[a], z[:, a])
        H[:, j] = h
    return H


def node_grid():
    x, wq = np.polynomial.legendre.leggauss(NGL)
    s_all, w_all = [], []
    for t in T_SET:
        s_all.append(0.5 * t * (x + 1.0))
        w_all.append(0.5 * t * wq)
    s = np.concatenate(s_all + [np.array(T_SET), np.zeros(1)])     # 4*NGL nodes, the 4 endpoints, then s = 0
    return s, np.array(w_all)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--src", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--b0", type=int, required=True)
    ap.add_argument("--b1", type=int, required=True)
    a = ap.parse_args()
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    S = Setup(a.src)
    sec, fib = S.sec, S.fib
    m4 = S.m4
    nK, nT, nM = len(K_SET), len(T_SET), len(m4)
    s_all, ws = node_grid()
    nS = len(s_all)
    end_idx = [nT * NGL + j for j in range(nT)]
    zero_idx = nT * NGL + nT
    Wd46 = np.array([float(mode_factorial(n)) for n in m4])
    # exact references
    EX = np.empty((nK, nS, nM), complex)
    for ik, kk in enumerate(K_SET):
        EX[ik] = moments_wick(np.repeat(kk[None], nS, 0), s_all, m4, sigma=SIGMA)
    UE = np.array([[u_exact(kk[None], t, SIGMA)[0] for t in T_SET] for kk in K_SET])          # (nK, nT, 4)
    U0 = physical_u0(SIGMA, K_SET)                                                             # (nK, 4)
    MATS = [S.mats(kk) for kk in K_SET]
    EP = np.empty((nK, nT, NGL, 11, 11), complex)
    ET = np.empty((nK, nT, 11, 11), complex)          # e^{t L_P}: telescoping-identity check (Amendment 2)
    for ik in range(nK):
        L = MATS[ik][0]
        for it, t in enumerate(T_SET):
            ET[ik, it] = expm(t * L)
            for i in range(NGL):
                EP[ik, it, i] = expm((t - s_all[it * NGL + i]) * L)
    DuG, S_sym = sec.DuG, fib.S_sym
    # pipeline self-check: the same source/propagation/readout path fed with the exact moments must reproduce the exact
    # readout (K3 acceptance, here through the K5 node grid and propagator cache)
    pipe = 0.0
    for ik in range(nK):
        L, Sin, S4 = MATS[ik]
        for it, t in enumerate(T_SET):
            sl = slice(it * NGL, (it + 1) * NGL)
            d = np.einsum("i,iab,ib->a", ws[it], EP[ik, it], EX[ik, sl, :11] @ Sin.T + EX[ik, sl, 11:] @ S4.T)
            ue = UE[ik, it]
            pipe = max(pipe, float(np.linalg.norm(DuG @ (EX[ik, end_idx[it], :11] + d) - ue) / np.linalg.norm(ue)))
    t_setup = time.perf_counter() - t_start

    nB = a.b1 - a.b0
    MH = np.empty((nB, nK, nS, nM), complex)
    SE = np.empty((nB, nK, nS, nM, 2), np.float32)
    batches = []
    for ib, b in enumerate(range(a.b0, a.b1)):
        tb = time.perf_counter()
        ss = np.random.SeedSequence(entropy=ENTROPY, spawn_key=(N_INDEX[a.N], b))
        rng = np.random.default_rng(ss)
        z = rng.standard_normal((a.N, 4))
        P0 = SIGMA * rng.standard_normal((a.N, 2))
        H = weights(z, m4)
        az = a_of_z(z)
        # rare-weight power sums of h_n
        hs = {"sum1": H.sum(0).tolist(), "sum2": (H ** 2).sum(0).tolist(), "sum3": (H ** 3).sum(0).tolist(),
              "sum4": (H ** 4).sum(0).tolist(), "maxabs": np.abs(H).max(0).tolist()}
        H2sum = (H ** 2).sum(0)
        for ik, kk in enumerate(K_SET):
            th = P0 @ kk
            ph = az @ kk
            accX = np.zeros((nM, nS))
            accY = np.zeros((nM, nS))
            accX2 = np.zeros((nM, nS))
            for c0 in range(0, a.N, CHUNK):
                sl = slice(c0, min(c0 + CHUNK, a.N))
                arg = np.multiply.outer(ph[sl], s_all)
                arg -= th[sl, None]
                X = np.cos(arg)
                Y = np.sin(arg)
                Hc = H[sl]
                accX += Hc.T @ X
                accY += Hc.T @ Y
                X *= X
                accX2 += (Hc * Hc).T @ X
            mre = accX / a.N
            mim = accY / a.N
            vre = (accX2 - a.N * mre ** 2) / (a.N - 1)
            vim = ((H2sum[:, None] - accX2) - a.N * mim ** 2) / (a.N - 1)
            MH[ib, ik] = (mre + 1j * mim).T
            SE[ib, ik, :, :, 0] = np.sqrt(np.maximum(vre, 0.0) / a.N).T
            SE[ib, ik, :, :, 1] = np.sqrt(np.maximum(vim, 0.0) / a.N).T
        # sources, Duhamel correction and readouts
        rec = {"batch": b, "seed_entropy": ENTROPY, "spawn_key": [N_INDEX[a.N], b], "rows": []}
        id_W, id_DG = 0.0, 0.0
        for ik, kk in enumerate(K_SET):
            L, Sin, S4 = MATS[ik]
            m0 = MH[ib, ik, zero_idx, :11]
            for it, t in enumerate(T_SET):
                sl = slice(it * NGL, (it + 1) * NGL)
                mP = MH[ib, ik, sl, :11]
                m4h = MH[ib, ik, sl, 11:]
                src_in = mP @ Sin.T
                src_4 = m4h @ S4.T
                d_in = np.einsum("i,iab,ib->a", ws[it], EP[ik, it], src_in)
                d_4 = np.einsum("i,iab,ib->a", ws[it], EP[ik, it], src_4)
                gP = MH[ib, ik, end_idx[it], :11]
                ue = UE[ik, it]
                nu = float(np.linalg.norm(ue))
                F = gP + d_in + d_4
                Ftel = ET[ik, it] @ m0
                id_W = max(id_W, S.wn(F - Ftel) / S.wn(sec.Bu @ ue))
                id_DG = max(id_DG, float(np.linalg.norm(DuG @ (F - Ftel))) / nu)
                rec["rows"].append({
                    "k": kk.tolist(), "t": t,
                    "pbme_DG": float(np.linalg.norm(DuG @ gP - ue)) / nu,
                    "pbme_sym": float(np.linalg.norm(S_sym @ gP - ue)) / nu,
                    "hcdc_DG": float(np.linalg.norm(DuG @ F - ue)) / nu,
                    "in_only_DG": float(np.linalg.norm(DuG @ (gP + d_in) - ue)) / nu,
                    "init_DG": float(np.linalg.norm(DuG @ m0 - U0[ik])) / float(np.linalg.norm(U0[ik]))})
        rec["telescoping_resid_W"] = id_W
        rec["telescoping_resid_DG"] = id_DG
        err = MH[ib] - EX
        rec["mom_err2_W"] = float(np.sum(Wd46 * np.abs(err) ** 2))
        zr = (MH[ib].real - EX.real) / SE[ib, ..., 0]
        zi = (MH[ib].imag - EX.imag) / SE[ib, ..., 1]
        rec["z_count"] = int(zr.size + zi.size)
        rec["z_exceed3"] = int(np.sum(np.abs(zr) > 3.0) + np.sum(np.abs(zi) > 3.0))
        rec["z_maxabs"] = float(max(np.abs(zr).max(), np.abs(zi).max()))
        rec["hstats"] = hs
        rec["sec"] = time.perf_counter() - tb
        batches.append(rec)
        print(f"batch {b} N={a.N} {rec['sec']:.1f}s exceed {rec['z_exceed3']}/{rec['z_count']}", flush=True)
    np.savez(run / f"g09k_K5_N{a.N}_b{a.b0:02d}_{a.b1:02d}.npz", m_hat=MH, se=SE, s_nodes=s_all, gl_weights=ws,
             k_set=K_SET, t_set=np.array(T_SET))
    res = {"spec": "G09-K K5", "host": platform.node(), "numpy": np.__version__, "sigma": SIGMA, "N": a.N,
           "b0": a.b0, "b1": a.b1, "n_gl": NGL, "T_SET": list(T_SET), "K_SET": K_SET.tolist(),
           "modes": [list(n) for n in m4], "exact_norm2_W": float(np.sum(Wd46 * np.abs(EX) ** 2)),
           "seed_entropy": ENTROPY, "chunk": CHUNK, "setup_sec": t_setup, "pipeline_exact_readout_max": pipe,
           "batches": batches,
           "peak_rss_mb_self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
           "elapsed_s": time.perf_counter() - t_start}
    (run / f"g09k_K5_N{a.N}_b{a.b0:02d}_{a.b1:02d}.json").write_text(json.dumps(res))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, (list, dict))}, indent=1))


if __name__ == "__main__":
    main()
