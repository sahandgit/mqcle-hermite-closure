r"""G09-K Stages K3-K4: exact references, algebraic acceptance test, deterministic correction analysis.

Definitions and gates: S20261114-04_RUNBOOK.md.  sigma = 1, t in {0.05, 0.2, 0.5, 1}, eight nonzero Fourier modes.
Parts: main (references, acceptance, decomposition, orders, readouts, leakage, truncation study, time series)
       dop  (independent DOP853 integration of the correction ODE)
Usage: g09k_K34.py RUN_DIR --src SOURCE_ROOT --part main|dop
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.linalg import expm  # noqa: E402

from hgcp.g09h_fiber import Fiber  # noqa: E402
from hgcp.g09j_prop import two_sided_U  # noqa: E402
from hgcp.g09k_hcdc import (F_mat, duhamel_gl, even_modes, moments_gh, moments_wick,  # noqa: E402
                            mult_matrices_gh, mult_matrices_ladder, physical_u0, u_exact)
from hgcp.reference import exact_force_fourier  # noqa: E402

SIGMA = 1.0
T_SET = (0.05, 0.2, 0.5, 1.0)
K_SET = np.array([[1, 0], [0, 1], [2, 0], [0, 2], [1, 1], [1.5, -1.5], [-1, 2], [0.5, 0.25]], float)
NGL = 40


class Setup:
    def __init__(self, src):
        self.fib = Fiber(src)
        sec = self.fib.sec
        self.sec = sec
        self.m2 = even_modes(2)
        self.m4 = even_modes(4)
        self.q4 = [n for n in self.m4 if sum(n) == 4]
        m6 = even_modes(6)
        A6 = mult_matrices_gh(m6)
        iP = [m6.index(n) for n in self.m2]
        i4 = [m6.index(n) for n in self.q4]
        self.A_PP = A6[:, iP][:, :, iP]
        self.A_P4 = A6[:, iP][:, :, i4]
        self.A_4P = A6[:, i4][:, :, iP]
        F = F_mat()
        _, self.GH = sec.hermite(np.zeros(3), [F[:, 0], F[:, 1]], [0.0, 0.0], [0.0, 0.0], tr=0.0, convention="traceless")
        self.Wd = np.array([float(np.prod([math.factorial(c) for c in n])) for n in self.m2])
        self.W4 = np.array([float(np.prod([math.factorial(c) for c in n])) for n in self.q4])

    def mats(self, k):
        L = 1j * np.einsum("j,jmn->mn", k, self.GH)
        Sin = 1j * np.einsum("j,jmn->mn", k, self.GH - self.A_PP)
        S4 = -1j * np.einsum("j,jmn->mn", k, self.A_P4)
        return L, Sin, S4

    def moments(self, k, s):
        g = moments_wick(np.repeat(k[None], len(s), 0), np.asarray(s), self.m4, sigma=SIGMA)
        return g[:, :11], g[:, 11:]

    def wn(self, c):
        return float(np.sqrt(np.sum(self.Wd * np.abs(c) ** 2)))

    def eps_phys(self, c):
        r = c - self.sec.Bu @ (self.sec.DuW @ c)
        return self.wn(r) / max(self.wn(c), 1e-300)


def part_main(S):
    out = {"refA": {}, "refB": {}, "accept": [], "orders": {}, "consistency": {}, "trunc": [], "series": {}}
    F = F_mat()
    sec, fib = S.sec, S.fib
    # ---------------- Reference A: three independent u-space propagators
    ra = 0.0
    for t in T_SET:
        ue = u_exact(K_SET, t, SIGMA)
        u2 = np.einsum("kab,kb->ka", two_sided_U(np.zeros(3), F, np.zeros(2), K_SET, t), physical_u0(SIGMA, K_SET))
        u6 = np.array([exact_force_fourier(physical_u0(SIGMA, kk[None])[0][:, None, None], np.array([kk[0]]),
                                           np.array([kk[1]]), F, None, t)[:, 0, 0] for kk in K_SET])
        ra = max(ra, float(np.abs(ue - u2).max()), float(np.abs(ue - u6).max()))
    out["refA"]["max_diff_expm_twosided_G06"] = ra
    # sector invariance: e^{tL} B_u u0 = B_u e^{t M} u0
    si = 0.0
    for kk in K_SET:
        L, _, _ = S.mats(kk)
        for t in T_SET:
            si = max(si, float(np.abs(expm(t * L) @ (sec.Bu @ physical_u0(SIGMA, kk[None])[0])
                                      - sec.Bu @ u_exact(kk[None], t, SIGMA)[0]).max()))
    out["refA"]["sector_invariance"] = si
    # ---------------- Reference B: Wick vs Gauss-Hermite (all 46 modes, all (k, t))
    rb, conv = 0.0, 0.0
    for t in T_SET:
        gw = moments_wick(K_SET, np.full(len(K_SET), t), S.m4, SIGMA)
        g96 = moments_gh(K_SET, np.full(len(K_SET), t), S.m4, SIGMA, nq=96)
        g128 = moments_gh(K_SET, np.full(len(K_SET), t), S.m4, SIGMA, nq=128)
        sc = np.abs(gw).max(axis=1, keepdims=True)
        rb = max(rb, float((np.abs(gw - g128) / sc).max()))
        conv = max(conv, float((np.abs(g96 - g128) / sc).max()))
    out["refB"] = {"wick_vs_gh128_rel": rb, "gh96_vs_gh128_rel": conv}
    # ---------------- acceptance test and decomposition
    S_sym, DuW, DuG = fib.S_sym, sec.DuW, sec.DuG
    for kk in K_SET:
        L, Sin, S4 = S.mats(kk)
        for t in T_SET:
            def src_all(s):
                gP, g4 = S.moments(kk, s)
                return gP @ Sin.T + g4 @ S4.T

            def src_in(s):
                gP, _ = S.moments(kk, s)
                return gP @ Sin.T

            def src_4(s):
                _, g4 = S.moments(kk, s)
                return g4 @ S4.T

            d = duhamel_gl(L, t, src_all, NGL)
            d_in = duhamel_gl(L, t, src_in, NGL)
            d_4 = duhamel_gl(L, t, src_4, NGL)
            gP, g4 = S.moments(kk, np.array([t]))
            gP, g4 = gP[0], g4[0]
            ue = u_exact(kk[None], t, SIGMA)[0]
            fe = sec.Bu @ ue
            nf = S.wn(fe)
            nu = float(np.linalg.norm(ue))
            rec = {"k": kk.tolist(), "t": t, "norm_f": nf,
                   "accept_rel": S.wn(gP + d - fe) / nf,
                   "split_consistency": S.wn(d - d_in - d_4) / max(S.wn(d), 1e-300),
                   "pbme_err_W": S.wn(gP - fe) / nf,
                   "err_with_in_only_W": S.wn(gP + d_in - fe) / nf,
                   "err_with_4_only_W": S.wn(gP + d_4 - fe) / nf,
                   "norm_delta_W": S.wn(d) / nf, "norm_delta_in_W": S.wn(d_in) / nf, "norm_delta_4_W": S.wn(d_4) / nf,
                   "readout_pbme_DW": float(np.linalg.norm(DuW @ gP - ue)) / nu,
                   "readout_pbme_DG": float(np.linalg.norm(DuG @ gP - ue)) / nu,
                   "readout_pbme_sym": float(np.linalg.norm(S_sym @ gP - ue)) / nu,
                   "readout_corr_DW": float(np.linalg.norm(DuW @ (gP + d) - ue)) / nu,
                   "readout_corr_DG": float(np.linalg.norm(DuG @ (gP + d) - ue)) / nu,
                   "readout_in_only_DG": float(np.linalg.norm(DuG @ (gP + d_in) - ue)) / nu,
                   "readout_4_only_DG": float(np.linalg.norm(DuG @ (gP + d_4) - ue)) / nu,
                   "eps_phys_pbme": S.eps_phys(gP), "eps_phys_corrected": S.eps_phys(gP + d),
                   "norm_g4_W_rel": float(np.sqrt(np.sum(S.W4 * np.abs(g4) ** 2))) / nf,
                   "source_in_t_W": S.wn(Sin @ gP) / nf, "source_4_t_W": S.wn(S4 @ g4) / nf,
                   "delta": [[float(x.real), float(x.imag)] for x in d]}
            out["accept"].append(rec)
    out["accept_max"] = max(r["accept_rel"] for r in out["accept"])
    # ---------------- short-time orders and the K1 consistency check
    od = []
    for kk in K_SET:
        L, Sin, S4 = S.mats(kk)
        f0 = sec.Bu @ physical_u0(SIGMA, kk[None])[0]
        Sin0 = Sin @ f0
        lim4 = 0.5 * (S4 @ (1j * np.einsum("j,jmn->mn", kk, S.A_4P)) @ f0)   # = -1/2 (i k.A_P4)(i k.A_4P) f0
        rows = []
        for t in (1e-4, 1e-3):
            d_in = duhamel_gl(L, t, lambda s: S.moments(kk, s)[0] @ Sin.T, 16)
            d_4 = duhamel_gl(L, t, lambda s: S.moments(kk, s)[1] @ S4.T, 16)
            rows.append((t, S.wn(d_in), S.wn(d_4), S.wn(d_in / t - Sin0) / S.wn(Sin0),
                         S.wn(d_4 / t ** 2 - lim4) / S.wn(lim4)))
        oi = float(np.log(rows[1][1] / rows[0][1]) / np.log(10.0))
        o4 = float(np.log(rows[1][2] / rows[0][2]) / np.log(10.0))
        # finite-difference consistency: (f(t) - g_P(t))/t -> (L_P - PAP) f0
        tfd = 1e-5
        gP, _ = S.moments(kk, np.array([tfd]))
        fe = sec.Bu @ u_exact(kk[None], tfd, SIGMA)[0]
        fd = (fe - gP[0]) / tfd
        od.append({"k": kk.tolist(), "order_in": oi, "order_4": o4, "dev_in_t1e-4": rows[0][3], "dev_in_t1e-3": rows[1][3],
                   "dev_4_t1e-4": rows[0][4], "dev_4_t1e-3": rows[1][4],
                   "dev_order_in": float(np.log(rows[1][3] / rows[0][3]) / np.log(10.0)),
                   "dev_order_4": float(np.log(rows[1][4] / rows[0][4]) / np.log(10.0)),
                   "fd_consistency_t1e-5": S.wn(fd - Sin0) / S.wn(Sin0)})
    out["orders"] = od
    # ---------------- indirect influence of orders >= 6: truncated PBME Hermite evolution vs exact moments
    for K in (4, 6, 8, 10):
        mK = even_modes(K)
        AK = mult_matrices_ladder(mK)
        i4 = [mK.index(n) for n in S.q4]
        worst = {}
        for t in (0.5, 1.0):
            e = 0.0
            for kk in K_SET:
                c0 = np.zeros(len(mK), complex)
                env = np.exp(-0.5 * SIGMA ** 2 * kk @ kk)
                for n in [(0, 0, 0, 0), (2, 0, 0, 0), (0, 0, 2, 0)]:
                    c0[mK.index(n)] = env
                c = expm(t * 1j * np.einsum("j,jmn->mn", kk, AK)) @ c0
                _, g4 = S.moments(kk, np.array([t]))
                e = max(e, float(np.abs(c[i4] - g4[0]).max() / np.abs(g4[0]).max()))
            worst[str(t)] = e
        out["trunc"].append({"K": K, "n_modes": len(mK), "max_rel_err_order4": worst})
    # ---------------- time series for figures
    tgrid = np.linspace(0.0, 1.0, 41)[1:]
    for kk in (np.array([1.0, 0.0]), np.array([1.0, 1.0]), np.array([-1.0, 2.0])):
        L, Sin, S4 = S.mats(kk)
        ser = []
        for t in tgrid:
            d_in = duhamel_gl(L, t, lambda s: S.moments(kk, s)[0] @ Sin.T, 24)
            d_4 = duhamel_gl(L, t, lambda s: S.moments(kk, s)[1] @ S4.T, 24)
            gP, _ = S.moments(kk, np.array([t]))
            ue = u_exact(kk[None], t, SIGMA)[0]
            fe = sec.Bu @ ue
            nu = float(np.linalg.norm(ue))
            ser.append({"t": float(t), "pbme_DG": float(np.linalg.norm(DuG @ gP[0] - ue)) / nu,
                        "pbme_sym": float(np.linalg.norm(S_sym @ gP[0] - ue)) / nu,
                        "in_only_DG": float(np.linalg.norm(DuG @ (gP[0] + d_in) - ue)) / nu,
                        "four_only_DG": float(np.linalg.norm(DuG @ (gP[0] + d_4) - ue)) / nu,
                        "corrected_DG": float(np.linalg.norm(DuG @ (gP[0] + d_in + d_4) - ue)) / nu,
                        "norm_delta_in_W": S.wn(d_in) / S.wn(fe), "norm_delta_4_W": S.wn(d_4) / S.wn(fe),
                        "eps_phys_pbme": S.eps_phys(gP[0])})
        out["series"][str(kk.tolist())] = ser
    return out


def part_dop(S):
    """Independent integration of the correction ODE by DOP853 (dense in s), compared with Gauss-Legendre Duhamel."""
    rows = []
    for kk in K_SET:
        L, Sin, S4 = S.mats(kk)

        def rhs(s, y):
            d = y[:11] + 1j * y[11:]
            gP, g4 = S.moments(kk, np.array([s]))
            r = L @ d + Sin @ gP[0] + S4 @ g4[0]
            return np.concatenate([r.real, r.imag])

        t0 = time.perf_counter()
        sol = solve_ivp(rhs, (0.0, max(T_SET)), np.zeros(22), method="DOP853", t_eval=list(T_SET), rtol=1e-13,
                        atol=1e-16)
        el = time.perf_counter() - t0
        for i, t in enumerate(T_SET):
            dd = sol.y[:11, i] + 1j * sol.y[11:, i]
            dg = duhamel_gl(L, t, lambda s: S.moments(kk, s)[0] @ Sin.T + S.moments(kk, s)[1] @ S4.T, NGL)
            fe = S.sec.Bu @ u_exact(kk[None], t, SIGMA)[0]
            rows.append({"k": kk.tolist(), "t": t, "dop_vs_gl_rel": S.wn(dd - dg) / max(S.wn(dg), 1e-300),
                         "dop_accept_rel": S.wn(S.moments(kk, np.array([t]))[0][0] + dd - fe) / S.wn(fe),
                         "nfev": int(sol.nfev), "sec": el})
    return {"rows": rows, "max_dop_vs_gl": max(r["dop_vs_gl_rel"] for r in rows),
            "max_dop_accept": max(r["dop_accept_rel"] for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--src", required=True)
    ap.add_argument("--part", choices=["main", "dop"], default="main")
    a = ap.parse_args()
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    S = Setup(a.src)
    res = {"spec": "G09-K K3-K4", "part": a.part, "host": platform.node(), "numpy": np.__version__, "sigma": SIGMA,
           "T_SET": list(T_SET), "K_SET": K_SET.tolist(), "n_gl": NGL}
    res.update(part_main(S) if a.part == "main" else part_dop(S))
    res["elapsed_s"] = time.perf_counter() - t0
    (run / f"g09k_K34_{a.part}.json").write_text(json.dumps(res))
    summ = {k: v for k, v in res.items() if not isinstance(v, (list, dict))}
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
