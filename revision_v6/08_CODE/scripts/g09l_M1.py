r"""G09-L M1: structural checks S1-S10 (definitions and thresholds: S20261114-05_RUNBOOK.md).
Usage: g09l_M1.py RUN_DIR --src SOURCE_ROOT
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.linalg import expm  # noqa: E402

from hgcp.g09g_sector import Sector  # noqa: E402
from hgcp.g09k_hcdc import F_mat, even_modes  # noqa: E402
from hgcp.g09l_hcpct import (A_SCAL, LATTICES, SIGMA, T_SET, SkewProp, T_formula, A_u, centers, force_ops,  # noqa: E402
                             gauss_overlap, he_eval, kgrid, op_X, op_Y, op_matrix, packet_ft, packet_mats, raising_U)


def mx(a):
    return float(np.abs(a).max()) if np.size(a) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--src", required=True)
    a = ap.parse_args()
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    sec = Sector(a.src)
    R = {"spec": "G09-L M1", "host": platform.node(), "numpy": np.__version__, "scipy": scipy.__version__}
    m2, m4, m6 = even_modes(2), even_modes(4), even_modes(6)
    R["ordering_matches_sector"] = bool(m2 == [tuple(x) for x in sec.modes])
    rng = np.random.default_rng(20261114)
    z = rng.normal(size=(1000, 4))
    # ---------------- S1, S2: X = U + T (Eq. T), Y = U (Eq. raise); matrix level (<=4 -> <=6) and pointwise
    s1m = s1p = s2m = s2p = lost = 0.0
    Hz = {n: he_eval(n, z) for n in m6}
    for i in range(4):
        for k in range(i, 4):
            X, l1 = op_matrix(op_X, i, k, m4, m6)
            Y, l2 = op_matrix(op_Y, i, k, m4, m6)
            U = raising_U(i, k, m4, m6)
            T = T_formula(i, k, m4, m6)
            lost = max(lost, l1, l2)
            s1m = max(s1m, mx(X - U - T))
            s2m = max(s2m, mx(Y - U))
            for c, n in enumerate(m4):
                lhs = (z[:, i] * z[:, k] - (1.0 if i == k else 0.0)) * Hz[n]
                rhs = sum(X[r, c] * Hz[m] for r, m in enumerate(m6) if X[r, c] != 0.0)
                s1p = max(s1p, mx(lhs - rhs) / max(mx(lhs), 1.0))
                # phi^-1 d_i d_k (phi p) = p_ik - z_i p_k - z_k p_i + (z_i z_k - d_ik) p   (product rule, evaluated)
                def dp(nn, a_):
                    if nn[a_] == 0:
                        return np.zeros(len(z))
                    out = np.ones(len(z))
                    for b, nb in enumerate(nn):
                        e = np.zeros(nb + 1)
                        e[nb] = 1.0
                        out = out * np.polynomial.hermite_e.hermeval(
                            z[:, b], np.polynomial.hermite_e.hermeder(e) if b == a_ else e)
                    return out

                def dpp(nn):
                    out = np.ones(len(z))
                    for b, nb in enumerate(nn):
                        e = np.zeros(nb + 1)
                        e[nb] = 1.0
                        nd = (b == i) + (b == k)
                        ce = np.polynomial.hermite_e.hermeder(e, nd) if nd and nb >= nd else (e if not nd else np.zeros(1))
                        out = out * np.polynomial.hermite_e.hermeval(z[:, b], ce)
                    return out
                lhs2 = dpp(n) - z[:, i] * dp(n, k) - z[:, k] * dp(n, i) + (z[:, i] * z[:, k] - (i == k)) * Hz[n]
                rhs2 = sum(Y[r, c] * Hz[m] for r, m in enumerate(m6) if Y[r, c] != 0.0)
                s2p = max(s2p, mx(lhs2 - rhs2) / max(mx(lhs2), 1.0))
    R["S1"] = {"X_minus_U_plus_T": s1m, "pointwise_rel": s1p, "image_outside_dst": lost,
               "pass": bool(s1m <= 1e-12 and s1p <= 1e-12 and lost == 0.0)}
    R["S2"] = {"Y_minus_U": s2m, "pointwise_rel": s2p, "pass": bool(s2m <= 1e-12 and s2p <= 1e-12)}
    # ---------------- S3, S4: independent PBME and excess operators on V2 -> modes <= 4
    GPB, GEX, UPB, UEX = force_ops(m2, m4)
    i2 = [m4.index(n) for n in m2]
    i4 = [r for r, n in enumerate(m4) if sum(n) == 4]
    GH = (GPB + GEX)[:, i2, :]
    _, GH_sub = sec.hermite(np.zeros(3), [F_mat()[:, 0], F_mat()[:, 1]], list(A_SCAL), [0.0, 0.0], tr=0.0,
                            convention="traceless")
    coef = {"UPB_plus_UEX": mx(UPB + UEX), "UPB_norm": mx(UPB), "raising_block_of_GPB_minus_UPB": mx(GPB[:, i4] - UPB[:, i4]),
            "GEX_minus_pure_raising": mx(GEX - UEX), "GEX_vacuum_to_degree2": mx(GEX[:, [r for r, n in enumerate(m4) if sum(n) == 2], 0]), "GH_vs_submitted": mx(GH - GH_sub),
            "leak_full_degree4": mx((GPB + GEX)[:, i4, :])}
    lat = {}
    for name in ("P3", "P5", "P7"):
        nb, h, w = LATTICES[name]
        C = centers(nb, h)
        M, D = packet_mats(C, w)
        Kpb = sum(np.kron(D[j], GPB[j][i4, :]) for j in range(2))
        Kex = sum(np.kron(D[j], GEX[j][i4, :]) for j in range(2))
        lat[name] = {"P4_Kpb_P2": float(np.linalg.norm(Kpb)), "P4_Kex_P2": float(np.linalg.norm(Kex)),
                     "P4_sum_P2": float(np.linalg.norm(Kpb + Kex))}
    R["S3"] = {"coefficient": coef, "packet": lat,
               "pass": bool(coef["UPB_plus_UEX"] <= 1e-15 and coef["raising_block_of_GPB_minus_UPB"] <= 1e-15
                            and coef["GEX_minus_pure_raising"] == 0.0
                            and all(v["P4_sum_P2"] <= 1e-14 * v["P4_Kpb_P2"] and v["P4_Kpb_P2"] > 0 for v in lat.values()))}
    R["S4"] = {"GH_vs_submitted": coef["GH_vs_submitted"], "leak_V2_to_degree4": coef["leak_full_degree4"],
               "pass": bool(coef["GH_vs_submitted"] <= 1e-13 and coef["leak_full_degree4"] <= 1e-14)}
    # ---------------- S5: intertwining
    H = np.array([GH[j] - A_SCAL[j] * np.eye(11) for j in range(2)])
    Au = np.array([A_u(j) for j in range(2)])
    s5 = max(mx(H[j] @ sec.Bu - sec.Bu @ Au[j]) for j in range(2))
    semi = {}
    for name in ("P3", "P5", "P7"):
        nb, h, w = LATTICES[name]
        M, D = packet_mats(centers(nb, h), w)
        N = len(M)
        K11 = sum(np.kron(D[j], H[j]) for j in range(2))
        K4 = sum(np.kron(D[j], Au[j]) for j in range(2))
        E = np.kron(np.eye(N), sec.Bu)
        semi[name] = {"K11E_minus_EK4_rel": mx(K11 @ E - E @ K4) / mx(K11),
                      "mass_rel": mx(np.kron(M, np.eye(11)) @ E - E @ np.kron(M, np.eye(4)))}
    R["S5"] = {"HjBu_minus_BuAj": s5, "semidiscrete": semi,
               "pass": bool(s5 <= 1e-14 and all(v["K11E_minus_EK4_rel"] <= 1e-13 and v["mass_rel"] <= 1e-15
                                                 for v in semi.values()))}
    # ---------------- S6: analytic packet matrices vs quadrature; connection term; S9 conditioning
    s6, s9 = {}, {}
    for name, (nb, h, w) in LATTICES.items():
        C = centers(nb, h)
        M, D = packet_mats(C, w)
        L = (nb - 1) / 2 * h + 8 * w
        x = np.arange(-L, L + 1e-12, w / 6)
        PX, PY = np.meshgrid(x, x, indexing="ij")
        P = np.stack([PX.ravel(), PY.ravel()], 1)
        dA = (x[1] - x[0]) ** 2
        d2 = np.sum((P[:, None, :] - C[None, :, :]) ** 2, 2)
        psi = np.exp(-d2 / (2 * w * w)) / math.sqrt(math.pi * w * w)
        Mq = psi.T @ psi * dA
        Dq = [psi.T @ (-(P[:, None, j] - C[None, :, j]) / (w * w) * psi) * dA for j in range(2)]
        dtpsi = sum(-A_SCAL[j] * (P[:, None, j] - C[None, :, j]) / (w * w) * psi for j in range(2))  # chain rule, dP_b/dt = -a
        Cq = psi.T @ dtpsi * dA
        Mt, _ = packet_mats(C - 1.0 * A_SCAL, w)
        s6[name] = {"M_vs_quad": mx(M - Mq), "D_vs_quad": max(mx(D[j] - Dq[j]) for j in range(2)),
                    "D_antisym": max(mx(D[j] + D[j].T) for j in range(2)),
                    "connection_minus_sum_aD": mx(Cq - sum(A_SCAL[j] * D[j] for j in range(2))),
                    "M_time_independent": mx(Mt - M)}
        s9[name] = {"n_packets": int(len(C)), "cond_M": float(np.linalg.cond(M)), "h": h, "w": w}
    R["S6"] = {"lattices": s6, "pass": bool(all(v["M_vs_quad"] <= 1e-12 and v["D_vs_quad"] <= 1e-12 and v["D_antisym"] == 0.0
                                               and v["connection_minus_sum_aD"] <= 1e-12 and v["M_time_independent"] <= 1e-14
                                               for v in s6.values()))}
    R["S9"] = {"lattices": s9, "pass": bool(all(v["cond_M"] <= 1e8 for v in s9.values()))}
    # ---------------- S7, S8 (P3, P5, P7) and S10
    s7, s8, s10 = {}, {}, {}
    GHsym = max(mx(sec.G @ H[j] - (sec.G @ H[j]).T) for j in range(2))
    kk, _ = kgrid(14.0, 0.07)
    for name in ("P3", "P5", "P7"):
        nb, h, w = LATTICES[name]
        C = centers(nb, h)
        M, D = packet_mats(C, w)
        N = len(C)
        c0 = np.argmin(np.sum(C * C, 1))
        U0 = np.zeros((N, 4))
        U0[c0] = np.array([1, 0, 0, 1]) / (2 * math.sqrt(math.pi) * SIGMA)
        q0 = (U0 @ sec.Bu.T).ravel()
        U0 = U0.ravel()
        p4 = SkewProp(M, D, Au, None)
        p11 = SkewProp(M, D, H, sec.G)
        n4 = lambda U: float(U @ np.kron(M, np.eye(4)) @ U)  # noqa: E731
        n11 = lambda q: float(q @ np.kron(M, sec.G) @ q)  # noqa: E731
        dn4 = dn11 = cross = eps_g = eps_w = equiv = 0.0
        A4 = np.linalg.solve(np.kron(M, np.eye(4)), p4.K)
        A11 = np.linalg.solve(np.kron(M, np.eye(11)), p11.K)
        for t in list(T_SET) + [100.0]:
            U, q = p4(U0, t), p11(q0, t)
            dn4 = max(dn4, abs(n4(U) - n4(U0)) / n4(U0))
            dn11 = max(dn11, abs(n11(q) - n11(q0)) / n11(q0))
            c = q.reshape(N, 11).T
            eps_g, eps_w = max(eps_g, sec.eps_phys(c, "G")), max(eps_w, sec.eps_phys(c, "W"))
            equiv = max(equiv, math.sqrt(n11(q - np.kron(np.eye(N), sec.Bu) @ U) / n11(q)))
            if t <= 1.0:
                cross = max(cross, mx(expm(t * A4) @ U0 - U) / mx(U), mx(expm(t * A11) @ q0 - q) / mx(q))
        ev4, ev11 = np.linalg.eigvals(A4), np.linalg.eigvals(A11)
        K4s = mx(p4.K + p4.K.T) / mx(p4.K)
        GK = np.kron(np.eye(N), sec.G) @ p11.K
        GKs = mx(GK + GK.T) / mx(GK)
        s7[name] = {"K4_skew_rel": K4s, "IxG_K11_skew_rel": GKs, "orthonormal_coord_skew_4": p4.skew_err,
                    "orthonormal_coord_skew_11": p11.skew_err, "norm_drift_4": dn4, "norm_drift_11": dn11,
                    "eig_re_rel_4": float(np.abs(ev4.real).max() / np.abs(ev4).max()),
                    "eig_re_rel_11": float(np.abs(ev11.real).max() / np.abs(ev11).max()), "expm_cross": cross}
        s8[name] = {"eps_phys_G": eps_g, "eps_phys_W": eps_w, "equivalence_rel": equiv}
        uh = packet_ft(kk, C, w)[:, c0][:, None] * (np.array([1, 0, 0, 1]) / (2 * math.sqrt(math.pi) * SIGMA))[None]
        u0 = np.exp(-0.5 * SIGMA ** 2 * np.sum(kk * kk, 1))[:, None] * np.array([1, 0, 0, 1])[None]
        qproj = np.linalg.solve(M, gauss_overlap(C, w, SIGMA))
        s10[name] = {"init_rel_L2": float(np.sqrt(np.sum(np.abs(uh - u0) ** 2) / np.sum(np.abs(u0) ** 2))),
                     "L2_projection_vs_exact_coeff": mx(qproj - U0.reshape(N, 4)[:, 0])}
    R["S7"] = {"GHj_sym": GHsym, "lattices": s7,
               "pass": bool(GHsym <= 1e-14 and all(v["K4_skew_rel"] <= 1e-15 and v["IxG_K11_skew_rel"] <= 1e-14
                                                   and v["norm_drift_4"] <= 1e-12 and v["norm_drift_11"] <= 1e-12
                                                   and v["eig_re_rel_4"] <= 1e-10 and v["eig_re_rel_11"] <= 1e-10
                                                   for v in s7.values()))}
    R["S8"] = {"lattices": s8, "pass": bool(all(v["eps_phys_G"] <= 1e-12 and v["eps_phys_W"] <= 1e-12 for v in s8.values()))}
    R["S10"] = {"lattices": s10, "pass": bool(all(v["init_rel_L2"] <= 1e-13 for v in s10.values()))}
    R["STRUCTURAL_M1_PASS"] = bool(all(R[s]["pass"] for s in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10")))
    (run / "g09l_M1.json").write_text(json.dumps(R, indent=1))
    print(json.dumps({s: R[s]["pass"] for s in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10")} |
                     {"STRUCTURAL_M1_PASS": R["STRUCTURAL_M1_PASS"]}))


if __name__ == "__main__":
    main()
