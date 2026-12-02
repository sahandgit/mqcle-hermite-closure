#!/usr/bin/env python3
"""G09-M stages M-A (source audit, exact grade decomposition) and M-B (symmetric-power algebra), runbook S20261115-01.

Usage: g09m_MAB.py RUN_DIR --src SOURCE_ROOT --stage A|B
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
from scipy.linalg import expm  # noqa: E402

from hgcp.g09g_sector import Sector, u_form  # noqa: E402
from hgcp.g09m_ghcap import (A_SCAL, J4, B2_from_polys, all_modes, gamma, grade_modes, grade_slices,  # noqa: E402
                             scale_closed, scale_numeric, sym_power, T_matrix)

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.array([[1, 0], [0, -1]], complex)


def herm(t, b):
    return t * np.eye(2) + b[0] * SX + b[1] * SY + b[2] * SZ


POINTS = {"P1": dict(tr=0.0, b=(0.0, 0.0, 0.0), t=(0.0, 0.0), f=((0.0, 0.0, 1.0), (0.5, 0.0, 0.0))),
          "P2": dict(tr=0.25, b=(0.3, 0.2, -0.2), t=(0.2, -0.35), f=((0.0, 0.0, 1.0), (0.5, 0.15, 0.0)))}
nrm = np.linalg.norm


def sympy_checks(deg):
    import sympy as sp
    z, y = sp.symbols("z1:5"), sp.symbols("y1:5")
    H = sp.Matrix(4, 4, lambda i, k: sp.Symbol(f"h{min(i, k) + 1}{max(i, k) + 1}"))
    B = sp.Matrix(4, 4, lambda i, k: 0 if i == k else (sp.Symbol(f"b{i + 1}{k + 1}") if i < k
                                                         else -sp.Symbol(f"b{k + 1}{i + 1}")))
    phi = sp.exp(-sum(v ** 2 for v in z) / 2)
    trH = H.trace()
    zHz = sp.expand(sum(z[i] * H[i, k] * z[k] for i in range(4) for k in range(4)))
    sub = {z[l]: y[l] / sp.sqrt(2) for l in range(4)}
    R4 = range(4)
    bad = dict.fromkeys(["i", "ii", "iii", "iv", "v", "vi"], 0)
    n = 0
    for m in all_modes(deg):
        p = sp.Mul(*[z[l] ** m[l] for l in R4])
        g = [sp.diff(p, v) for v in z]
        hs = [[sp.diff(p, z[i], z[k]) for k in R4] for i in R4]
        rhs = sp.expand((2 * sum(z[i] * H[i, k] * g[k] for i in R4 for k in R4)
                         - sum(H[i, k] * hs[i][k] for i in R4 for k in R4)) / 4)
        exc = sp.expand(-sum(H[i, k] * sp.expand(sp.diff(phi * p, z[i], z[k]) / phi) for i in R4 for k in R4) / 4)
        src_sum = sp.expand((zHz - trH) * p / 4 + exc)
        bad["i"] += int(sp.expand(src_sum - rhs) != 0)
        q = sp.expand(p.subs(sub))

        def bd(i, f):
            return sp.expand(y[i] * f - sp.diff(f, y[i]))

        def gam(C):
            return sp.expand(sum(C[i, l] * bd(i, sp.diff(q, y[l])) for i in R4 for l in R4))
        bad["ii"] += int(sp.expand(rhs.subs(sub) - gam(H) / 2) != 0)
        rot = sp.expand((-sum(B[i, l] * z[l] * g[i] for i in R4 for l in R4)).subs(sub))
        bad["iii"] += int(sp.expand(rot - gam(B)) != 0)
        spec_ex = sp.expand((-(zHz - trH) * p + 2 * sum(z[i] * H[i, k] * g[k] for i in R4 for k in R4)
                             - sum(H[i, k] * hs[i][k] for i in R4 for k in R4)) / 4)
        bad["v"] += int(sp.expand(spec_ex - exc) != 0)
        bad["iv"] += int(sp.expand(zHz * p / 4 + spec_ex - src_sum - trH * p / 4) != 0)
        pb_y = sp.expand(((zHz - trH) * p / 4).subs(sub))
        split = sp.expand(sum(H[i, l] * (bd(i, bd(l, q)) + sp.diff(q, y[i], y[l])) for i in R4 for l in R4) / 8
                          + gam(H) / 4 - trH * q / 8)
        bad["vi"] += int(sp.expand(pb_y - split) != 0)
        n += 1
    return {"monomials": n, "max_degree": deg, "nonzero_differences": bad,
            "statements": {"i": "source PBME (zHz - trH)/4 + manuscript excess = (2 z^T H grad - grad^T H grad)/4",
                           "ii": "= (1/2) sum H_il b_i^dag b_l in y = sqrt2 z",
                           "iii": "-(Bz).grad = sum B_il b_i^dag b_l (B skew)",
                           "iv": "spec Eq. 2.1 sum = source sum + trH/4",
                           "v": "spec F_ex = manuscript excess -(1/4) phi^-1 sum H_ik d_i d_k (phi p)",
                           "vi": "PBME in y = (1/8) sum H_il (b_i^dag b_l^dag + b_i b_l) + Gamma(H)/4 - trH/8"}}


def source_point(modes, Tm, P):
    from mqcle.hermite.operator import force_matrix, real_hamiltonian, rotation_matrix
    h = herm(P["tr"], P["b"])
    dh = [herm(t, f) for t, f in zip(P["t"], P["f"])]
    Hr = real_hamiltonian(h[None])
    R = rotation_matrix(Hr, 1.0, modes)[0]
    Gs = [force_matrix(np.array([a]), real_hamiltonian(d[None]), Tm, modes)[0] for d, a in zip(dh, A_SCAL)]
    imag = max([float(np.abs(np.imag(R)).max())] + [float(np.abs(np.imag(G)).max()) for G in Gs])
    Hj = [real_hamiltonian(d[None])[0].real for d in dh]
    return np.real(R), [np.real(G) for G in Gs], Hr[0].real, Hj, imag


def regrade(src, P, Kmax=4):
    from mqcle.hermite.operator import active_modes, hermite_T_matrices
    modes = [tuple(m) for m in active_modes(2, Kmax, None)]
    R, Gs, Hr, Hj, imag = source_point(modes, hermite_T_matrices(modes), P)
    T = T_matrix(modes, all_modes(Kmax), scale_closed(Kmax))
    Ti = np.linalg.inv(T)
    return modes, T @ R @ Ti, [T @ G @ Ti for G in Gs], Hr, Hj, imag, float(np.linalg.cond(T))


def stage_A(src):
    out = {}
    t0 = time.time()
    out["A1"] = sympy_checks(5)
    out["A1"]["seconds"] = round(time.time() - t0, 1)
    sn, sc = scale_numeric(6), scale_closed(6)
    m6 = all_modes(6)
    Tn, Tc = T_matrix(m6, m6, sn), T_matrix(m6, m6, sc)
    viol = sum(1 for a, m in enumerate(m6) for b, n in enumerate(m6)
               if Tc[a, b] != 0 and (sum(m) > sum(n) or (sum(n) - sum(m)) % 2 or any(x > y for x, y in zip(m, n))))
    sec = Sector(src)
    T2 = T_matrix(sec.modes, list(grade_modes(0)) + list(grade_modes(2)), sc)
    from mqcle.hermite.operator import active_modes
    am = [tuple(m) for m in active_modes(2, 4, None)]
    out["A2"] = {"T_routes_maxdiff": float(np.abs(Tn - Tc).max()), "T_structure_violations": viol,
                 "sectorG_minus_TtT": float(np.abs(sec.G - T2.T @ T2).max()),
                 "grade_sets_equal": all(sorted(m for m in am if sum(m) == K) == sorted(grade_modes(K)) for K in range(5)),
                 "submitted_within_grade_order": "ascending-lex" if all([m for m in am if sum(m) == K] == sorted(
                     grade_modes(K)) for K in range(5)) else "other", "n_submitted_modes_K4_all": len(am)}
    sl = grade_slices(4)
    A3 = {}
    for name, P in POINTS.items():
        modes, Rt, Gt, Hr, Hj, imag, condT = regrade(src, P)
        off = lambda M: float(np.sqrt(sum(nrm(M[sl[K], sl[L]]) ** 2 for K in sl for L in sl if K != L)) / max(nrm(M), 1e-300))
        Bs = Rt[sl[1], sl[1]]
        JH = J4 @ Hr
        r = {"imag_max": imag, "cond_T": condT, "offgrade_R_rel": off(Rt), "offgrade_G_rel": [off(G) for G in Gt],
             "B_skew_abs": float(nrm(Bs + Bs.T)), "B_norm": float(nrm(Bs)),
             "B_minus_JH_abs": float(nrm(Bs - JH)), "B_plus_JH_abs": float(nrm(Bs + JH)),
             "R_vs_GammaB_abs": max(float(nrm(Rt[sl[K], sl[K]] - gamma(Bs, K))) for K in sl),
             "R_norm": float(nrm(Rt))}
        src_f, spec_f, g0 = [], [], []
        for j in (0, 1):
            for K in sl:
                blk = Gt[j][sl[K], sl[K]]
                Fs = A_SCAL[j] * np.eye(blk.shape[0]) + gamma(Hj[j], K) / 2
                src_f.append(float(nrm(blk - Fs) / nrm(Gt[j])))
                spec_f.append(float(nrm(blk - Fs - np.trace(Hj[j]) / 4 * np.eye(blk.shape[0])) / nrm(Gt[j])))
            g0.append(float(Gt[j][0, 0]))
        r.update({"G_vs_source_form_rel": max(src_f), "G_vs_spec_form_rel": max(spec_f), "grade0_force": g0,
                  "a": A_SCAL.tolist(), "t": list(P["t"]), "trH_over_4": [float(np.trace(H) / 4) for H in Hj],
                  "Hj_commute_J": max(float(nrm(J4 @ H - H @ J4)) for H in Hj),
                  "charge_comm_rel": max(float(nrm(gamma(J4, K) @ M[sl[K], sl[K]] - M[sl[K], sl[K]] @ gamma(J4, K))
                                               / max(nrm(M), 1e-300)) for K in sl for M in [Rt] + Gt)})
        A3[name] = r
    out["A3"] = A3
    conv = ["source" if r["G_vs_source_form_rel"] <= 1e-13 else ("spec" if r["G_vs_spec_form_rel"] <= 1e-13 else "neither")
            for r in A3.values()]
    out["trace_convention_of_submitted_force"] = conv[1]
    sign = "+JH" if A3["P2"]["B_minus_JH_abs"] < 1e-13 * A3["P2"]["B_norm"] else (
        "-JH" if A3["P2"]["B_plus_JH_abs"] < 1e-13 * A3["P2"]["B_norm"] else "other")
    out["rotation_B_equals"] = sign
    g = {"A1": all(v == 0 for v in out["A1"]["nonzero_differences"].values()),
         "A2": out["A2"]["T_routes_maxdiff"] <= 1e-14 and viol == 0 and out["A2"]["sectorG_minus_TtT"] <= 1e-14
         and out["A2"]["grade_sets_equal"],
         "A3": all(r["offgrade_R_rel"] <= 1e-13 and max(r["offgrade_G_rel"]) <= 1e-13 and r["B_skew_abs"] <= 1e-14
                   and r["R_vs_GammaB_abs"] <= 1e-13 * max(r["R_norm"], 1.0) and r["charge_comm_rel"] <= 1e-13
                   for r in A3.values()) and all(c != "neither" for c in conv) and sign != "other"}
    out["gates"] = g
    out["M_A_PASS"] = all(g.values())
    return out


def stage_B(src):
    rng = np.random.default_rng(20261115)
    out = {"B1": {}}
    for K in range(5):
        e, u, hom, sym = [], [], [], []
        for _ in range(20):
            X = rng.normal(size=(4, 4))
            Bm = (X - X.T) / 2
            Hx, Hy = [(Y + Y.T) / 2 for Y in (rng.normal(size=(4, 4)), rng.normal(size=(4, 4)))]
            k, t = rng.uniform(-3, 3, 2), rng.uniform(0.05, 1.5)
            C = Bm + 0.5j * (k[0] * Hx + k[1] * Hy)
            S, E = sym_power(expm(t * C), K), expm(t * gamma(C, K))
            e.append(nrm(S - E) / nrm(E))
            u.append(nrm(S.conj().T @ S - np.eye(len(S))))
            A1, A2 = rng.normal(size=(4, 4)), rng.normal(size=(4, 4))
            G1, G2 = gamma(A1, K), gamma(A2, K)
            hom.append(nrm(G1 @ G2 - G2 @ G1 - gamma(A1 @ A2 - A2 @ A1, K)) / max(nrm(G1) * nrm(G2), 1e-300))
            sym.append(float(np.abs(gamma(Hx, K) - gamma(Hx, K).T).max()))
        out["B1"][K] = {"sym_vs_expm_rel_max": float(max(e)), "unitarity_max": float(max(u)),
                        "homomorphism_rel_max": float(max(hom)), "F_symmetric_max": float(max(sym))}
    sec = Sector(src)
    sc = scale_closed(6)
    T2 = T_matrix(sec.modes, list(grade_modes(0)) + list(grade_modes(2)), sc)
    Bsrc = T2 @ sec.Bu
    B2, Q = B2_from_polys(sec.modes, T2, slice(1, 11))
    flip = B2.copy()
    flip[:, 2] *= -1
    out["B2"] = {"polys_vs_source_frame": float(np.abs(B2 - Bsrc[1:]).max()),
                 "polys_with_Ey_flipped_vs_source": float(np.abs(flip - Bsrc[1:]).max()),
                 "grade0_rows_source_frame": float(np.abs(Bsrc[0]).max()), "grade0_rows_polys": float(np.abs(Q[0]).max()),
                 "gram_minus_half_I": float(np.abs(B2.T @ B2 - np.eye(4) / 2).max())}
    sl = grade_slices(4)
    B4 = {}
    for name, P in POINTS.items():
        modes, Rt, Gt, Hr, Hj, imag, condT = regrade(src, P)
        Om, Gu = u_form(P["b"], [np.array(f) for f in P["f"]], list(A_SCAL), list(P["t"]))
        F2 = [Gt[j][sl[2], sl[2]] for j in (0, 1)]
        out["B2"][name] = {"force_intertwining": max(float(nrm(F2[j] @ B2 - B2 @ Gu[j])) for j in (0, 1)),
                           "rotation_intertwining": float(nrm(Rt[sl[2], sl[2]] @ B2 - B2 @ Om)),
                           "rotation_B_scale": float(nrm(Om))}
        Bs = Rt[sl[1], sl[1]]
        k = np.array([0.7, -1.3])
        for K in range(5):
            C = Bs + 0.5j * (k[0] * Hj[0] + k[1] * Hj[1])
            S, E = sym_power(expm(0.83 * C), K), expm(0.83 * gamma(C, K))
            out["B1"][K][f"{name}_sym_vs_expm_rel"] = float(nrm(S - E) / nrm(E))
        V = np.block([[np.eye(2), 1j * np.eye(2)], [np.eye(2), -1j * np.eye(2)]]) / np.sqrt(2)
        C = Bs + 0.5j * (k[0] * Hj[0] + k[1] * Hj[1])
        Cp = V @ C @ V.conj().T
        r = {"Cp_offblock": float(nrm(Cp[:2, 2:]) + nrm(Cp[2:, :2])), "adjoint": 0.0, "factor": 0.0, "dims": {}}
        for K in range(5):
            SV = sym_power(V, K)
            G, Gp = gamma(C, K), gamma(Cp, K)
            r["adjoint"] = max(r["adjoint"], float(nrm(SV @ G @ SV.conj().T - Gp) / nrm(G)))
            modes = grade_modes(K)
            for m in range(K + 1):
                ia = grade_modes(m, 2)
                ib = grade_modes(K - m, 2)
                rows = [i for i, s in enumerate(modes) if s[0] + s[1] == m]
                kr = [ia.index(modes[i][:2]) * len(ib) + ib.index(modes[i][2:]) for i in rows]
                blk = np.zeros((len(rows), len(rows)), complex)
                ref = np.kron(gamma(Cp[:2, :2], m, 2), np.eye(len(ib))) + np.kron(np.eye(len(ia)), gamma(Cp[2:, 2:], K - m, 2))
                blk[np.ix_(range(len(rows)), range(len(rows)))] = Gp[np.ix_(rows, rows)]
                other = [i for i in range(len(modes)) if i not in rows]
                leak = float(nrm(Gp[np.ix_(other, rows)])) if other else 0.0
                r["factor"] = max(r["factor"], float(nrm(blk - ref[np.ix_(kr, kr)]) / max(nrm(Gp), 1e-300)), leak)
                r["dims"][f"K{K}m{m}"] = len(rows)
        S2 = sym_power(V, 2)
        rows = [i for i, s in enumerate(grade_modes(2)) if s[0] + s[1] == 1]
        Pi = (S2 @ B2)[rows]
        Mu = Om + 1j * (k[0] * (Gu[0] - A_SCAL[0] * np.eye(4)) + k[1] * (Gu[1] - A_SCAL[1] * np.eye(4)))
        blk = gamma(Cp, 2)[np.ix_(rows, rows)]
        r["physical_block_vs_u_expm"] = float(nrm(np.linalg.solve(Pi, expm(0.83 * blk) @ Pi) - expm(0.83 * Mu))
                                              / nrm(expm(0.83 * Mu)))
        r["cond_Pi"] = float(np.linalg.cond(Pi))
        B4[name] = r
    out["B4"] = B4
    Uv, Sv, Vt = np.linalg.svd(gamma(J4, 2))
    null = Vt[Sv < 1e-12].T
    out["B2"]["kerGammaJ_dim"] = int(null.shape[1])
    out["B2"]["RanB2_minus_proj_ker"] = float(np.abs(B2 - null @ (null.T @ B2)).max())
    out["B3"] = {f"cond_T_K{K}": float(np.linalg.cond(T_matrix(all_modes(K), all_modes(K), sc))) for K in range(7)}
    b1 = out["B1"]
    g = {"B1": all(v["sym_vs_expm_rel_max"] <= 1e-13 and v["unitarity_max"] <= 1e-13 and v["homomorphism_rel_max"] <= 1e-13
                   and v["F_symmetric_max"] == 0.0 and v["P1_sym_vs_expm_rel"] <= 1e-13 and v["P2_sym_vs_expm_rel"] <= 1e-13
                   for v in b1.values()),
         "B2": out["B2"]["polys_vs_source_frame"] <= 1e-15 and out["B2"]["gram_minus_half_I"] <= 1e-15
         and out["B2"]["grade0_rows_source_frame"] <= 1e-15 and out["B2"]["kerGammaJ_dim"] == 4
         and out["B2"]["RanB2_minus_proj_ker"] <= 1e-14
         and all(out["B2"][p]["force_intertwining"] <= 1e-14 and out["B2"][p]["rotation_intertwining"] <= 1e-14 for p in POINTS),
         "B4": all(r["adjoint"] <= 1e-13 and r["factor"] <= 1e-13 and r["physical_block_vs_u_expm"] <= 1e-13 for r in B4.values())}
    out["gates"] = g
    out["M_B_PASS"] = all(g.values())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--src", required=True)
    ap.add_argument("--stage", choices=["A", "B"], required=True)
    a = ap.parse_args()
    t0 = time.time()
    res = stage_A(a.src) if a.stage == "A" else stage_B(a.src)
    res.update({"stage": a.stage, "seconds": round(time.time() - t0, 2), "python": platform.python_version(),
                "numpy": np.__version__})
    name = {"A": "g09m_MA.json", "B": "g09m_MB.json"}[a.stage]
    Path(a.run_dir, name).write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in res if k in ("gates", "M_A_PASS", "M_B_PASS", "seconds",
                                                       "trace_convention_of_submitted_force", "rotation_B_equals")}))


if __name__ == "__main__":
    main()
