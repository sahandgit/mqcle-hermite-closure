#!/usr/bin/env python3
"""G09-H Level 0: exact operator algebra behind the closure-corrected trajectory (HCCT) candidates.

Everything is a fiber (single bath point) statement in the submitted q-representation
    rho_W(z, X) = q(z, X) phi(z),   q = sum_n c_n(X) He_n(z),   phi = (2 pi)^-N exp(-|z|^2/2),
with the Hermite metric W = diag(n!) (W-inner product = L2(phi) for q = L2(phi^-1) for rho).

Checks (all on V_K, K <= KMAX, all parities; exactness is tested on V_{K+2} so that nothing is truncated):
  A1  multiplication (z_a z_b - delta_ab) = a+_a a+_b + T_ab                     (operator identity)
  A2  exact force G = dV_b + 1/4 dH:T and rotation R never raise:  (I-P_K) L P_K = 0
  A3  PBME force G^A = dV_b + 1/4 dH:(zz-I);  (I-P_K) A P_K = (I-P_K) U P_K d_P,  U = 1/4 dH:a+a+
  A4  metrics: R is W-skew and G-skew; G^A is W-symmetric; G (exact) is G-symmetric but NOT W-symmetric
  A5  Zeno generator on V_2:  P_2 G^A P_2 = G|V2 + P_2 U P_2  with P_2 U P_2 = vacuum -> degree-2 only (nilpotent)
  A6  physical sector (traceless convention): defect D_W (P U P) B_u in u coordinates; invariance checks
  A7  no measure-preserving trajectory flow reproduces L|V2 after W-projection (W-skew obstruction), quantified
  A8  per-trajectory projection kernel K(z,z') = sum_{n in S} He_n(z) He_n(z')/n!: E K(z,z), E ||K(z,.)||_L1^2
  A9  variation-of-constants identities and the observable pairing/adjoint on a truncated frozen-R k-fiber
Usage: g09h_algebra.py OUTDIR [--src SUBMITTED_ROOT] [--kmax 6] [--seed 20261114]
"""
import sys
sys.dont_write_bytecode = True          # never write caches into the submitted package
import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
from hgcp.g09g_sector import Sector, u_form, SX, SY, SZ  # noqa: E402


# ----------------------------------------------------------------------------------------------
# Hermite ladder algebra on an arbitrary mode list
# ----------------------------------------------------------------------------------------------
def ladders(modes):
    """raise_a (He_n -> He_{n+e_a}), lower_a (He_n -> n_a He_{n-e_a}), mult_a = raise_a + lower_a."""
    idx = {tuple(n): i for i, n in enumerate(modes)}
    d, M = len(modes[0]), len(modes)
    up = np.zeros((d, M, M))
    dn = np.zeros((d, M, M))
    for j, n in enumerate(modes):
        for a in range(d):
            m = list(n)
            m[a] += 1
            i = idx.get(tuple(m))
            if i is not None:
                up[a, i, j] = 1.0
            if n[a] > 0:
                m = list(n)
                m[a] -= 1
                i = idx.get(tuple(m))
                if i is not None:
                    dn[a, i, j] = n[a]
    return up, dn


def degree(modes):
    return np.array([sum(n) for n in modes])


def hs_metric(modes):
    """Hilbert-Schmidt metric G_mn = int phi^2 He_m He_n / int phi^2 (product of 1-D Gauss-Hermite integrals)."""
    kmax = max(max(n) for n in modes)
    x, w = np.polynomial.hermite.hermgauss(60)
    w = w / np.sqrt(np.pi)
    He = [np.ones_like(x), x.copy()]
    for k in range(1, kmax):
        He.append(x * He[k] - k * He[k - 1])
    He = np.array(He[:kmax + 1])
    g = (He * w) @ He.T
    M = len(modes)
    G = np.ones((M, M))
    for i, m in enumerate(modes):
        for j, n in enumerate(modes):
            G[i, j] = np.prod([g[a, c] for a, c in zip(m, n)])
    return G


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def hermitian(rng, n=2):
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return 0.5 * (a + a.conj().T)


# ----------------------------------------------------------------------------------------------
# A1-A4: ladder identities, no-raising, metrics on V_K
# ----------------------------------------------------------------------------------------------
def part_ladder(src, kmax, rng):
    from mqcle.hermite.operator import (active_modes, hermite_T_matrices, rotation_matrix, real_hamiltonian,
                                        force_matrix)
    out = {"K": []}
    for K in range(2, kmax + 1):
        big = active_modes(2, K + 2)                       # V_{K+2}: images of V_K are never truncated
        deg = degree(big)
        inK = deg <= K
        up, dn = ladders(big)
        mult = up + dn
        T = hermite_T_matrices(big)
        d = mult.shape[0]
        # A1 on columns of V_K
        a1 = 0.0
        for a in range(d):
            for b in range(d):
                lhs = (mult[a] @ mult[b] - (a == b) * np.eye(len(big)))[:, inK]
                rhs = (up[a] @ up[b] + T[a, b])[:, inK]
                a1 = max(a1, np.abs(lhs - rhs).max())
        # random bath point, full convention (generic: complex h, trace parts present)
        h, dh = hermitian(rng), hermitian(rng)
        dvb = float(rng.normal())
        H, dH = real_hamiltonian(h[None])[0], real_hamiltonian(dh[None])[0]
        R = rotation_matrix(H[None], 1.0, big)[0].real
        Gx = force_matrix(np.array([dvb]), dH[None], T, big)[0].real
        Zq = np.einsum("ab,abmn->mn", dH, np.einsum("amk,bkn->abmn", mult, mult)) - np.trace(dH) * np.eye(len(big))
        GA = dvb * np.eye(len(big)) + 0.25 * Zq
        U = 0.25 * np.einsum("ab,abmn->mn", dH, np.einsum("amk,bkn->abmn", up, up))
        out_m = ~inK
        raiseL = max(np.abs(R[np.ix_(out_m, inK)]).max(), np.abs(Gx[np.ix_(out_m, inK)]).max())
        raiseA = GA[np.ix_(out_m, inK)]
        rec = {
            "K": K, "modes_VK": int(inK.sum()),
            "A1_mult_minus_raise_minus_T_max": float(a1),
            "A2_exact_raising_block_max": float(raiseL),
            "A2_exact_force_upper_triangular_max": float(np.abs(Gx[deg[:, None] > deg[None, :]]).max()),
            "A3_PBME_raising_block_norm": float(np.linalg.norm(raiseA)),
            "A3_PBME_raising_equals_U": rel(raiseA, U[np.ix_(out_m, inK)]),
            "A3_GA_minus_G_minus_U_on_VK": float(np.abs((GA - Gx - U)[:, inK]).max()),
            "A3_U_pure_raise_by_2": bool(all(deg[i] == deg[j] + 2 for i, j in zip(*np.nonzero(np.abs(U) > 1e-14)))),
        }
        # A4 metrics on V_K itself (square blocks)
        Wd = np.array([float(np.prod([math.factorial(c) for c in n])) for n in big])
        sel = np.nonzero(inK)[0]
        W = np.diag(Wd[sel])
        G = hs_metric([big[i] for i in sel])
        Rk, Gk, GAk = R[np.ix_(sel, sel)], Gx[np.ix_(sel, sel)], GA[np.ix_(sel, sel)]
        sk = lambda X, Mtr: float(np.linalg.norm(Mtr @ X + (Mtr @ X).T) / max(np.linalg.norm(Mtr @ X), 1e-300))
        sy = lambda X, Mtr: float(np.linalg.norm(Mtr @ X - (Mtr @ X).T) / max(np.linalg.norm(Mtr @ X), 1e-300))
        rec.update({
            "A4_R_W_skew_defect": sk(Rk, W), "A4_R_G_skew_defect": sk(Rk, G),
            "A4_GA_W_sym_defect_on_PKAPK": sy(GAk, W),
            "A4_exact_G_G_sym_defect": sy(Gk, G), "A4_exact_G_W_sym_defect": sy(Gk, W),
        })
        out["K"].append(rec)
    worst = lambda key: max(r[key] for r in out["K"])
    out["PASS"] = bool(worst("A1_mult_minus_raise_minus_T_max") < 1e-12 and worst("A2_exact_raising_block_max") < 1e-12
                       and worst("A2_exact_force_upper_triangular_max") < 1e-12
                       and min(r["A3_PBME_raising_block_norm"] for r in out["K"]) > 1e-3
                       and worst("A3_PBME_raising_equals_U") < 1e-12 and worst("A3_GA_minus_G_minus_U_on_VK") < 1e-12
                       and all(r["A3_U_pure_raise_by_2"] for r in out["K"])
                       and worst("A4_R_W_skew_defect") < 1e-12 and worst("A4_R_G_skew_defect") < 1e-12
                       and worst("A4_GA_W_sym_defect_on_PKAPK") < 1e-12 and worst("A4_exact_G_G_sym_defect") < 1e-12
                       and min(r["A4_exact_G_W_sym_defect"] for r in out["K"]) > 1e-3)
    return out


# ----------------------------------------------------------------------------------------------
# A5-A7: Zeno generator and the in-sector defect on V_2 (even), physical sector
# ----------------------------------------------------------------------------------------------
def v2_objects(sec, b, f, a, t, conv):
    """Exact (R_H, G_H) on V_2 even from the sector helper and the PBME force P2 G^A P2 built independently."""
    from mqcle.hermite.operator import real_hamiltonian
    RH, GH = sec.hermite(b, [f], [a], [t], tr=0.0, convention=conv)
    modes = sec.modes
    from mqcle.hermite.operator import active_modes as _am
    allm = _am(2, 2)
    upa, _ = ladders(allm)
    ev = [allm.index(m) for m in modes]
    dh = f[0] * SX + f[1] * SY + f[2] * SZ
    if conv == "full":
        dh, dvb = dh + t * np.eye(2), a
    else:
        dvb = a + t
    dH = real_hamiltonian(dh[None])[0]
    # P_2 (z_a z_b - delta) P_2 on the 11 even modes: build on V_4 even and restrict
    from mqcle.hermite.operator import active_modes
    big = active_modes(2, 4)
    upb, dnb = ladders(big)
    mult = upb + dnb
    sel = [big.index(m) for m in modes]
    Zq = np.zeros((len(big), len(big)))
    for i in range(4):
        for j in range(4):
            Zq += dH[i, j] * (mult[i] @ mult[j] - (i == j) * np.eye(len(big)))
    GA = dvb * np.eye(len(modes)) + 0.25 * Zq[np.ix_(sel, sel)]
    U = 0.25 * np.einsum("ab,abmn->mn", dH, np.einsum("amk,bkn->abmn", upa, upa))[np.ix_(ev, ev)]
    return RH, GH[0], GA, U


def part_zeno(sec, rng):
    out = {}
    Bu, Du, Wd = sec.Bu, sec.DuW, sec.Wd
    W = np.diag(Wd)
    deg = degree(sec.modes)
    cases = {"generic": None, "cases": []}
    recs = []
    for trial in range(6):
        b, f = rng.normal(size=3), rng.normal(size=3)
        a, t = float(rng.normal()), float(rng.normal())
        for conv in ("traceless", "full"):
            RH, GH, GA, U = v2_objects(sec, b, f, a, t, conv)
            PUP = GA - GH                                     # must be the vacuum -> degree-2 raising only
            nz = np.argwhere(np.abs(PUP) > 1e-13)
            only_0_to_2 = bool(all(deg[i] == 2 and deg[j] == 0 for i, j in nz))
            # physical sector images (u coordinates) and invariance
            Pphys = Bu @ Du
            leak_exact = float(np.abs((np.eye(11) - Pphys) @ GH @ Bu).max())
            leak_zeno = float(np.abs((np.eye(11) - Pphys) @ GA @ Bu).max())
            defect_u = Du @ PUP @ Bu                          # 4x4: the Zeno defect in u coordinates
            Om, Gu = u_form(b, [f], [a], [t])
            exact_u = Du @ GH @ Bu
            rec = {"trial": trial, "conv": conv, "PUP_only_vacuum_to_deg2": only_0_to_2,
                   "PUP_norm": float(np.linalg.norm(PUP)),
                   "exact_force_u_vs_u_form": rel(exact_u, Gu[0]),
                   "phys_leak_exact": leak_exact, "phys_leak_zeno": leak_zeno,
                   "defect_u": defect_u.round(12).tolist(),
                   "defect_over_f_col0": (defect_u[1:, 0] / np.where(np.abs(f) > 1e-12, f, np.nan)).tolist(),
                   "defect_other_entries_max": float(np.abs(np.delete(defect_u, 0, axis=1)).max()
                                                     if conv == "traceless" else np.nan),
                   "W_skew_defect_exact_force_on_phys": float(np.linalg.norm(Bu.T @ W @ GH @ Bu - (Bu.T @ W @ GH @ Bu).T)
                                                              / np.linalg.norm(Bu.T @ W @ GH @ Bu)),
                   "W_sym_defect_GA": float(np.linalg.norm(W @ GA - (W @ GA).T) / np.linalg.norm(W @ GA))}
            recs.append(rec)
    out["cases"] = recs
    tl = [r for r in recs if r["conv"] == "traceless"]
    fu = [r for r in recs if r["conv"] == "full"]
    kap = np.array([r["defect_over_f_col0"] for r in tl], float)
    out["kappa_traceless_mean"] = float(np.nanmean(kap))
    out["kappa_traceless_spread"] = float(np.nanmax(kap) - np.nanmin(kap))
    out["PASS"] = bool(all(r["PUP_only_vacuum_to_deg2"] for r in recs)
                       and max(r["exact_force_u_vs_u_form"] for r in recs) < 1e-12
                       and max(r["phys_leak_exact"] for r in recs) < 1e-12
                       and max(r["phys_leak_zeno"] for r in tl) < 1e-12
                       and min(r["phys_leak_zeno"] for r in fu) > 1e-6
                       and max(r["W_sym_defect_GA"] for r in recs) < 1e-12
                       and min(r["W_skew_defect_exact_force_on_phys"] for r in recs) > 1e-3
                       and out["kappa_traceless_spread"] < 1e-10
                       and max(r["defect_other_entries_max"] for r in tl) < 1e-12)
    return out


# ----------------------------------------------------------------------------------------------
# A8: per-trajectory projection kernels
# ----------------------------------------------------------------------------------------------
def he_vec(modes, z):
    """He_n(z) for all modes, z shape (S, 4) -> (S, M)."""
    kmax = max(max(n) for n in modes)
    He = [np.ones_like(z), z.copy()]
    for k in range(1, kmax):
        He.append(z * He[k] - k * He[k - 1])
    He = np.stack(He[:kmax + 1])                       # (kmax+1, S, 4)
    out = np.ones((z.shape[0], len(modes)))
    for i, n in enumerate(modes):
        for a, c in enumerate(n):
            if c:
                out[:, i] *= He[c, :, a]
    return out


def part_kernel(sec, rng, n_outer=4000, n_inner=20000):
    modes = sec.modes
    inv_fact = 1.0 / np.array([float(np.prod([math.factorial(c) for c in n])) for n in modes])
    Pphys = sec.Bu @ sec.DuW
    kernels = {"V2_even": np.diag(inv_fact), "physical": Pphys @ np.diag(inv_fact)}
    # K(z, z') = He(z')^T Kmat He(z)
    zo = rng.normal(size=(n_outer, 4))
    zi = rng.normal(size=(n_inner, 4))
    Ho, Hi = he_vec(modes, zo), he_vec(modes, zi)
    out = {}
    for name, Km in kernels.items():
        diag = np.einsum("sm,mn,sn->s", Ho, Km, Ho)           # K(z,z)
        L1 = np.empty(n_outer)
        mean = np.empty(n_outer)
        for s0 in range(0, n_outer, 500):
            Kv = Hi @ (Km @ Ho[s0:s0 + 500].T)                 # (n_inner, chunk)
            L1[s0:s0 + 500] = np.abs(Kv).mean(axis=0)
            mean[s0:s0 + 500] = Kv.mean(axis=0)
        out[name] = {"E_K_zz_plain_second_moment": float(diag.mean()), "rank": int(np.linalg.matrix_rank(Km)),
                     "E_L1": float(L1.mean()), "E_L1_sq_min_variance_factor": float((L1 ** 2).mean()),
                     "E_mean_check_should_be_1": float(mean.mean()),
                     "inner_mc_se_L1": float(L1.std() / np.sqrt(n_outer))}
    # PBME initial weight for diabat 1 (q = Pi_11 = z_r1^2 + z_p1^2 - 1) for comparison
    q0 = zi[:, 0] ** 2 + zi[:, 2] ** 2 - 1.0
    out["pbme_initial_weight"] = {"E_q": float(q0.mean()), "E_absq": float(np.abs(q0).mean()),
                                  "E_q2": float((q0 ** 2).mean()), "exact_E_q2": 5.0, "exact_E_absq": float(4 * np.exp(-0.5) - 1)}
    out["PASS"] = bool(abs(out["V2_even"]["E_K_zz_plain_second_moment"] - 11) < 0.5
                       and abs(out["physical"]["E_K_zz_plain_second_moment"] - 4) < 0.3
                       and out["V2_even"]["E_L1_sq_min_variance_factor"] > 1.0 and out["physical"]["E_L1_sq_min_variance_factor"] > 1.0
                       and abs(out["V2_even"]["E_mean_check_should_be_1"] - 1) < 0.05)
    return out


# ----------------------------------------------------------------------------------------------
# A9: variation-of-constants identities on a truncated frozen-R k-fiber
# ----------------------------------------------------------------------------------------------
def part_duhamel(rng, K=6):
    from mqcle.hermite.operator import (active_modes, hermite_T_matrices, rotation_matrix, real_hamiltonian)
    allm = active_modes(2, K)
    modes = active_modes(2, K, "even")
    ev = [allm.index(m) for m in modes]
    M = len(modes)
    deg = degree(modes)
    upa, _ = ladders(allm)
    T = hermite_T_matrices(modes)
    b, f = np.array([0.4, 0.0, 0.2]), np.array([0.0, 0.0, 0.6])
    h, dh = b[0] * SX + b[1] * SY + b[2] * SZ, f[0] * SX + f[1] * SY + f[2] * SZ
    H, dH = real_hamiltonian(h[None])[0], real_hamiltonian(dh[None])[0]
    R = rotation_matrix(H[None], 1.0, modes)[0].real
    G = 0.25 * np.einsum("ab,abmn->mn", dH, T)
    U = 0.25 * np.einsum("ab,abmn->mn", dH, np.einsum("amk,bkn->abmn", upa, upa))[np.ix_(ev, ev)]
    k = 0.7
    Lk = R + 1j * k * G                       # exact (closed on V_K)
    Ak = R + 1j * k * (G + U)                 # PBME truncated to V_K (raising beyond K dropped)
    Ck = Lk - Ak
    Wd = np.array([float(np.prod([math.factorial(c) for c in n])) for n in modes])
    c0 = np.zeros(M, complex)
    c0[0], c0[modes.index((2, 0, 0, 0))], c0[modes.index((0, 0, 2, 0))] = 1.0, 1.0, 1.0   # Pi_11 (diabat 1)
    o = np.zeros(M, complex)
    o[modes.index((2, 0, 0, 0))], o[modes.index((0, 0, 2, 0))] = 0.25, 0.25          # population-1 symbol
    t = 2.0
    s, w = np.polynomial.legendre.leggauss(40)
    s, w = 0.5 * t * (s + 1), 0.5 * t * w
    lhs = expm(t * Lk) - expm(t * Ak)
    rhs1 = sum(wi * expm((t - si) * Lk) @ Ck @ expm(si * Ak) for si, wi in zip(s, w))
    rhs2 = sum(wi * expm((t - si) * Ak) @ Ck @ expm(si * Lk) for si, wi in zip(s, w))
    pair = lambda oo, cc: np.sum(oo * Wd * cc)                  # <O, rho> = sum_n o_n n! c_n
    adj = lambda X: np.diag(1 / Wd) @ X.T @ np.diag(Wd)        # pairing adjoint (bilinear, no conjugation)
    dO = pair(o, lhs @ c0)
    dO_formula = sum(wi * pair(expm((t - si) * adj(Lk)) @ o, Ck @ expm(si * Ak) @ c0) for si, wi in zip(s, w))
    # closure-truncation statement used by CP-D1: only the degree<=4 part of O(t-s) under PBME matters
    return {"K": K, "M": M, "rel_err_LA_ordering": rel(rhs1, lhs), "rel_err_AL_ordering": rel(rhs2, lhs),
            "pairing_formula_abs_err": float(abs(dO - dO_formula)), "dO": [float(dO.real), float(dO.imag)],
            "adjoint_check": float(abs(pair(o, Lk @ c0) - pair(adj(Lk) @ o, c0))),
            "exact_closed_on_V2": float(np.abs(expm(t * Lk)[np.ix_(deg > 2, deg <= 2)]).max()),
            "PBME_leaks_from_V2": float(np.abs(expm(t * Ak)[np.ix_(deg > 2, deg <= 2)]).max()),
            "PASS": bool(rel(rhs1, lhs) < 1e-10 and rel(rhs2, lhs) < 1e-10 and abs(dO - dO_formula) < 1e-10
                         and np.abs(expm(t * Lk)[np.ix_(deg > 2, deg <= 2)]).max() < 1e-12)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--src", default=str(ROOT.parent))
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261114)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    sec = Sector(a.src)
    res = {"script": "g09h_algebra.py", "seed": a.seed, "kmax": a.kmax}
    res["ladder"] = part_ladder(a.src, a.kmax, rng)
    res["zeno"] = part_zeno(sec, rng)
    res["kernel"] = part_kernel(sec, rng)
    res["duhamel"] = part_duhamel(rng)
    res["PASS"] = bool(all(res[k]["PASS"] for k in ("ladder", "zeno", "kernel", "duhamel")))
    res["runtime_s"] = time.time() - t0
    out = pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "g09h_algebra.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["PASS"] if isinstance(v, dict) and "PASS" in v else v) for k, v in res.items()
                      if k in ("ladder", "zeno", "kernel", "duhamel", "PASS", "runtime_s")}))
    print("kappa_traceless", res["zeno"]["kappa_traceless_mean"], "kernel", json.dumps(res["kernel"]))


if __name__ == "__main__":
    main()
