#!/usr/bin/env python3
"""G09-G algebra: closure, PBME leakage, physical-sector intertwining, metrics and block structure.

Part 1 (independent of the submitted Hermite matrices; exact rational arithmetic, sympy).
  The generator terms are applied to phi(z) He_n(z) through the conjugation identities
      phi^-1 d_i (phi Q) = d_i Q - z_i Q,      phi^-1 d_i d_j (phi Q) = Dc_i Dc_j Q,
  which are themselves verified symbolically with phi = exp(-z.z/2).  The results are expanded in
  probabilists' Hermite polynomials by the exact inversion z^m = sum_k m!/(2^k k! (m-2k)!) He_{m-2k}.
  No ladder formula (T, N or U matrices) is used.  Recorded per (N, K, convention): the largest change of
  Hermite order produced by rotation, MQCLE force (force + excess) and PBME force; parity; the entrywise
  difference from the submitted rotation_matrix / force_matrix; the PBME raising part against a^dag a^dag.
  Generic symmetric (non-u(N)) matrices are included as controls: the force closure needs only symmetry,
  the rotation needs K = J H / hbar antisymmetric.

Part 2 (submitted matrices, N = 2 unless stated).
  u-form intertwining G_H,j B_u = B_u G_j and R_H B_u = B_u Omega in both trace conventions, hbar != 1;
  Gram matrices of B_u in the Hermite metric W and in the Hilbert-Schmidt metric G_ij = int phi^2 He_i He_j dz;
  G-skewness / W-asymmetry of R and G_j on V_2(even), V_4(even), V_3(odd) and N = 3 V_2(even);
  the vacuum / physical / two-coherence decomposition of V_2(even) and invariance of each block;
  non-invariance of the W-orthogonal complement of the physical sector; readout coupling D_W vs D_G;
  trace-convention differences; mixed-convention and non-u(N) counterexamples; PBME in-frame (V_2) and
  quartic (order 4) parts of physical data; frozen-R symbols: spectra, eigenvector conditioning, W-norm
  transient growth vs the G-metric bound; order-truncated PBME symbols (W-Galerkin: W-skew) and their
  G-orthogonal Galerkin counterparts (G-skew).
Usage: g09g_algebra.py OUTDIR [--src SUBMITTED_ROOT] [--seed 20261113]
"""
import sys
sys.dont_write_bytecode = True          # never write caches into the submitted package
import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from math import factorial  # noqa: E402

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from scipy.linalg import expm  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOL = 1e-12


# ----------------------------------------------------------------------------------------------
# Part 1: exact symbolic route
# ----------------------------------------------------------------------------------------------
def rat_matrix_sym(n, rng, lo=-6, hi=6):
    A = sp.zeros(n, n)
    for i in range(n):
        for j in range(i, n):
            A[i, j] = A[j, i] = sp.Rational(int(rng.integers(lo, hi + 1)), int(rng.integers(1, 5)))
    return A


def rat_matrix_antisym(n, rng, lo=-6, hi=6):
    B = sp.zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            v = sp.Rational(int(rng.integers(lo, hi + 1)), int(rng.integers(1, 5)))
            B[i, j], B[j, i] = v, -v
    return B


def real_form(A, B):
    """[[A, -B], [B, A]] for h = A + iB (A symmetric, B antisymmetric)."""
    n = A.shape[0]
    H = sp.zeros(2 * n, 2 * n)
    H[:n, :n], H[:n, n:], H[n:, :n], H[n:, n:] = A, -B, B, A
    return H


def J_sym(n):
    J = sp.zeros(2 * n, 2 * n)
    J[:n, n:] = sp.eye(n)
    J[n:, :n] = -sp.eye(n)
    return J


def he_1d(k, z):
    a, b = sp.Integer(1), z
    if k == 0:
        return a
    for m in range(1, k):
        a, b = b, sp.expand(z * b - m * a)
    return b


def he_poly(n, zs):
    e = sp.Integer(1)
    for k, z in zip(n, zs):
        e = e * he_1d(k, z)
    return sp.Poly(sp.expand(e), *zs, domain="QQ")


def mono_to_herm_1d(m):
    return [(m - 2 * k, sp.Rational(factorial(m), 2 ** k * factorial(k) * factorial(m - 2 * k)))
            for k in range(m // 2 + 1)]


def poly_to_hermite(P):
    acc = defaultdict(lambda: sp.Integer(0))
    for monom, coeff in P.terms():
        for combo in itertools.product(*[mono_to_herm_1d(mk) for mk in monom]):
            w = sp.Integer(1)
            for _, c in combo:
                w *= c
            acc[tuple(c[0] for c in combo)] += coeff * w
    return {n: v for n, v in acc.items() if v != 0}


def conj_d(P, i, zs):
    """phi^-1 d_i (phi P) = d_i P - z_i P."""
    return P.diff(zs[i]) - P * sp.Poly(zs[i], *zs, domain="QQ")


def verify_conjugation(zs, rng):
    """Symbolic check of the conjugation identities with phi = exp(-z.z/2) for random polynomials."""
    phi = sp.exp(-sum(z * z for z in zs) / 2)
    worst = 0
    for _ in range(3):
        Q = sum(sp.Rational(int(rng.integers(-5, 6)), int(rng.integers(1, 4))) * sp.prod(
            [z ** int(rng.integers(0, 3)) for z in zs]) for _ in range(4))
        P = sp.Poly(sp.expand(Q), *zs, domain="QQ")
        for i in range(len(zs)):
            lhs = sp.expand(sp.diff(phi * Q, zs[i]) / phi)
            worst = max(worst, 0 if sp.expand(lhs - conj_d(P, i, zs).as_expr()) == 0 else 1)
            for j in range(len(zs)):
                lhs2 = sp.expand(sp.diff(phi * Q, zs[i], zs[j]) / phi)
                rhs2 = conj_d(conj_d(P, j, zs), i, zs).as_expr()
                worst = max(worst, 0 if sp.expand(lhs2 - rhs2) == 0 else 1)
    return worst == 0


def symbolic_generators(N, K, rng, hbar, convention="full", generic=False):
    """Independent coefficient matrices on source modes |n| <= K (both parities).

    Returns dict of {source mode: {target mode: Rational}} for rot, force (MQCLE) and force_pb,
    plus the rational data used.  convention: 'full' (h, bare V_b) or 'traceless' (h-bar, V_b + tr h / N).
    generic=True replaces dH by a generic symmetric matrix (no u(N) structure) for the force only.
    """
    d = 2 * N
    zs = sp.symbols(f"z0:{d}")
    A, Bm = rat_matrix_sym(N, rng), rat_matrix_antisym(N, rng)
    dA, dB = rat_matrix_sym(N, rng), rat_matrix_antisym(N, rng)
    dVb = sp.Rational(int(rng.integers(-7, 8)), 3)
    H, dH = real_form(A, Bm), real_form(dA, dB)
    if generic:
        dH = rat_matrix_sym(d, rng)
    if convention == "traceless":
        tr, dtr = A.trace() / N, dA.trace() / N            # tr h / N  (imaginary part of tr h is 0)
        H = H - tr * sp.eye(d)
        dH = dH - dtr * sp.eye(d)
        dVb = dVb + dtr
    Kmat = J_sym(N) * H / hbar
    zvec = sp.Matrix(zs)
    Kz = [sp.Poly(sp.expand(e), *zs, domain="QQ") for e in (Kmat * zvec)]
    one = sp.Poly(1, *zs, domain="QQ")
    quad = sp.Poly(sp.expand(sum(dH[i, j] * (zs[i] * zs[j] - (1 if i == j else 0))
                                 for i in range(d) for j in range(d)) / 4), *zs, domain="QQ")
    modes = [n for o in range(K + 1) for n in sorted(itertools.product(range(o + 1), repeat=d)) if sum(n) == o]
    out = {"rot": {}, "force": {}, "force_pb": {}}
    for n in modes:
        Q = he_poly(n, zs)
        dc = [conj_d(Q, i, zs) for i in range(d)]
        rot = sum((Kz[i] * dc[i] for i in range(d)), one * 0) * (-1)
        pb = Q * (dVb * one + quad)
        exc = one * 0
        for i in range(d):
            for j in range(d):
                if dH[i, j] != 0:
                    exc = exc + conj_d(dc[j], i, zs) * dH[i, j]
        force = pb - exc * sp.Rational(1, 4)
        out["rot"][n] = poly_to_hermite(rot)
        out["force"][n] = poly_to_hermite(force)
        out["force_pb"][n] = poly_to_hermite(pb)
    data = {"A": A, "B": Bm, "dA": dA, "dB": dB, "dVb_bare_or_shifted": dVb, "H": H, "dH": dH}
    return modes, out, data


def order_changes(table):
    """(min, max) of |m| - |n| over all nonzero entries, and parity violations."""
    lo, hi, par = 10 ** 9, -10 ** 9, 0
    for n, row in table.items():
        for m in row:
            dlt = sum(m) - sum(n)
            lo, hi = min(lo, dlt), max(hi, dlt)
            par += dlt % 2
    return lo, hi, par


def part1(src, rng, cases):
    from mqcle.hermite.operator import (active_modes, hermite_T_matrices, force_matrix,  # noqa: E402
                                        rotation_matrix)
    res = {"conjugation_identity_symbolic": verify_conjugation(sp.symbols("z0:3"), rng)}
    zs4 = sp.symbols("z0:4")
    rt = [poly_to_hermite(he_poly(n, zs4)) == {tuple(n): 1}
          for n in [(0, 0, 0, 0), (2, 1, 0, 3), (4, 0, 2, 1), (1, 1, 1, 1)]]
    res["hermite_roundtrip"] = all(rt)
    rows = []
    for (N, K, conv, generic) in cases:
        t0 = time.time()
        hbar = sp.Rational(7, 5)
        modes, tabs, data = symbolic_generators(N, K, rng, hbar, conv, generic)
        rec = {"N": N, "K": K, "convention": conv, "generic_dH": generic, "n_source_modes": len(modes)}
        for key in ("rot", "force", "force_pb"):
            lo, hi, par = order_changes(tabs[key])
            rec[key] = {"min_order_change": lo, "max_order_change": hi, "parity_violations": par}
        # PBME raising part equals 1/4 sum dH_ij He_{n+e_i+e_j}
        d = 2 * N
        dH = data["dH"]
        worst_raise = sp.Integer(0)
        for n in modes:
            expect = defaultdict(lambda: sp.Integer(0))
            for i in range(d):
                for j in range(d):
                    m = list(n)
                    m[i] += 1
                    m[j] += 1
                    expect[tuple(m)] += dH[i, j] / 4
            got = {m: v for m, v in tabs["force_pb"][n].items() if sum(m) == sum(n) + 2}
            keys = set(expect) | set(got)
            worst_raise = max([worst_raise] + [abs(expect.get(m, 0) - got.get(m, 0)) for m in keys])
        rec["pb_raising_equals_adag_adag"] = bool(worst_raise == 0)
        # compare with the submitted matrices on the same source modes (closed set |n| <= K)
        if not generic:
            idx = {n: a for a, n in enumerate(modes)}
            M = len(modes)
            Rind, Gind = np.zeros((M, M)), np.zeros((M, M))
            for n, a in idx.items():
                for m, v in tabs["rot"][n].items():
                    Rind[idx[m], a] = float(v)
                for m, v in tabs["force"][n].items():
                    if m in idx:
                        Gind[idx[m], a] = float(v)
            cm = [tuple(n) for n in active_modes(N, K, None)]
            assert cm == modes, "mode ordering differs from submitted active_modes"
            Hn = np.array(data["H"].tolist(), dtype=float)
            dHn = np.array(data["dH"].tolist(), dtype=float)
            Rc = rotation_matrix(Hn[None], float(hbar), cm)[0]
            Gc = force_matrix(np.array([float(data["dVb_bare_or_shifted"])]), dHn[None],
                              hermite_T_matrices(cm), cm)[0]
            rec["submitted_rot_maxdiff"] = float(np.abs(Rc - Rind).max())
            rec["submitted_force_maxdiff"] = float(np.abs(Gc - Gind).max())
            rec["submitted_imag_max"] = float(max(np.abs(Rc.imag).max(), np.abs(Gc.imag).max()))
            rec["scale_rot"] = float(np.abs(Rind).max())
            rec["scale_force"] = float(np.abs(Gind).max())
        rec["seconds"] = round(time.time() - t0, 2)
        rows.append(rec)
    res["cases"] = rows
    ok = res["conjugation_identity_symbolic"] and res["hermite_roundtrip"]
    for r in rows:
        if r["generic_dH"]:
            ok &= r["force"]["max_order_change"] <= 0 and r["force_pb"]["max_order_change"] == 2
        else:
            ok &= (r["rot"]["min_order_change"] == 0 and r["rot"]["max_order_change"] == 0
                   and r["force"]["max_order_change"] <= 0 and r["force"]["min_order_change"] >= -2
                   and r["force_pb"]["max_order_change"] == 2 and r["pb_raising_equals_adag_adag"]
                   and r["rot"]["parity_violations"] == 0 and r["force"]["parity_violations"] == 0
                   and r["submitted_rot_maxdiff"] <= TOL * max(1, r["scale_rot"])
                   and r["submitted_force_maxdiff"] <= TOL * max(1, r["scale_force"]))
    res["PASS"] = bool(ok)
    return res


# ----------------------------------------------------------------------------------------------
# Part 2: submitted matrices
# ----------------------------------------------------------------------------------------------
def g1_table(kmax):
    """g1[a, b] = int exp(-z^2) He_a He_b dz / sqrt(pi) by Gauss-Hermite (exact for these degrees)."""
    x, w = np.polynomial.hermite.hermgauss(40)
    w = w / np.sqrt(np.pi)
    He = [np.ones_like(x), x.copy()]
    for k in range(1, kmax):
        He.append(x * He[k] - k * He[k - 1])
    He = np.array(He[:kmax + 1])
    return (He * w) @ He.T


def hs_metric(modes):
    k = max(max(n) for n in modes)
    g = g1_table(max(k, 2))
    M = len(modes)
    G = np.ones((M, M))
    for a, m in enumerate(modes):
        for b, n in enumerate(modes):
            G[a, b] = np.prod([g[mi, ni] for mi, ni in zip(m, n)])
    return G


def rnd_herm(N, rng, s=1.0):
    X = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    return s * 0.5 * (X + X.conj().T)


def rel(a, b):
    return float(np.linalg.norm(a) / max(np.linalg.norm(b), 1e-300))


def gen_mats(N, modes, h, dh_list, dvb_list, hbar, convention, ops):
    """Submitted R and G_j for one R-point.  convention 'full' or 'traceless' or 'mixed' (control)."""
    real_hamiltonian, rotation_matrix, force_matrix, T = ops
    trh = np.trace(h).real / N
    if convention == "full":
        hr = h
        G = [force_matrix(np.array([v]), real_hamiltonian(dh[None]), T, modes)[0].real
             for dh, v in zip(dh_list, dvb_list)]
    elif convention == "traceless":
        hr = h - trh * np.eye(N)
        G = [force_matrix(np.array([v + np.trace(dh).real / N]),
                          real_hamiltonian((dh - np.trace(dh).real / N * np.eye(N))[None]), T, modes)[0].real
             for dh, v in zip(dh_list, dvb_list)]
    elif convention == "mixed":            # traceless dh in the force with the bare V_b: inconsistent
        hr = h
        G = [force_matrix(np.array([v]),
                          real_hamiltonian((dh - np.trace(dh).real / N * np.eye(N))[None]), T, modes)[0].real
             for dh, v in zip(dh_list, dvb_list)]
    else:
        raise ValueError(convention)
    R = rotation_matrix(real_hamiltonian(hr[None]), hbar, modes)[0].real
    return R, G


def pauli_u_form(h, dh_list, dvb_list, hbar):
    """Analytic Omega and G_j of the subsystem QCLE in u = (u0, ux, uy, uz), h = h0 I + b.sigma."""
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]], complex)
    sz = np.array([[1, 0], [0, -1]], complex)
    vec = lambda m: np.array([0.5 * np.trace(m @ s).real for s in (sx, sy, sz)])  # noqa: E731
    b = vec(h)
    Om = np.zeros((4, 4))
    Om[1:, 1:] = (2.0 / hbar) * np.array([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])
    Gs = []
    for dh, v in zip(dh_list, dvb_list):
        f = vec(dh)
        G = (v + 0.5 * np.trace(dh).real) * np.eye(4)
        G[0, 1:] = f
        G[1:, 0] = f
        Gs.append(G)
    return Om, Gs


def part2(src, rng):
    from mqcle.hermite.operator import (active_modes, hermite_T_matrices, force_matrix,  # noqa: E402
                                        rotation_matrix, real_hamiltonian)
    from mqcle.hermite.frame import physical_frame_matrix, hermite_metric, weighted_pseudoinverse  # noqa: E402
    out = {}
    modes = active_modes(2, 2, "even")
    T = hermite_T_matrices(modes)
    ops = (real_hamiltonian, rotation_matrix, force_matrix, T)
    B = physical_frame_matrix(2, modes)
    Wd = hermite_metric(modes)
    W = np.diag(Wd)
    D = weighted_pseudoinverse(B, Wd)
    s0 = np.eye(2)
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]], complex)
    sz = np.array([[1, 0], [0, -1]], complex)
    Pm = np.stack([0.5 * s.reshape(-1) for s in (s0, sx, sy, sz)], axis=1)
    Bu_c, Du_c = B @ Pm, np.linalg.solve(Pm, D)
    out["Bu_imag_max"], out["DuW_imag_max"] = float(np.abs(Bu_c.imag).max()), float(np.abs(Du_c.imag).max())
    Bu, DuW = Bu_c.real, Du_c.real
    G = hs_metric(modes)
    DuG = np.linalg.solve(Bu.T @ G @ Bu, Bu.T @ G)
    out["modes_V2_even"] = [list(n) for n in modes]
    out["gram_W"] = (Bu.T @ W @ Bu).round(14).tolist()
    out["gram_G"] = (Bu.T @ G @ Bu).round(14).tolist()
    out["DuW_Bu_minus_I"] = float(np.abs(DuW @ Bu - np.eye(4)).max())
    out["DuG_Bu_minus_I"] = float(np.abs(DuG @ Bu - np.eye(4)).max())
    out["G_eigs"] = np.linalg.eigvalsh(G).round(12).tolist()
    e0 = np.zeros(len(modes))
    e0[0] = 1.0
    out["vacuum_W_overlap_with_physical"] = (Bu.T @ W @ e0).round(14).tolist()
    out["vacuum_G_overlap_with_physical"] = (Bu.T @ G @ e0).round(14).tolist()

    # --- intertwining with the u-form, both conventions, hbar = 0.7, two bath coordinates ----------
    inter = []
    for trial in range(6):
        h = rnd_herm(2, rng)
        dhs = [rnd_herm(2, rng), rnd_herm(2, rng)]
        dvb = list(rng.normal(size=2))
        hbar = 0.7
        Om, Gu = pauli_u_form(h, dhs, dvb, hbar)
        for conv in ("full", "traceless", "mixed"):
            R, Gh = gen_mats(2, modes, h, dhs, dvb, hbar, conv, ops)
            rec = {"trial": trial, "convention": conv,
                   "R_Bu_minus_Bu_Omega": rel(R @ Bu - Bu @ Om, Bu @ Om + 1e-300),
                   "G_Bu_minus_Bu_G": max(rel(Gh[j] @ Bu - Bu @ Gu[j], Bu @ Gu[j]) for j in range(2)),
                   "DuW_G_Bu_minus_Gu": max(float(np.abs(DuW @ Gh[j] @ Bu - Gu[j]).max()) for j in range(2)),
                   "noncommuting_G": float(np.abs(Gu[0] @ Gu[1] - Gu[1] @ Gu[0]).max()),
                   "Omega_G_commutator": float(np.abs(Om @ Gu[0] - Gu[0] @ Om).max())}
            inter.append(rec)
    out["intertwining"] = inter

    # --- metric structure on several invariant spaces --------------------------------------------
    met = []
    for (N, K, par) in ((2, 2, "even"), (2, 4, "even"), (2, 3, "odd"), (3, 2, "even")):
        md = active_modes(N, K, par)
        Tm = hermite_T_matrices(md)
        opsm = (real_hamiltonian, rotation_matrix, force_matrix, Tm)
        Gm = hs_metric(md)
        Wm = np.diag(hermite_metric(md))
        for conv in ("full", "traceless"):
            h = rnd_herm(N, rng)
            dh = rnd_herm(N, rng)
            R, Gl = gen_mats(N, md, h, [dh], [rng.normal()], 1.0, conv, opsm)
            Gf = Gl[0]
            nR, nG = np.linalg.norm(R), np.linalg.norm(Gf)
            met.append({"N": N, "K": K, "parity": par, "convention": conv, "M": len(md),
                        "G_skew_R": float(np.linalg.norm(R.T @ Gm + Gm @ R) / (nR * np.linalg.norm(Gm))),
                        "G_sym_force": float(np.linalg.norm(Gm @ Gf - Gf.T @ Gm) / (nG * np.linalg.norm(Gm))),
                        "W_skew_R": float(np.linalg.norm(R.T @ Wm + Wm @ R) / (nR * np.linalg.norm(Wm))),
                        "W_sym_force": float(np.linalg.norm(Wm @ Gf - Gf.T @ Wm) / (nG * np.linalg.norm(Wm))),
                        "cond_G": float(np.linalg.cond(Gm))})
    out["metric_structure"] = met

    # --- block decomposition of V_2(even), N = 2 ----------------------------------------------------
    M = len(modes)
    Lg = np.linalg.cholesky(G)                      # G = Lg Lg^T; y = Lg^T c is G-orthonormal coordinates
    Gi = np.linalg.inv(Lg.T)
    Y_vac = (Lg.T @ e0)[:, None]
    Y_phys = Lg.T @ Bu
    Y_known = np.concatenate([Y_vac, Y_phys], axis=1)
    U, _, _ = np.linalg.svd(Y_known, full_matrices=True)
    Y_coh = U[:, Y_known.shape[1]:]                 # orthonormal complement in G-coordinates
    C_coh = Gi @ Y_coh                              # coefficient vectors spanning the coherence block
    out["dim_coherence_block"] = int(C_coh.shape[1])
    blocks = {"vac": e0[:, None], "phys": Bu, "coh": C_coh}

    def proj_G(X):
        return X @ np.linalg.solve(X.T @ G @ X, X.T @ G)
    PG = {k: proj_G(v) for k, v in blocks.items()}
    out["projector_sum_minus_I"] = float(np.abs(PG["vac"] + PG["phys"] + PG["coh"] - np.eye(M)).max())
    PW_phys = Bu @ DuW
    blk = []
    for trial in range(4):
        h, dh = rnd_herm(2, rng), rnd_herm(2, rng)
        for conv in ("full", "traceless"):
            R, Gl = gen_mats(2, modes, h, [dh], [rng.normal()], 1.0, conv, ops)
            for name, Mx in (("R", R), ("G", Gl[0])):
                nrm = np.linalg.norm(Mx)
                offd = max(np.linalg.norm(PG[a] @ Mx @ PG[b]) / nrm
                           for a in blocks for b in blocks if a != b)
                blk.append({"trial": trial, "convention": conv, "op": name, "max_offdiag_block_rel": float(offd),
                            "W_complement_leak_rel": float(np.linalg.norm(PW_phys @ Mx @ (np.eye(M) - PW_phys)) / nrm),
                            "G_complement_leak_rel": float(np.linalg.norm(PG["phys"] @ Mx @ (np.eye(M) - PG["phys"])) / nrm)})
    out["blocks"] = blk
    # non-u(N) control: generic symmetric dH keeps V_2 closed but not the physical sector
    dHg = rng.normal(size=(4, 4))
    dHg = 0.5 * (dHg + dHg.T)
    Gg = force_matrix(np.array([0.3]), dHg[None], T, modes)[0].real
    out["non_uN_force_phys_leak_rel"] = float(np.linalg.norm((np.eye(M) - PG["phys"]) @ Gg @ Bu) / np.linalg.norm(Gg @ Bu))

    # --- readout coupling -----------------------------------------------------------------------
    u = rng.normal(size=4)
    alpha = 0.1
    c = Bu @ u + alpha * e0
    out["readout"] = {"alpha_vacuum": alpha,
                      "DuW_error": float(np.linalg.norm(DuW @ c - u)), "DuG_error": float(np.linalg.norm(DuG @ c - u)),
                      "DuW_e0": (DuW @ e0).round(14).tolist(), "DuG_e0": (DuG @ e0).round(14).tolist(),
                      "epsW_phys_of_vacuum": float(np.sqrt((e0 - PW_phys @ e0) @ W @ (e0 - PW_phys @ e0)))}
    cc = Bu @ u + alpha * C_coh[:, 0]
    out["readout"]["coherence_DuW_error"] = float(np.linalg.norm(DuW @ cc - u))
    out["readout"]["coherence_DuG_error"] = float(np.linalg.norm(DuG @ cc - u))

    # --- trace-convention differences -------------------------------------------------------------
    h, dh = rnd_herm(2, rng), rnd_herm(2, rng)
    dvb = rng.normal()
    Rf, Gf = gen_mats(2, modes, h, [dh], [dvb], 1.0, "full", ops)
    Rt, Gt = gen_mats(2, modes, h, [dh], [dvb], 1.0, "traceless", ops)
    dG, dR = Gf[0] - Gt[0], Rf - Rt
    out["convention_difference"] = {
        "dG_rank": int(np.linalg.matrix_rank(dG, tol=1e-12)), "dG_Bu": float(np.abs(dG @ Bu).max()),
        "dG_e0": (dG @ e0).round(14).tolist(), "dG_coh": float(np.abs(dG @ C_coh).max()),
        "expected_dG_e0_component": float(-np.trace(dh).real / 2),
        "dR_Bu": float(np.abs(dR @ Bu).max()), "dR_e0": float(np.abs(dR @ e0).max()),
        "dR_coh": float(np.abs(dR @ C_coh).max())}

    # --- PBME on physical data: in-frame (V_2) and quartic (order 4) parts ---------------------------
    modes4 = active_modes(2, 4, "even")
    i4 = {tuple(n): a for a, n in enumerate(modes4)}
    i2 = [i4[tuple(n)] for n in modes]
    pbme = []
    for conv in ("full", "traceless"):
        dvb = 0.4
        dhh = dh if conv == "full" else dh - np.trace(dh).real / 2 * np.eye(2)
        dVb = dvb if conv == "full" else dvb + np.trace(dh).real / 2
        dHr = real_hamiltonian(dhh[None])[0]
        U = np.zeros((len(modes4), len(modes)))         # a^dag_i a^dag_j raising, V_2 -> V_4
        for a, n in enumerate(modes):
            for i in range(4):
                for j in range(4):
                    m = list(n)
                    m[i] += 1
                    m[j] += 1
                    U[i4[tuple(m)], a] += 0.25 * dHr[i, j]
        X = U @ Bu                                       # PBME minus MQCLE force on physical data (coefficient of d_P)
        X2, X4 = X[i2], np.delete(X, i2, axis=0)
        comp = {k: float(np.linalg.norm(Lg.T @ (PG[k] @ X2)) / max(np.linalg.norm(Lg.T @ X2), 1e-300))
                for k in blocks}
        # expected in-frame action in u: delta(d_t u) = (1/2) d b d_P u0 ; plus trace part in 'full'
        sxp = [sx, sy, sz]
        f = np.array([0.5 * np.trace(dhh @ s).real for s in sxp])
        expect = np.zeros((4, 4))
        expect[1:, 0] = 0.5 * f
        expect[0, 0] = 0.25 * np.trace(dhh).real
        pbme.append({"convention": conv, "V2_part_block_fractions_G": comp,
                     "inframe_DuG_minus_expected": float(np.abs(DuG @ X2 - expect).max()),
                     "inframe_DuG": (DuG @ X2).round(12).tolist(),
                     "quartic_norm_W": float(np.sqrt(np.sum(X4 ** 2 * hermite_metric(modes4)[np.setdiff1d(
                         np.arange(len(modes4)), i2)][:, None]))),
                     "quartic_rank": int(np.linalg.matrix_rank(X4, tol=1e-12))})
    out["pbme_on_physical"] = pbme

    # --- frozen-R symbols: spectrum, conditioning, W-norm transient growth -------------------------
    sym = []
    for trial in range(4):
        h, dh = rnd_herm(2, rng), rnd_herm(2, rng)
        R, Gl = gen_mats(2, modes, h, [dh], [rng.normal()], 1.0, "full", ops)
        for k in (0.5, 2.0):
            Mk = R + 1j * k * Gl[0]
            ev, V = np.linalg.eig(Mk)
            ts = np.linspace(0, 20, 201)
            Wh = np.sqrt(Wd)
            growth = max(np.linalg.norm(Wh[:, None] * expm(t * Mk) / Wh[None, :], 2) for t in ts)
            Ggrowth = max(np.linalg.norm(Lg.T @ expm(t * Mk) @ Gi, 2) for t in ts[::20])
            lam = np.linalg.eigvals(np.linalg.solve(np.diag(Wd), G)).real
            sym.append({"trial": trial, "k": k, "max_abs_real_eig": float(np.abs(ev.real).max()),
                        "cond_eigvecs": float(np.linalg.cond(V)), "max_W_growth": float(growth),
                        "G_metric_growth": float(Ggrowth),
                        "W_growth_bound_sqrt_kappa": float(np.sqrt(lam.max() / lam.min()))})
    out["frozen_symbols"] = sym

    # --- order-truncated PBME hierarchy symbols ------------------------------------------------------
    # PBME force on V_K computed exactly into V_{K+2}; two truncations back to V_K: by order (drop the
    # raised modes, i.e. W-orthogonal) and G-orthogonal Galerkin.  The rotation preserves order exactly.
    trunc = []
    h, dh = rnd_herm(2, rng), rnd_herm(2, rng)
    dvb = 0.2
    for Kmax in (2, 4, 6):
        md2 = active_modes(2, Kmax + 2, "even")
        T2 = hermite_T_matrices(md2)
        im = {tuple(n): a for a, n in enumerate(md2)}
        idxK = [a for a, n in enumerate(md2) if sum(n) <= Kmax]
        R2 = rotation_matrix(real_hamiltonian(h[None]), 1.0, md2)[0].real
        G2 = force_matrix(np.array([dvb]), real_hamiltonian(dh[None]), T2, md2)[0].real
        dHr = real_hamiltonian(dh[None])[0]
        Upb = np.zeros_like(G2)
        for a, n in enumerate(md2):
            for i in range(4):
                for j in range(4):
                    m = list(n)
                    m[i] += 1
                    m[j] += 1
                    b = im.get(tuple(m))
                    if b is not None:
                        Upb[b, a] += 0.25 * dHr[i, j]
        A = (G2 + Upb)[:, idxK]                     # exact PBME force on V_K (complete images in V_{K+2})
        H2 = hs_metric(md2)
        HK = H2[np.ix_(idxK, idxK)]
        A_W = A[idxK]                                # order truncation
        A_G = np.linalg.solve(HK, H2[idxK] @ A)      # G-orthogonal Galerkin
        RK = R2[np.ix_(idxK, idxK)]
        LK = np.linalg.cholesky(HK)
        worst_W = worst_G = 0.0
        for k in np.linspace(0.25, 4.0, 16):
            worst_W = max(worst_W, float(np.linalg.eigvals(RK + 1j * k * A_W).real.max()))
            worst_G = max(worst_G, float(np.abs(np.linalg.eigvals(RK + 1j * k * A_G).real).max()))
        sym_def = lambda X: float(np.linalg.norm(HK @ X - X.T @ HK) / np.linalg.norm(HK @ X))  # noqa: E731
        WK = np.diag(hermite_metric([md2[a] for a in idxK]))
        wsym = float(np.linalg.norm(WK @ A_W - A_W.T @ WK) / np.linalg.norm(WK @ A_W))
        wskR = float(np.linalg.norm(WK @ RK + RK.T @ WK) / np.linalg.norm(WK @ RK))
        trunc.append({"Kmax": Kmax, "M": len(idxK), "max_real_eig_order_truncated": worst_W,
                      "max_abs_real_eig_G_galerkin": worst_G,
                      "W_sym_defect_order_truncated": wsym, "W_skew_defect_rotation": wskR,
                      "G_sym_defect_order_truncated": sym_def(A_W), "G_sym_defect_G_galerkin": sym_def(A_G),
                      "galerkin_minus_order_truncation_rel": float(np.linalg.norm(A_G - A_W) / np.linalg.norm(A_W))})
        del LK
    out["pbme_truncated_symbols"] = trunc

    # --- verdicts -------------------------------------------------------------------------------------
    v = {}
    v["Bu_real"] = out["Bu_imag_max"] < TOL and out["DuW_imag_max"] < TOL
    v["intertwining_full_traceless"] = all(r["R_Bu_minus_Bu_Omega"] < TOL and r["G_Bu_minus_Bu_G"] < TOL
                                           for r in inter if r["convention"] != "mixed")
    v["mixed_convention_breaks"] = all(r["G_Bu_minus_Bu_G"] > 1e-3 for r in inter if r["convention"] == "mixed")
    v["gram_G_proportional_I"] = bool(np.allclose(np.array(out["gram_G"]), out["gram_G"][0][0] * np.eye(4), atol=1e-13))
    v["gram_W_not_proportional_I"] = not bool(np.allclose(np.array(out["gram_W"]), out["gram_W"][0][0] * np.eye(4)))
    v["G_skew_all"] = all(r["G_skew_R"] < TOL and r["G_sym_force"] < TOL for r in met)
    v["W_skew_R_all"] = all(r["W_skew_R"] < TOL for r in met)
    v["W_asym_force_all"] = all(r["W_sym_force"] > 1e-3 for r in met)
    v["blocks_invariant"] = all(r["max_offdiag_block_rel"] < TOL for r in blk)
    v["W_complement_not_invariant"] = all(r["W_complement_leak_rel"] > 1e-3 for r in blk if r["op"] == "G")
    v["G_complement_invariant"] = all(r["G_complement_leak_rel"] < TOL for r in blk)
    v["non_uN_breaks_sector"] = out["non_uN_force_phys_leak_rel"] > 1e-3
    v["readout_G_immune"] = out["readout"]["DuG_error"] < TOL and out["readout"]["coherence_DuG_error"] < TOL
    v["readout_W_contaminated_by_vacuum"] = out["readout"]["DuW_error"] > 1e-3
    cd = out["convention_difference"]
    v["convention_difference_off_sector_only"] = (cd["dG_Bu"] < TOL and cd["dR_Bu"] < TOL and cd["dG_coh"] < TOL
                                                  and cd["dR_e0"] < TOL)
    v["pbme_traceless_inframe_physical"] = (pbme[1]["V2_part_block_fractions_G"]["phys"] > 1 - 1e-12
                                            and pbme[1]["inframe_DuG_minus_expected"] < TOL)
    v["pbme_quartic_nonzero"] = all(p["quartic_norm_W"] > 1e-3 for p in pbme)
    v["frozen_symbols_imaginary"] = all(s["max_abs_real_eig"] < 1e-10 for s in sym)
    v["W_growth_within_bound"] = all(s["max_W_growth"] <= s["W_growth_bound_sqrt_kappa"] * (1 + 1e-9) for s in sym)
    v["G_growth_unit"] = all(abs(s["G_metric_growth"] - 1) < 1e-9 for s in sym)
    v["pbme_order_truncation_W_skew"] = all(t["W_sym_defect_order_truncated"] < 1e-12 and t["W_skew_defect_rotation"] < 1e-12
                                            and t["max_real_eig_order_truncated"] < 1e-9 for t in trunc)
    v["pbme_G_galerkin_symmetric"] = all(t["G_sym_defect_G_galerkin"] < 1e-10 and t["max_abs_real_eig_G_galerkin"] < 1e-9
                                         for t in trunc)
    out["verdicts"] = v
    out["PASS"] = bool(all(v.values()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--src", default=str(ROOT.parent), help="root of the submitted package (contains src/mqcle)")
    ap.add_argument("--seed", type=int, default=20261113)
    a = ap.parse_args()
    src = pathlib.Path(a.src) / "src"
    sys.path.insert(0, str(src))
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    cases = [(2, 4, "full", False), (2, 4, "traceless", False), (2, 5, "full", False),
             (3, 3, "full", False), (3, 3, "traceless", False), (2, 4, "full", True)]
    res = {"seed": a.seed, "numpy": np.__version__, "sympy": sp.__version__}
    res["part1"] = part1(src, rng, cases)
    res["part2"] = part2(src, rng)
    res["seconds"] = round(time.time() - t0, 2)
    res["ALL_PASS"] = bool(res["part1"]["PASS"] and res["part2"]["PASS"])
    out = pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "g09g_algebra.json").write_text(json.dumps(res, indent=1, default=str))
    print("part1 PASS", res["part1"]["PASS"], "| part2 PASS", res["part2"]["PASS"])
    for k, val in res["part2"]["verdicts"].items():
        print(f"  {k}: {val}")
    print("ALL PASS", res["ALL_PASS"], f"({res['seconds']} s)")


if __name__ == "__main__":
    main()
