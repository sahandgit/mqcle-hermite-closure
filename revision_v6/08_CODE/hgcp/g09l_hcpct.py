r"""G09-L: Hermite-closure-preserving correlated trajectories (HCPCT) on the frozen-R noncommuting toy.

Definitions: 06_LOCAL_EXECUTION/session_records/S20261114-05_RUNBOOK.md.
* Hermite operators built independently from numpy's probabilists' Hermite algebra (hermemulx, hermeder):
  X_ik = multiplication by (z_i z_k - delta_ik)  (PBME back-reaction force),
  Y_ik = phi^-1 d_i d_k (phi .)                 (excess coupling, manuscript Eq. mqcle-excess in z variables).
* Moving Gaussian packets psi_a = (pi w^2)^-1/2 exp(-|P - P_a(t)|^2 / 2w^2), dP_a/dt = -a; analytic M, D_j.
* Galerkin systems (M (x) I) dq/dt = sum_j D_j (x) H_j q integrated in skew (orthonormal) coordinates by eigh.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.polynomial import hermite_e as HE

from hgcp.g09k_hcdc import D_mats, F_mat, even_modes, mode_factorial

A_SCAL = np.array([0.15, -0.10])
SIGMA = 0.75
T_SET = (0.05, 0.2, 0.5, 1.0)
LATTICES = {"P3": (3, 0.9, 0.75), "P5": (5, 0.9, 0.75), "P7": (7, 0.9, 0.75),
            "P9": (9, 0.9, 0.75), "R60": (11, 0.72, 0.6), "R50": (13, 0.6, 0.5)}


# ------------------------------------------------------------------------------------------------ Hermite algebra
def _apply1d(poly, a, fn):
    """Apply a 1-D coefficient map fn (HermiteE basis) to coordinate a of a multi-index polynomial {n: c}."""
    out = {}
    for n, c in poly.items():
        e = np.zeros(n[a] + 1)
        e[n[a]] = 1.0
        r = fn(e)
        for m, v in enumerate(r):
            if v != 0.0:
                nn = n[:a] + (m,) + n[a + 1:]
                out[nn] = out.get(nn, 0.0) + c * v
    return out


def _mulz(e):
    return HE.hermemulx(e)


def _dphi(e):
    """phi^-1 d/dz (phi p) = p' - z p in the HermiteE basis."""
    d = HE.hermeder(e) if len(e) > 1 else np.zeros(1)
    x = HE.hermemulx(e)
    out = np.zeros(max(len(d), len(x)))
    out[:len(d)] += d
    out[:len(x)] -= x
    return out


def op_X(n, i, k):
    p = _apply1d(_apply1d({tuple(n): 1.0}, k, _mulz), i, _mulz)
    if i == k:
        p[tuple(n)] = p.get(tuple(n), 0.0) - 1.0
    return p


def op_Y(n, i, k):
    return _apply1d(_apply1d({tuple(n): 1.0}, k, _dphi), i, _dphi)


def op_matrix(op, i, k, src, dst):
    idx = {m: r for r, m in enumerate(dst)}
    A = np.zeros((len(dst), len(src)))
    lost = 0.0
    for c, n in enumerate(src):
        for m, v in op(n, i, k).items():
            if abs(v) < 1e-300:
                continue
            if m in idx:
                A[idx[m], c] += v
            else:
                lost = max(lost, abs(v))
    return A, lost


def raising_U(i, k, src, dst):
    idx = {m: r for r, m in enumerate(dst)}
    A = np.zeros((len(dst), len(src)))
    for c, n in enumerate(src):
        m = list(n)
        m[i] += 1
        m[k] += 1
        if tuple(m) in idx:
            A[idx[tuple(m)], c] = 1.0
    return A


def T_formula(i, k, src, dst):
    """Manuscript Eq. (T): T_ik He_n = n_k He_{n+e_i-e_k} + n_i He_{n-e_i+e_k} + n_i (n_k - d_ik) He_{n-e_i-e_k}."""
    idx = {m: r for r, m in enumerate(dst)}
    A = np.zeros((len(dst), len(src)))
    for c, n in enumerate(src):
        terms = []
        m = list(n); m[i] += 1; m[k] -= 1
        terms.append((m, n[k]))
        m = list(n); m[i] -= 1; m[k] += 1
        terms.append((m, n[i]))
        m = list(n); m[i] -= 1; m[k] -= 1
        terms.append((m, n[i] * (n[k] - (1 if i == k else 0))))
        for m, v in terms:
            if v != 0 and min(m) >= 0:
                A[idx[tuple(m)], c] += v
    return A


def he_eval(n, z):
    out = np.ones(z.shape[0])
    for a, na in enumerate(n):
        e = np.zeros(na + 1)
        e[na] = 1.0
        out = out * HE.hermeval(z[:, a], e)
    return out


def force_ops(src, dst):
    """Per j: PBME force G^PB_j (incl. a_j I on the common modes), excess G^ex_j; and the separate raising parts."""
    D = D_mats()
    common = np.array([[1.0 if m == n else 0.0 for n in src] for m in dst])
    GPB, GEX, UPB, UEX = [], [], [], []
    for j in range(2):
        gpb = A_SCAL[j] * common
        gex = np.zeros_like(common)
        upb = np.zeros_like(common)
        uex = np.zeros_like(common)
        for i in range(4):
            for k in range(4):
                if D[j][i, k] == 0.0:
                    continue
                X, _ = op_matrix(op_X, i, k, src, dst)
                Y, _ = op_matrix(op_Y, i, k, src, dst)
                U = raising_U(i, k, src, dst)
                gpb = gpb + 0.25 * D[j][i, k] * X
                gex = gex - 0.25 * D[j][i, k] * Y
                upb = upb + 0.25 * D[j][i, k] * U          # raising part carried by the force (Eq. force-split)
                uex = uex - 0.25 * D[j][i, k] * Y          # excess term is pure raising (checked in S2)
        GPB.append(gpb)
        GEX.append(gex)
        UPB.append(upb)
        UEX.append(uex)
    return np.array(GPB), np.array(GEX), np.array(UPB), np.array(UEX)


def A_u(j):
    f = F_mat()[:, j]
    A = np.zeros((4, 4))
    A[0, 1:] = f
    A[1:, 0] = f
    return A


# ------------------------------------------------------------------------------------------------ packets
def centers(nb, h):
    x = (np.arange(nb) - (nb - 1) / 2) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    return np.stack([X.ravel(), Y.ravel()], axis=1)


def packet_mats(C, w):
    dP = C[None, :, :] - C[:, None, :]                      # dP[a, b] = P_b - P_a
    M = np.exp(-np.sum(dP ** 2, axis=2) / (4 * w * w))
    D = np.stack([dP[:, :, j] / (2 * w * w) * M for j in range(2)])
    return M, D


def packet_ft(k, C, w):
    """psi_hat_a(k) = 2 sqrt(pi) w exp(-w^2|k|^2/2 - i k.P_a);  k (K, 2), C (N, 2) -> (K, N)."""
    return (2 * math.sqrt(math.pi) * w) * np.exp(-0.5 * w * w * np.sum(k * k, 1))[:, None] * np.exp(-1j * (k @ C.T))


def packet_eval(P, C, w):
    d2 = np.sum((P[:, None, :] - C[None, :, :]) ** 2, axis=2)
    return np.exp(-d2 / (2 * w * w)) / math.sqrt(math.pi * w * w)


def gauss_overlap(C, w, s):
    """<psi_a, g_s> with g_s the normalised isotropic Gaussian of width s (density), analytic."""
    v = w * w + s * s
    return (2 * math.sqrt(math.pi) * w) / (2 * math.pi * v) * np.exp(-np.sum(C * C, 1) / (2 * v))


# ------------------------------------------------------------------------------------------------ propagation
class SkewProp:
    """Exact propagation of (M (x) I_m) dq/dt = K q, K = sum_j D_j (x) H_j, in coordinates y = (L^T (x) S^T) q where
    M = L L^T and S^T S is the component metric; the generator there is real skew (checked), so exp(tS) is unitary."""

    def __init__(self, M, D, Hs, Smet):
        L = np.linalg.cholesky(M)
        Li = np.linalg.inv(L)
        m = Hs[0].shape[0]
        Sm = np.linalg.cholesky(Smet).T if Smet is not None else np.eye(m)     # metric = Sm^T Sm
        Smi = np.linalg.inv(Sm)
        self.Tq = np.kron(L.T, Sm)                       # y = Tq q
        self.Ti = np.kron(Li.T, Smi)                     # q = Ti y
        Sk = sum(np.kron(Li @ D[j] @ Li.T, Sm @ Hs[j] @ Smi) for j in range(len(Hs)))
        self.skew_err = float(np.abs(Sk + Sk.T).max() / max(np.abs(Sk).max(), 1e-300))
        lam, V = np.linalg.eigh(1j * Sk)                 # Sk = -i V diag(lam) V^H
        self.lam, self.V = lam, V
        self.K = sum(np.kron(D[j], Hs[j]) for j in range(len(Hs)))
        self.Mi = np.kron(np.linalg.inv(M), np.eye(m))

    def __call__(self, q0, t):
        y0 = self.Tq @ q0
        y = self.V @ (np.exp(-1j * self.lam * t) * (self.V.conj().T @ y0))
        return (self.Ti @ y).real


def u_exact_closed(k, t, u0hat):
    """exp(i t k.a) exp(i t A(k)) u0hat with A(k) = [[0, (Fk)^T], [Fk, 0]], A^3 = |Fk|^2 A (closed form)."""
    F = F_mat()
    wv = k @ F.T                                          # (K, 3)
    mu = np.sqrt(np.sum(wv * wv, 1))
    s = np.where(mu > 0, np.sin(t * mu) / np.where(mu > 0, mu, 1), t)
    c2 = np.where(mu > 0, (np.cos(t * mu) - 1) / np.where(mu > 0, mu * mu, 1), -0.5 * t * t)
    Au0 = np.concatenate([np.sum(wv * u0hat[:, 1:], 1)[:, None], wv * u0hat[:, :1]], 1)
    A2u0 = np.concatenate([np.sum(wv * Au0[:, 1:], 1)[:, None], wv * Au0[:, :1]], 1)
    out = u0hat + 1j * s[:, None] * Au0 + c2[:, None] * A2u0
    return np.exp(1j * t * (k @ A_SCAL))[:, None] * out


def kgrid(K, dk):
    x = np.arange(-K, K + dk / 2, dk)
    X, Y = np.meshgrid(x, x, indexing="ij")
    return np.stack([X.ravel(), Y.ravel()], 1), x


def modes_V2():
    return even_modes(2)


def mfact(modes):
    return np.array([float(mode_factorial(n)) for n in modes])
