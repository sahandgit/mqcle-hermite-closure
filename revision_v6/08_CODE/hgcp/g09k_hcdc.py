r"""G09-K: Hermite-closure-driven defect correction (HCDC) on the frozen-R two-dimensional LVC toy.

Conventions follow the submitted manuscript: z = (r1, r2, p1, p2) sqrt(2/hbar), phi(z) = (2 pi)^-2 exp(-|z|^2/2),
rho~ = phi sum_n c_n He_n(z) (probabilists' Hermite), int phi He_m He_n = n! delta, W = diag(n!), traceless convention,
Fourier convention f^(k) = int e^{-i k.P} f(P) dP.  Model h = kappa x sigma_z + lambda y sigma_x at R0 = (0, 0) (no
rotation, no bath potential), hbar = 1.

  PBME force amplitudes  a_j(z) = (1/4) z^T D_j z,  D_x = kappa diag(1,-1,1,-1),  D_y = lambda (E12+E21+E34+E43)
  PBME Fourier moments   g^_n(k,t) = e^{-sigma^2|k|^2/2}/n! E_z[w He_n e^{i t z^T C z}],  C = sum_j k_j D_j / 4,
                         w = z1^2 + z3^2 - 1;  E_z[p e^{i t z^T C z}] = Z E_Sigma[p],  Sigma = (I - 2itC)^-1,
                         Z = prod_i (1 - 2 i t c_i)^(-1/2) (principal roots, continuous from t = 0; c_i eigenvalues of C)
  Coefficient generators exact  d_t c^ = i sum_j k_j G_{H,j} c^,  PBME  d_t c^ = i sum_j k_j A^(j) c^,
                         A^(j)_{mn} = E[He_m a_j He_n]/m!  (multiplication by a_j; = G_{H,j} + 1/4 sum D_j,ab U^{ab})
  Correction             d_t delta^ = L delta^ + S,  L = i sum k_j G_{H,j} (on V_2),
                         S = i sum k_j (G_{H,j} - A^(j)_PP) g^_P - i sum k_j A^(j)_P4 g^_4,  delta(0) = 0.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.linalg import expm

__all__ = ["KAP", "LAM", "D_mats", "F_mat", "even_modes", "he_poly", "poly_mul", "W_POLY", "mode_factorial",
           "Isserlis", "C_of_k", "moments_wick", "moments_gh", "mult_matrices_gh", "mult_matrices_ladder",
           "a_of_z", "duhamel_gl", "u_exact", "physical_u0"]

KAP, LAM = 1.0, 0.5


def D_mats(kap=KAP, lam=LAM):
    Dx = kap * np.diag([1.0, -1.0, 1.0, -1.0])
    Dy = np.zeros((4, 4))
    Dy[0, 1] = Dy[1, 0] = Dy[2, 3] = Dy[3, 2] = lam
    return np.array([Dx, Dy])


def F_mat(kap=KAP, lam=LAM):
    """Pauli force matrix F = [f_x f_y] (3 x 2): f_x = (0, 0, kappa), f_y = (lambda, 0, 0)."""
    return np.array([[0.0, lam], [0.0, 0.0], [kap, 0.0]])


def a_of_z(z, kap=KAP, lam=LAM):
    z = np.asarray(z, float)
    ax = 0.25 * kap * (z[..., 0] ** 2 - z[..., 1] ** 2 + z[..., 2] ** 2 - z[..., 3] ** 2)
    ay = 0.5 * lam * (z[..., 0] * z[..., 1] + z[..., 2] * z[..., 3])
    return np.stack([ax, ay], axis=-1)


def even_modes(K):
    """Even multi-indices of total order <= K, by increasing order then lexicographic (submitted ordering)."""
    out = []
    for order in range(0, K + 1, 2):
        out += sorted(n for n in itertools.product(range(order + 1), repeat=4) if sum(n) == order)
    return out


def mode_factorial(n):
    return float(np.prod([math.factorial(c) for c in n]))


_HE1 = {0: {0: 1}, 1: {1: 1}, 2: {2: 1, 0: -1}, 3: {3: 1, 1: -3}, 4: {4: 1, 2: -6, 0: 3},
        5: {5: 1, 3: -10, 1: 15}, 6: {6: 1, 4: -15, 2: 45, 0: -15}, 7: {7: 1, 5: -21, 3: 105, 1: -105},
        8: {8: 1, 6: -28, 4: 210, 2: -420, 0: 105}}


def he_poly(n):
    """He_n(z) = prod_a He_{n_a}(z_a) as {exponent tuple: coefficient}."""
    terms = {(0, 0, 0, 0): 1.0}
    for a, na in enumerate(n):
        new = {}
        for ex, c in terms.items():
            for p, d in _HE1[na].items():
                e = list(ex)
                e[a] += p
                e = tuple(e)
                new[e] = new.get(e, 0.0) + c * d
        terms = new
    return {e: c for e, c in terms.items() if c != 0}


def poly_mul(p, q):
    out = {}
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            e = tuple(a + b for a, b in zip(e1, e2))
            out[e] = out.get(e, 0.0) + c1 * c2
    return {e: c for e, c in out.items() if c != 0}


W_POLY = {(2, 0, 0, 0): 1.0, (0, 0, 2, 0): 1.0, (0, 0, 0, 0): -1.0}


class Isserlis:
    """E[z^alpha] for z ~ N(0, Sigma), Sigma a batch (B, 4, 4) of complex symmetric matrices (Isserlis recursion)."""

    def __init__(self, Sig):
        self.S = np.asarray(Sig)
        self.B = self.S.shape[0]
        self.cache = {}

    def E(self, alpha):
        alpha = tuple(alpha)
        v = self.cache.get(alpha)
        if v is not None:
            return v
        s = sum(alpha)
        if s % 2:
            v = np.zeros(self.B, complex)
        elif s == 0:
            v = np.ones(self.B, complex)
        else:
            i = next(j for j in range(4) if alpha[j] > 0)
            a = list(alpha)
            a[i] -= 1
            v = np.zeros(self.B, complex)
            for j in range(4):
                if a[j] > 0:
                    b = list(a)
                    b[j] -= 1
                    v = v + a[j] * self.S[:, i, j] * self.E(b)
        self.cache[alpha] = v
        return v

    def expect(self, poly):
        out = np.zeros(self.B, complex)
        for e, c in poly.items():
            out = out + c * self.E(e)
        return out


def C_of_k(k, kap=KAP, lam=LAM):
    """C(k) = sum_j k_j D_j / 4 for k of shape (B, 2): (B, 4, 4)."""
    D = D_mats(kap, lam)
    return 0.25 * np.einsum("bj,jmn->bmn", np.atleast_2d(np.asarray(k, float)), D)


def moments_wick(k, t, modes, sigma=1.0, kap=KAP, lam=LAM):
    """g^_n(k, t) for batches k (B, 2), t (B,): (B, len(modes)) complex."""
    k = np.atleast_2d(np.asarray(k, float))
    t = np.broadcast_to(np.asarray(t, float), (k.shape[0],))
    C = C_of_k(k, kap, lam)
    ev, _ = np.linalg.eigh(C)
    M = np.eye(4)[None] - 2j * t[:, None, None] * C
    Sig = np.linalg.inv(M)
    Z = np.prod((1.0 - 2j * t[:, None] * ev) ** -0.5, axis=1)
    iss = Isserlis(Sig)
    env = np.exp(-0.5 * sigma ** 2 * np.sum(k * k, axis=1)) * Z
    out = np.empty((k.shape[0], len(modes)), complex)
    for i, n in enumerate(modes):
        out[:, i] = env * iss.expect(poly_mul(W_POLY, he_poly(n))) / mode_factorial(n)
    return out


def _gh_nodes(nq):
    x, w = hermegauss(nq)
    return x, w / math.sqrt(2.0 * math.pi)


def moments_gh(k, t, modes, sigma=1.0, nq=48, kap=KAP, lam=LAM):
    """Independent check by Gauss-Hermite quadrature.  C(k) is block diagonal on (z1, z2) and (z3, z4) with identical
    2 x 2 blocks, and w He_n is a sum of three products, so the 4-D expectation factorises into 2-D quadratures."""
    k = np.atleast_2d(np.asarray(k, float))
    t = np.broadcast_to(np.asarray(t, float), (k.shape[0],))
    x, w = _gh_nodes(nq)
    X1, X2 = np.meshgrid(x, x, indexing="ij")
    W2 = np.outer(w, w)
    nmax = max(max(m) for m in modes) + 2
    He = [np.ones_like(x), x.copy()]
    for j in range(1, nmax):
        He.append(x * He[j] - j * He[j - 1])
    He = np.array(He)                                           # (nmax+1, nq)
    out = np.empty((k.shape[0], len(modes)), complex)
    for b in range(k.shape[0]):
        c2 = np.array([[0.25 * kap * k[b, 0], 0.25 * lam * k[b, 1]], [0.25 * lam * k[b, 1], -0.25 * kap * k[b, 0]]])
        q = c2[0, 0] * X1 ** 2 + 2 * c2[0, 1] * X1 * X2 + c2[1, 1] * X2 ** 2
        ph = W2 * np.exp(1j * t[b] * q)                       # weight x phase on one (z1,z2)-type plane
        env = math.exp(-0.5 * sigma ** 2 * float(k[b] @ k[b]))

        def E2(i1, i2, p1=0):
            f = He[i1][:, None] * He[i2][None, :] * (X1 ** p1 if p1 else 1.0)
            return np.sum(ph * f)

        for i, n in enumerate(modes):
            n1, n2, n3, n4 = n
            A12, B12 = E2(n1, n2, 2), E2(n1, n2)            # plane (z1, z2): with z1^2 and without
            A34, B34 = E2(n3, n4, 2), E2(n3, n4)            # plane (z3, z4): with z3^2 and without
            val = A12 * B34 + B12 * A34 - B12 * B34
            out[b, i] = env * val / mode_factorial(n)
    return out


def _e1d_table(nmax, pmax=2, nq=24):
    x, w = _gh_nodes(nq)
    He = [np.ones_like(x), x.copy()]
    for j in range(1, nmax + 1):
        He.append(x * He[j] - j * He[j - 1])
    T = np.zeros((nmax + 1, pmax + 1, nmax + 1))
    for m in range(nmax + 1):
        for p in range(pmax + 1):
            for n in range(nmax + 1):
                T[m, p, n] = np.sum(w * He[m] * x ** p * He[n])
    return T


def mult_matrices_gh(modes, kap=KAP, lam=LAM):
    """A^(j)_{mn} = E[He_m a_j He_n]/m! by 1-D Gauss-Hermite products (exact for these polynomial degrees)."""
    nmax = max(max(m) for m in modes)
    T = _e1d_table(nmax)
    M = len(modes)
    A = np.zeros((2, M, M))
    terms = [  # (j, coefficient, exponents p_a)
        (0, 0.25 * kap, (2, 0, 0, 0)), (0, -0.25 * kap, (0, 2, 0, 0)), (0, 0.25 * kap, (0, 0, 2, 0)),
        (0, -0.25 * kap, (0, 0, 0, 2)), (1, 0.5 * lam, (1, 1, 0, 0)), (1, 0.5 * lam, (0, 0, 1, 1))]
    for i, m in enumerate(modes):
        fm = mode_factorial(m)
        for jn, n in enumerate(modes):
            if abs(sum(m) - sum(n)) > 2:
                continue
            for j, c, p in terms:
                A[j, i, jn] += c * np.prod([T[m[a], p[a], n[a]] for a in range(4)]) / fm
    return A


def mult_matrices_ladder(modes, kap=KAP, lam=LAM):
    """A^(j) = (1/4) sum_ab D_ab z_a z_b in the Hermite basis, column by column with exact ladder arithmetic
    (z_a He_n = He_{n+e_a} + n_a He_{n-e_a}); rows outside `modes` are dropped after the exact product, so there is no
    intermediate truncation."""
    idx = {tuple(n): i for i, n in enumerate(modes)}
    D = D_mats(kap, lam)
    out = np.zeros((2, len(modes), len(modes)))

    def zmul(a, terms):
        new = {}
        for n, c in terms.items():
            m = list(n)
            m[a] += 1
            m = tuple(m)
            new[m] = new.get(m, 0.0) + c
            if n[a] > 0:
                m = list(n)
                m[a] -= 1
                m = tuple(m)
                new[m] = new.get(m, 0.0) + c * n[a]
        return new

    for jn, n in enumerate(modes):
        for j in range(2):
            for a in range(4):
                for b in range(4):
                    if D[j, a, b] == 0.0:
                        continue
                    for m, c in zmul(a, zmul(b, {tuple(n): 1.0})).items():
                        i = idx.get(m)
                        if i is not None:
                            out[j, i, jn] += 0.25 * D[j, a, b] * c
    return out


def duhamel_gl(Lk, t, S_of_s, nodes=40):
    """int_0^t e^{(t-s) L} S(s) ds by Gauss-Legendre quadrature with exact matrix exponentials.
    S_of_s(s_array) -> (n_nodes, dim) complex."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    s = 0.5 * t * (x + 1.0)
    ws = 0.5 * t * w
    Ss = S_of_s(s)
    out = np.zeros(Lk.shape[0], complex)
    for i in range(nodes):
        out += ws[i] * (expm((t - s[i]) * Lk) @ Ss[i])
    return out


def physical_u0(sigma, k):
    k = np.atleast_2d(np.asarray(k, float))
    env = np.exp(-0.5 * sigma ** 2 * np.sum(k * k, axis=1))
    return env[:, None] * np.array([1.0, 0.0, 0.0, 1.0])[None, :]


def u_exact(k, t, sigma=1.0, kap=KAP, lam=LAM):
    """Reference A: u^(k, t) = exp(i t (k_x G_x + k_y G_y)) u^(k, 0) via scipy expm, G_j = A(f_j)."""
    k = np.atleast_2d(np.asarray(k, float))
    F = F_mat(kap, lam)
    out = np.empty((k.shape[0], 4), complex)
    u0 = physical_u0(sigma, k)
    for b in range(k.shape[0]):
        w = F @ k[b]
        G = np.zeros((4, 4))
        G[0, 1:] = w
        G[1:, 0] = w
        out[b] = expm(1j * float(t) * G) @ u0[b]
    return out
