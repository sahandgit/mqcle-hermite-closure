r"""G09-J: exact coupled electronic propagator of the frozen-R physical sector, exp(t M(R,k)).

Physical sector u = (u0, ux, uy, uz), rho_W = (u0 I + u.sigma)/2, Fourier convention u^(k) = int e^{-i k.P} u(P) dP.
At a frozen nuclear point:  h = b.sigma (trace irrelevant),  d_j h = c_j I + f_j.sigma  (c_j scalar force, F = [f_1 f_2]).
  QCLE generator (u form):   M(k) = Omega + i sum_j k_j G_j,   Omega = 2 [b]_x on u,   G_j = c_j I + A(f_j),
                             A(q) = [[0, q^T], [q, 0]].
Exact exponential, two equivalent closed forms:
  (1) two-sided (any h):     exp(t M) rho^ = e^{-i t h_-} rho^ e^{+i t h_+},   h_-/+ = h -/+ (k.grad h)/2,
                             since M rho^ = -i [h, rho^] + (i/2) {k.grad h, rho^} = -i (h_- rho^ - rho^ h_+).
                             e^{-i t (c0 I + beta.sigma)} = e^{-i t c0} [cos(t|beta|) I - i t sinc(t|beta|) beta.sigma].
  (2) polynomial:            M = i ((c.k) I + H0),  H0 = A(w) - i Omega (Hermitian),  w = F k,
                             det(lambda - H0) = lambda^4 - P lambda^2 + Q,  P = |w|^2 + 4|b|^2,  Q = 4 (b.w)^2,
                             mu1 = Q / mu2 (stable), mu2 = (P + D)/2, D = sqrt((|w|^2 - 4|b|^2)^2 + 16 |w x b|^2),
                             (H0^2 - mu1)(H0^2 - mu2) = 0,  exp(i t H0) = c(H0^2) + i H0 s(H0^2),
                             c(mu) = cos(t sqrt mu), s(mu) = sin(t sqrt mu)/sqrt mu  (entire in mu),
                             f(H0^2) = f(mu1) I + f[mu1, mu2] (H0^2 - mu1 I), divided differences evaluated stably
                             (product formulas; Taylor series near mu = 0), including mu1 = mu2 (w = +/- 2b) and mu1 = 0.
Frequencies: sqrt(mu2), sqrt(mu1) = |beta_+| + |beta_-|, ||beta_+| - |beta_-||, beta_-/+ = b -/+ w/2.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["A_of", "generator", "exp_eigh", "two_sided_U", "two_sided_apply", "freqs", "poly_U", "dd_c", "dd_s",
           "lift_check", "SIG"]

SIG = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)


def _sinc(x):
    return np.sinc(np.asarray(x) / np.pi)


def A_of(q):
    q = np.asarray(q, float)
    A = np.zeros(q.shape[:-1] + (4, 4))
    A[..., 0, 1:] = q
    A[..., 1:, 0] = q
    return A


def _cross(b):
    b = np.asarray(b, float)
    return np.array([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])


def generator(b, F, c, k):
    """M(k) for k (nk, 2): (nk, 4, 4) complex.  F (3, 2) has columns f_j; c (2,) scalar forces."""
    k = np.atleast_2d(np.asarray(k, float))
    Om = np.zeros((4, 4))
    Om[1:, 1:] = 2.0 * _cross(b)
    w = k @ np.asarray(F, float).T
    M = Om[None].astype(complex) + 1j * (A_of(w) + (k @ np.asarray(c, float))[:, None, None] * np.eye(4)[None])
    return M


def exp_eigh(M, t):
    """Reference: exp(t M) via the Hermitian eigendecomposition of H = -i M."""
    H = -1j * M
    H = 0.5 * (H + np.conj(np.swapaxes(H, -1, -2)))
    lam, V = np.linalg.eigh(H)
    return np.einsum("kab,kb,kcb->kac", V, np.exp(1j * t * lam), V.conj())


def _u2(beta, t):
    """e^{-i t beta.sigma} for beta (nk, 3): (nk, 2, 2)."""
    nb = np.linalg.norm(beta, axis=1)
    co, si = np.cos(t * nb), t * _sinc(t * nb)
    out = np.empty(beta.shape[:1] + (2, 2), complex)
    out[:, 0, 0] = co - 1j * si * beta[:, 2]
    out[:, 1, 1] = co + 1j * si * beta[:, 2]
    out[:, 0, 1] = -1j * si * (beta[:, 0] - 1j * beta[:, 1])
    out[:, 1, 0] = -1j * si * (beta[:, 0] + 1j * beta[:, 1])
    return out


def _factors(b, F, c, k, t):
    k = np.atleast_2d(np.asarray(k, float))
    w = k @ np.asarray(F, float).T
    b = np.asarray(b, float)[None]
    X = _u2(b - 0.5 * w, t)                       # e^{-i t beta_- . sigma}
    Yd = _u2(b + 0.5 * w, t)                      # e^{-i t beta_+ . sigma};  right factor is Yd^dagger
    ph = np.exp(1j * t * (k @ np.asarray(c, float)))
    return X, Yd, ph


def two_sided_U(b, F, c, k, t):
    """4x4 matrices U_ab = (1/2) Tr(sigma_a X sigma_b Yd^dagger) e^{i t c.k}: (nk, 4, 4)."""
    X, Yd, ph = _factors(b, F, c, k, t)
    Y = np.conj(np.swapaxes(Yd, -1, -2))
    XS = np.einsum("kij,bjl->kbil", X, SIG)               # X sigma_b
    XSY = np.einsum("kbil,klm->kbim", XS, Y)              # X sigma_b Y
    U = 0.5 * np.einsum("aji,kbij->kab", SIG, XSY)        # Tr(sigma_a ...)
    return U * ph[:, None, None]


def two_sided_apply(b, F, c, k, t, uhat):
    """u^(k, t) for u^(k, 0) of shape (nk, 4), without forming 4x4 matrices."""
    X, Yd, ph = _factors(b, F, c, k, t)
    rho = 0.5 * np.einsum("ka,aij->kij", uhat, SIG)
    rho = np.einsum("kij,kjl,kml->kim", X, rho, np.conj(Yd))      # X rho Yd^dagger
    out = np.empty(uhat.shape, complex)
    out[:, 0] = rho[:, 0, 0] + rho[:, 1, 1]
    out[:, 1] = rho[:, 0, 1] + rho[:, 1, 0]
    out[:, 2] = 1j * (rho[:, 0, 1] - rho[:, 1, 0])
    out[:, 3] = rho[:, 0, 0] - rho[:, 1, 1]
    return out * ph[:, None]


def freqs(b, F, k):
    """(mu1, mu2) of H0^2, computed without cancellation."""
    k = np.atleast_2d(np.asarray(k, float))
    w = k @ np.asarray(F, float).T
    b = np.asarray(b, float)
    ww, bb = np.einsum("ki,ki->k", w, w), float(b @ b)
    P = ww + 4.0 * bb
    cr = np.cross(w, b[None])
    D = np.sqrt((ww - 4.0 * bb) ** 2 + 16.0 * np.einsum("ki,ki->k", cr, cr))
    mu2 = 0.5 * (P + D)
    Q = 4.0 * (w @ b) ** 2
    mu1 = np.where(mu2 > 0, Q / np.where(mu2 > 0, mu2, 1.0), 0.0)
    return mu1, mu2


def dd_c(s1, s2, t):
    """Divided difference of c(mu) = cos(t sqrt mu) at mu = s1^2, s2^2 (always stable)."""
    return -0.5 * t * t * _sinc(0.5 * t * (s1 + s2)) * _sinc(0.5 * t * (s2 - s1))


def dd_s(s1, s2, t, nser=14):
    """Divided difference of s(mu) = sin(t sqrt mu)/sqrt mu at mu = s1^2, s2^2 (s1, s2 >= 0, any sign of t).
    Branches are chosen on |t| s; the Taylor branch is even in s and odd in t."""
    s1, s2 = np.broadcast_arrays(np.asarray(s1, float), np.asarray(s2, float))
    s1, s2 = np.minimum(s1, s2), np.maximum(s1, s2)
    x1, x2 = abs(t) * s1, abs(t) * s2
    out = np.empty(s1.shape)
    small = x2 < 0.5                              # both frequencies small: series
    low = (~small) & (s1 <= 0.5 * s2)             # well separated: direct quotient, abs. error O(eps |t|) in U
    gen = ~(small | low)                          # close (s2/2 < s1 <= s2): product formula, no 0/0 at s1 = s2
    if small.any():                               # Taylor: t^3 sum_{n>=1} (-1)^n h_{n-1}(a, b)/(2n+1)!
        a, bq = x1[small] ** 2, x2[small] ** 2
        h = np.ones_like(a)
        apow = np.ones_like(a)
        acc = np.zeros_like(a)
        for n in range(1, nser + 1):
            if n > 1:
                apow = apow * a
                h = bq * h + apow
            acc += (-1) ** n * h / math.factorial(2 * n + 1)
        out[small] = t ** 3 * acc
    if low.any():                                 # mu1 ~ 0, mu2 well separated: direct difference
        a1, a2 = s1[low], s2[low]
        f2 = t * _sinc(t * a2)
        f1 = t * _sinc(t * a1)
        out[low] = (f2 - f1) / (a2 * a2 - a1 * a1)
    if gen.any():                                 # product formula, stable as s1 -> s2
        a1, a2 = s1[gen], s2[gen]
        m, d = 0.5 * (a1 + a2), 0.5 * (a2 - a1)
        out[gen] = t * (np.cos(t * m) * _sinc(t * d) - _sinc(t * m) * np.cos(t * d)) / (2.0 * a1 * a2)
    return out


def poly_U(b, F, c, k, t):
    """exp(t M) by the Newton-form matrix polynomial in H0 (biquadratic characteristic polynomial)."""
    k = np.atleast_2d(np.asarray(k, float))
    w = k @ np.asarray(F, float).T
    Om = np.zeros((4, 4))
    Om[1:, 1:] = 2.0 * _cross(b)
    H0 = A_of(w).astype(complex) - 1j * Om[None]
    H2 = H0 @ H0
    mu1, mu2 = freqs(b, F, k)
    s1, s2 = np.sqrt(mu1), np.sqrt(mu2)
    I4 = np.eye(4)[None]
    E = H2 - mu1[:, None, None] * I4
    cpart = np.cos(t * s1)[:, None, None] * I4 + dd_c(s1, s2, t)[:, None, None] * E
    spart = (t * _sinc(t * s1))[:, None, None] * I4 + dd_s(s1, s2, t)[:, None, None] * E
    U = cpart + 1j * H0 @ spart
    return U * np.exp(1j * t * (k @ np.asarray(c, float)))[:, None, None]


def lift_check(MH, Bu, M):
    """max |M_H B_u - B_u M| over a batch (nk, 11, 11), (11, 4), (nk, 4, 4)."""
    return float(np.abs(np.einsum("kmn,na->kma", MH, Bu) - np.einsum("ma,kab->kmb", Bu, M)).max())
