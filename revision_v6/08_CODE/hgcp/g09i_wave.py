r"""G09-I: closure-derived adaptive wave-kernel propagation (CDAWP) of the frozen-R force step.

Physical sector u = (u0, ux, uy, uz), rho_W = (u0 I + u.sigma)/2, frozen R, no electronic rotation (hgcp.dg conventions):
    d_t u = sum_j G_j d_{P_j} u,   G_j = a_j I_4 + A(f_j),   A(q) = [[0, q^T], [q, 0]],   F = [f_1 f_2] (3 x 2).
With calA = sum_j A(f_j) d_j one has calA^3 = -K calA, K = -div(Gamma grad), Gamma = F^T F, hence (exactly)
    u(P, t) = [ u0 + S_t (calA u0) + I_t (calA^2 u0) ](P + t a),
    S_t = sin(t sqrt K)/sqrt K,   I_t = (1 - cos(t sqrt K))/K = int_0^t S_s ds,   C_t = I - I_t K = d_t S_t.
Kernels, valid for every positive semidefinite Gamma (M = Gamma^{1/2}, e_theta = (cos theta, sin theta)):
    S_t f(P) = (t/2pi)   int_0^{2pi} dtheta int_0^{pi/2} dpsi  sin(psi) f(P + t sin(psi) M e_theta)
    I_t f(P) = (t^2/2pi) int int  sin(psi) cos(psi) ln((1 + cos psi)/sin psi)  f(...)
    C_t f(P) = S_t f(P)/t + (t/2pi) int int sin^2(psi) (M e_theta).grad f(...)          (gradient form)
             = f(P) + I_t div(Gamma grad f)(P)                                              (Hessian form)
(spherical-mean / Poisson form of the anisotropic 2-D wave kernel; S_t 1 = t, I_t 1 = t^2/2, C_t 1 = 1.)

Quadrature rules (per target point; no global grid):
  'uniform'   : trapezoid in theta (full circle) x Gauss-Legendre in v with psi = (pi/2) g(v), g the quintic smoothstep
                (removes the log singularity of the I_t weight at psi = 0 and resolves psi = pi/2).
  'geometric' : source-aware panels.  For each source term with support ellipse E = {(x-c)^T Q (x-c) <= 1} and each target,
                theta is restricted to the arc of rays that meet E (tangent geometry; full circle if the target is inside E),
                and psi to the exact ray-ellipse intersection, intersected with the wave disc r = t sin(psi) <= t.  Tensor
                Gauss-Legendre on each panel (graded map when the panel starts at psi = 0).
  p-ladder    : orders n in LEVELS; eta_Q = max_component |Q_{m+1} u - Q_m u| per target (empirical indicator, not a bound);
                the finer value is returned.  Every source evaluation of every level is counted.
Sources provide value, gradient and Hessian (and, for Gaussians, any derivative order); supports are explicit.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["A_of", "ForceGeom", "symbol_U", "GaussTerm", "BumpTerm", "Field", "rule_nodes", "kernel_apply",
           "cdawp_points", "LEVELS", "smoothstep5"]

TWO_PI = 2.0 * np.pi
LEVELS = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
_TINY = 1e-300


# ------------------------------------------------------------------------------------------------- algebra
def A_of(q) -> np.ndarray:
    q = np.asarray(q, float)
    A = np.zeros((4, 4))
    A[0, 1:] = q
    A[1:, 0] = q
    return A


class ForceGeom:
    """Frozen-R force data: F (3 x 2), scalar gradient a (2,), Gamma = F^T F, M = Gamma^{1/2}, SVD, A_j, A_j A_l."""

    def __init__(self, F, a=None):
        self.F = np.asarray(F, float).reshape(3, 2)
        self.a = np.zeros(2) if a is None else np.asarray(a, float).reshape(2)
        self.Gam = self.F.T @ self.F
        lam, V = np.linalg.eigh(self.Gam)
        lam = np.clip(lam, 0.0, None)
        self.M = (V * np.sqrt(lam)) @ V.T
        self.U, self.s, self.Wt = np.linalg.svd(self.F, full_matrices=False)
        self.A = np.array([A_of(self.F[:, j]) for j in range(2)])
        self.AA = np.einsum("jab,lbc->jlac", self.A, self.A)
        self.normal = np.cross(self.F[:, 0], self.F[:, 1])


def symbol_U(k, t, F, a=None):
    """Closed-form multiplier U(k, t) = e^{i t a.k} [I + i S A + C A^2], A = A(F k), S = sin(t w)/w, C = (cos t w - 1)/w^2."""
    k = np.atleast_2d(np.asarray(k, float))
    F = np.asarray(F, float)
    a = np.zeros(2) if a is None else np.asarray(a, float)
    q = k @ F.T
    w = np.sqrt(np.sum(q * q, axis=1))
    S = t * np.sinc(t * w / np.pi)
    C = -0.5 * t * t * np.sinc(t * w / (2 * np.pi)) ** 2
    A = np.zeros((k.shape[0], 4, 4))
    A[:, 0, 1:] = q
    A[:, 1:, 0] = q
    A2 = np.einsum("kab,kbc->kac", A, A)
    U = np.eye(4)[None] + 1j * S[:, None, None] * A + C[:, None, None] * A2
    return np.exp(1j * t * (k @ a))[:, None, None] * U


# ------------------------------------------------------------------------------------------------- sources
class GaussTerm:
    """amp * exp(-(x-c)^T S (x-c)/2) * cos(k0.(x-c) + phase), S = Sigma^{-1} (real field).

    Written as Re[amp' exp(-(x-c')^T S (x-c')/2)] with complex centre c' = c + i Sigma k0 and
    amp' = amp e^{i phase - k0^T Sigma k0 / 2}, so every derivative follows from
        d^{alpha + e_j} g = -y_j d^alpha g - sum_l alpha_l S_jl d^{alpha - e_l} g,   y = S (x - c').
    Support ellipse (relative magnitude of the term and its first two derivatives below ~1e-17): (x-c)^T S (x-c) <= rcut^2.
    """

    kind = "gauss"

    def __init__(self, c, Sigma, amp=1.0, k0=(0.0, 0.0), phase=0.0, rcut=9.5):
        self.c = np.asarray(c, float).reshape(2)
        self.Sigma = np.asarray(Sigma, float).reshape(2, 2)
        self.S = np.linalg.inv(self.Sigma)
        self.k0 = np.asarray(k0, float).reshape(2)
        self.amp, self.phase, self.rcut = float(amp), float(phase), float(rcut)
        self.cc = self.c + 1j * (self.Sigma @ self.k0)
        self.ampc = self.amp * np.exp(1j * self.phase - 0.5 * self.k0 @ self.Sigma @ self.k0)
        self.Q = self.S / self.rcut ** 2

    def key(self):
        return ("g", tuple(np.round(self.c, 14)), tuple(np.round(self.Q.ravel(), 14)))

    def derivs(self, X, Y, order=2):
        """Dict {(i, j): d_x^i d_y^j f} for i + j <= order (real arrays shaped like X)."""
        S = self.S
        dx = np.asarray(X) - self.cc[0]
        dy = np.asarray(Y) - self.cc[1]
        y1 = S[0, 0] * dx + S[0, 1] * dy
        y2 = S[1, 0] * dx + S[1, 1] * dy
        E = self.ampc * np.exp(-0.5 * (dx * y1 + dy * y2))
        D = {(0, 0): np.ones_like(E)}
        for tot in range(1, order + 1):
            for i in range(tot, -1, -1):
                j = tot - i
                if i > 0:
                    v = -y1 * D[(i - 1, j)]
                    if i >= 2:
                        v = v - (i - 1) * S[0, 0] * D[(i - 2, j)]
                    if j >= 1:
                        v = v - j * S[0, 1] * D[(i - 1, j - 1)]
                else:
                    v = -y2 * D[(0, j - 1)]
                    if j >= 2:
                        v = v - (j - 1) * S[1, 1] * D[(0, j - 2)]
                D[(i, j)] = v
        return {key: (E * v).real for key, v in D.items()}

    def fourier(self, kx, ky):
        """Continuous Fourier transform int e^{-i k.x} f(x) dx on a k grid (analytic)."""
        out = 0.0
        for sgn in (1.0, -1.0):
            kk = np.stack([kx - sgn * self.k0[0], ky - sgn * self.k0[1]])
            quad = np.einsum("i...,ij,j...->...", kk, self.Sigma, kk)
            ph = np.exp(-1j * (kx * self.c[0] + ky * self.c[1]))
            out = out + 0.5 * self.amp * np.exp(1j * sgn * self.phase) * TWO_PI * np.sqrt(np.linalg.det(self.Sigma)) \
                * np.exp(-0.5 * quad) * ph
        return out


class BumpTerm:
    """amp * exp(-r^2/(2 sigma^2)) * exp(1 - 1/(1 - r^2/R^2)) for r = |x - c| < R, else 0 (the G07 profile); C^infinity,
    compact support |x - c| <= R (all derivatives vanish there)."""

    kind = "bump"

    def __init__(self, c, sigma=0.35, R=1.0, amp=1.0):
        self.c = np.asarray(c, float).reshape(2)
        self.sigma, self.R, self.amp = float(sigma), float(R), float(amp)
        self.Q = np.eye(2) / self.R ** 2

    def key(self):
        return ("b", tuple(np.round(self.c, 14)), self.R)

    def derivs(self, X, Y, order=2):
        if order > 2:
            raise ValueError("bump derivatives implemented to order 2")
        dx = np.asarray(X, float) - self.c[0]
        dy = np.asarray(Y, float) - self.c[1]
        s = dx * dx + dy * dy
        R2 = self.R ** 2
        m = s < R2 * (1.0 - 1e-12)
        q = np.where(m, 1.0 - s / R2, 1.0)
        f = np.where(m, self.amp * np.exp(-s / (2 * self.sigma ** 2) + 1.0 - 1.0 / q), 0.0)
        out = {(0, 0): f}
        if order >= 1:
            g1 = np.where(m, -1.0 / (2 * self.sigma ** 2) - (1.0 / R2) / (q * q), 0.0)
            out[(1, 0)] = f * 2 * g1 * dx
            out[(0, 1)] = f * 2 * g1 * dy
            if order >= 2:
                g2 = np.where(m, -2.0 / (R2 * R2) / (q * q * q), 0.0)
                h = 4 * (g1 * g1 + g2)
                out[(2, 0)] = f * (h * dx * dx + 2 * g1)
                out[(1, 1)] = f * (h * dx * dy)
                out[(0, 2)] = f * (h * dy * dy + 2 * g1)
        return out


class PlaneWaveTerm:
    """cos(k.x + phase) (not localized: no support, uniform rule only); derivatives to any order."""

    kind = "plane"

    def __init__(self, k, phase=0.0):
        self.k = np.asarray(k, float).reshape(2)
        self.phase = float(phase)
        self.c, self.Q = np.zeros(2), None

    def key(self):
        return ("p", tuple(self.k), self.phase)

    def derivs(self, X, Y, order=2):
        ph = self.k[0] * np.asarray(X) + self.k[1] * np.asarray(Y) + self.phase
        E = np.exp(1j * ph)
        return {(i, tot - i): ((1j * self.k[0]) ** i * (1j * self.k[1]) ** (tot - i) * E).real
                for tot in range(order + 1) for i in range(tot + 1)}


class Field:
    """u(P) = sum_m w_m phi_m(P), w_m in R^4 (Pauli coordinates)."""

    def __init__(self, terms, weights):
        self.terms = list(terms)
        self.W = np.asarray(weights, float).reshape(len(self.terms), 4)

    def value(self, X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        out = np.zeros((4,) + np.broadcast(X, Y).shape)
        for T, w in zip(self.terms, self.W):
            out += np.multiply.outer(w, T.derivs(X, Y, 0)[(0, 0)])
        return out

    def derivs(self, X, Y, order=2):
        """Dict {(i, j): (4, ...) array} of derivatives of the 4-component field."""
        out = {}
        for T, w in zip(self.terms, self.W):
            for key, v in T.derivs(X, Y, order).items():
                out[key] = out.get(key, 0.0) + np.multiply.outer(w, v)
        return out


# ------------------------------------------------------------------------------------------------- quadrature
def smoothstep5(v):
    """g(v) = v^3 (10 - 15 v + 6 v^2) and g'(v) = 30 v^2 (1 - v)^2 on [0, 1]."""
    return v ** 3 * (10 - 15 * v + 6 * v * v), 30 * v * v * (1 - v) ** 2


def _gl(n):
    x, w = np.polynomial.legendre.leggauss(int(n))
    return 0.5 * (x + 1.0), 0.5 * w            # nodes and weights on [0, 1]


def _de(n, tmax=3.2):
    """Tanh-sinh (double-exponential) rule with n nodes on [0, 1]: x = (1 + tanh(pi/2 sinh tau))/2, tau uniform in
    [-tmax, tmax].  Converges exponentially (in n / log n) for integrands analytic inside the interval, including those
    with endpoint singularities or flat C^infinity endpoint behaviour (compact-support bumps, log weights)."""
    tau = np.linspace(-tmax, tmax, int(n))
    h = tau[1] - tau[0]
    s = 0.5 * np.pi * np.sinh(tau)
    x = 0.5 * (1.0 + np.tanh(s))
    w = 0.5 * h * 0.5 * np.pi * np.cosh(tau) / np.cosh(s) ** 2
    return x, w


def _ray_interval(Pt, d, c, Q, t):
    """Ray P + r d (r >= 0) against the ellipse (x-c)^T Q (x-c) <= 1: clipped interval [r_lo, r_hi] within [0, t]."""
    delta = Pt - c
    Qd = d @ Q                                   # (..., 2)
    alpha = np.sum(Qd * d, axis=-1)
    beta = np.sum(Qd * delta, axis=-1)
    gam = np.einsum("...i,ij,...j->...", delta, Q, delta) - 1.0
    disc = beta * beta - alpha * gam
    ok = disc >= 0
    sq = np.sqrt(np.where(ok, disc, 0.0))
    qq = -(beta + np.where(beta >= 0, 1.0, -1.0) * sq)
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = np.where(np.abs(alpha) > _TINY, qq / np.where(np.abs(alpha) > _TINY, alpha, 1.0), np.inf)
        r2 = np.where(np.abs(qq) > _TINY, gam / np.where(np.abs(qq) > _TINY, qq, 1.0), np.inf)
    rmin, rmax = np.minimum(r1, r2), np.maximum(r1, r2)
    degenerate = np.abs(alpha) <= _TINY * np.maximum(1.0, np.abs(gam))
    rmin = np.where(degenerate, np.where(gam <= 0, 0.0, np.inf), rmin)
    rmax = np.where(degenerate, np.where(gam <= 0, np.inf, -np.inf), rmax)
    rmin = np.where(ok | degenerate, rmin, np.inf)
    rmax = np.where(ok | degenerate, rmax, -np.inf)
    lo = np.clip(rmin, 0.0, t)
    hi = np.clip(rmax, 0.0, t)
    return lo, hi, gam


def _theta_arcs(Pt, M, c, Q):
    """Arc [theta_c - phi0, theta_c + phi0] of directions whose rays meet E (targets outside E); full circle inside E."""
    delta = Pt - c
    gam = np.einsum("ni,ij,nj->n", delta, Q, delta) - 1.0
    MQM = M @ Q @ M
    MQd = delta @ (Q @ M)                         # (n, 2) = M Q delta (M, Q symmetric)
    Nm = np.einsum("ni,nj->nij", MQd, MQd) - gam[:, None, None] * MQM[None]
    lam, V = np.linalg.eigh(Nm)                   # ascending
    l_small, l_big = lam[:, 0], lam[:, 1]
    n1 = V[:, :, 1]
    inside = gam <= 0
    th_n1 = np.arctan2(n1[:, 1], n1[:, 0])
    flip = np.sum(n1 * MQd, axis=1) > 0           # beta(theta_n1) = e.(M Q delta) must be < 0
    th_c = np.where(flip, th_n1 + np.pi, th_n1)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi0 = np.where(l_small < 0, np.arctan(np.sqrt(np.clip(l_big, 0, None) / np.maximum(-l_small, _TINY))), 0.5 * np.pi)
    th_alt = np.arctan2(-MQd[:, 1], -MQd[:, 0])
    th_c = np.where(l_small < 0, th_c, th_alt)
    phi0 = np.where(l_big <= 0, 0.0, phi0)
    return inside, th_c, phi0, gam


def rule_nodes(Pt, t, geom, n_theta, n_psi, rule="uniform", support=None, n_sub=1):
    """Nodes and kernel weights for targets Pt (N, 2) in the moving frame and |t| > 0.

    Returns X, Y (N, nth, nps), WS, WI, WG (N, nth, nps) and the ray directions D (N, nth, 2), where
        S_t f = sum WS f,   I_t f = sum WI f,   C_t f = S_t f / t + sum WG (D . grad f).
    """
    Pt = np.atleast_2d(np.asarray(Pt, float))
    N = Pt.shape[0]
    t = float(abs(t))
    M = geom.M
    if rule == "uniform" or support is None:
        th = TWO_PI * (np.arange(n_theta) + 0.5) / n_theta
        wth = np.full(n_theta, TWO_PI / n_theta)
        v, wv = _gl(n_psi)
        g, dg = smoothstep5(v)
        psi = 0.5 * np.pi * g
        wps = 0.5 * np.pi * dg * wv
        th = np.broadcast_to(th, (N, n_theta))
        wth = np.broadcast_to(wth, (N, n_theta))
        psi = np.broadcast_to(psi, (N, n_theta, n_psi))
        wps = np.broadcast_to(wps, (N, n_theta, n_psi))
    elif rule in ("geometric", "geometric-de"):
        de = rule == "geometric-de"
        c, Q = support
        inside, th_c, phi0, _ = _theta_arcs(Pt, M, c, Q)
        # theta nodes: trapezoid (full circle) inside, Gauss-Legendre (or tanh-sinh) on n_sub sub-arcs outside
        ntot = n_theta * n_sub
        tr = TWO_PI * (np.arange(ntot) + 0.5) / ntot
        u, wu = _de(n_theta) if de else _gl(n_theta)
        sub = (np.arange(n_sub)[:, None] + u[None, :]).ravel() / n_sub          # [0, 1]
        wsub = np.tile(wu, n_sub) / n_sub
        th_out = th_c[:, None] + phi0[:, None] * (2 * sub[None, :] - 1)
        w_out = 2 * phi0[:, None] * wsub[None, :]
        th = np.where(inside[:, None], tr[None, :], th_out)
        wth = np.where(inside[:, None], TWO_PI / ntot, w_out)
        n_theta = ntot
        e = np.stack([np.cos(th), np.sin(th)], axis=-1)                       # (N, nth, 2)
        d = e @ M.T
        lo, hi, gam = _ray_interval(Pt[:, None, :], d, c, Q, t)
        empty = hi <= lo
        plo = np.arcsin(np.clip(lo / t, 0, 1))
        phi = np.arcsin(np.clip(hi / t, 0, 1))
        span = (phi - plo)[..., None]
        if de:
            v, wv = _de(n_psi)
            psi = plo[..., None] + span * v[None, None, :]
            wps = span * wv[None, None, :]
        else:
            v, wv = _gl(n_psi)
            g, dg = smoothstep5(v)
            graded = (lo <= 0.0)[..., None]
            psi = plo[..., None] + span * np.where(graded, g[None, None, :], v[None, None, :])
            wps = span * np.where(graded, (dg * wv)[None, None, :], wv[None, None, :])
        wps = np.where(empty[..., None], 0.0, wps)
        psi = np.where(empty[..., None], 0.0, psi)
    else:
        raise ValueError(rule)
    e = np.stack([np.cos(th), np.sin(th)], axis=-1)
    D = e @ M.T                                                                 # (N, nth, 2)
    sp, cp = np.sin(psi), np.cos(psi)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.where(sp > 0, np.log((1.0 + cp) / np.where(sp > 0, sp, 1.0)), 0.0)
    base = (wth[..., None] * wps) / TWO_PI
    WS = t * sp * base
    WI = t * t * sp * cp * L * base
    WG = t * sp * sp * base
    r = t * sp
    X = Pt[:, None, None, 0] + r * D[..., None, 0]
    Y = Pt[:, None, None, 1] + r * D[..., None, 1]
    return X, Y, WS, WI, WG, D


def kernel_apply(term, Pt, t, geom, n_theta, n_psi, rule="uniform", n_sub=1, extra=False, node_budget=262144):
    """For one source term and targets Pt (moving frame): S_t d_j phi (j = x, y) and I_t d_j d_l phi (xx, xy, yy).
    With extra=True also S_t phi, I_t phi, C_t phi (gradient form) and C_t phi (Hessian form).
    Targets are processed in chunks of at most node_budget quadrature nodes (bounded memory)."""
    Pt = np.atleast_2d(np.asarray(Pt, float))
    N = Pt.shape[0]
    per = int(n_theta) * int(n_sub) * int(n_psi)
    step = max(1, node_budget // max(per, 1))
    keys = ["Sx", "Sy", "Ixx", "Ixy", "Iyy"] + (["S", "I", "Cgrad", "Chess"] if extra else [])
    out = {k: np.zeros(N) for k in keys}
    out["nodes"] = 0
    sup = (term.c, term.Q) if (rule.startswith("geometric") and term.Q is not None) else None
    sgn = 1.0 if t >= 0 else -1.0
    G = geom.Gam
    for c0 in range(0, N, step):
        sl = slice(c0, min(N, c0 + step))
        X, Y, WS, WI, WG, D = rule_nodes(Pt[sl], t, geom, n_theta, n_psi, rule, sup, n_sub)
        der = term.derivs(X, Y, 2)
        out["nodes"] += int(X.size)
        out["Sx"][sl] = sgn * np.sum(WS * der[(1, 0)], axis=(1, 2))
        out["Sy"][sl] = sgn * np.sum(WS * der[(0, 1)], axis=(1, 2))
        out["Ixx"][sl] = np.sum(WI * der[(2, 0)], axis=(1, 2))
        out["Ixy"][sl] = np.sum(WI * der[(1, 1)], axis=(1, 2))
        out["Iyy"][sl] = np.sum(WI * der[(0, 2)], axis=(1, 2))
        if extra:
            S0 = np.sum(WS * der[(0, 0)], axis=(1, 2))
            dgrad = D[..., None, 0] * der[(1, 0)] + D[..., None, 1] * der[(0, 1)]
            lap = G[0, 0] * der[(2, 0)] + 2 * G[0, 1] * der[(1, 1)] + G[1, 1] * der[(0, 2)]
            f0 = term.derivs(Pt[sl, 0], Pt[sl, 1], 0)[(0, 0)]
            out["S"][sl] = sgn * S0
            out["I"][sl] = np.sum(WI * der[(0, 0)], axis=(1, 2))
            out["Cgrad"][sl] = S0 / abs(t) + np.sum(WG * dgrad, axis=(1, 2))
            out["Chess"][sl] = f0 + np.sum(WI * lap, axis=(1, 2))
    return out


def _combine(field, geom, Pt, parts):
    """u = sum_m [w_m phi_m + sum_j A_j w_m S_t d_j phi_m + sum_jl A_j A_l w_m I_t d_j d_l phi_m] at Pt."""
    N = Pt.shape[0]
    u = np.zeros((4, N))
    for T, w, p in zip(field.terms, field.W, parts):
        f0 = T.derivs(Pt[:, 0], Pt[:, 1], 0)[(0, 0)]
        u += np.outer(w, f0)
        u += np.outer(geom.A[0] @ w, p["Sx"]) + np.outer(geom.A[1] @ w, p["Sy"])
        u += np.outer(geom.AA[0, 0] @ w, p["Ixx"]) + np.outer((geom.AA[0, 1] + geom.AA[1, 0]) @ w, p["Ixy"]) \
            + np.outer(geom.AA[1, 1] @ w, p["Iyy"])
    return u


def cdawp_points(field, geom, t, P, rule="geometric", tol=1e-10, levels=LEVELS, fixed=None, n_sub=1, chunk=4096,
                 mode="iso", start=2):
    """CDAWP output u(P, t) (4, N) at arbitrary momentum points P (N, 2).

    fixed=(n_theta, n_psi): one fixed rule.  mode="iso" (default): joint p-ladder n_theta = n_psi over `levels` with
    eta_Q = max_comp |Q_{m+1} - Q_m| (the finer value is returned).  mode="aniso": directional refinement per target; from (n_theta, n_psi)
    the two refined rules (next n_theta, n_psi) and (n_theta, next n_psi) are evaluated, eta_theta and eta_psi are the
    max-component changes, the target is accepted when both are <= tol (absolute), otherwise the direction with the
    larger indicator is refined.  Every evaluation is counted.  Returns (u, info) with eta, the final orders, total
    source-term evaluations and the number of targets that exhausted the level list (nonconverged).
    """
    P = np.atleast_2d(np.asarray(P, float))
    N = P.shape[0]
    if t == 0:
        return field.value(P[:, 0], P[:, 1]).reshape(4, N), {"evals": 0, "eta": np.zeros(N), "order": np.zeros(N, int),
                                                             "order_theta": np.zeros(N, int), "order_psi": np.zeros(N, int),
                                                             "nonconverged": 0}
    Pt = P + t * geom.a
    evals = 0
    # conservative domain-of-dependence test per term: the wave disc {Pt + M y, |y| <= |t|} lies in the circle of radius
    # |t| s_1 about Pt and the support ellipse in the circle of radius 1/sqrt(lambda_min(Q)) about c; terms whose circles
    # do not meet contribute exactly zero and are not evaluated (no source evaluations are spent on them).
    reach = abs(t) * float(geom.s[0]) if geom.s.size else 0.0
    live = []
    for T in field.terms:
        if T.Q is None:
            live.append(np.ones(N, bool))
        else:
            rho = 1.0 / np.sqrt(np.linalg.eigvalsh(T.Q)[0])
            live.append(np.linalg.norm(Pt - T.c, axis=1) <= rho + reach + 1e-12)
    keys = ("Sx", "Sy", "Ixx", "Ixy", "Iyy")

    def evaluate(idx, n, ns):
        nonlocal evals
        out = np.zeros((4, idx.size))
        for c0 in range(0, idx.size, chunk):
            sel = idx[c0:c0 + chunk]
            parts = []
            for T, lv in zip(field.terms, live):
                m = lv[sel]
                p = {k: np.zeros(sel.size) for k in keys}
                if m.any():
                    q = kernel_apply(T, Pt[sel[m]], t, geom, n, ns, rule, n_sub)
                    evals += q["nodes"]
                    for k in keys:
                        p[k][m] = q[k]
                parts.append(p)
            out[:, c0:c0 + chunk] = _combine(field, geom, Pt[sel], parts)
        return out

    if fixed is not None:
        u = evaluate(np.arange(N), fixed[0], fixed[1])
        return u, {"evals": evals, "eta": np.full(N, np.nan), "order": np.full(N, fixed[0]),
                   "order_theta": np.full(N, fixed[0]), "order_psi": np.full(N, fixed[1]), "nonconverged": 0}
    if mode == "iso":
        u = np.zeros((4, N))
        eta = np.full(N, np.inf)
        order = np.zeros(N, int)
        idx = np.arange(N)
        prev = evaluate(idx, levels[0], levels[0])
        for n in levels[1:]:
            cur = evaluate(idx, n, n)
            e = np.max(np.abs(cur - prev), axis=0)
            done = e <= tol
            u[:, idx] = cur
            eta[idx] = e
            order[idx] = n
            idx, prev = idx[~done], cur[:, ~done]
            if idx.size == 0:
                break
        return u, {"evals": evals, "eta": eta, "order": order, "order_theta": order.copy(), "order_psi": order.copy(),
                   "nonconverged": int(idx.size)}
    nL = len(levels)
    ith = np.full(N, start)
    ips = np.full(N, start)
    Q = evaluate(np.arange(N), levels[start], levels[start])
    eta = np.full(N, np.inf)
    et_last = np.full(N, np.inf)
    ep_last = np.full(N, np.inf)
    active = np.arange(N)
    nonconv = np.zeros(N, bool)
    while active.size:
        key = ith[active] * nL + ips[active]
        nxt = []
        for kk in np.unique(key):
            sel = active[key == kk]
            i, j = divmod(int(kk), nL)
            can_t, can_p = i + 1 < nL, j + 1 < nL
            if can_t:
                Qt = evaluate(sel, levels[i + 1], levels[j])
                et_last[sel] = np.max(np.abs(Qt - Q[:, sel]), axis=0)
            if can_p:
                Qp = evaluate(sel, levels[i], levels[j + 1])
                ep_last[sel] = np.max(np.abs(Qp - Q[:, sel]), axis=0)
            et, ep = et_last[sel], ep_last[sel]
            conv = (et <= tol) & (ep <= tol)
            best = Qt if can_t else Qp
            Q[:, sel[conv]] = best[:, conv]
            eta[sel[conv]] = np.maximum(et, ep)[conv]
            rem = ~conv
            go_t = rem & can_t & ((et >= ep) | (not can_p))
            go_p = rem & can_p & ~go_t
            stuck = rem & ~go_t & ~go_p
            if go_t.any():
                Q[:, sel[go_t]] = Qt[:, go_t]
                ith[sel[go_t]] += 1
            if go_p.any():
                Q[:, sel[go_p]] = Qp[:, go_p]
                ips[sel[go_p]] += 1
            eta[sel[rem]] = np.maximum(et, ep)[rem]
            nonconv[sel[stuck]] = True
            nxt.append(sel[go_t | go_p])
        active = np.concatenate(nxt) if nxt else np.zeros(0, int)
    lv = np.asarray(levels)
    return Q, {"evals": evals, "eta": eta, "order": np.maximum(lv[ith], lv[ips]), "order_theta": lv[ith],
               "order_psi": lv[ips], "nonconverged": int(nonconv.sum())}
