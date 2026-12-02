r"""G09-O: closure-corrected trajectories (CCT) for two-level mapping PBME (derivation 02_ALGORITHMS/G09O_CCT_DERIVATION.md).

Reduced PBME flow y = (s0, Sx, Sy, Sz, R, P):  s0' = 0, S' = 2 b(R) x S, R' = P/M, P' = -V'(R) - mu0(R)(s0-1) - mu(R).S,
h = h0(R) I + b(R).sigma, dh/dR = mu0 I + mu.sigma.  CCT integrand at node s (derivation Sec. 6):
    kappa = 1/4 [ 1/4 sum_m lam_m d^2_{v_m} d_P U + 1/2 d_tau d_P U ],  U = O o Phi_{t-s},  Q(y_s) = sum lam_m v_m v_m^T,
    Q_ab = sum_e tr((s_a mu s_b + s_b mu s_a) s_e) s_e,  tau_a = 2 tr(mu s_a).
Forward jets per node (RK4 on a merged time grid), composite Gauss-Legendre in s.  No grid, kernel or density estimate.
"""
from __future__ import annotations

import numpy as np

SIG = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]),
       np.array([[1, 0], [0, -1]], complex)]
LVC = dict(c1=0.3, g=0.6, eps=0.2, Delta=0.4, M=1.0, w=1.0, R0=1.0, P0=0.5)


class Model:
    """Linear vibronic model: h = c1 R I + (g R + eps) sz + Delta sx, V_b = w^2 R^2 / 2."""

    def __init__(self, p=LVC):
        self.p = dict(p)
        q = self.p
        self.mu0, self.mu = q["c1"], np.array([0.0, 0.0, q["g"]])
        mu2 = self.mu0 * SIG[0] + sum(self.mu[i] * SIG[i + 1] for i in range(3))
        self.Gam = np.real(np.array([[[np.trace((SIG[a] @ mu2 @ SIG[b] + SIG[b] @ mu2 @ SIG[a]) @ SIG[e])
                                       for e in range(4)] for b in range(4)] for a in range(4)]))
        self.tau = np.real(np.array([2 * np.trace(mu2 @ SIG[a]) for a in range(4)]))

    def b(self, R):
        q = self.p
        return np.stack([np.full_like(R, q["Delta"]), 0 * R, q["g"] * R + q["eps"]])

    # derivatives: b' = mu (constant), b'' = 0; mu0' = 0; V'' = w^2 M; V''' = 0

    @staticmethod
    def _cross(a, b):
        return np.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])

    def f(self, y):
        q = self.p
        s0, S, R, P = y[0], y[1:4], y[4], y[5]
        out = np.empty_like(y)
        out[0] = 0.0
        out[1:4] = 2 * self._cross(self.b(R), S)
        out[4] = P / q["M"]
        out[5] = -q["w"] ** 2 * q["M"] * R - self.mu0 * (s0 - 1.0) - (self.mu[0] * S[0] + self.mu[1] * S[1] + self.mu[2] * S[2])
        return out

    def Df(self, y, u):
        """Jacobian action at y on u (component axis first; y broadcastable)."""
        q = self.p
        out = np.empty(np.broadcast_shapes(y.shape, u.shape))
        uS, uR = u[1:4], u[4]
        out[0] = 0.0
        out[1:4] = 2 * self._cross(self.b(y[4]), uS) + 2 * uR * self._cross(self.mu, y[1:4])
        out[4] = u[5] / q["M"]
        out[5] = -q["w"] ** 2 * q["M"] * uR - self.mu0 * u[0] - (self.mu[0] * uS[0] + self.mu[1] * uS[1] + self.mu[2] * uS[2])
        return out

    def D2f(self, u, v):
        """Second derivative: only the R-S block 2 mu x is non-zero for the LVC model."""
        out = np.zeros(np.broadcast_shapes(u.shape, v.shape))
        out[1:4] = 2 * u[4] * self._cross(self.mu, v[1:4]) + 2 * v[4] * self._cross(self.mu, u[1:4])
        return out

    def Q(self, y):
        """Q_ab(y) (4, 4, ...)."""
        return np.einsum("abe,e...->ab...", self.Gam, y[0:4])


# ---------------------------------------------------------------------------------------------------- observables
def psi_parts(name, y):
    """psi(s) value, gradient (4, N) and constant Hessian (4, 4) over s = (s0, Sx, Sy, Sz)."""
    N = y.shape[1]
    g = np.zeros((4, N))
    H = np.zeros((4, 4))
    if name in ("Sx", "Sy", "Sz"):
        i = {"Sx": 1, "Sy": 2, "Sz": 3}[name]
        g[i] = 1.0
        return y[i], g, H
    if name == "psi0":
        g[0] = 1.0
        return y[0] - 1.0, g, H
    if name == "psi4":
        q = y[0] + y[3]
        g[0] = g[3] = 8 * q - 16
        H[0, 0] = H[0, 3] = H[3, 0] = H[3, 3] = 8.0
        return 4 * q * q - 16 * q + 8, g, H
    raise KeyError(name)


def B_parts(name, y):
    """B(R,P) value, gradient (2, N), Hessian (2, 2, N), third derivative (2, 2, 2, N) over (R, P)."""
    R, P = y[4], y[5]
    N = y.shape[1]
    d1, d2, d3 = np.zeros((2, N)), np.zeros((2, 2, N)), np.zeros((2, 2, 2, N))
    if name == "1":
        return np.ones(N), d1, d2, d3
    if name == "R":
        d1[0] = 1.0
        return R, d1, d2, d3
    if name == "cosP":
        d1[1], d2[1, 1], d3[1, 1, 1] = -np.sin(P), -np.cos(P), np.sin(P)
        return np.cos(P), d1, d2, d3
    if name == "sinP":
        d1[1], d2[1, 1], d3[1, 1, 1] = np.cos(P), -np.sin(P), -np.cos(P)
        return np.sin(P), d1, d2, d3
    if name == "P2":
        d1[1], d2[1, 1] = 2 * P, 2.0
        return P * P, d1, d2, d3
    raise KeyError(name)


OBS = [("Sz", "1"), ("Sx", "1"), ("Sy", "1"), ("psi0", "1"), ("Sz", "R"), ("psi0", "R"),
       ("Sz", "cosP"), ("Sz", "sinP"), ("psi0", "cosP"), ("psi0", "sinP"), ("psi4", "P2")]
OBS_NAMES = [f"{a}*{b}" for a, b in OBS]
CLASS = {"Sz*1": "integrated", "Sx*1": "integrated", "Sy*1": "integrated", "psi0*1": "trace", "Sz*R": "position",
         "psi0*R": "position", "Sz*cosP": "momentum", "Sz*sinP": "momentum", "psi0*cosP": "momentum",
         "psi0*sinP": "momentum", "psi4*P2": "density"}


class ObsEval:
    """Value and the multilinear derivative forms O', O'', O''' of O = psi(s) B(R,P) at a set of points."""

    def __init__(self, ps, Bs, y):
        self.v_psi, self.g_psi, self.H_psi = psi_parts(ps, y)
        self.v_B, self.d1, self.d2, self.d3 = B_parts(Bs, y)
        self.value = self.v_psi * self.v_B

    def _bn(self, u):
        return u[4:6]

    def d(self, u):
        return np.einsum("an,a...n->...n", self.g_psi, u[0:4]) * self.v_B + self.v_psi * np.einsum(
            "an,a...n->...n", self.d1, self._bn(u))

    def dd(self, u, v):
        ps_u = np.einsum("an,a...n->...n", self.g_psi, u[0:4])
        ps_v = np.einsum("an,a...n->...n", self.g_psi, v[0:4])
        Bu = np.einsum("an,a...n->...n", self.d1, self._bn(u))
        Bv = np.einsum("an,a...n->...n", self.d1, self._bn(v))
        Huv = np.einsum("ab,a...,b...->...", self.H_psi, u[0:4], v[0:4])
        Buv = np.einsum("abn,a...n,b...n->...n", self.d2, self._bn(u), self._bn(v))
        return Huv * self.v_B + ps_u * Bv + ps_v * Bu + self.v_psi * Buv

    def ddd(self, u, v, w):
        H = lambda x, y_: np.einsum("ab,a...,b...->...", self.H_psi, x[0:4], y_[0:4])
        g = lambda x: np.einsum("an,a...n->...n", self.g_psi, x[0:4])
        B1 = lambda x: np.einsum("an,a...n->...n", self.d1, self._bn(x))
        B2 = lambda x, y_: np.einsum("abn,a...n,b...n->...n", self.d2, self._bn(x), self._bn(y_))
        B3 = np.einsum("abcn,a...n,b...n,c...n->...n", self.d3, self._bn(u), self._bn(v), self._bn(w))
        return (H(u, v) * B1(w) + H(u, w) * B1(v) + H(v, w) * B1(u) + g(u) * B2(v, w) + g(v) * B2(u, w)
                + g(w) * B2(u, v) + self.v_psi * B3)


# ---------------------------------------------------------------------------------------------------- sampling
def det_nodes(nGL, nTh, nRP, p=LVC):
    """Deterministic product quadrature for phi(z) p0(z) W(R,P): returns y0 (6, N) and weights W*p0 (N,)."""
    x, wx = np.polynomial.laguerre.laggauss(nGL)
    n = x / 2.0
    th = 2 * np.pi * np.arange(nTh) / nTh
    h, wh = np.polynomial.hermite.hermgauss(nRP)
    N1, N2, TH, RR, PP = np.meshgrid(n, n, th, p["R0"] + h, p["P0"] + h, indexing="ij")
    W1, W2, _, WR, WP = np.meshgrid(wx, wx, np.full(nTh, 1.0 / nTh), wh / np.sqrt(np.pi), wh / np.sqrt(np.pi),
                                    indexing="ij")
    N1, N2, TH, RR, PP = (a.ravel() for a in (N1, N2, TH, RR, PP))
    W = (W1 * W2 * WR * WP).ravel() / nTh
    y0 = np.stack([N1 + N2, 2 * np.sqrt(N1 * N2) * np.cos(TH), 2 * np.sqrt(N1 * N2) * np.sin(TH), N1 - N2, RR, PP])
    return y0, W * (4 * N1 - 1)


def mc_nodes(N, rng, kind="standard", p=LVC):
    """Monte Carlo initial conditions with exact weights (derivation Sec. 3)."""
    n2 = rng.exponential(0.5, N)
    if kind == "standard":
        n1 = rng.exponential(0.5, N)
        w = 4 * n1 - 1
    else:
        Z = 4 * np.exp(-0.5) - 1
        p1 = (2 * np.exp(-0.5) - 1) / Z                      # mass of X < 1
        X = np.empty(N)
        low = rng.random(N) < p1
        nl = int(low.sum())
        acc = np.empty(0)
        while acc.size < nl:                                  # rejection on [0, 1]: density ~ (1 - X) e^{-X/2}
            c = rng.random(2 * nl + 16)
            acc = np.concatenate([acc, c[rng.random(c.size) < (1 - c) * np.exp(-c / 2)]])
        X[low] = acc[:nl]
        X[~low] = 1.0 + rng.gamma(2.0, 2.0, N - nl)
        n1 = X / 4.0
        w = Z * np.sign(X - 1.0)
    th = rng.uniform(0, 2 * np.pi, N)
    R = p["R0"] + rng.normal(0, np.sqrt(0.5), N)
    P = p["P0"] + rng.normal(0, np.sqrt(0.5), N)
    y0 = np.stack([n1 + n2, 2 * np.sqrt(n1 * n2) * np.cos(th), 2 * np.sqrt(n1 * n2) * np.sin(th), n1 - n2, R, P])
    return y0, w


# ---------------------------------------------------------------------------------------------------- propagation
def panels_for(outputs, hmax):
    """Panel boundaries containing every output time, each panel <= hmax."""
    b = [0.0]
    for t in sorted(outputs):
        while t - b[-1] > hmax + 1e-12:
            b.append(b[-1] + (t - b[-1]) / np.ceil((t - b[-1]) / hmax - 1e-12))
        b.append(t)
    return np.array(sorted(set(np.round(b, 14))))


def run_cct(model, y0, outputs, dt, hmax=0.5, ngl=8, obs=OBS, with_cct=True):
    """Propagate trajectories y0 (6, N); return {t: {'O': (nobs, N), 'dO': (nobs, N)}} and grid info.
    dO = int_0^t kappa ds per trajectory (composite Gauss-Legendre on panels <= hmax ending at the output times)."""
    outs = sorted(outputs)
    bnd = panels_for(outs, hmax)
    xg, wg = np.polynomial.legendre.leggauss(ngl)
    nodes = np.concatenate([a + (b_ - a) * (xg + 1) / 2 for a, b_ in zip(bnd[:-1], bnd[1:])])
    nw = np.concatenate([(b_ - a) * wg / 2 for a, b_ in zip(bnd[:-1], bnd[1:])])
    grid = np.unique(np.round(np.concatenate([np.arange(0, outs[-1], dt), nodes, outs, [0.0]]), 13))
    grid = grid[grid <= outs[-1] + 1e-13]
    N = y0.shape[1]
    y = y0.copy()
    J, lam, act, res = None, None, np.zeros(0, int), {}
    KEYS = ("b", "a", "aa", "ab", "aab", "t", "tb")

    def rhs(yv, Jv):
        fy = model.f(yv)
        if Jv is None:
            return fy, None
        y3, y4 = yv[:, :, None], yv[:, None, :, None]
        b4 = Jv["b"][:, None]
        return fy, {"b": model.Df(y3, Jv["b"]), "a": model.Df(y4, Jv["a"]),
                    "aa": model.Df(y4, Jv["aa"]) + model.D2f(Jv["a"], Jv["a"]),
                    "ab": model.Df(y4, Jv["ab"]) + model.D2f(Jv["a"], b4),
                    "aab": model.Df(y4, Jv["aab"]) + model.D2f(Jv["aa"], b4) + 2 * model.D2f(Jv["a"], Jv["ab"]),
                    "t": model.Df(y3, Jv["t"]), "tb": model.Df(y3, Jv["tb"]) + model.D2f(Jv["t"], Jv["b"])}

    t_now = 0.0
    for t_next in list(grid[1:]) + [None]:
        new = np.where(np.abs(nodes - t_now) < 1e-12)[0] if with_cct else np.zeros(0, int)
        if new.size:
            ev, V = np.linalg.eigh(model.Q(y).transpose(2, 0, 1))          # (N, 4), (N, 4, 4)
            K = new.size
            seed = {k: np.zeros((6, 4, N, K)) if k in ("a", "aa", "ab", "aab") else np.zeros((6, N, K)) for k in KEYS}
            seed["b"][5] = 1.0
            seed["a"][0:4] = V.transpose(1, 2, 0)[:, :, :, None]
            seed["t"][0:4] = model.tau[:, None, None]
            J = seed if J is None else {k: np.concatenate([J[k], seed[k]], axis=-1) for k in KEYS}
            lnew = np.repeat(ev.T[:, :, None], K, axis=2)                    # (4, N, K)
            lam = lnew if lam is None else np.concatenate([lam, lnew], axis=-1)
            act = np.concatenate([act, new])
        for t_out in outs:
            if abs(t_out - t_now) < 1e-12 and t_out > 0:
                O = np.empty((len(obs), N))
                dO = np.zeros((len(obs), N))
                use = nodes[act] < t_out - 1e-12
                Ku = int(use.sum())
                if Ku:
                    M = N * Ku
                    fl = lambda X: X[..., use].reshape(X.shape[:-2] + (M,))
                    a, aa, ab, aab = (fl(J[k]) for k in ("a", "aa", "ab", "aab"))
                    bb, tt, tb = (fl(J[k]) for k in ("b", "t", "tb"))
                    b4 = np.broadcast_to(bb[:, None, :], a.shape)
                    lm = fl(lam)
                    yk = np.broadcast_to(y[:, :, None], (6, N, Ku)).reshape(6, M)
                for i, (ps, Bs) in enumerate(obs):
                    O[i] = ObsEval(ps, Bs, y).value
                    if with_cct and Ku:
                        e = ObsEval(ps, Bs, yk)
                        d3 = e.ddd(a, a, b4) + e.dd(aa, b4) + 2 * e.dd(ab, a) + e.d(aab)     # (4, M)
                        d2t = e.dd(tt, bb) + e.d(tb)                                         # (M,)
                        kap = 0.25 * (0.25 * np.sum(lm * d3, axis=0) + 0.5 * d2t)
                        dO[i] = kap.reshape(N, Ku) @ nw[act[use]]
                res[t_out] = {"O": O, "dO": dO}
        if t_next is None:
            break
        h = t_next - t_now
        k1 = rhs(y, J)
        st = lambda kk, c: (y + c * h * kk[0], None if J is None else {k: J[k] + c * h * kk[1][k] for k in KEYS})
        k2 = rhs(*st(k1, 0.5))
        k3 = rhs(*st(k2, 0.5))
        k4 = rhs(*st(k3, 1.0))
        y = y + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        if J is not None:
            J = {k: J[k] + h / 6 * (k1[1][k] + 2 * k2[1][k] + 2 * k3[1][k] + k4[1][k]) for k in KEYS}
        t_now = t_next
    return res, {"nodes": nodes, "weights": nw, "steps": len(grid) - 1}
