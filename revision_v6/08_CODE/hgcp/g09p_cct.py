"""G09-P numerical CCT for two-level models with one nuclear coordinate: partitions A and B of the G09-O linear
vibronic model and the nonlinear (NL) model.  Complete jet equations (D^3 f included), R-dependent excess coefficients,
and two deterministic quadrature families: F1 (G09-O rule) and F2 (s0 generalised Gauss-Laguerre x Bloch sphere x
Gauss-Hermite).  The observable evaluation is reused unchanged from g09o_cct."""
from __future__ import annotations
import numpy as np
from scipy.special import roots_genlaguerre
from hgcp.g09o_cct import LVC, SIG, OBS, ObsEval, det_nodes, mc_nodes, panels_for
GAM = np.real(np.array([[[[np.trace((SIG[a] @ SIG[c] @ SIG[b] + SIG[b] @ SIG[c] @ SIG[a]) @ SIG[e]) for e in range(4)]
                          for b in range(4)] for a in range(4)] for c in range(4)]))      # GAM[c, a, b, e]
def cross(a, b): return np.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
def dot3(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
class GModel:
    """h = h0p*R*I + b(R).sigma,  b = (Delta, 0, gR + eps + al R^2),  V = w^2 M R^2/2 + Vlin R + be R^4."""
    def __init__(self, kind, p=LVC, alpha=0.05, beta=0.01):
        self.p, self.kind = dict(p), kind
        self.c1, self.g, self.eps, self.D, self.M, self.w = (p[k] for k in ("c1", "g", "eps", "Delta", "M", "w"))
        self.al, self.be = (alpha, beta) if kind == "NL" else (0.0, 0.0)
        self.h0p = self.c1 if kind == "A" else 0.0
        self.Vlin = self.c1 if kind == "B" else 0.0
        if kind == "NL": self.h0p = self.Vlin = 0.0
    def b(self, R): return np.stack([np.full(np.shape(R), self.D), np.zeros(np.shape(R)), self.g * R + self.eps + self.al * R**2])
    def b1(self, R): return np.stack([np.zeros(np.shape(R)), np.zeros(np.shape(R)), self.g + 2 * self.al * R])
    def b2(self, R): return np.stack([np.zeros(np.shape(R)), np.zeros(np.shape(R)), np.full(np.shape(R), 2 * self.al)])
    def V1(self, R): return self.w**2 * self.M * R + self.Vlin + 4 * self.be * R**3
    def V2(self, R): return self.w**2 * self.M + 12 * self.be * R**2
    def V3(self, R): return 24 * self.be * R
    def f(self, y):
        s0, S, R, P = y[0], y[1:4], y[4], y[5]; out = np.empty_like(y)
        out[0] = 0.0; out[1:4] = 2 * cross(self.b(R), S); out[4] = P / self.M
        out[5] = -self.V1(R) - self.h0p * (s0 - 1.0) - dot3(self.b1(R), S)
        return out
    def Df(self, y, u):
        R, S = y[4], y[1:4]; uS, uR = u[1:4], u[4]
        out = np.empty(np.broadcast_shapes(y.shape, u.shape)); out[0] = 0.0
        out[1:4] = 2 * cross(self.b(R), uS) + 2 * uR * cross(self.b1(R), S)
        out[4] = u[5] / self.M
        out[5] = -(self.V2(R) + dot3(self.b2(R), S)) * uR - self.h0p * u[0] - dot3(self.b1(R), uS)
        return out
    def D2f(self, y, u, v):
        R, S = y[4], y[1:4]; out = np.zeros(np.broadcast_shapes(y.shape, u.shape, v.shape))
        out[1:4] = 2 * cross(self.b1(R), u[4] * v[1:4] + v[4] * u[1:4]) + 2 * u[4] * v[4] * cross(self.b2(R), S)
        out[5] = -self.V3(R) * u[4] * v[4] - dot3(self.b2(R), u[4] * v[1:4] + v[4] * u[1:4])
        return out
    def D3f(self, y, u, v, w):
        R = y[4]; out = np.zeros(np.broadcast_shapes(y.shape, u.shape, v.shape, w.shape))
        out[1:4] = 2 * cross(self.b2(R), u[4] * v[4] * w[1:4] + u[4] * w[4] * v[1:4] + v[4] * w[4] * u[1:4])
        out[5] = -24 * self.be * u[4] * v[4] * w[4]
        return out
    def mu(self, R):
        b1 = self.b1(R); return np.stack([np.full(np.shape(R), self.h0p), b1[0], b1[1], b1[2]])   # (mu0, mux, muy, muz)
    def Q(self, y): return np.einsum("cabe,c...,e...->ab...", GAM, self.mu(y[4]), y[0:4])
    def tau(self, y): return 4 * self.mu(y[4])
def f2_nodes(ns, nu, nRP, p=LVC):
    """F2: s0 ~ Gamma(2, rate 2) by generalised Gauss-Laguerre (alpha = 1); S/s0 on the sphere by GL(u) x trapezoid(2 nu);
    R, P Gauss-Hermite (variance 1/2).  Returns y0 (6, N) and weights w (incl. p0 = 2 s0 (1 + u) - 1)."""
    x, wx = roots_genlaguerre(ns, 1.0); s0 = x / 2; ws0 = wx / wx.sum()
    u, wu = np.polynomial.legendre.leggauss(nu); wu = wu / 2; nphi = 2 * nu; phi = 2 * np.pi * np.arange(nphi) / nphi
    h, wh = np.polynomial.hermite.hermgauss(nRP); wh = wh / np.sqrt(np.pi)
    S0, U, PH, RR, PP = np.meshgrid(s0, u, phi, p["R0"] + h, p["P0"] + h, indexing="ij")
    W0, WU, _, WR, WP = np.meshgrid(ws0, wu, np.ones(nphi) / nphi, wh, wh, indexing="ij")
    st = np.sqrt(1 - U**2); y0 = np.stack([S0, S0 * st * np.cos(PH), S0 * st * np.sin(PH), S0 * U, RR, PP]).reshape(6, -1)
    w = (W0 * WU * WR * WP / nphi).ravel() * (2 * y0[0] + 2 * y0[3] - 1)
    return y0, w
def run_cct_general(model, y0, outputs, dt, hmax=0.5, ngl=8, obs=OBS, with_cct=True, use_d3=True):
    """As g09o_cct.run_cct, with R-dependent Q and tau and the D^3 f term in the X_aab equation."""
    outs = sorted(outputs); bnd = panels_for(outs, hmax); xg, wg = np.polynomial.legendre.leggauss(ngl)
    nodes = np.concatenate([a + (b_ - a) * (xg + 1) / 2 for a, b_ in zip(bnd[:-1], bnd[1:])])
    nw = np.concatenate([(b_ - a) * wg / 2 for a, b_ in zip(bnd[:-1], bnd[1:])])
    grid = np.unique(np.round(np.concatenate([np.arange(0, outs[-1], dt), nodes, outs, [0.0]]), 13)); grid = grid[grid <= outs[-1] + 1e-13]
    N = y0.shape[1]; y = y0.copy(); J, lam, act, res = None, None, np.zeros(0, int), {}
    KEYS = ("b", "a", "aa", "ab", "aab", "t", "tb")
    def rhs(yv, Jv):
        fy = model.f(yv)
        if Jv is None: return fy, None
        y3, y4 = yv[:, :, None], yv[:, None, :, None]; b4 = Jv["b"][:, None]
        aab = model.Df(y4, Jv["aab"]) + model.D2f(y4, Jv["aa"], b4) + 2 * model.D2f(y4, Jv["a"], Jv["ab"])
        if use_d3: aab = aab + model.D3f(y4, Jv["a"], Jv["a"], b4)
        return fy, {"b": model.Df(y3, Jv["b"]), "a": model.Df(y4, Jv["a"]), "aa": model.Df(y4, Jv["aa"]) + model.D2f(y4, Jv["a"], Jv["a"]),
                    "ab": model.Df(y4, Jv["ab"]) + model.D2f(y4, Jv["a"], b4), "aab": aab,
                    "t": model.Df(y3, Jv["t"]), "tb": model.Df(y3, Jv["tb"]) + model.D2f(y3, Jv["t"], Jv["b"])}
    t_now = 0.0
    for t_next in list(grid[1:]) + [None]:
        new = np.where(np.abs(nodes - t_now) < 1e-12)[0] if with_cct else np.zeros(0, int)
        if new.size:
            ev, Vv = np.linalg.eigh(model.Q(y).transpose(2, 0, 1)); K = new.size
            seed = {k: np.zeros((6, 4, N, K)) if k in ("a", "aa", "ab", "aab") else np.zeros((6, N, K)) for k in KEYS}
            seed["b"][5] = 1.0; seed["a"][0:4] = Vv.transpose(1, 2, 0)[:, :, :, None]; seed["t"][0:4] = model.tau(y)[:, :, None]
            J = seed if J is None else {k: np.concatenate([J[k], seed[k]], axis=-1) for k in KEYS}
            lnew = np.repeat(ev.T[:, :, None], K, axis=2); lam = lnew if lam is None else np.concatenate([lam, lnew], axis=-1)
            act = np.concatenate([act, new])
        for t_out in outs:
            if abs(t_out - t_now) < 1e-12 and t_out > 0:
                O = np.empty((len(obs), N)); dO = np.zeros((len(obs), N)); use = nodes[act] < t_out - 1e-12; Ku = int(use.sum())
                if Ku:
                    Mm = N * Ku; fl = lambda X: X[..., use].reshape(X.shape[:-2] + (Mm,))
                    a, aa, ab, aab = (fl(J[k]) for k in ("a", "aa", "ab", "aab")); bb, tt, tb = (fl(J[k]) for k in ("b", "t", "tb"))
                    b4 = np.broadcast_to(bb[:, None, :], a.shape); lm = fl(lam)
                    yk = np.broadcast_to(y[:, :, None], (6, N, Ku)).reshape(6, Mm)
                for i, (ps, Bs) in enumerate(obs):
                    O[i] = ObsEval(ps, Bs, y).value
                    if with_cct and Ku:
                        e = ObsEval(ps, Bs, yk)
                        d3 = e.ddd(a, a, b4) + e.dd(aa, b4) + 2 * e.dd(ab, a) + e.d(aab); d2t = e.dd(tt, bb) + e.d(tb)
                        dO[i] = (0.25 * (0.25 * np.sum(lm * d3, axis=0) + 0.5 * d2t)).reshape(N, Ku) @ nw[act[use]]
                res[t_out] = {"O": O, "dO": dO}
        if t_next is None: break
        h = t_next - t_now; k1 = rhs(y, J)
        st = lambda kk, c: (y + c * h * kk[0], None if J is None else {k: J[k] + c * h * kk[1][k] for k in KEYS})
        k2 = rhs(*st(k1, 0.5)); k3 = rhs(*st(k2, 0.5)); k4 = rhs(*st(k3, 1.0))
        y = y + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        if J is not None: J = {k: J[k] + h / 6 * (k1[1][k] + 2 * k2[1][k] + 2 * k3[1][k] + k4[1][k]) for k in KEYS}
        t_now = t_next
    return res, {"nodes": nodes, "weights": nw, "steps": len(grid) - 1}
