"""PF-CCT (G12-E; 02_ALGORITHMS/G12E_REGISTRATION.md section B, derivation 02_ALGORITHMS/G12E_PF_DERIVATION.md).
Exact-limit-consistent focused representation: ring n1 = n1*, n2 = 1/4 (node of W_1), projected observables
O = exp(-2 (s0 - s0*)) l with l = (c0 + c.(s0, S1, S2, S3)) / (s0* - 1/2), s0* = n1* + 1/4.  PBME value l(Phi_t x0) (s0 is
conserved exactly); first-order correction kernel kappa_PF = kappa_lin + q dP U - (1/2) sum_a (V y_a) d_a dP U (U = l o Phi).
The raw observables below carry the gamma = 1/4 coefficients without the 1/(s0* - 1/2) factor; the kernel is linear in the
observable, so callers divide O and dO column-wise by (s0* - 1/2), which lets several shells share one vectorised batch."""
import numpy as np
from .mapping import Observable
from .trajectories import forward
from .sensitivities import _bfirst, adj_rhs, kappa
from .cct import simpson, uniform_grid
NAMES = ("p1", "p2", "re_c12", "im_c12", "trace")
COEF = {"p1": (-0.25, (0.5, 0.0, 0.0, 0.5)), "p2": (-0.25, (0.5, 0.0, 0.0, -0.5)), "re_c12": (0.0, (0.0, 0.5, 0.0, 0.0)),
        "im_c12": (0.0, (0.0, 0.0, -0.5, 0.0)), "trace": (-0.5, (1.0, 0.0, 0.0, 0.0))}
def shell(n1s): return float(n1s) + 0.25
def norm(n1s): return float(n1s) - 0.25                          # s0* - 1/2
def observables_raw(): return [Observable(k, COEF[k][0], COEF[k][1]) for k in NAMES]
def draw(g, B, P0, R0=-15.0):
    """Common random numbers shared by every shell of a batch, drawn in the order R, P, theta."""
    R = R0 + (10.0 / P0) * g.standard_normal(B); P = P0 + (P0 / 20.0) * g.standard_normal(B); th = g.uniform(0.0, 2 * np.pi, B)
    return R, P, th
def ring(n1s, R, P, th):
    """x0 (6, B): s0 = n1* + 1/4, S1 + i S2 = sqrt(n1*) e^{i theta} (= 2 sqrt(n1 n2)), S3 = n1* - 1/4; Tully (d = 1)."""
    a = np.sqrt(float(n1s)); B = np.size(th)
    return np.stack([np.full(B, shell(n1s)), a * np.cos(th), a * np.sin(th), np.full(B, float(n1s) - 0.25), np.asarray(R, float), np.asarray(P, float)])
def kappa_extra(model, x, y):
    """q dP U - (1/2) sum_a (V y_a) d_a dP U at the points x (n, B); y = (g, H, T) batch-first (K, B, ...)."""
    d = model.d; g, H = y[0], y[1]; D = model.derivs(x[4:4 + d]); s0, S = x[0], x[1:4]; out = 0.0; b1 = D["b"][1]
    if np.any(b1[1] != 0): raise NotImplementedError("PF kernel identity verified for b2 = 0 only (G12-E registration B.4)")
    for j in range(d):
        h0p = D["h0"][0][j]; bp = b1[:, j]; bS = (bp * S).sum(0); q = h0p * (s0 - 1.0) + bS
        Vy = np.stack([2 * (h0p * s0 + bS), 2 * (h0p * S[0] + bp[0] * s0), 2 * (h0p * S[1] + bp[1] * s0), 2 * (h0p * S[2] + bp[2] * s0)])
        p = 4 + d + j
        out = out + q[None, :] * g[:, :, p] - 0.5 * np.einsum("aB,kBa->kB", Vy, H[:, :, 0:4, p])
    return out
def backward_pf(model, X, Xm, grid, k_out, y_t, extra=True):
    """sensitivities.backward with kappa_PF (extra=False reproduces kappa_lin, i.e. the G12-D kernel)."""
    kk = (lambda xx, yy: kappa(model, xx, yy) + kappa_extra(model, xx, yy)) if extra else (lambda xx, yy: kappa(model, xx, yy))
    kap = np.zeros((k_out + 1,) + y_t[0].shape[:2]); y = y_t; kap[k_out] = kk(X[k_out], y)
    add = lambda y, a, dy: tuple(u + a * v for u, v in zip(y, dy))
    for k in range(k_out - 1, -1, -1):
        h = grid[k + 1] - grid[k]; dA, dM, dB = _bfirst(model, X[k + 1]), _bfirst(model, Xm[k]), _bfirst(model, X[k])
        k1 = adj_rhs(dA, y); k2 = adj_rhs(dM, add(y, h / 2, k1)); k3 = adj_rhs(dM, add(y, h / 2, k2)); k4 = adj_rhs(dB, add(y, h, k3))
        y = tuple(u + h / 6 * (a + 2 * b + 2 * c + e) for u, a, b, c, e in zip(y, k1, k2, k3, k4)); kap[k] = kk(X[k], y)
    return kap
def run_batch_pf(model, x0, t_outs, h, extra=True, obs=None):
    """{t: (l_raw(Phi_t x0) (K, B), dO_raw (K, B))} for the raw gamma = 1/4 observables; divide by norm(n1*) per column."""
    obs = obs or observables_raw(); grid, ks = uniform_grid(t_outs, h); X, Xm = forward(model, x0, grid); d = model.d; out = {}
    for t, k in zip(t_outs, ks):
        O = np.stack([o.value(X[k], d) for o in obs]); D = [o.derivs(X[k], d) for o in obs]
        y = tuple(np.stack([Di[q] for Di in D]) for q in range(3)); out[t] = (O, simpson(backward_pf(model, X, Xm, grid, k, y, extra), h))
    return out
