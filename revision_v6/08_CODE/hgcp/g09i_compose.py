r"""G09-I: repeated CDAWP propagation, electronic rotation, reconstruction and pointwise k-space evaluation.

TreeStep      v = R2 U_F(tau) R1 prev evaluated at arbitrary points WITHOUT any intermediate representation.  Because
              d^alpha commutes with U_F and with constant R1, R2,
                  d^alpha v(P) = R2 [ R1 d^alpha prev + sum_j A_j R1 S_tau d^{alpha+e_j} prev
                                      + sum_jl A_j A_l R1 I_tau d^{alpha+e_j+e_l} prev ](P + tau a),
              so a value at the end of n steps needs prev derivatives of order 2n at N_q^n leaf points (the evaluation
              tree).  Every leaf evaluation is counted (`counter`).  Fixed uniform rule per level.
SplineField   controlled reconstruction: tensor quintic splines (scipy RectBivariateSpline, s = 0) of grid values on a box;
              value, gradient and Hessian; zero outside the box.  The projection (interpolation) loss of each
              reconstruction is measured separately against the exact field (error ledger).
rot_half      e^{tau Omega / 2} for the 4x4 physical rotation generator Omega (hgcp.g09g_sector.u_form).
kspace_points pointwise evaluation of the exact frozen-R propagator from analytic Fourier data:
                  u(P, t) = (2 pi)^-2 int e^{i k.P} exp(t (Omega + i sum_j k_j G_j)) u_hat(k, 0) dk,
              trapezoid rule on a truncated k box (spectral for analytic Gaussian data); cost = k nodes per point.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.linalg import expm

from .g09i_wave import rule_nodes

__all__ = ["TreeStep", "SplineField", "rot_half", "multi_indices", "kspace_points", "cdawp_on_field"]


def multi_indices(order):
    return [(i, tot - i) for tot in range(order + 1) for i in range(tot, -1, -1)]


def rot_half(Om, tau):
    return expm(0.5 * tau * np.asarray(Om, float))


class TreeStep:
    """One exact force step (optionally sandwiched by constant 4x4 matrices) applied to `prev` lazily."""

    def __init__(self, prev, geom, tau, n_theta, n_psi, R1=None, R2=None, node_budget=131072):
        self.prev, self.geom, self.tau = prev, geom, float(tau)
        self.nt, self.nps = int(n_theta), int(n_psi)
        self.R1 = np.eye(4) if R1 is None else np.asarray(R1, float)
        self.R2 = np.eye(4) if R2 is None else np.asarray(R2, float)
        self.node_budget = int(node_budget)
        self.counter = {"calls": 0, "target_points": 0, "nodes": 0}

    def derivs(self, X, Y, order=0):
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        shape = X.shape
        Xf, Yf = X.ravel(), Y.ravel()
        S = Xf.size
        mi = multi_indices(order)
        out = {a: np.zeros((4, S)) for a in mi}
        per = self.nt * self.nps
        step = max(1, self.node_budget // per)
        g = self.geom
        sgn = 1.0 if self.tau >= 0 else -1.0
        self.counter["calls"] += 1
        self.counter["target_points"] += S
        for c0 in range(0, S, step):
            sl = slice(c0, min(S, c0 + step))
            Pt = np.stack([Xf[sl], Yf[sl]], 1) + self.tau * g.a
            Xn, Yn, WS, WI, WG, D = rule_nodes(Pt, self.tau, g, self.nt, self.nps, "uniform")
            self.counter["nodes"] += int(Xn.size)
            dn = self.prev.derivs(Xn, Yn, order + 2)              # {(i,j): (4, s, nt, nps)}
            d0 = self.prev.derivs(Pt[:, 0], Pt[:, 1], order)       # {(i,j): (4, s)}
            for (i, j) in mi:
                acc = self.R1 @ d0[(i, j)]
                Sx = sgn * np.sum(WS[None] * dn[(i + 1, j)], axis=(2, 3))
                Sy = sgn * np.sum(WS[None] * dn[(i, j + 1)], axis=(2, 3))
                Ixx = np.sum(WI[None] * dn[(i + 2, j)], axis=(2, 3))
                Ixy = np.sum(WI[None] * dn[(i + 1, j + 1)], axis=(2, 3))
                Iyy = np.sum(WI[None] * dn[(i, j + 2)], axis=(2, 3))
                acc = acc + g.A[0] @ (self.R1 @ Sx) + g.A[1] @ (self.R1 @ Sy)
                acc = acc + g.AA[0, 0] @ (self.R1 @ Ixx) + (g.AA[0, 1] + g.AA[1, 0]) @ (self.R1 @ Ixy) \
                    + g.AA[1, 1] @ (self.R1 @ Iyy)
                out[(i, j)][:, sl] = self.R2 @ acc
        return {k: v.reshape((4,) + shape) for k, v in out.items()}


class LeafCounter:
    """Wraps an analytic Field and counts leaf evaluations (points x calls)."""

    def __init__(self, field):
        self.field = field
        self.points = 0

    def derivs(self, X, Y, order=0):
        self.points += int(np.asarray(X).size)
        return self.field.derivs(X, Y, order)


class SplineField:
    """Quintic tensor splines of grid values U (4, nx, ny) on xs x ys; derivatives to order 2; zero outside the box."""

    def __init__(self, xs, ys, U, k=5):
        self.xs, self.ys = np.asarray(xs, float), np.asarray(ys, float)
        self.spl = [RectBivariateSpline(self.xs, self.ys, np.asarray(U[c], float), kx=k, ky=k, s=0) for c in range(4)]
        self.box = (self.xs[0], self.xs[-1], self.ys[0], self.ys[-1])
        self.c, self.Q = np.zeros(2), None
        self.evals = 0

    def derivs(self, X, Y, order=2):
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        shape = np.broadcast(X, Y).shape
        Xf, Yf = np.broadcast_to(X, shape).ravel(), np.broadcast_to(Y, shape).ravel()
        inside = (Xf >= self.box[0]) & (Xf <= self.box[1]) & (Yf >= self.box[2]) & (Yf <= self.box[3])
        self.evals += int(inside.sum())
        out = {}
        for (i, j) in multi_indices(order):
            v = np.zeros((4, Xf.size))
            if inside.any():
                for c in range(4):
                    v[c, inside] = self.spl[c].ev(Xf[inside], Yf[inside], dx=i, dy=j)
            out[(i, j)] = v.reshape((4,) + shape)
        return out


def cdawp_on_field(src, geom, t, P, n_theta, n_psi, node_budget=131072):
    """One exact force step applied to an arbitrary derivative-capable source (uniform rule, fixed order)."""
    step = TreeStep(src, geom, t, n_theta, n_psi, node_budget=node_budget)
    d = step.derivs(P[:, 0], P[:, 1], 0)
    return d[(0, 0)], step.counter


def kspace_points(fourier_fn, F, a, Om, t, P, kmax, nk, chunk_pts=64):
    """Pointwise k-space evaluation at P (N, 2): trapezoid on [-kmax, kmax]^2 with nk^2 nodes.

    fourier_fn(KX, KY) -> (4, ...) analytic Fourier transform of the initial field (int e^{-i k.x} u dx)."""
    from .dg import pauli_force_matrices
    k1 = np.linspace(-kmax, kmax, nk, endpoint=False) + kmax / nk
    dk = 2 * kmax / nk
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    kv = np.stack([KX.ravel(), KY.ravel()], 1)
    G = pauli_force_matrices(F, a)
    Hh = -1j * np.asarray(Om, float)[None] + np.einsum("kj,jab->kab", kv, G)
    lam, V = np.linalg.eigh(Hh)
    u0 = fourier_fn(KX.ravel(), KY.ravel())                       # (4, nk^2)
    ut = np.einsum("kab,kb,kcb,ck->ak", V, np.exp(1j * t * lam), V.conj(), u0)
    P = np.atleast_2d(P)
    out = np.empty((4, P.shape[0]))
    for c0 in range(0, P.shape[0], chunk_pts):
        ph = np.exp(1j * (P[c0:c0 + chunk_pts] @ kv.T))           # (n, nk^2)
        out[:, c0:c0 + chunk_pts] = (ph @ ut.T).T.real * dk * dk / (2 * np.pi) ** 2
    return out, {"k_nodes_per_point": int(kv.shape[0])}
