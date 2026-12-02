r"""V6-G09: physical Hermite-guided moving-channel translation mode (frozen R, rank <= 1 force).

Rank one, F = s e w^T (s > 0, |e| = |w| = 1), A = A(e):
    Pi_+ = (A^2 + A)/2,  Pi_- = (A^2 - A)/2,  Pi_0 = I - A^2,   g_+- = a +- s w,  g_0 = a,
    u(P, t + tau) = sum_alpha Pi_alpha u(P + tau g_alpha, t)                     (exact; G08 E3)
Rank zero (F = 0): one channel, Pi = I, g = a (no singular direction is formed).
Sign flip (e, w) -> (-e, -w) swaps (Pi_+, g_+) <-> (Pi_-, g_-): the sum is unchanged.

Moving representation: channel alpha stores Pi_alpha U_src on a source DG mesh and a displacement d_alpha;
its field is f_alpha(P) = (Pi_alpha u_src)(P + d_alpha) on the torus.  A constant-force step adds tau g_alpha
to d_alpha: no projection, no loss, O(1) work.  ||sum_alpha f_alpha||^2 = sum_alpha ||Pi_alpha u_src||^2.
Reconstruction: exact L2 projection P_h onto a target h/p DG space (orthonormal Legendre bases):
    c_K = sum_alpha sum_{K'} M^x(K, K', d) F_{K'} M^y(K, K', d)^T,
    M^x_ab = int_{I_K cap (I_K' - d - o)} psi^K_a(x) psi^K'_b(x + d + o) dx   (Gauss, exact degree p_K + p_K'),
over the periodic images o; candidate pairs from a bucket index of the source mesh.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import legendre as lg
from .dg import DGSpace
from .rank_controller import A_of, numerical_rank, svd_force

__all__ = ["channels_for", "Channel", "MovingField", "reconstruct", "axis_pieces"]


def channels_for(F, a, rtol=1e-12):
    """[(Pi, g, label)] for a force of numerical rank <= 1 (ValueError otherwise)."""
    U, s, Wt = svd_force(F)
    a = np.asarray(a, float)
    r = numerical_rank(s, rtol)
    if r == 0:
        return [(np.eye(4), a.copy(), "scalar")]
    if r > 1:
        raise ValueError(f"rank {r}: no exact translation channels")
    A = A_of(U[:, 0])
    A2 = A @ A
    return [(0.5 * (A2 + A), a + s[0] * Wt[0], "+"), (np.eye(4) - A2, a.copy(), "0"),
            (0.5 * (A2 - A), a - s[0] * Wt[0], "-")]


@dataclass
class Channel:
    label: str
    Pi: np.ndarray
    g: np.ndarray
    space: DGSpace            # source mesh
    U: np.ndarray             # Pi applied to the source coefficients, shape (4, ndof)
    d: np.ndarray             # displacement: f(P) = u_src(P + d)
    norm2: float = 0.0
    integral: np.ndarray = None

    def __post_init__(self):
        self.norm2 = float(np.sum(self.U ** 2))
        self.integral = self.U @ self.space.trace_weights()


@dataclass
class MovingField:
    channels: list
    meta: dict = field(default_factory=dict)

    @classmethod
    def create(cls, space, U, F, a):
        chans = [Channel(lab, Pi, g, space, Pi @ U, np.zeros(2)) for Pi, g, lab in channels_for(F, a)]
        return cls(chans, {"created_from_ndof": space.ndof, "steps": 0, "time": 0.0})

    def step(self, tau):
        for c in self.channels:
            c.d = c.d + tau * c.g
        self.meta["steps"] += 1
        self.meta["time"] += tau

    def norm2(self):
        return sum(c.norm2 for c in self.channels)

    def integral(self):
        return sum(c.integral for c in self.channels)

    def evaluate(self, X, Y):
        out = 0.0
        for c in self.channels:
            x0, x1, y0, y1 = c.space.mesh.box
            Xs = x0 + np.mod(np.asarray(X) + c.d[0] - x0, x1 - x0)
            Ys = y0 + np.mod(np.asarray(Y) + c.d[1] - y0, y1 - y0)
            out = out + np.stack([c.space.evaluate(c.U[k], Xs, Ys) for k in range(4)])
        return out


def axis_pieces(lo, hi, d, b0, b1):
    """Source-coordinate pieces of [lo, hi] + d wrapped into [b0, b1): list of (s_lo, s_hi, o) with
    source coordinate = target coordinate + d + o."""
    L = b1 - b0
    s0 = lo + d
    o = -np.floor((s0 - b0) / L) * L
    a0, a1 = s0 + o, hi + d + o
    if a1 <= b1 + 1e-12 * L:
        return [(a0, min(a1, b1), o)]
    return [(a0, b1, o), (b0, a1 - L, o - L)]


class _Buckets:
    def __init__(self, space):
        g = space.geo
        self.box = space.mesh.box
        lev = int(g["level"].max())
        self.nx, self.ny = space.mesh.base[0] << lev, space.mesh.base[1] << lev
        x0, x1, y0, y1 = self.box
        self.hx, self.hy = (x1 - x0) / self.nx, (y1 - y0) / self.ny
        self.cells = {}
        for k in range(space.ncell):
            i0, i1 = self._ix(g["xlo"][k], g["xhi"][k], 0)
            j0, j1 = self._ix(g["ylo"][k], g["yhi"][k], 1)
            for i in range(i0, i1):
                for j in range(j0, j1):
                    self.cells.setdefault((i, j), []).append(k)

    def _ix(self, lo, hi, ax):
        b0, h, n = (self.box[0], self.hx, self.nx) if ax == 0 else (self.box[2], self.hy, self.ny)
        i0 = int(np.clip(np.floor((lo - b0) / h + 1e-9), 0, n - 1))
        i1 = int(np.clip(np.ceil((hi - b0) / h - 1e-9), i0 + 1, n))
        return i0, i1

    def query(self, xlo, xhi, ylo, yhi):
        i0, i1 = self._ix(xlo, xhi, 0)
        j0, j1 = self._ix(ylo, yhi, 1)
        out = set()
        for i in range(i0, i1):
            for j in range(j0, j1):
                out.update(self.cells.get((i, j), ()))
        return out


def _vals(p, x):
    return np.polynomial.legendre.legvander(x, p) * np.sqrt((2.0 * np.arange(p + 1) + 1.0) / 2.0)


def _overlap_1d(tc, th, tp, sc, sh, sp, xa, xb, shift):
    """M[a, b] = int_xa^xb psi^t_a(x) psi^s_b(x + shift) dx (exact Gauss rule)."""
    x, w = lg.gauss((tp + sp) // 2 + 1)
    X = 0.5 * (xa + xb) + 0.5 * (xb - xa) * x
    W = 0.5 * (xb - xa) * w
    Vt = _vals(tp, 2 * (X - tc) / th) * np.sqrt(2 / th)
    Vs = _vals(sp, 2 * (X + shift - sc) / sh) * np.sqrt(2 / sh)
    return (Vt * W[:, None]).T @ Vs


def reconstruct(field_: MovingField, target: DGSpace, stats=None):
    """Exact L2 projection of the moving field onto target (coefficients (4, ndof))."""
    t0 = time.perf_counter()
    out = np.zeros((4, target.ndof))
    tg = target.geo
    n_ov = 0
    for c in field_.channels:
        sg, sp_ = c.space.geo, c.space
        B = _Buckets(sp_)
        x0, x1, y0, y1 = sp_.mesh.box
        for K in range(target.ncell):
            pt = int(tg["p"][K])
            acc = np.zeros((4, pt + 1, pt + 1))
            for (sxl, sxh, ox) in axis_pieces(tg["xlo"][K], tg["xhi"][K], c.d[0], x0, x1):
                for (syl, syh, oy) in axis_pieces(tg["ylo"][K], tg["yhi"][K], c.d[1], y0, y1):
                    for Kp in B.query(sxl, sxh, syl, syh):
                        ax, bx = max(sxl, sg["xlo"][Kp]), min(sxh, sg["xhi"][Kp])
                        ay, by = max(syl, sg["ylo"][Kp]), min(syh, sg["yhi"][Kp])
                        if bx - ax <= 1e-13 * (x1 - x0) or by - ay <= 1e-13 * (y1 - y0):
                            continue
                        ps = int(sg["p"][Kp])
                        Mx = _overlap_1d(tg["xc"][K], tg["hx"][K], pt, sg["xc"][Kp], sg["hx"][Kp], ps,
                                         ax - c.d[0] - ox, bx - c.d[0] - ox, c.d[0] + ox)
                        My = _overlap_1d(tg["yc"][K], tg["hy"][K], pt, sg["yc"][Kp], sg["hy"][Kp], ps,
                                         ay - c.d[1] - oy, by - c.d[1] - oy, c.d[1] + oy)
                        Fk = c.U[:, sp_.dofs(Kp)].reshape(4, ps + 1, ps + 1)
                        acc += np.einsum("ab,kbc,dc->kad", Mx, Fk, My)
                        n_ov += 1
            out[:, target.dofs(K)] += acc.reshape(4, -1)
    if stats is not None:
        stats.update({"overlaps": n_ov, "seconds": time.perf_counter() - t0, "channels": len(field_.channels)})
    return out


def calibrated_cost_model(space, t_unit, t_recon, t_move, horizon, cheb_tol=1e-12):
    """G08 CostModel with MEASURED translation cost: one reconstruction amortized over `horizon` steps plus the
    O(1) displacement update; switching DG -> channels costs a channel creation (measured as part of t_move)."""
    from .rank_controller import CostModel
    units = 4.0 * float(np.sum((space.p + 1.0) ** 4)) * t_unit
    return CostModel(t_unit=t_unit, trans_factor=(t_recon / horizon + t_move) / units, switch_factor=0.0,
                     cheb_tol=cheb_tol)
