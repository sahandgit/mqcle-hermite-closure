r"""G09-N track N1: force-rank hybrid (FRH) on the 3-D phase-space streaming toy (runbook S20261115-02, Amendments 1-2).

Four-field QCLE (physical sector of the closure), u = (u0, ux, uy, uz)(R, Px, Py):
    d_t u = -(Px/M) d_R u + Omega(R) u + A(f_x(R)) d_Px u + A(f_y(R)) d_Py u,     A(f) = [[0, f^T], [f, 0]],
h = kap*ell*tanh(R/ell) sz + Delta sx,  d_x h = kap sech^2(R/ell) sz,  d_y h = lam g(R) sx,  Omega = 2[b]_x (hbar = 1).
Strang step S_h Rot_h Force Rot_h S_h with exact substeps (all L2 isometries).  Force step per column R, Fourier k:
    E(k) = exp(i dt A(w)),  w = F(R) k,  mu = |w|:  E = I + i sin(dt mu)/mu A(w) + (cos(dt mu) - 1)/mu^2 A(w)^2.
Wave columns use w = (f_y k_y, 0, f_x k_x) (2-D transform).  Translation columns (nu = sigma_2/sigma_1 <= eps) use the
rank-one symbol of the dominant force (1-D transform along that axis = rigid channel translation).  Certified bound
(isometric substeps, Duhamel):  ||u_FRH - u_wave|| <= sum_n sum_{transl. cols} dt sigma_2(R) ||d_perp v_n(R)||.
Internal state of the merged loop: v_n = S_{dt/2} u_n,  v_{n+1} = S_dt Rot_h Force Rot_h v_n,  u_n = S_{-dt/2} v_n.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.fft as sfft

PAR = dict(M=20.0, kap=0.3, ell=3.0, Delta=0.2, lam=0.8, s=0.7)
GRID = dict(R=(-8.0, 10.0, 128), Px=(2.0, 22.0, 80), Py=(-8.0, 8.0, 64))
GRID_ODD = dict(R=(-8.0, 10.0, 127), Px=(2.0, 22.0, 79), Py=(-8.0, 8.0, 63))   # Amendment 4 diagnostic (no Nyquist)
INIT = dict(R0=-3.5, sR=0.5, P0=12.0, sP=1.0, Py0=0.0, sPy=1.0)
WORKERS = 2


def axis(lo, hi, n):
    return lo + (hi - lo) * np.arange(n) / n


def bvec(R):
    p = PAR
    return np.stack([np.full_like(R, p["Delta"]), 0 * R, p["kap"] * p["ell"] * np.tanh(R / p["ell"])], 1)


def fvecs(R):
    """Pauli vectors of d_x h and d_y h: (N, 3) each."""
    p = PAR
    fx = p["kap"] / np.cosh(R / p["ell"]) ** 2
    fy = p["lam"] * np.exp(-R ** 2 / (2 * p["s"] ** 2))
    z = 0 * R
    return np.stack([z, z, fx], 1), np.stack([fy, z, z], 1)


def rodrigues(b, tau):
    """exp(tau * 2[b]_x) for b (N, 3)."""
    nb = np.linalg.norm(b, axis=1)
    n = b / nb[:, None]
    th = 2 * nb * tau
    K = np.zeros((len(b), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -n[:, 2], n[:, 1], -n[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = n[:, 2], -n[:, 1], n[:, 0]
    return np.eye(3)[None] + np.sin(th)[:, None, None] * K + (1 - np.cos(th))[:, None, None] * (K @ K)


def generator_matrices(R):
    """(Omega4, Gx, Gy) as used by the propagator, for comparison with u_form."""
    b = bvec(R)
    fx, fy = fvecs(R)
    out = []
    for i in range(len(R)):
        Om = np.zeros((4, 4))
        bx, by, bz = b[i]
        Om[1:, 1:] = 2 * np.array([[0, -bz, by], [bz, 0, -bx], [-by, bx, 0]])
        A = lambda f: np.block([[np.zeros((1, 1)), f[None, :]], [f[:, None], np.zeros((3, 3))]])
        out.append((Om, A(fx[i]), A(fy[i])))
    return out


class Symbol:
    """Precomputed exp(i dt A(w)) data with w = (wx, 0, wz) (the toy has no sigma_y force component)."""

    def __init__(self, wx, wz, dt):
        self.wx, self.wz = wx, wz
        mu = np.sqrt(wx ** 2 + wz ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.sinc = np.where(mu > 0, np.sin(dt * mu) / np.where(mu > 0, mu, 1), dt)
            self.cosm = np.where(mu > 0, (np.cos(dt * mu) - 1) / np.where(mu > 0, mu, 1) ** 2, -0.5 * dt ** 2)
        self.cosv = np.cos(dt * mu)

    def apply(self, v):
        """v: (4, ...) complex Fourier data broadcastable with the symbol arrays."""
        wx, wz, sc, cm = self.wx, self.wz, self.sinc, self.cosm
        s = wx * v[1] + wz * v[3]
        out = np.empty(np.broadcast_shapes(v.shape, (4,) + np.shape(s)), complex)
        out[0] = self.cosv * v[0] + 1j * sc * s
        out[1] = v[1] + 1j * sc * wx * v[0] + cm * wx * s
        out[2] = v[2]
        out[3] = v[3] + 1j * sc * wz * v[0] + cm * wz * s
        return out


class Toy:
    def __init__(self, grid=GRID, R=None):
        self.R, self.Px, self.Py = (axis(*grid[a]) for a in ("R", "Px", "Py"))
        self.dR, self.dPx, self.dPy = ((grid[a][1] - grid[a][0]) / grid[a][2] for a in ("R", "Px", "Py"))
        if R is not None:                      # explicit columns (frozen-R checks; streaming must be off)
            self.R, self.dR = np.asarray(R, float), 1.0
        self.b = bvec(self.R)
        fxv, fyv = fvecs(self.R)
        self.fx, self.fy = fxv[:, 2], fyv[:, 0]
        self.s1, self.s2 = np.maximum(self.fx, self.fy), np.minimum(self.fx, self.fy)
        self.nu = self.s2 / self.s1
        self.dom_x = self.fx >= self.fy
        self.kR = 2 * np.pi * np.fft.fftfreq(len(self.R), self.dR)
        self.kx = 2 * np.pi * np.fft.fftfreq(len(self.Px), self.dPx)
        self.ky = 2 * np.pi * np.fft.fftfreq(len(self.Py), self.dPy)

    def initial(self):
        q = INIT
        G = (np.exp(-(self.R[:, None, None] - q["R0"]) ** 2 / (2 * q["sR"] ** 2))
             * np.exp(-(self.Px[None, :, None] - q["P0"]) ** 2 / (2 * q["sP"] ** 2))
             * np.exp(-(self.Py[None, None, :] - q["Py0"]) ** 2 / (2 * q["sPy"] ** 2)))
        G /= G.sum() * self.dR * self.dPx * self.dPy
        return np.stack([G, 0 * G, 0 * G, G])


class Propagator:
    def __init__(self, toy, dt, scheme, eps=0.0, bound=False, M=None):
        self.toy, self.dt, self.bound = toy, dt, bound
        NR = len(toy.R)
        trans = {"wave": np.zeros(NR, bool), "trans": np.ones(NR, bool)}.get(scheme)
        if trans is None:
            trans = toy.nu <= eps
        self.trans = trans
        self.cw = np.where(~trans)[0]
        self.ctx = np.where(trans & toy.dom_x)[0]
        self.cty = np.where(trans & ~toy.dom_x)[0]
        KX, KY = np.meshgrid(toy.kx, toy.ky, indexing="ij")
        cw = self.cw
        self.sym_w = Symbol(toy.fy[cw, None, None] * KY[None], toy.fx[cw, None, None] * KX[None], dt)
        self.sym_tx = Symbol(np.zeros((len(self.ctx), len(toy.kx), 1)),
                             toy.fx[self.ctx, None, None] * toy.kx[None, :, None], dt)
        self.sym_ty = Symbol(toy.fy[self.cty, None, None] * toy.ky[None, None, :],
                             np.zeros((len(self.cty), 1, len(toy.ky))), dt)
        Mv = PAR["M"] if M is None else M
        self.streaming = np.isfinite(Mv)
        if self.streaming:
            v = toy.Px / Mv
            self.ph = {h: np.exp(-1j * toy.kR[:, None] * v[None, :] * h)[:, :, None] for h in (dt, dt / 2, -dt / 2)}
        self.rot = rodrigues(toy.b, dt / 2)
        self.acc = dict(bound=0.0, imag=0.0, nsteps=0, col_trans=0, col_total=0, mass_trans=0.0, mass_total=0.0,
                        t_force=0.0, t_total=0.0)

    # ---------------------------------------------------------------------------------------------- substeps
    def _imag(self, z, scale):
        """Imaginary residue of an inverse transform, relative to the global max |u| (Amendment 3)."""
        m = float(np.abs(z.imag).max()) / max(scale, 1e-300)
        self.acc["imag"] = max(self.acc["imag"], m)

    def stream(self, u, h):
        if not self.streaming:
            return u
        z = sfft.ifft(sfft.fft(u, axis=1, workers=WORKERS) * self.ph[h][None], axis=1, workers=WORKERS)
        self._imag(z, float(np.abs(u).max()))
        return z.real.copy()

    def rotate(self, u):
        NR = u.shape[1]
        v = np.moveaxis(u[1:].reshape(3, NR, -1), 1, 0)
        u = u.copy()
        u[1:] = np.moveaxis(np.matmul(self.rot, v), 0, 1).reshape(u[1:].shape)
        return u

    def force(self, u):
        t0 = time.perf_counter()
        u = u.copy()
        dt, toy = self.dt, self.toy
        scale = float(np.abs(u).max())
        if self.bound and (len(self.ctx) or len(self.cty)):
            for cols, ax, kp in ((self.ctx, 3, toy.ky), (self.cty, 2, toy.kx)):
                if len(cols):
                    F = sfft.fft(u[:, cols], axis=ax, workers=WORKERS)
                    shp = (1, 1, 1, -1) if ax == 3 else (1, 1, -1, 1)
                    nrm = np.sqrt(np.sum(np.abs(F * kp.reshape(shp)) ** 2, axis=(0, 2, 3)) / len(kp))
                    self.acc["bound"] += float(np.sum(dt * toy.s2[cols] * nrm))
        if len(self.cw):
            sub = sfft.fft2(u[:, self.cw], axes=(2, 3), workers=WORKERS)
            z = sfft.ifft2(self.sym_w.apply(sub), axes=(2, 3), workers=WORKERS)
            self._imag(z, scale)
            u[:, self.cw] = z.real
        for cols, ax, sym in ((self.ctx, 2, self.sym_tx), (self.cty, 3, self.sym_ty)):
            if len(cols):
                sub = sfft.fft(u[:, cols], axis=ax, workers=WORKERS)
                z = sfft.ifft(sym.apply(sub), axis=ax, workers=WORKERS)
                self._imag(z, scale)
                u[:, cols] = z.real
        m = np.sum(u ** 2, axis=(0, 2, 3))
        self.acc["mass_trans"] += float(m[self.trans].sum())
        self.acc["mass_total"] += float(m.sum())
        self.acc["col_trans"] += int(self.trans.sum())
        self.acc["col_total"] += len(self.trans)
        self.acc["t_force"] += time.perf_counter() - t0
        return u

    def core(self, v):
        """y_{n+1} = Rot_h Force Rot_h v_n (the merged step without the closing streaming)."""
        return self.rotate(self.force(self.rotate(v)))

    def start(self, u0):
        return self.stream(u0, self.dt / 2)

    def advance(self, v, n_target, n_now, wall=None, every=None, record=None):
        """Advance v from step n_now toward n_target; stop early once the wall budget is exceeded.
        record(n, u_n) is called whenever n % every == 0 (u_n = S_h y_n, physical state)."""
        t0 = time.perf_counter()
        n = n_now
        while n < n_target:
            y = self.core(v)
            n += 1
            if record is not None and n % every == 0:
                record(n, self.stream(y, self.dt / 2))
            v = self.stream(y, self.dt)
            self.acc["nsteps"] += 1
            if wall is not None and time.perf_counter() - t0 > wall:
                break
        self.acc["t_total"] += time.perf_counter() - t0
        return v, n

    def physical(self, v):
        return self.stream(v, -self.dt / 2)


def observables(toy, u):
    vol = toy.dR * toy.dPx * toy.dPy
    d1, d2 = 0.5 * (u[0] + u[3]), 0.5 * (u[0] - u[3])
    return {"pop1": float(d1.sum() * vol), "pop2": float(d2.sum() * vol), "trace": float(u[0].sum() * vol),
            "norm": float(np.sqrt(np.sum(u ** 2))),
            "py1": d1.sum(axis=(0, 1)) * toy.dR * toy.dPx, "py2": d2.sum(axis=(0, 1)) * toy.dR * toy.dPx}


def edge_fractions(toy, u):
    e = np.sum(u ** 2, axis=0)
    tot = e.sum()
    px = np.abs(toy.Px - 12.0) > 9.0
    py = np.abs(toy.Py) > 7.5
    rr = (toy.R < -7.0) | (toy.R > 9.0)
    return {"P_strip": float((e[:, px, :].sum() + e[:, ~px, :][:, :, py].sum()) / tot),
            "R_strip": float(e[rr].sum() / tot)}
