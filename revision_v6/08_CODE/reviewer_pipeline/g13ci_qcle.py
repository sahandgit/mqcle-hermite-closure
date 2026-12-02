"""G13-2D-CI subsystem QCLE on the 4-D grid (x, y, Px, Py) (registration D.2): Strang splitting mirroring the submitted 1-D
mqcle.propagation.StrangPropagator term by term.
  A_adv rho = -(Px/M) d_x rho - (Py/M) d_y rho                       exact phase exp(-i (kx Px + ky Py) t/M)
  A_el  rho = -i [h, rho] - 1/2 sum_j (F_j d_Pj rho + d_Pj rho F_j)    exact flow e^{-iA t} rho^ e^{+iB t} at (x, y, kPx, kPy),
with F_j = -d_j(V0 I + h), A = h + (kPx F_x + kPy F_y)/2, B = h - (kPx F_x + kPy F_y)/2 (real symmetric 2x2, closed-form exponentials).
The noncommuting forces enter through one matrix k.F, so they are not split.  Step = A_adv(dt/2) A_el(dt) A_adv(dt/2); adjacent half
advections are merged in advance() as in the submitted code; Nyquist modes are zeroed on every axis.  Field layout (4, nx, ny, nPx, nPy):
components rho_00, rho_01, rho_10, rho_11."""
import numpy as np
import scipy.fft as sf
from .g13ci_qm import right_spectral


class Grid4D:
    def __init__(self, xb, nx, yb, ny, Pxb, nPx, Pyb, nPy):
        self.shape = (int(nx), int(ny), int(nPx), int(nPy)); ax = []
        for (lo, hi), n in zip((xb, yb, Pxb, Pyb), self.shape):
            v = lo + (hi - lo) * np.arange(n) / n; v[np.abs(v) < 1e-12 * (hi - lo)] = 0.0; d = (hi - lo) / n
            ax.append((v, d, 2 * np.pi * np.fft.fftfreq(n, d=d)))      # nodes within 1e-12 L of 0 are exactly 0 (CI node, x = 0 cut)
        (self.x, self.dx, self.kx), (self.y, self.dy, self.ky), (self.Px, self.dPx, self.kPx), (self.Py, self.dPy, self.kPy) = ax
        self.dV = self.dx * self.dy * self.dPx * self.dPy

    def bcast(self, axis, v):
        s = [1, 1, 1, 1]; s[axis] = -1; return np.asarray(v).reshape(s)


def _nyq0(k):
    k = np.array(k, float)
    if len(k) % 2 == 0: k[len(k) // 2] = 0.0
    return k


def wigner_gaussian(R, P, R0, P0, sR):
    sP = 0.5 / sR; return np.exp(-(R - R0) ** 2 / (2 * sR ** 2) - (P - P0) ** 2 / (2 * sP ** 2)) / np.pi


def initial_field(g, p):
    """Diabat 1, product Wigner Gaussian W_x(x, Px) W_y(y, Py) (the submitted initial_coefficient_field in each pair)."""
    rho = np.zeros((4,) + g.shape, complex)
    rho[0] = wigner_gaussian(g.bcast(0, g.x), g.bcast(2, g.Px), p.x0, p.Px0, p.sig_x) * wigner_gaussian(g.bcast(1, g.y), g.bcast(3, g.Py), p.y0, 0.0, p.sig_y)
    return rho


def _expi(s, c0, cx, cz):
    """exp(i s (c0 I + cx sx + cz sz)) for real arrays: returns symmetric matrix entries (u11, u12, u22)."""
    n = np.hypot(cx, cz); ph = np.exp(1j * s * c0); co = np.cos(s * n); si = np.where(n > 0, np.sin(s * n) / np.where(n > 0, n, 1.0), s)
    return ph * (co + 1j * si * cz), ph * (1j * si * cx), ph * (co - 1j * si * cz)


class Strang4D:
    def __init__(self, p, g, dt, workers=1):
        self.p, self.g, self.dt, self.w = p, g, float(dt), int(workers)
        kx, ky, kPx, kPy = (_nyq0(k) for k in (g.kx, g.ky, g.kPx, g.kPy))
        self._axh = np.exp(-1j * kx[:, None] * g.Px[None, :] * 0.5 * self.dt / p.M)[:, None, :, None]     # (kx, 1, Px, 1)
        self._ayh = np.exp(-1j * ky[:, None] * g.Py[None, :] * 0.5 * self.dt / p.M)[None, :, None, :]     # (1, ky, 1, Py)
        X, Y, KX, KY = g.bcast(0, g.x), g.bcast(1, g.y), g.bcast(2, kPx), g.bcast(3, kPy)
        bx, bz = p.bvec(X, Y); f0 = KX * p.Vx(X, 1) + KY * p.Vy(Y, 1)                                   # k.F = -f0 I - KX kappa sz - KY lam sx
        self.UA = _expi(-self.dt, -0.5 * f0, bx - 0.5 * KY * p.lam, bz - 0.5 * KX * p.kappa)               # exp(-i dt A)
        self.UB = _expi(+self.dt, +0.5 * f0, bx + 0.5 * KY * p.lam, bz + 0.5 * KX * p.kappa)               # exp(+i dt B)

    def _advect(self, rho, power):
        f = sf.fftn(rho, axes=(1, 2), workers=self.w, overwrite_x=False)
        f *= self._axh if power == 1 else self._axh ** 2; f *= self._ayh if power == 1 else self._ayh ** 2
        return sf.ifftn(f, axes=(1, 2), workers=self.w, overwrite_x=True)

    def _electronic(self, rho):
        r = sf.fftn(rho, axes=(3, 4), workers=self.w, overwrite_x=False); (a11, a12, a22), (b11, b12, b22) = self.UA, self.UB
        t00 = a11 * r[0] + a12 * r[2]; t01 = a11 * r[1] + a12 * r[3]; t10 = a12 * r[0] + a22 * r[2]; t11 = a12 * r[1] + a22 * r[3]
        r[0] = t00 * b11 + t01 * b12; r[1] = t00 * b12 + t01 * b22; r[2] = t10 * b11 + t11 * b12; r[3] = t10 * b12 + t11 * b22
        del t00, t01, t10, t11
        return sf.ifftn(r, axes=(3, 4), workers=self.w, overwrite_x=True)

    def step(self, rho):
        return self._advect(self._electronic(self._advect(rho, 1)), 1)

    def advance(self, rho, n_steps):
        if n_steps <= 0: return rho
        s = self._advect(rho, 1)
        for i in range(n_steps):
            s = self._electronic(s); s = self._advect(s, 1 if i == n_steps - 1 else 2)
        return s


def observables(p, g, rho, right_w=None):
    dV = g.dV; X, Y, PY = g.bcast(0, g.x), g.bcast(1, g.y), g.bcast(3, g.Py); tr = rho[0] + rho[3]
    bxh, bzh = p.bhat(X, Y)
    s = lambda a: complex(np.sum(a)) * dV
    o = {"trace": s(tr).real, "p1": s(rho[0]).real, "p2": s(rho[3]).real, "re": s(rho[1]).real, "im": s(rho[1]).imag,
         "up": (0.5 * s(tr) + 0.5 * s(bxh * (rho[1] + rho[2]) + bzh * (rho[0] - rho[3]))).real, "right": right_spectral(np.real(np.sum(tr, axis=(1, 2, 3))) * g.dy * g.dPx * g.dPy, g.x, g.dx),
         "x": s(X * tr).real, "y": s(Y * tr).real, "y1": s(Y * rho[0]).real, "y2": s(Y * rho[3]).real,
         "Ey": s((PY ** 2 / (2 * p.M) + 0.5 * p.M * p.wy ** 2 * Y ** 2) * tr).real, "herm": float(np.max(np.abs(rho[1] - np.conj(rho[2]))))}
    a = np.abs(tr)
    for i, k in enumerate(("bx", "by", "bPx", "bPy")):
        o[k] = float((np.sum(np.take(a, 0, axis=i)) + np.sum(np.take(a, -1, axis=i))) * dV)
    return o


def run_qcle(p, xb, nx, yb, ny, Pxb, nPx, Pyb, nPy, dt, T, n_out, workers=1, rho0=None):
    n = int(round(T / dt))
    if abs(n * dt - T) > 1e-9 * T or n % n_out: raise ValueError(f"T/dt = {T / dt} must be an integer multiple of n_out = {n_out}")
    g = Grid4D(xb, nx, yb, ny, Pxb, nPx, Pyb, nPy); prop = Strang4D(p, g, dt, workers); rho = initial_field(g, p) if rho0 is None else rho0
    every = n // n_out; out = {}
    def rec(t, rho):
        o = observables(p, g, rho); o["t"] = t
        for k, v in o.items(): out.setdefault(k, []).append(v)
    rec(0.0, rho)
    for s_ in range(n_out):
        rho = prop.advance(rho, every); rec((s_ + 1) * every * dt, rho)
    return {k: np.asarray(v, float) for k, v in out.items()}
