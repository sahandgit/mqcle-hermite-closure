"""G13-2D-CI exact quantum reference (registration D.1): two-state Schroedinger equation on a periodic 2-D grid, Strang split operator
T/2 - V - T/2 exactly as the submitted 1-D SplitOperatorPropagator (scripts reference), with the 2x2 potential exponential in closed form
exp(-i dt (V0 + b.s)) = exp(-i dt V0) [cos(|b| dt) I - i sin(|b| dt) b^.s].  rho12 = int psi1 psi2^* (submitted convention)."""
import numpy as np
import scipy.fft as sf


class Grid2D:
    """Periodic grid [x_min, x_max) x [y_min, y_max) as mqcle.schrodinger.build_schrodinger_grid in each axis."""

    def __init__(self, xbox, nx, ybox, ny):
        self.nx, self.ny = int(nx), int(ny)
        self.x = xbox[0] + (xbox[1] - xbox[0]) * np.arange(nx) / nx; self.dx = (xbox[1] - xbox[0]) / nx
        self.y = ybox[0] + (ybox[1] - ybox[0]) * np.arange(ny) / ny; self.dy = (ybox[1] - ybox[0]) / ny
        self.x[np.abs(self.x) < 1e-12 * (xbox[1] - xbox[0])] = 0.0; self.y[np.abs(self.y) < 1e-12 * (ybox[1] - ybox[0])] = 0.0   # exact CI node
        self.kx = 2 * np.pi * np.fft.fftfreq(nx, d=self.dx); self.ky = 2 * np.pi * np.fft.fftfreq(ny, d=self.dy); self.dV = self.dx * self.dy
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")


def gaussian2d(g, p, state=0):
    """Product of two submitted-convention packets (mqcle.schrodinger.gaussian_wavepacket): e^{-(x-x0)^2/4sx^2 + i Px0 (x-x0)} and
    e^{-(y-y0)^2/4sy^2} (Py0 = 0), each normalised on its grid axis; one diabat, shape (2, nx, ny)."""
    fx = np.exp(-(g.x - p.x0) ** 2 / (4 * p.sig_x ** 2) + 1j * p.Px0 * (g.x - p.x0)); fx /= np.sqrt(np.sum(np.abs(fx) ** 2) * g.dx)
    fy = np.exp(-(g.y - p.y0) ** 2 / (4 * p.sig_y ** 2)) + 0j; fy /= np.sqrt(np.sum(np.abs(fy) ** 2) * g.dy)
    psi = np.zeros((2, g.nx, g.ny), complex); psi[state] = fx[:, None] * fy[None, :]; return psi


def right_spectral(m, x, d):
    """int_{x > 0} m(x) dx for samples m on the periodic grid x_j = x_0 + j d, integrating the trigonometric interpolant exactly
    (Nyquist mode dropped): spectrally accurate for a resolved marginal, unlike any nodal weighting of the cut."""
    n = len(m); k = 2 * np.pi * np.fft.fftfreq(n, d=d); c = np.fft.fft(m) / n; lo = x[0]; hi = lo + n * d
    if n % 2 == 0: c[n // 2] = 0.0
    kk = np.where(k == 0, 1.0, k); f = np.where(k == 0, hi, (1.0 - np.exp(-1j * k * lo)) / (1j * kk))
    return float(np.real(np.sum(c * f)))


def potential_exponential(p, X, Y, dt):
    """Closed-form exp(-i dt (V0 + bx sx + bz sz)) on the grid: arrays (U11, U12, U22) (U21 = U12)."""
    V0 = p.Vx(X) + p.Vy(Y); bx, bz = p.bvec(X, Y); nb = np.hypot(bx, bz); ph = np.exp(-1j * dt * V0)
    c = np.cos(nb * dt); s = np.where(nb > 0, np.sin(nb * dt) / np.where(nb > 0, nb, 1.0), dt)    # sin(|b|dt)/|b| -> dt at the CI
    return ph * (c - 1j * s * bz), ph * (-1j * s * bx), ph * (c + 1j * s * bz)


class QM2D:
    def __init__(self, p, g, dt, workers=1):
        self.p, self.g, self.dt, self.w = p, g, float(dt), int(workers)
        self.U11, self.U12, self.U22 = potential_exponential(p, g.X, g.Y, self.dt)
        K = g.kx[:, None] ** 2 + g.ky[None, :] ** 2; self.Kh = np.exp(-1j * K * self.dt / (4.0 * p.M))
        bxh, bzh = p.bhat(g.X, g.Y); self.bxh, self.bzh = bxh, bzh
        self.right = np.where(g.X == 0.0, 0.5, (g.X > 0).astype(float))

    def _kin(self, psi):
        return sf.ifft2(self.Kh[None] * sf.fft2(psi, axes=(1, 2), workers=self.w), axes=(1, 2), workers=self.w)

    def step(self, psi):
        psi = self._kin(psi); a, b = psi[0], psi[1]
        psi = np.stack([self.U11 * a + self.U12 * b, self.U12 * a + self.U22 * b]); return self._kin(psi)

    def observables(self, psi, boxes=None):
        g, p = self.g, self.p; dV = g.dV; d1, d2 = np.abs(psi[0]) ** 2, np.abs(psi[1]) ** 2; dens = d1 + d2
        c12 = np.sum(psi[0] * np.conj(psi[1])) * dV
        up = 0.5 * np.sum(dens) * dV + 0.5 * np.sum(self.bxh * 2 * np.real(np.conj(psi[0]) * psi[1]) + self.bzh * (d1 - d2)) * dV
        fy = sf.fft(psi, axis=2, workers=self.w); py2 = np.sum(g.ky[None, None, :] ** 2 * np.abs(fy) ** 2) * dV / g.ny
        o = {"norm": float(np.sum(dens) * dV), "p1": float(np.sum(d1) * dV), "p2": float(np.sum(d2) * dV), "re": float(np.real(c12)),
             "im": float(np.imag(c12)), "up": float(up), "right": right_spectral(np.sum(dens, axis=1) * g.dy, g.x, g.dx),
             "x": float(np.sum(g.X * dens) * dV), "y": float(np.sum(g.Y * dens) * dV), "y1": float(np.sum(g.Y * d1) * dV),
             "y2": float(np.sum(g.Y * d2) * dV), "Ey": float(py2 / (2 * p.M) + 0.5 * p.M * p.wy ** 2 * np.sum(g.Y ** 2 * dens) * dV),
             "bmass": float((np.sum(dens[0]) + np.sum(dens[-1]) + np.sum(dens[:, 0]) + np.sum(dens[:, -1])) * dV)}
        if boxes is not None:
            (xl, xh), Pxb, yb, Pyb = boxes
            fx = sf.fft(psi, axis=1, workers=self.w); mkx = np.sum(np.abs(fx) ** 2, axis=(0, 2)) * dV / g.nx
            mky = np.sum(np.abs(fy) ** 2, axis=(0, 1)) * dV / g.ny; mx = np.sum(dens, axis=1) * dV; my = np.sum(dens, axis=0) * dV
            o["out_x"] = float(np.sum(mx[(g.x < xl) | (g.x > xh)])); o["out_Px"] = float(np.sum(mkx[np.abs(g.kx) > Pxb]))
            o["out_y"] = float(np.sum(my[np.abs(g.y) > yb])); o["out_Py"] = float(np.sum(mky[np.abs(g.ky) > Pyb]))
        return o


KEYS = ("t", "norm", "p1", "p2", "re", "im", "up", "right", "x", "y", "y1", "y2", "Ey", "bmass")


def run_qm(p, xbox, nx, ybox, ny, dt, T, n_out, workers=1, boxes=None):
    """QM reference: observables at n_out + 1 equally spaced times in [0, T]."""
    n = int(round(T / dt))
    if abs(n * dt - T) > 1e-9 * T or n % n_out: raise ValueError(f"T/dt = {T / dt} must be an integer multiple of n_out = {n_out}")
    g = Grid2D(xbox, nx, ybox, ny); q = QM2D(p, g, dt, workers); psi = gaussian2d(g, p); every = n // n_out; out = {}
    def rec(t, psi):
        o = q.observables(psi, boxes); o["t"] = t
        for k, v in o.items(): out.setdefault(k, []).append(v)
    rec(0.0, psi)
    for s in range(1, n + 1):
        psi = q.step(psi)
        if s % every == 0: rec(s * dt, psi)
    return {k: np.asarray(v, float) for k, v in out.items()}
