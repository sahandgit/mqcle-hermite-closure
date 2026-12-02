"""G13-2D-CI model (registration 02_ALGORITHMS/G13CI_REGISTRATION.md A-C; derivation 02_ALGORITHMS/G13CI_DERIVATION.md).
H = [(Px^2 + Py^2)/2M + beta (x^2 - a^2)^2 + M wy^2 y^2/2] I + kappa x sz + lambda y sx   (hbar = 1).
kind "DW" is the benchmark.  kind "HOX" replaces the double well by M wx^2 x^2/2 (Theorem T1-2D: QCLE exact); it is a stage-1
verification control only, never a benchmark.  Interfaces: Src2D (submitted mqcle.models.TwoStateModel, nbath = 2) for the projected
PBME; Traj2D (revision trajectory model, d = 2, derivative tensors to fourth order) for PF-PBME / PF-CCT; plain arrays for the grid solvers."""
import math, sys
from pathlib import Path
import numpy as np
PAPER = Path(__file__).resolve().parents[3]; SRC = PAPER / "src"
if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))
from mqcle import models as _src_models                       # noqa: E402  (submitted package, read-only)
from .models import Model                                     # noqa: E402


class CIParams:
    """Design rules of registration B/C.  lam=None: Landau-Zener rule exp(-pi lam^2 y0^2/(v kappa)) = 1/2, v = (2 eps Vb/M)^(1/2)."""

    def __init__(self, kind="DW", M=2000.0, wx=0.02, bw=1.0, tau=0.5, ry=0.5, eps=0.5, ny0=2.0, lam=None):
        if kind not in ("DW", "HOX"): raise ValueError(kind)
        self.kind, self.M, self.wx, self.bw, self.tau, self.ry, self.eps, self.ny0 = kind, float(M), float(wx), float(bw), float(tau), float(ry), float(eps), float(ny0)
        self.Vb = self.bw * self.wx; self.a = math.sqrt(8.0 * self.Vb / (self.M * self.wx ** 2)); self.beta = self.Vb / self.a ** 4
        self.kappa = self.tau * self.wx / self.a; self.wy = self.ry * self.wx
        self.sig_y = 1.0 / math.sqrt(2.0 * self.M * self.wy); self.sig_Py = 0.5 / self.sig_y; self.y0 = self.ny0 * self.sig_y
        self.E = (1.0 + self.eps) * self.Vb; self.v_seam = math.sqrt(2.0 * self.eps * self.Vb / self.M)
        self.lam = math.sqrt(math.log(2.0) * self.v_seam * self.kappa / (math.pi * self.y0 ** 2)) if lam is None else float(lam)
        self.x0 = self._donor(); self.w0 = math.sqrt(float(self.Vx(self.x0, 2)) / self.M)
        self.sig_x = 1.0 / math.sqrt(2.0 * self.M * self.w0); self.sig_Px = 0.5 / self.sig_x
        z, wq = np.polynomial.hermite_e.hermegauss(40); wq = wq / wq.sum(); xs = self.x0 + self.sig_x * z
        p2 = 2.0 * self.M * (self.E - float(wq @ (self.Vx(xs) + self.kappa * xs))) - self.sig_Px ** 2
        if p2 <= 0: raise ValueError("launch energy below the packet's mean potential energy")
        self.Px0 = math.sqrt(p2)

    # potentials ------------------------------------------------------------------------------------------------------------
    def Vx(self, x, n=0):
        x = np.asarray(x, float); b, a = self.beta, self.a
        if self.kind == "DW": c = [b * (x * x - a * a) ** 2, 4 * b * x * (x * x - a * a), 4 * b * (3 * x * x - a * a), 24 * b * x, 24 * b + 0 * x]
        else: k = self.M * self.wx ** 2; c = [0.5 * k * x * x, k * x, k + 0 * x, 0 * x, 0 * x]
        return c[n] if n < 5 else 0 * x

    def Vy(self, y, n=0):
        y = np.asarray(y, float); k = self.M * self.wy ** 2; c = [0.5 * k * y * y, k * y, k + 0 * y, 0 * y, 0 * y]
        return c[n] if n < 5 else 0 * y

    def _donor(self):
        if self.kind == "HOX": return -self.kappa / (self.M * self.wx ** 2)
        rr = np.roots([4 * self.beta, 0.0, -4 * self.beta * self.a ** 2, self.kappa])
        rr = [float(z.real) for z in rr if abs(z.imag) < 1e-12 and z.real < 0 and self.Vx(z.real, 2) > 0]
        if len(rr) != 1: raise ValueError(f"donor minimum not unique: {rr}")
        return rr[0]

    def bvec(self, x, y):
        """h = bx sx + bz sz with bx = lambda y, bz = kappa x."""
        return self.lam * np.asarray(y, float), self.kappa * np.asarray(x, float)

    def bhat(self, x, y):
        """Unit vector of b (0 at the conical intersection, where the upper adiabatic projector is I/2)."""
        bx, bz = np.broadcast_arrays(*self.bvec(x, y)); n = np.hypot(bx, bz); s = np.where(n > 0, 1.0 / np.where(n > 0, n, 1.0), 0.0)
        return bx * s, bz * s

    # classical x-orbit on Vx + kappa x at energy E (registration C, E) ------------------------------------------------------
    def orbit(self, E=None, n_pass=4, rtol=1e-12):
        """Passage times of x = 0 and the period of the orbit from (x0, P_E > 0) on Vx + kappa x with energy E."""
        from scipy.integrate import solve_ivp
        E = self.E if E is None else E; P = math.sqrt(2 * self.M * (E - float(self.Vx(self.x0) + self.kappa * self.x0)))
        f = lambda t, u: [u[1] / self.M, -float(self.Vx(u[0], 1)) - self.kappa]
        ev = lambda t, u: u[0]; ev.direction = 0
        up = lambda t, u: u[0] - self.x0; up.direction = 1
        tmax = 50 * 2 * math.pi / self.wx
        s = solve_ivp(f, (0, tmax), [self.x0, P], method="DOP853", rtol=rtol, atol=1e-14, events=[ev, up],
                      dense_output=False, max_step=2 * math.pi / self.wx / 50)
        tp, tu = list(s.t_events[0]), [t for t in s.t_events[1] if t > 1e-6]
        if len(tu) < 1: raise RuntimeError("orbit did not return")
        Tcl = tu[0]; tp = [t for t in tp if t <= n_pass * Tcl / 2 + Tcl]
        return {"T_cl": Tcl, "passages": tp, "P_E": P}

    def run_length(self):
        return 100.0 * math.ceil(2.0 * self.orbit()["T_cl"] / 100.0 - 1e-12)

    def as_dict(self):
        d = {k: getattr(self, k) for k in ("kind", "M", "wx", "bw", "tau", "ry", "eps", "ny0", "Vb", "a", "beta", "kappa", "wy", "lam", "E",
                                           "v_seam", "x0", "w0", "sig_x", "sig_Px", "Px0", "y0", "sig_y", "sig_Py")}
        d["Py0"] = 0.0; return d


def params_from(cfg_model, kind="DW"):
    m = dict(cfg_model); return CIParams(kind, **{k: m[k] for k in ("M", "wx", "bw", "tau", "ry", "eps", "ny0") if k in m})


class Src2D(_src_models.TwoStateModel):
    """Submitted-package interface, nbath = 2: R[..., 0] = x, R[..., 1] = y."""
    nbath = 2

    def __init__(self, p):
        self.p = p; self.mass = float(p.M); self.name = f"g13ci_{p.kind.lower()}"

    def h(self, R):
        R = np.asarray(R, float); out = np.zeros(R.shape[:-1] + (2, 2)); bx, bz = self.p.bvec(R[..., 0], R[..., 1])
        out[..., 0, 0] = bz; out[..., 1, 1] = -bz; out[..., 0, 1] = out[..., 1, 0] = bx
        return out

    def dh_dR(self, R):
        R = np.asarray(R, float); out = np.zeros(R.shape[:-1] + (2, 2, 2))
        out[..., 0, 0, 0] = self.p.kappa; out[..., 0, 1, 1] = -self.p.kappa; out[..., 1, 0, 1] = out[..., 1, 1, 0] = self.p.lam
        return out

    def bath_potential(self, R):
        R = np.asarray(R, float); return self.p.Vx(R[..., 0]) + self.p.Vy(R[..., 1])

    def dbath_dR(self, R):
        R = np.asarray(R, float); out = np.zeros(R.shape); out[..., 0] = self.p.Vx(R[..., 0], 1); out[..., 1] = self.p.Vy(R[..., 1], 1); return out

    def parameters(self):
        out = super().parameters(); out.update(self.p.as_dict()); return out


class Traj2D(Model):
    """Trajectory interface (d = 2): b = (lambda y, 0, kappa x), h0 = 0, V = Vx + Vy; tensors b[n] (3, 2^n, B), V[n-1] (2^n, B)."""
    d = 2

    def __init__(self, p):
        self.p = p; self.M = np.array([p.M, p.M]); self.name = f"g13ci_{p.kind.lower()}"

    def derivs(self, R):
        x, y = R[0], R[1]; z = np.zeros_like(x); B = x.shape; bx, bz = self.p.bvec(x, y)
        b = [np.stack([bx + z, z, bz + z])]
        b1 = np.zeros((3, 2) + B); b1[0, 1] = self.p.lam; b1[2, 0] = self.p.kappa; b.append(b1)
        b += [np.zeros((3,) + (2,) * n + B) for n in range(2, 5)]
        V = []
        for n in range(1, 5):
            t = np.zeros((2,) * n + B); t[(0,) * n] = self.p.Vx(x, n); t[(1,) * n] = self.p.Vy(y, n); V.append(t)
        return {"b": b, "V": V, "h0": [np.zeros((2,) * n + B) for n in range(1, 5)]}

    def params(self): return self.p.as_dict()


def rhs_lean(m, x):
    """PBME characteristics for Traj2D (h0 = 0): S' = 2 b x S, R' = P/M, Px' = -Vx' - kappa S3, Py' = -Vy' - lambda S1 (== trajectories.rhs, tested)."""
    p = m.p; S1, S2, S3, X, Y = x[1], x[2], x[3], x[4], x[5]; f = np.zeros_like(x); bx, bz = p.lam * Y, p.kappa * X
    f[1] = -2 * bz * S2; f[2] = 2 * (bz * S1 - bx * S3); f[3] = 2 * bx * S2; f[4] = x[6] / p.M; f[5] = x[7] / p.M
    f[6] = -p.Vx(X, 1) - p.kappa * S3; f[7] = -p.Vy(Y, 1) - p.lam * S1
    return f
