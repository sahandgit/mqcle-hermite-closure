"""G13-DW model (registration 02_ALGORITHMS/G13DW_REGISTRATION.md section B; derivation 02_ALGORITHMS/G13DW_DERIVATION.md).
H = P^2/2M + V(R) + kappa R sigma_z + Delta sigma_x  (hbar = 1).  DW: V = Vb (R^2/a^2 - 1)^2, a = sqrt(8 Vb/(M w^2)); HO control:
V = M w^2 R^2/2 with the same M, kappa, Delta, w.  Parameters (w, beta = Vb/w, tau = kappa a/w, delta = Delta/w).
Two interfaces of one model: SrcDW subclasses the submitted mqcle.models.TwoStateModel (../src, read-only, imported unchanged) for the
Strang, Schroedinger, Gauss-Hermite and projected-PBME solvers; TrajDW is the revision trajectory interface (b, V, h0 derivative tensors
to fourth order) for PF-PBME / PF-CCT.  tests/test_g13dw.py cross-checks them."""
import math, sys
from pathlib import Path
import numpy as np
PAPER = Path(__file__).resolve().parents[3]; SRC = PAPER / "src"; SCRIPTS = PAPER / "scripts"
if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))
from mqcle import models as _src_models                       # noqa: E402  (submitted package, read-only)
from .models import Model                                     # noqa: E402


class Params:
    def __init__(self, kind, M=2000.0, w=0.02, beta=1.0, tau=0.5, delta=0.25):
        if kind not in ("DW", "HO"): raise ValueError(kind)
        self.kind, self.M, self.w, self.beta, self.tau, self.delta = kind, float(M), float(w), float(beta), float(tau), float(delta)
        self.Vb = self.beta * self.w; self.a = math.sqrt(8.0 * self.Vb / (self.M * self.w ** 2))
        self.kappa = self.tau * self.w / self.a; self.Delta = self.delta * self.w

    def V(self, r, n=0):
        """n-th derivative of the scalar potential (n = 0..4; zero beyond)."""
        r = np.asarray(r, float); Vb, a, Mw2 = self.Vb, self.a, self.M * self.w ** 2
        if self.kind == "DW":
            c = [Vb * (r * r / a ** 2 - 1.0) ** 2, 4 * Vb * (r ** 3 / a ** 4 - r / a ** 2), 4 * Vb * (3 * r * r / a ** 4 - 1 / a ** 2),
                 24 * Vb * r / a ** 4, 24 * Vb / a ** 4 + 0 * r]
        else:
            c = [0.5 * Mw2 * r * r, Mw2 * r, Mw2 + 0 * r, 0 * r, 0 * r]
        return c[n] if n < 5 else 0 * r

    def R0(self):
        """Minimum of V11 = V + kappa R in R < 0 (registration B)."""
        if self.kind == "HO": return -self.kappa / (self.M * self.w ** 2)
        rr = np.roots([4 * self.Vb / self.a ** 4, 0.0, -4 * self.Vb / self.a ** 2, self.kappa])
        rr = [float(z.real) for z in rr if abs(z.imag) < 1e-12 and z.real < 0 and self.V(z.real, 2) > 0]
        if len(rr) != 1: raise ValueError(f"donor minimum not unique: {rr}")
        return rr[0]

    def w0(self): return math.sqrt(float(self.V(self.R0(), 2)) / self.M)
    def sigma_R(self): return 1.0 / math.sqrt(2.0 * self.M * self.w0())
    def sigma_P(self): return 0.5 / self.sigma_R()
    def period(self): return 2 * math.pi / self.w

    def as_dict(self):
        return {"kind": self.kind, "M": self.M, "w": self.w, "beta": self.beta, "tau": self.tau, "delta": self.delta, "Vb": self.Vb, "a": self.a,
                "kappa": self.kappa, "Delta": self.Delta, "R0": self.R0(), "P0": 0.0, "w0": self.w0(), "sigma_R": self.sigma_R(), "sigma_P": self.sigma_P()}


def params_from(cfg_model, kind):
    m = dict(cfg_model); return Params(kind, M=m["M"], w=m["w"], beta=m["beta"], tau=m["tau"], delta=m["delta"])


class SrcDW(_src_models.TwoStateModel):
    """Submitted-package interface (mqcle.models.TwoStateModel): h(R) (..., 2, 2), dh_dR (..., 1, 2, 2), V and dV."""
    nbath = 1

    def __init__(self, p):
        self.p = p; self.mass = float(p.M); self.name = f"g13dw_{p.kind.lower()}"

    def h(self, R):
        R = _src_models._atleast_bath(np.asarray(R, float)); r = R[..., 0]; out = np.zeros(r.shape + (2, 2))
        out[..., 0, 0] = self.p.kappa * r; out[..., 1, 1] = -self.p.kappa * r; out[..., 0, 1] = out[..., 1, 0] = self.p.Delta
        return out

    def dh_dR(self, R):
        R = _src_models._atleast_bath(np.asarray(R, float)); r = R[..., 0]; out = np.zeros(r.shape + (1, 2, 2))
        out[..., 0, 0, 0] = self.p.kappa; out[..., 0, 1, 1] = -self.p.kappa
        return out

    def bath_potential(self, R):
        R = _src_models._atleast_bath(np.asarray(R, float)); return self.p.V(R[..., 0], 0)

    def dbath_dR(self, R):
        R = _src_models._atleast_bath(np.asarray(R, float)); out = np.zeros_like(R); out[..., 0] = self.p.V(R[..., 0], 1); return out

    def parameters(self):
        out = super().parameters(); out.update(self.p.as_dict()); return out


def register_src(p):
    """Runtime registration in the submitted registry (no file is modified): build_model({'name': ...}) then works."""
    m = SrcDW(p); _src_models._REGISTRY[m.name] = (lambda mass=None, **kw: SrcDW(p)); return m


class TrajDW(Model):
    """Trajectory interface: b = (Delta, 0, kappa R), h0 = 0, V; derivative tensors as in models.Tully (d = 1)."""
    d = 1

    def __init__(self, p):
        self.p = p; self.M = np.array([p.M]); self.name = f"g13dw_{p.kind.lower()}"

    def derivs(self, R):
        r = R[0]; z = np.zeros_like(r); k, D = self.p.kappa, self.p.Delta
        b = [np.stack([D + z, z, k * r])] + [np.stack([z, z, (k + z) if n == 1 else z]).reshape((3,) + (1,) * n + r.shape) for n in range(1, 5)]
        V = [np.asarray(self.p.V(r, n) + z).reshape((1,) * n + r.shape) for n in range(1, 5)]
        return {"b": b, "V": V, "h0": [np.zeros((1,) * n + r.shape) for n in range(1, 5)]}

    def params(self): return self.p.as_dict()


def rhs_lean(m, x):
    """PBME characteristics for TrajDW (d = 1, h0 = 0): S' = 2 b x S, R' = P/M, P' = -V' - kappa S3; equals trajectories.rhs (tested)."""
    p = m.p; R, S = x[4], x[1:4]; f = np.zeros_like(x); kR = p.kappa * R
    f[1] = -2 * kR * S[1]; f[2] = 2 * (kR * S[0] - p.Delta * S[2]); f[3] = 2 * p.Delta * S[1]; f[4] = x[5] / p.M; f[5] = -p.V(R, 1) - p.kappa * S[2]
    return f


def bhat(p, R, n=0):
    """n-th R-derivative (n = 0..3) of the unit vector components (bx, bz) of b = (Delta, 0, kappa R); sympy-exact (registered lazily)."""
    key = (p.kappa, p.Delta)
    if key not in _BH:
        import sympy as sp
        r = sp.symbols("R", real=True); nb = sp.sqrt(p.Delta ** 2 + (p.kappa * r) ** 2)
        _BH[key] = [[sp.lambdify(r, sp.diff(e, r, k), "numpy") for k in range(4)] for e in (p.Delta / nb, p.kappa * r / nb)]
    fx, fz = _BH[key]; R = np.asarray(R, float); one = np.ones_like(R)
    return np.asarray(fx[n](R), float) * one, np.asarray(fz[n](R), float) * one
_BH = {}


def register_bhat(p):
    """mapping.PHI factors 'g13_bx', 'g13_bz' (functions of R via Observable(..., j=-1)) for the upper adiabatic population."""
    from . import mapping
    mapping.PHI["g13_bx"] = lambda R, k: bhat(p, R, k)[0]; mapping.PHI["g13_bz"] = lambda R, k: bhat(p, R, k)[1]
