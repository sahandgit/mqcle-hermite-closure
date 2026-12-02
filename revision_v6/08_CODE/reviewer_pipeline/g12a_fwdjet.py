"""G12-A (S20261116-03, post-registered) C1/C2: Tully model in the directional interface of hgcp.g09p_cct.GModel, so the
validated G09-P forward-jet CCT (run_cct_general) can be run on long Tully trajectories.  Hand-derived directional forms
of f, Df, D2f, D3f with all b''', b'''' and V'''' terms (GModel.D2f/D3f omit them; they vanish for LVC/NL)."""
import numpy as np
def _gauss(a, R):
    """[g, g', g'', g''', g''''] of exp(-a R^2)."""
    e = np.exp(-a * R * R); aR = a * R
    return [e, -2 * aR * e, (4 * aR * aR - 2 * a) * e, (12 * a * aR - 8 * aR ** 3) * e, (16 * aR ** 4 - 48 * a * aR * aR + 12 * a * a) * e]
def _cross(a, b): return np.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
class TullyG:
    """y = (s0, S1, S2, S3, R, P); traceless partition (h0 = 0); V_b = (E0 - A e^{-BR^2})/2, b = (C e^{-DR^2}, 0, (A e^{-BR^2} - E0)/2)."""
    def __init__(self, A=0.10, B=0.28, C=0.015, D=0.06, E0=0.05, M=2000.0):
        self.A, self.Bp, self.C, self.Dp, self.E0, self.M = A, B, C, D, E0, M
    def bV(self, R):
        """b^(n), V^(n) for n = 0..4; cached on the values of R (the same R reaches every call within one RK stage)."""
        R = np.asarray(R, float); key = (R.size, R.tobytes())
        if getattr(self, "_key", None) != key:
            Rf = R.reshape(-1); gB, gD = _gauss(self.Bp, Rf), _gauss(self.Dp, Rf); z = np.zeros(Rf.shape)
            self._b = [np.stack([self.C * gD[n], z, 0.5 * self.A * gB[n] - (0.5 * self.E0 if n == 0 else 0.0)]) for n in range(5)]
            self._V = [0.5 * (self.E0 - self.A * gB[0])] + [-0.5 * self.A * gB[n] for n in range(1, 5)]; self._key = key
        return [b.reshape((3,) + R.shape) for b in self._b], [V.reshape(R.shape) for V in self._V]
    def f(self, y):
        b, V = self.bV(y[4]); S = y[1:4]; out = np.zeros(y.shape)
        out[1:4] = 2 * _cross(b[0], S); out[4] = y[5] / self.M; out[5] = -V[1] - _dot(b[1], S)
        return out
    def Df(self, y, u):
        b, V = self.bV(y[4]); S = y[1:4]; out = np.zeros(np.broadcast_shapes(y.shape, u.shape))
        out[1:4] = 2 * _cross(b[0], u[1:4]) + 2 * u[4] * _cross(b[1], S); out[4] = u[5] / self.M
        out[5] = -(V[2] + _dot(b[2], S)) * u[4] - _dot(b[1], u[1:4])
        return out
    def D2f(self, y, u, v):
        b, V = self.bV(y[4]); S = y[1:4]; out = np.zeros(np.broadcast_shapes(y.shape, u.shape, v.shape))
        m = u[4] * v[1:4] + v[4] * u[1:4]; uv = u[4] * v[4]
        out[1:4] = 2 * _cross(b[1], m) + 2 * uv * _cross(b[2], S); out[5] = -(V[3] + _dot(b[3], S)) * uv - _dot(b[2], m)
        return out
    def D3f(self, y, u, v, w):
        b, V = self.bV(y[4]); S = y[1:4]; out = np.zeros(np.broadcast_shapes(y.shape, u.shape, v.shape, w.shape))
        m = u[4] * v[4] * w[1:4] + u[4] * w[4] * v[1:4] + v[4] * w[4] * u[1:4]; uvw = u[4] * v[4] * w[4]
        out[1:4] = 2 * _cross(b[2], m) + 2 * uvw * _cross(b[3], S); out[5] = -(V[4] + _dot(b[4], S)) * uvw - _dot(b[3], m)
        return out
    def mu(self, R):
        b, _ = self.bV(R); return np.stack([np.zeros(np.shape(R)), b[1][0], b[1][1], b[1][2]])
    def Q(self, y):
        from hgcp.g09p_cct import GAM
        return np.einsum("cabe,c...,e...->ab...", GAM, self.mu(y[4]), y[0:4])
    def tau(self, y): return 4 * self.mu(y[4])
def check_adapter(n=1000, seed=7):
    """C1: directional forms vs the sympy-verified pipeline tensors (trajectories.derivatives) at random points/directions."""
    from .models import Tully
    from .trajectories import rhs, derivatives
    g = np.random.default_rng(seed); m, G = Tully(), TullyG()
    y = np.vstack([g.uniform(0, 4, n), g.normal(0, 1, (3, n)), g.uniform(-7, 7, n), g.normal(30, 10, n)])
    u, v, w = (g.normal(0, 1, (6, n)) for _ in range(3)); Df, D2, D3 = derivatives(m, y)
    pairs = {"f": (G.f(y), rhs(m, y)), "Df": (G.Df(y, u), np.einsum("mib,ib->mb", Df, u)),
             "D2f": (G.D2f(y, u, v), np.einsum("mijb,ib,jb->mb", D2, u, v)), "D3f": (G.D3f(y, u, v, w), np.einsum("mijkb,ib,jb,kb->mb", D3, u, v, w))}
    return {k: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)) for k, (a, b) in pairs.items()}
