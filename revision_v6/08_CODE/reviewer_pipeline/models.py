"""Two-level models  H = sum_j P_j^2/2M_j + V_b(R) + h(R),  h = h0(R) I + b(R).sigma, with derivatives to fourth order
(the D^3 f term of the third-order sensitivities needs 4th derivatives of V_b, h0 and b).
derivs(R) with R of shape (d, B) returns b[n] (3, d^n.., B), V[n-1] and h0[n-1] (d^n.., B) for n = 1..4."""
import numpy as np
def _g(a, R, n):
    """n-th derivative of exp(-a R^2)."""
    e = np.exp(-a * R * R)
    return [e, -2 * a * R * e, (4 * a * a * R * R - 2 * a) * e, (-8 * a ** 3 * R ** 3 + 12 * a * a * R) * e,
            (16 * a ** 4 * R ** 4 - 48 * a ** 3 * R * R + 12 * a * a) * e][n]
def _r(x, n): return x.reshape((1,) * n + x.shape) if x.ndim == 1 else x
class Model:
    d, name = 1, "model"
    def params(self): return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in vars(self).items() if not k.startswith("_")}
class Tully(Model):
    """Tully dual avoided crossing, traceless convention: V_b = (E0 - A e^{-BR^2})/2, h0 = 0,
    b = (C e^{-DR^2}, 0, (A e^{-BR^2} - E0)/2)."""
    name = "tully_dac_traceless"
    def __init__(self, A=0.10, B=0.28, C=0.015, D=0.06, E0=0.05, M=2000.0):
        self.A, self.B, self.C, self.D, self.E0, self.M = A, B, C, D, E0, np.array([M]); self.d = 1
    def derivs(self, R):
        r = R[0]; z = np.zeros_like(r); b = []
        for n in range(5):
            bz = 0.5 * self.A * _g(self.B, r, n) - (0.5 * self.E0 if n == 0 else 0.0)
            b.append(np.stack([self.C * _g(self.D, r, n), z, bz]).reshape((3,) + (1,) * n + r.shape))
        V = [(-0.5 * self.A * _g(self.B, r, n)).reshape((1,) * n + r.shape) for n in range(1, 5)]
        return {"b": b, "V": V, "h0": [np.zeros((1,) * n + r.shape) for n in range(1, 5)]}
    def potential(self, R):
        r = R[0]; return 0.5 * (self.E0 - self.A * np.exp(-self.B * r * r))
class Vibronic(Model):
    """G09-O/P test models: b = (Delta, 0, gR + eps + al R^2), h0 = h0p R, V = M w^2 R^2/2 + Vlin R + be R^4."""
    def __init__(self, kind, c1=0.3, g=0.6, eps=0.2, Delta=0.4, M=1.0, w=1.0, al=0.05, be=0.01):
        self.name, self.d, self.M = f"vibronic_{kind}", 1, np.array([M]); self.g, self.eps, self.De, self.w = g, eps, Delta, w
        self.al, self.be = (al, be) if kind == "NL" else (0.0, 0.0)
        self.h0p, self.Vlin = (c1, 0.0) if kind == "A" else ((0.0, c1) if kind == "B" else (0.0, 0.0))
    def derivs(self, R):
        r = R[0]; z = np.zeros_like(r); o = np.ones_like(r); M = self.M[0]
        bz = [self.g * r + self.eps + self.al * r * r, self.g + 2 * self.al * r, 2 * self.al * o, z, z]
        b = [np.stack([self.De * o if n == 0 else z, z, bz[n]]).reshape((3,) + (1,) * n + r.shape) for n in range(5)]
        V = [M * self.w ** 2 * r + self.Vlin + 4 * self.be * r ** 3, M * self.w ** 2 + 12 * self.be * r * r, 24 * self.be * r, 24 * self.be * o]
        h = [self.h0p * o, z, z, z]
        return {"b": b, "V": [v.reshape((1,) * (n + 1) + r.shape) for n, v in enumerate(V)], "h0": [v.reshape((1,) * (n + 1) + r.shape) for n, v in enumerate(h)]}
class AnharmonicCI(Model):
    """2-D anharmonic conical intersection (stage 5 only): h = kappa Rx sigma_z + lambda Ry sigma_x,
    V_b = M w^2 (Rx^2 + Ry^2)/2 + eta (Rx^4 + Ry^4)."""
    name = "anharmonic_ci"
    def __init__(self, kappa, lam, eta, M, w):
        self.kappa, self.lam, self.eta, self.w, self.M, self.d = kappa, lam, eta, w, np.array([M, M]), 2
    def derivs(self, R):
        Bs = R.shape[1:]; z = np.zeros(Bs); M = self.M[0]
        b0 = np.stack([self.lam * R[1], z, self.kappa * R[0]])
        b1 = np.zeros((3, 2) + Bs); b1[2, 0] = self.kappa; b1[0, 1] = self.lam
        b = [b0, b1] + [np.zeros((3,) + (2,) * n + Bs) for n in (2, 3, 4)]
        V = [np.zeros((2,) * n + Bs) for n in (1, 2, 3, 4)]
        for j in range(2):
            V[0][j] = M * self.w ** 2 * R[j] + 4 * self.eta * R[j] ** 3; V[1][j, j] = M * self.w ** 2 + 12 * self.eta * R[j] ** 2
            V[2][j, j, j] = 24 * self.eta * R[j]; V[3][j, j, j, j] = 24 * self.eta
        return {"b": b, "V": V, "h0": [np.zeros((2,) * n + Bs) for n in (1, 2, 3, 4)]}
