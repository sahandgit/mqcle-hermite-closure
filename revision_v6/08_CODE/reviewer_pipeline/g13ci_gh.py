"""G13-2D-CI Gauss-Hermite coefficient propagation on the 4-D grid (registration D.3).
  dC/dt = L_H C = -(Px/M) D_x C - (Py/M) D_y C + R(x, y) C + G_x(x, y) D_Px C + G_y(x, y) D_Py C,
the two-coordinate form of Eq. (L-H) of the submitted mqcle.hermite.propagator.  The mode algebra is the submitted one, unchanged:
active_modes (K = 2, even parity: 11 modes for two states), rotation_matrix of the full real Hamiltonian, and force_matrix called once per
bath coordinate with (d_j V_b, d_j H_real) exactly as its docstring prescribes ("the caller supplies one pair per bath coordinate"); the
physical frame B and its weighted pseudoinverse read out rho.  State: real, mode-major (M, nx, ny, nPx, nPy).  Spectral derivatives use
real FFTs with the Nyquist mode zeroed (the submitted spectral_derivative convention).  Integrators: the classical RK4 tableau of the
submitted rk4_real / propagate_rk4 (four live registers) or the submitted Krylov-Arnoldi exponential (krylov_arnoldi_real) through
apply(x, out)."""
import numpy as np
import scipy.fft as sf
from .g13ci_model import Src2D
from .g13ci_qcle import wigner_gaussian
from .g13ci_qm import right_spectral


def _khalf(n, d):
    k = 2 * np.pi * np.fft.rfftfreq(n, d=d)
    if n % 2 == 0: k[-1] = 0.0
    return k


def _deriv(a, axis, kh, w):
    f = sf.rfft(a, axis=axis, workers=w); s = [1] * a.ndim; s[axis] = -1; f *= (1j * kh).reshape(s)
    return sf.irfft(f, n=a.shape[axis], axis=axis, workers=w)


def _blocks(mat, shape):
    from mqcle.hermite.operator import sparse_blocks
    out = []
    for m, n, c in sparse_blocks(mat):
        c = np.asarray(c)
        if np.max(np.abs(np.imag(c))) > 1e-14 * max(1.0, float(np.max(np.abs(c)))): raise RuntimeError("complex generator block: real kernel invalid")
        out.append((int(m), int(n), np.ascontiguousarray(np.real(c)).reshape(shape)))
    return out


class GH4D:
    def __init__(self, p, g, K=2, parity="even", workers=1):
        from mqcle.hermite.operator import (active_modes, hermite_T_matrices, rotation_basis_matrices, rotation_matrix, force_matrix,
                                            real_hamiltonian, d_real_hamiltonian_dR)
        from mqcle.hermite.frame import physical_frame_matrix, hermite_metric, weighted_pseudoinverse
        self.p, self.g, self.w = p, g, int(workers); self.modes = active_modes(2, K, parity=parity); self.M = len(self.modes)
        m = Src2D(p); nx, ny, nPx, nPy = g.shape
        XY = np.stack(np.meshgrid(g.x, g.y, indexing="ij"), -1).reshape(-1, 2); h, dh, dvb = m.h(XY), m.dh_dR(XY), m.dbath_dR(XY)
        Tm = hermite_T_matrices(self.modes)
        R = rotation_matrix(real_hamiltonian(h), 1.0, self.modes, N_ij=rotation_basis_matrices(self.modes))
        Gx = force_matrix(dvb[:, 0], d_real_hamiltonian_dR(dh[:, 0]), Tm, self.modes)
        Gy = force_matrix(dvb[:, 1], d_real_hamiltonian_dR(dh[:, 1]), Tm, self.modes)
        self.Rb, self.Gxb, self.Gyb = (_blocks(A, (nx, ny)) for A in (R, Gx, Gy))
        self.B = physical_frame_matrix(2, self.modes); self.Bp = weighted_pseudoinverse(self.B, hermite_metric(self.modes))
        self.kxh, self.kyh, self.kPxh, self.kPyh = _khalf(nx, g.dx), _khalf(ny, g.dy), _khalf(nPx, g.dPx), _khalf(nPy, g.dPy)
        self.sx = (-g.Px / p.M)[None, None, :, None]; self.sy = (-g.Py / p.M)[None, None, None, :]

    @property
    def state_bytes(self): return self.M * int(np.prod(self.g.shape)) * 8

    def initial(self):
        """C0 = B vec(rho_W(0)), rho_W(0) = diag(W_x W_y, 0) (real)."""
        g, p = self.g, self.p
        W = wigner_gaussian(g.bcast(0, g.x), g.bcast(2, g.Px), p.x0, p.Px0, p.sig_x) * wigner_gaussian(g.bcast(1, g.y), g.bcast(3, g.Py), p.y0, 0.0, p.sig_y)
        col = self.B[:, 0]
        if np.max(np.abs(col.imag)) > 0: raise RuntimeError("complex initial coefficients")
        C = np.zeros((self.M,) + g.shape)
        for m in range(self.M):
            if col[m].real != 0: C[m] = col[m].real * W
        return C

    def apply(self, C, out=None):
        """out = L_H C (C real, mode-major); per-source-mode derivatives keep the work space to a few planes."""
        out = np.empty_like(C) if out is None else out; w = self.w
        for n in range(self.M):
            np.multiply(_deriv(C[n], 0, self.kxh, w), self.sx, out=out[n]); out[n] += self.sy * _deriv(C[n], 1, self.kyh, w)
        for m, n, c in self.Rb: out[m] += c[:, :, None, None] * C[n]
        for blocks, ax, kh in ((self.Gxb, 2, self.kPxh), (self.Gyb, 3, self.kPyh)):
            for n in sorted({b[1] for b in blocks}):
                dP = _deriv(C[n], ax, kh, w)
                for m, n2, c in blocks:
                    if n2 == n: out[m] += c[:, :, None, None] * dP
        return out

    rhs = apply

    def spectral_radius_bound(self):
        """Upper bound of |L_H| (anti-symmetric streaming + local blocks): sum of the axis maxima (for the RK4 step)."""
        g = self.g; s = np.max(np.abs(g.Px)) / self.p.M * np.max(self.kxh) + np.max(np.abs(g.Py)) / self.p.M * np.max(self.kyh)
        nb = lambda blocks: max(float(np.sum([np.max(np.abs(c)) for (m, n, c) in blocks if m == r] or [0.0])) for r in range(self.M))
        return s + nb(self.Gxb) * np.max(self.kPxh) + nb(self.Gyb) * np.max(self.kPyh) + nb(self.Rb)

    def rk4(self, C, dt, n_steps, regs=None):
        """Classical RK4 (submitted tableau, accumulation order (((k1 + 2k2) + 2k3) + k4) dt/6 added last); C updated in place."""
        acc, stage, k = regs if regs is not None else (np.empty_like(C), np.empty_like(C), np.empty_like(C))
        for _ in range(n_steps):
            self.apply(C, out=k); np.copyto(acc, k); np.multiply(k, 0.5 * dt, out=stage); stage += C
            self.apply(stage, out=k); acc += 2 * k; np.multiply(k, 0.5 * dt, out=stage); stage += C
            self.apply(stage, out=k); acc += 2 * k; np.multiply(k, dt, out=stage); stage += C
            self.apply(stage, out=k); acc += k; acc *= dt / 6.0; C += acc
        return C

    def observables(self, C):
        """Physical read-out rho_k = sum_m Bp[k, m] C[m]: integrals of C against the observable weights, then contracted."""
        g, p = self.g, self.p; dV = g.dV; X, Y, PY = g.bcast(0, g.x), g.bcast(1, g.y), g.bcast(3, g.Py); bxh, bzh = p.bhat(X, Y)
        wts = {"1": None, "y": Y, "Ey": PY ** 2 / (2 * p.M) + 0.5 * p.M * p.wy ** 2 * Y ** 2, "bx": bxh, "bz": bzh, "x": X}
        I = {k: np.array([float(np.sum(C[m] if w_ is None else w_ * C[m])) * dV for m in range(self.M)]) for k, w_ in wts.items()}
        rho = {k: self.Bp @ v for k, v in I.items()}                          # (4,) complex: 00, 01, 10, 11
        tr = lambda r: (r[0] + r[3]).real
        mx = np.array([np.sum(C[m], axis=(1, 2, 3)) for m in range(self.M)]) * g.dy * g.dPx * g.dPy; mtr = np.real((self.Bp[0] + self.Bp[3]) @ mx)
        trd = np.real(np.tensordot(self.Bp[0] + self.Bp[3], C, axes=(0, 0))); a = np.abs(trd)
        o = {"trace": tr(rho["1"]), "p1": rho["1"][0].real, "p2": rho["1"][3].real, "re": rho["1"][1].real, "im": rho["1"][1].imag,
             "up": 0.5 * tr(rho["1"]) + 0.5 * float(np.real(rho["bx"][1] + rho["bx"][2] + rho["bz"][0] - rho["bz"][3])),
             "right": right_spectral(mtr, g.x, g.dx), "x": tr(rho["x"]), "y": tr(rho["y"]), "y1": rho["y"][0].real, "y2": rho["y"][3].real,
             "Ey": tr(rho["Ey"]), "herm": float(abs(rho["1"][1] - np.conj(rho["1"][2])))}
        for i, k in enumerate(("bx", "by", "bPx", "bPy")):
            o[k] = float((np.sum(np.take(a, 0, axis=i)) + np.sum(np.take(a, -1, axis=i))) * dV)
        return o
