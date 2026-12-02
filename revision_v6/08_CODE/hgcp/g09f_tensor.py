r"""G09-F prototype: anisotropic tensor-product periodic DG spaces (standalone; G06/G07 untouched).

Space (Nx, Ny, px, py): uniform periodic cells hx x hy, orthonormal tensor Legendre basis, M = I.
Central-flux 1D matrix (same as G06 dg.py on uniform meshes):
  S_KK = (2/h)[-Dref + (r r^T - l l^T)/2],  S_{K,K+1} = (1/h) r l^T,  S_{K+1,K} = -(1/h) l r^T  (periodic),
so S_x = D_x (x) I_y, S_y = I_x (x) D_y and L = sum_j G_j (x) S_j is skew.
Nested injections: subdivision via two-scale matrices, enrichment by zero padding; J^T J = I.
Residual decomposition (V0 c Va c V*, P = J J^T orthogonal): r* = (I - P0) L* J0 v,
  r* = (Pa - P0) r* + (I - Pa) r*, and the two pieces lie in Va (-) V0 and V* (-) Va, hence
  ||r*||^2 = g_a^2 + r_a^2 (Pythagoras).  r* = D_h v with D_h = L* J0 - J0 L0 (Galerkin L0 = J0^T L* J0).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import legendre as lg
from .dg import reference_symbol_norm, pauli_force_matrices


def d1(N, p, h):
    Dr = lg.derivative_matrix(p)
    l, r = lg.edge_values(p)
    S = sp.lil_matrix((N * (p + 1), N * (p + 1)))
    blk = (2.0 / h) * (-Dr + 0.5 * (np.outer(r, r) - np.outer(l, l)))
    up, lo = (1.0 / h) * np.outer(r, l), -(1.0 / h) * np.outer(l, r)
    for K in range(N):
        i, j = K * (p + 1), ((K + 1) % N) * (p + 1)
        S[i:i + p + 1, i:i + p + 1] = blk
        S[i:i + p + 1, j:j + p + 1] += up
        S[j:j + p + 1, i:i + p + 1] += lo
    return S.tocsr()


def inj1(N, p, Nf, pf):
    """1D isometric injection (N, p) -> (Nf, pf), Nf in {N, 2N}, pf >= p."""
    if Nf == N:
        E = np.zeros((pf + 1, p + 1)); E[: p + 1, : p + 1] = np.eye(p + 1)
        return sp.kron(sp.eye(N), E).tocsr()
    HL, HR = lg.two_scale(p)
    E = np.zeros((pf + 1, p + 1)); E[: p + 1, : p + 1] = np.eye(p + 1)
    B = sp.lil_matrix((Nf * (pf + 1), N * (p + 1)))
    for K in range(N):
        B[(2 * K) * (pf + 1):(2 * K + 1) * (pf + 1), K * (p + 1):(K + 1) * (p + 1)] = E @ HL.T
        B[(2 * K + 1) * (pf + 1):(2 * K + 2) * (pf + 1), K * (p + 1):(K + 1) * (p + 1)] = E @ HR.T
    return B.tocsr()


class TSpace:
    def __init__(self, L, Nx, Ny, px, py):
        self.L, self.Nx, self.Ny, self.px, self.py = L, Nx, Ny, px, py
        self.hx, self.hy = L / Nx, L / Ny
        self.nx, self.ny = Nx * (px + 1), Ny * (py + 1)
        self.n = self.nx * self.ny
        self.S = [sp.kron(d1(Nx, px, self.hx), sp.eye(self.ny)).tocsr(), sp.kron(sp.eye(self.nx), d1(Ny, py, self.hy)).tocsr()]

    def op(self, G):
        return sum(sp.kron(sp.csr_matrix(Gj), Sj) for Gj, Sj in zip(G, self.S)).tocsr()

    def lam(self, F, a):
        """Certified ||L|| bound (G06 Cor. 3 with direction-dependent degrees)."""
        sig = np.array([2 * reference_symbol_norm(self.px) / self.hx, 2 * reference_symbol_norm(self.py) / self.hy])
        gam, W = np.linalg.eigh(np.asarray(F).T @ np.asarray(F))
        return float(np.abs(a) @ sig + np.sqrt(np.sum(np.clip(gam, 0, None) * (np.abs(W).T @ sig) ** 2)))

    def inj_to(self, o):
        return sp.kron(sp.eye(4), sp.kron(inj1(self.Nx, self.px, o.Nx, o.px), inj1(self.Ny, self.py, o.Ny, o.py))).tocsr()

    def project_trig(self, Uhat, N, x0):
        """Exact L2 projection of a trigonometric polynomial (numpy FFT layout, Nyquist removed) onto the space."""
        from .reference import _E_factor
        k = 2 * np.pi * np.fft.fftfreq(N, d=self.L / N)
        keep = np.ones(N, bool); keep[N // 2] = False
        U = Uhat[:, keep][:, :, keep] / (N * N)
        out = np.zeros((4, self.nx, self.ny))
        Ex = np.concatenate([_E_factor(k[keep], x0 + (K + .5) * self.hx, self.hx, x0, self.px) for K in range(self.Nx)], 1)
        Ey = np.concatenate([_E_factor(k[keep], x0 + (K + .5) * self.hy, self.hy, x0, self.py) for K in range(self.Ny)], 1)
        out = np.einsum("xa,cxy,yb->cab", Ex, U, Ey, optimize=True)
        return out.real.reshape(4, -1).ravel()


def force_G(F, a):
    return pauli_force_matrices(np.asarray(F, float), np.asarray(a, float))
