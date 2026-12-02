r"""G09 end-to-end continuum certificate for rank truncation acting on a discontinuous DG state.

Torus Omega = [x0, x0+Lx) x [y0, y0+Ly), orthonormal Fourier modes e_k = e^{i k.P}/sqrt(|Omega|).
For any v in L^2 (no H^1 assumption), Parseval and the per-mode bounds ||U_F(k) - U_{F1}(k)|| <= min(2, tau|Dk|):
  ||(E_F - E_{F1}) v||^2 <= sum_{|k|_inf <= K} min(4, tau^2 |D k|^2) |v_k|^2 + 4 (||v||^2 - sum_{|k|_inf <= K} |v_k|^2).
The DG Fourier coefficients are exact: int_cell psi_a e^{-i k x} dx in closed form (spherical Bessel).
Floating point: the tail is max(diff, 0) + allowance, allowance = 1e-12 ||v||^2 + 2 n u (||v||^2 + S_K)
(summation bound plus special-function accuracy; an allowance, not interval arithmetic).
"""
from __future__ import annotations

import numpy as np

from .reference import _E_factor


def dg_fourier(space, U, K):
    """Exact Fourier coefficients (4, nk, nk) of the DG field for |k_x|, |k_y| <= K (orthonormal modes)."""
    x0, x1, y0, y1 = space.mesh.box
    Lx, Ly = x1 - x0, y1 - y0
    kx = 2 * np.pi / Lx * np.arange(-int(K * Lx / (2 * np.pi)), int(K * Lx / (2 * np.pi)) + 1)
    ky = 2 * np.pi / Ly * np.arange(-int(K * Ly / (2 * np.pi)), int(K * Ly / (2 * np.pi)) + 1)
    g = space.geo
    V = np.zeros((4, kx.size, ky.size), complex)
    for k in range(space.ncell):
        p = int(space.p[k])
        Ex = _E_factor(-kx, g["xc"][k], g["hx"][k], 0.0, p)      # int psi_a e^{-i kx x}
        Ey = _E_factor(-ky, g["yc"][k], g["hy"][k], 0.0, p)
        C = U[:, space.dofs(k)].reshape(4, p + 1, p + 1)
        V += np.einsum("xa,cab,yb->cxy", Ex, C, Ey, optimize=True)
    return V / np.sqrt(Lx * Ly), kx, ky


def rank_truncation_bound(space, U, D, tau, K):
    """Certified (up to the stated floating-point allowance) bound on ||(E_F - E_{F1}) v||, D = F - F1."""
    V, kx, ky = dg_fourier(space, U, K)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    Dk = np.sqrt(np.sum((D[:, 0][:, None, None] * KX + D[:, 1][:, None, None] * KY) ** 2, axis=0))
    w = np.sum(np.abs(V) ** 2, axis=0)
    SK = float(w.sum())
    nv2 = float(np.sum(U ** 2))
    n = U.size + w.size
    allowance = 1e-12 * nv2 + 2 * n * np.finfo(float).eps * (nv2 + SK)
    tail = max(nv2 - SK, 0.0) + allowance
    low = float(np.sum(np.minimum(4.0, (tau * Dk) ** 2) * w))
    return {"bound": float(np.sqrt(low + 4 * tail)), "low_part": float(np.sqrt(low)), "tail_energy": tail,
            "captured_fraction": SK / nv2, "modes": int(w.size), "allowance": allowance}
