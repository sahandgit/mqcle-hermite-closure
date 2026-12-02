r"""Exact continuum frozen-force evolution and its L2 projection onto a DG space.

Fourier convention u_hat(k) = int exp(-i k.P) u(P) dP (numpy FFT sign), so
d_P -> i k and  d_t u_hat = i (a I + A(q)) u_hat,  a = k . grad V_b,  q = F k,
A = [[0, q^T], [q, 0]],  A^3 = |q|^2 A.  The exact multiplier is

    U = e^{i tau a} [ I + i S A + C A^2 ],  S = sin(tau|q|)/|q|,  C = (cos(tau|q|)-1)/|q|^2,

with the analytic limits S -> tau, C -> -tau^2/2 at q = 0.

Reference field.  Initial data sampled on a periodic grid x0 + n dx are replaced by
their trigonometric interpolant (Nyquist mode removed); the multiplier is then
exact for every retained mode.  The L2 projection of a trigonometric polynomial
onto a DG leaf is evaluated in closed form with
    int_{-1}^{1} P_a(xi) e^{i w xi} dxi = 2 i^a j_a(w),
separably in P_x and P_y, so the projection has no quadrature error.
"""
from __future__ import annotations

import numpy as np
from scipy.special import spherical_jn

__all__ = ["exact_force_fourier", "project_trig_poly", "trig_grid"]


def trig_grid(box, N):
    x0, x1, y0, y1 = box
    dx = (x1 - x0) / N
    dy = (y1 - y0) / N
    if abs(dx - dy) > 1e-14 * max(dx, dy):
        raise ValueError("square grid spacing expected")
    xs = x0 + dx * np.arange(N)
    ys = y0 + dy * np.arange(N)
    kx = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(N, d=dy)
    return xs, ys, kx, ky, dx


def exact_force_fourier(Uhat: np.ndarray, kx, ky, F, scalar_gradient, tau) -> np.ndarray:
    """Apply the exact frozen-force multiplier to Fourier data Uhat of shape (4, Nx, Ny)."""
    F = np.asarray(F, float)
    s = np.zeros(2) if scalar_gradient is None else np.asarray(scalar_gradient, float)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    q = F[:, 0][:, None, None] * KX[None] + F[:, 1][:, None, None] * KY[None]   # (3,Nx,Ny)
    qn = np.sqrt(np.sum(q * q, axis=0))
    S = tau * np.sinc(tau * qn / np.pi)                       # sin(tau q)/q
    C = -0.5 * tau * tau * np.sinc(tau * qn / (2 * np.pi)) ** 2   # (cos(tau q)-1)/q^2
    a = s[0] * KX + s[1] * KY
    u0, ue = Uhat[0], Uhat[1:]
    Au0 = np.sum(q * ue, axis=0)              # (A u)_0 = q . u_e
    Aue = q * u0[None]                        # (A u)_e = q u_0
    A2u0 = qn ** 2 * u0
    A2ue = q * Au0[None]
    out = np.empty_like(Uhat, dtype=complex)
    out[0] = Uhat[0] + 1j * S * Au0 + C * A2u0
    out[1:] = ue + 1j * S[None] * Aue + C[None] * A2ue
    return np.exp(1j * tau * a)[None] * out


def _E_factor(kappa, c, h, x0, p):
    """E[k,a] = int_cell psi_a(P) e^{i kappa_k (P - x0)} dP, shape (Nk, p+1)."""
    w = 0.5 * kappa * h
    a = np.arange(p + 1)
    jn = np.stack([spherical_jn(n, w) for n in a], axis=1)
    return (np.exp(1j * kappa * (c - x0))[:, None] * np.sqrt(h * (2 * a + 1))[None, :]
            * (1j ** a)[None, :] * jn)


def project_trig_poly(space, Uhat: np.ndarray, box, N, drop_below: float = 1e-20
                      ) -> tuple[np.ndarray, float]:
    """Project the trigonometric interpolant with FFT coefficients Uhat (ncomp,N,N) onto space.

    Wavenumber rows/columns whose largest |coefficient| (over all components and
    the other axis) is below drop_below * max|Uhat| are skipped; the omitted part
    has L2 norm below sqrt(N^2) * drop_below relative, i.e. negligible.
    Returns (coeffs of shape (ncomp, ndof), max imaginary residue).
    """
    xs, ys, kx, ky, dx = trig_grid(box, N)
    keep = np.ones(N, bool)
    keep[N // 2] = False                       # remove Nyquist (even N)
    A = np.abs(Uhat)
    amax = A.max() if A.size else 0.0
    keepx = keep & (A.max(axis=(0, 2)) > drop_below * amax)
    keepy = keep & (A.max(axis=(0, 1)) > drop_below * amax)
    kxk, kyk = kx[keepx], ky[keepy]
    U = Uhat[:, keepx][:, :, keepy] / (N * N)
    g = space.geo
    ncomp = U.shape[0]
    out = np.zeros((ncomp, space.ndof))
    imag = 0.0
    cacheY = {}
    for k in range(space.ncell):
        p = int(space.p[k])
        keyY = (g["yc"][k], g["hy"][k], p)
        if keyY not in cacheY:
            Ey = _E_factor(kyk, g["yc"][k], g["hy"][k], ys[0], p)
            cacheY[keyY] = np.einsum("cxy,yb->cxb", U, Ey, optimize=True)   # (ncomp, Nx, p+1)
        V = cacheY[keyY]
        Ex = _E_factor(kxk, g["xc"][k], g["hx"][k], xs[0], p)
        C = np.einsum("xa,cxb->cab", Ex, V, optimize=True)
        imag = max(imag, float(np.abs(C.imag).max()))
        out[:, space.dofs(k)] = C.real.reshape(ncomp, -1)
    return out, imag
