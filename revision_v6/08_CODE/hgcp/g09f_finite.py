r"""G09-F-C7 helpers: dense Chebyshev output, operator counters, continuum Fourier evolution of DG fields,
Legendre-tail reconstruction (standalone; G06-G09 modules are imported read-only, never modified).

Dense output.  With X = L / Lambda fixed, the Chebyshev vectors C_l = i^l T_l(-iX) v do not depend on the
time; only the coefficients a_l(z) = 2 J_l(z) (a_0 = J_0) do.  One recurrence of degree m therefore yields
e^{s L} v for every s with z = s Lambda, at m extra vector updates per extra s and no extra operator
application.  The certified tail of each output is bessel_tail(z, m), evaluated per z by the caller.

Continuum evolution of a DG field f (piecewise polynomial on a uniform tensor mesh of the torus):
    f(x) = |T|^{-1} sum_n f^(n) e^{i kappa_n (x - x0)},  f^(n) = int_T f e^{-i kappa_n (x - x0)} dx  (exact per cell),
E(tau) acts by the exact multiplier of hgcp.reference, and the L2 projection of each mode onto a uniform DG
mesh is exact (spherical Bessel closed form).  The only approximation is truncation |n_x|, |n_y| <= K; f^ is
O(1/|n|) per direction for discontinuous f, so results are reported for several K.

Legendre tails.  Per cell and component, directional modal energies E_x(a) = sum_b c_ab^2, E_y(b) = sum_a c_ab^2
are fitted by a geometric law on parity-paired energies; the extrapolated tail beyond the cell degree is an
empirical estimate of the missing fine-scale energy (no reliability guarantee).
"""
from __future__ import annotations

import numpy as np

from .chebyshev import cheb_coefficients
from .reference import _E_factor, exact_force_fourier

__all__ = ["Counter", "cheb_dense", "tensor_layout", "to_tensor", "from_tensor", "continuum_project",
           "legendre_tails"]


class Counter:
    """Counts applications of a linear operator (CSR matrix or matrix-free object with @)."""

    def __init__(self, op, cols_per_call=1):
        self.op, self.n, self.shape = op, 0, op.shape

    def __matmul__(self, v):
        self.n += 1 if np.ndim(v) == 1 else np.shape(v)[1]
        return self.op @ v


def cheb_dense(apply_X, v, z_list, m):
    """[W_m(z) v for z in z_list] from one Chebyshev-Bessel recurrence of degree m (z = s * Lambda)."""
    A = [cheb_coefficients(z, m) for z in z_list]
    c_prev = np.array(v, dtype=float, copy=True)
    outs = [a[0] * c_prev for a in A]
    if m == 0:
        return outs
    c_cur = apply_X(c_prev)
    for o, a in zip(outs, A):
        o += a[1] * c_cur
    for l in range(2, m + 1):
        c_next = 2.0 * apply_X(c_cur) + c_prev
        for o, a in zip(outs, A):
            o += a[l] * c_next
        c_prev, c_cur = c_cur, c_next
    return outs


def tensor_layout(mesh):
    """(Nx, Ny, px, py) if mesh is a uniform tensor mesh in AMesh.uniform cell order; raises otherwise."""
    px, py = int(mesh.px[0]), int(mesh.py[0])
    wx, wy = int(mesh.ix1[0] - mesh.ix0[0]), int(mesh.iy1[0] - mesh.iy0[0])
    Nx, Ny = mesh.NX // wx, mesh.NY // wy
    i, j = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing="ij")
    ok = (mesh.ncell == Nx * Ny and (mesh.px == px).all() and (mesh.py == py).all()
          and np.array_equal(mesh.ix0, i.ravel() * wx) and np.array_equal(mesh.iy0, j.ravel() * wy)
          and np.array_equal(mesh.ix1 - mesh.ix0, np.full(mesh.ncell, wx)) and np.array_equal(mesh.iy1 - mesh.iy0, np.full(mesh.ncell, wy)))
    if not ok:
        raise ValueError("not a uniform tensor mesh in AMesh.uniform order")
    return Nx, Ny, px, py


def to_tensor(mesh, coeffs):
    Nx, Ny, px, py = tensor_layout(mesh)
    c = np.asarray(coeffs).reshape(-1, Nx, Ny, px + 1, py + 1)
    return c.transpose(0, 1, 3, 2, 4).reshape(c.shape[0], Nx * (px + 1), Ny * (py + 1))


def from_tensor(mesh, T):
    Nx, Ny, px, py = tensor_layout(mesh)
    c = np.asarray(T).reshape(-1, Nx, px + 1, Ny, py + 1).transpose(0, 1, 3, 2, 4)
    return c.reshape(c.shape[0], -1)


def _phi(kappa, mesh, axis):
    """Phi[n, (i,a)] = int_{cell i} psi_a(x) e^{+i kappa_n (x - x0)} dx along one axis of a uniform tensor mesh."""
    Nx, Ny, px, py = tensor_layout(mesh)
    N, p = (Nx, px) if axis == 0 else (Ny, py)
    h = mesh.L / N
    return np.concatenate([_E_factor(kappa, mesh.x0 + (i + 0.5) * h, h, mesh.x0, p) for i in range(N)], axis=1)


def continuum_project(src, coeffs, dst, F, a, tau, K, block=128):
    """P_dst E(tau) f for the DG field f = coeffs (4, ndof) on uniform tensor mesh src; Fourier truncation |n| <= K.

    Returns (coeffs on dst (4, ndof_dst), diagnostics).  tau = 0 gives the plain L2 projection P_dst f, which is
    an exact identity when V_src c V_dst and measures the truncation error.
    """
    n = np.arange(-K, K + 1)
    kap = 2.0 * np.pi * n / src.L
    Psx, Psy = _phi(kap, src, 0), _phi(kap, src, 1)
    Pdx, Pdy = _phi(kap, dst, 0), _phi(kap, dst, 1)
    Csrc = to_tensor(src, coeffs)                                      # (4, Nsx, Nsy) real
    T = np.einsum("cij,kj->cik", Csrc, Psy.conj(), optimize=True)       # sum over (j,b): (4, Nsx, nk)
    S = np.zeros((4, Pdx.shape[1], kap.size), dtype=complex)
    for b0 in range(0, kap.size, block):
        sl = slice(b0, b0 + block)
        fh = np.einsum("ki,cil->ckl", Psx[sl].conj(), T, optimize=True)  # f^(n_x in block, all n_y)
        wh = exact_force_fourier(fh, kap[sl], kap, F, a, tau) if tau != 0.0 else fh
        S += np.einsum("ki,ckl->cil", Pdx[sl], wh, optimize=True)
    out = np.einsum("cil,lj->cij", S, Pdy, optimize=True) / (src.L * src.L)
    return from_tensor(dst, out.real), {"K": K, "max_imag": float(np.abs(out.imag).max())}


def legendre_tails(mesh, coeffs, rmax=0.9):
    """Empirical directional tail energies beyond each cell's degree (per cell, summed over components).

    Parity-paired energies P(k) = E(k) + E(k-1) for k = 1..p are fitted by log P(k) = alpha + k log r over the
    last three pairs (fewer if p < 3); r is capped at rmax.  Tail(x) = E_x-like geometric continuation
    P(p) * r / (1 - r) / 2 (pairs counted once).  Returns arrays tail_x, tail_y, rate_x, rate_y (per cell).
    """
    nc = np.asarray(coeffs).reshape(4, -1)
    tx, ty = np.zeros(mesh.ncell), np.zeros(mesh.ncell)
    rx, ry = np.zeros(mesh.ncell), np.zeros(mesh.ncell)
    for k in range(mesh.ncell):
        px, py = int(mesh.px[k]), int(mesh.py[k])
        c = nc[:, mesh.offsets[k]:mesh.offsets[k + 1]].reshape(4, px + 1, py + 1)
        for axis, p, out_t, out_r in ((0, px, tx, rx), (1, py, ty, ry)):
            E = (c ** 2).sum(axis=(0, 2)) if axis == 0 else (c ** 2).sum(axis=(0, 1))
            if p < 2 or E.sum() <= 0:
                out_t[k], out_r[k] = 0.0, np.nan
                continue
            P = E[1:] + E[:-1]                                         # P(k), k = 1..p
            kk = np.arange(1, p + 1)
            sel = slice(max(0, p - 3), p)
            y = np.log(np.maximum(P[sel], 1e-300))
            r = float(np.exp(np.polyfit(kk[sel], y, 1)[0])) if (sel.stop - sel.start) >= 2 else rmax
            r = min(r, rmax)
            out_r[k] = r
            out_t[k] = 0.5 * P[-1] * r / (1.0 - r)
    return tx, ty, rx, ry
