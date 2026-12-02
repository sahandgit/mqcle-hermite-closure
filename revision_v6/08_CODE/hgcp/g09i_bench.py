r"""G09-I benchmark helpers (validation only; never used inside CDAWP).

Independent references
  fourier_ref     exact frozen-force evolution on an automatically sized periodic box: hgcp.reference.exact_force_fourier
                  (the validated G07 combined Fourier force propagator) applied to the FFT of the sampled initial field.
  fourier_ref_rot exact frozen-R evolution with electronic rotation, u(k, t) = exp(t (Omega + i sum_j k_j G_j)) u(k, 0),
                  via hgcp.g09h_fiber.u_propagate (validated in G09-H).
The box half-width covers the source support, the domain of dependence |t| (s_1 + |a|) and a margin; the grid spacing
resolves the narrowest source width with `ppw` points (and any carrier wavenumber).  `periodization` returns the energy
fraction within one margin of the box edge (an indicator of the R^2 vs torus difference).
Metrics (momentum resolved): relative L2, absolute L1, negative mass of u0 and of the diabatic populations, total
variation (centred differences on the grid), integrated trace and norm.
"""
from __future__ import annotations

import numpy as np

from .reference import exact_force_fourier, trig_grid

__all__ = ["box_for", "fourier_ref", "fourier_ref_rot", "sample_active", "metrics", "relL2"]


def _widths(term):
    if term.kind == "gauss":
        s = float(np.sqrt(np.linalg.eigvalsh(term.Sigma)[0]))
        kmax = float(np.linalg.norm(term.k0))
        return s, kmax, 1.0 / np.sqrt(np.linalg.eigvalsh(term.Q)[0])
    if term.kind == "bump":
        return term.sigma / 3.0, 0.0, term.R
    raise ValueError(term.kind)


def box_for(field, geom, t, ppw=5.0, margin=1.5, Lmin=3.0, Nmax=4096, Nmin=64):
    ext, wmin, kmax = 0.0, np.inf, 0.0
    for T in field.terms:
        w, k, rho = _widths(T)
        ext = max(ext, float(np.max(np.abs(T.c))) + rho)
        wmin, kmax = min(wmin, w), max(kmax, k)
    reach = abs(t) * (float(geom.s[0]) + float(np.linalg.norm(geom.a)))
    L = max(Lmin, ext + reach + margin)
    dx = min(wmin / ppw, np.pi / (kmax + 8.0 / wmin)) if kmax > 0 else wmin / ppw
    N = int(2 ** np.ceil(np.log2(2 * L / dx)))
    N = int(min(max(N, Nmin), Nmax))
    return float(L), N


def fourier_ref(field, geom, t, L, N):
    xs, ys, kx, ky, dx = trig_grid((-L, L, -L, L), N)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    U0 = np.fft.fft2(field.value(X, Y), axes=(1, 2))
    U0[:, N // 2, :] = 0
    U0[:, :, N // 2] = 0
    ut = np.fft.ifft2(exact_force_fourier(U0, kx, ky, geom.F, geom.a, t), axes=(1, 2))
    return X, Y, ut.real, float(np.abs(ut.imag).max()), dx


def fourier_ref_rot(field, F, a, Om, t, L, N):
    from .g09h_fiber import u_propagate
    from .dg import pauli_force_matrices
    xs, ys, kx, ky, dx = trig_grid((-L, L, -L, L), N)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    U0 = np.fft.fft2(field.value(X, Y), axes=(1, 2))
    U0[:, N // 2, :] = 0
    U0[:, :, N // 2] = 0
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    kv = np.stack([KX.ravel(), KY.ravel()], 1)
    G = pauli_force_matrices(F, a)
    Ut = u_propagate(kv, t, Om, G, U0.reshape(4, -1).T).T.reshape(4, N, N)
    ut = np.fft.ifft2(Ut, axes=(1, 2))
    return X, Y, ut.real, float(np.abs(ut.imag).max()), dx


def sample_active(u, X, Y, n, rng, frac=1e-3, n_any=0):
    """n points where max_component |u| > frac max |u| (plus n_any uniformly random grid points)."""
    A = np.abs(u).reshape(u.shape[0], -1).max(axis=0)
    act = np.nonzero(A > frac * A.max())[0]
    idx = rng.choice(act, min(n, act.size), replace=False)
    if n_any:
        idx = np.concatenate([idx, rng.choice(A.size, n_any, replace=False)])
    return idx, np.stack([X.ravel()[idx], Y.ravel()[idx]], 1)


def relL2(a, b):
    return float(np.sqrt(np.sum((a - b) ** 2)) / max(np.sqrt(np.sum(b ** 2)), 1e-300))


def metrics(u, dx):
    """Momentum-resolved diagnostics of a (4, nx, ny) field on a uniform grid of spacing dx."""
    u0 = u[0]
    r11, r22 = 0.5 * (u[0] + u[3]), 0.5 * (u[0] - u[3])
    gx, gy = np.gradient(u0, dx, axis=0), np.gradient(u0, dx, axis=1)
    return {"trace": float(u0.sum() * dx * dx), "norm2": float(np.sum(u * u) * dx * dx),
            "L1_u0": float(np.abs(u0).sum() * dx * dx), "neg_u0": float(-np.minimum(u0, 0).sum() * dx * dx),
            "neg_r11": float(-np.minimum(r11, 0).sum() * dx * dx), "neg_r22": float(-np.minimum(r22, 0).sum() * dx * dx),
            "TV_u0": float(np.sqrt(gx * gx + gy * gy).sum() * dx * dx),
            "coh_abs_int": float(0.5 * np.sqrt(u[1] ** 2 + u[2] ** 2).sum() * dx * dx)}
