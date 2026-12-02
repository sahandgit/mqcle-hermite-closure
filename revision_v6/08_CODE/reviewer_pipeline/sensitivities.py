"""Adjoint (reverse) form of the G09-P sensitivity equations.  For U(s, y) = O(Phi_{t-s}(y)) the gradient g, Hessian H and
third-derivative tensor T at y = x(s) obey, with sigma = t - s,
  g' = Df^T g,  H' = Df^T H + H Df + sum_m g_m D2f_m,
  T'_ijk = X_ijk + X_jik + X_kij + Z_ijk + Z_ikj + Z_jki + sum_m g_m D3f_m,ijk,  X_ijk = sum_m Df_mi T_mjk, Z_ijk = sum_m D2f_m,ij H_mk,
from (g, H, T)(t) = derivatives of O.  The CCT integrand is kappa(s) = [C^dagger U](x(s)) =
  1/4 sum_j [ 1/4 sum_ab Q^(j)_ab T_{P_j a b} + 1/2 sum_a tau^(j)_a H_{P_j a} ],  a, b over (s0, S1, S2, S3),
with Q^(j)_ab = sum_ce GAM[c,a,b,e] mu_j[c] s[e], tau^(j)_a = 4 mu_j[a], mu_j = d h / d R_j in the (I, sigma) basis."""
import numpy as np
from .trajectories import derivatives
_S = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]
GAM = np.real(np.array([[[[np.trace((_S[a] @ _S[c] @ _S[b] + _S[b] @ _S[c] @ _S[a]) @ _S[e]) for e in range(4)]
                          for b in range(4)] for a in range(4)] for c in range(4)]))
def _bfirst(model, x):
    Df, D2, D3 = derivatives(model, x)
    return np.moveaxis(Df, -1, 0), np.moveaxis(D2, -1, 0), np.moveaxis(D3, -1, 0)
def adj_rhs(dfs, y):
    Df, D2, D3 = dfs; g, H, T = y; K, B, n = g.shape; DfT = np.swapaxes(Df, 1, 2)
    dg = (DfT @ g[..., None])[..., 0]
    Y = DfT @ H; dH = Y + np.swapaxes(Y, -1, -2) + np.einsum("bmij,kbm->kbij", D2, g)
    X = (DfT @ T.reshape(K, B, n, n * n)).reshape(K, B, n, n, n)
    Z = (np.swapaxes(D2.reshape(B, n, n * n), 1, 2) @ H).reshape(K, B, n, n, n)
    dT = (X + X.transpose(0, 1, 3, 2, 4) + X.transpose(0, 1, 3, 4, 2) + Z + Z.transpose(0, 1, 2, 4, 3) + Z.transpose(0, 1, 4, 2, 3)
          + np.einsum("bmijl,kbm->kbijl", D3, g))
    return dg, dH, dT
def kappa(model, x, y):
    d = model.d; g, H, T = y; D = model.derivs(x[4:4 + d]); s = x[0:4]; out = 0.0
    for j in range(d):
        mu = np.concatenate([D["h0"][0][j][None], D["b"][1][:, j]])                  # (4, B)
        Q = np.einsum("cabe,cB,eB->Bab", GAM, mu, s); tau = 4 * mu.T                     # (B,4,4), (B,4)
        p = 4 + d + j
        out = out + 0.25 * (0.25 * np.einsum("Bab,kBab->kB", Q, T[:, :, p, 0:4, 0:4]) + 0.5 * np.einsum("Ba,kBa->kB", tau, H[:, :, p, 0:4]))
    return out
def backward(model, X, Xm, grid, k_out, y_t):
    """Integrates (g, H, T) from grid[k_out] down to grid[0]; returns kappa at grid points 0..k_out, shape (k_out+1, K, B)."""
    kap = np.zeros((k_out + 1,) + y_t[0].shape[:2]); y = y_t; kap[k_out] = kappa(model, X[k_out], y)
    add = lambda y, a, dy: tuple(u + a * v for u, v in zip(y, dy))
    for k in range(k_out - 1, -1, -1):
        h = grid[k + 1] - grid[k]; dA, dM, dB = _bfirst(model, X[k + 1]), _bfirst(model, Xm[k]), _bfirst(model, X[k])
        k1 = adj_rhs(dA, y); k2 = adj_rhs(dM, add(y, h / 2, k1)); k3 = adj_rhs(dM, add(y, h / 2, k2)); k4 = adj_rhs(dB, add(y, h, k3))
        y = tuple(u + h / 6 * (a + 2 * b + 2 * c + e) for u, a, b, c, e in zip(y, k1, k2, k3, k4)); kap[k] = kappa(model, X[k], y)
    return kap
