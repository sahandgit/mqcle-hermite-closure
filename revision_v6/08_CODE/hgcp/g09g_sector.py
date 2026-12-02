r"""G09-G: two-state Hermite sector V_2(even), its physical subspace and the metrics used by the CPAHP tests.

Standalone research helper (G06-G09 modules and the submitted package are imported read-only).

Objects (N = 2, eleven modes, the submitted ordering ``active_modes(2, 2, "even")``):
  B_u (11 x 4, real)  coefficients of the physical density with u = (u0, ux, uy, uz), rho_W = (u0 I + u.sigma)/2;
  W = diag(n!)        Hermite metric (manuscript);  D_W = (B_u^T W B_u)^-1 B_u^T W (manuscript readout);
  G                   Hilbert-Schmidt metric G_mn = int phi^2 He_m He_n dz / int phi^2 dz, in which the coefficient
                      generator is skew on every V_K;  D_G = (B_u^T G B_u)^-1 B_u^T G;  B_u^T G B_u = I/2;
  blocks              vacuum (e_0), physical (Ran B_u) and the six-dimensional two-coherence block (the
                      G-orthogonal complement of the first two); all three are invariant.
Generators at one bath point: h = tr I + b.sigma, d_j h = t_j I + f_j.sigma, d_j V_b = a_j.
  'full'      : full h in R and G, bare V_b (the submitted generator's convention);
  'traceless' : h-bar with V_b + tr h / 2 (the manuscript's PBME convention).
Both agree on Ran B_u (G09-G algebra checks); they differ on the vacuum (force) and coherence (rotation) blocks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

__all__ = ["Sector", "pauli_vec", "u_form", "skew_exp_batched"]

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.array([[1, 0], [0, -1]], complex)


def pauli_vec(m: np.ndarray) -> np.ndarray:
    return np.array([0.5 * np.trace(m @ s).real for s in (SX, SY, SZ)])


def u_form(b, f_list, a_list, t_list, hbar: float = 1.0):
    """Omega (4x4 antisymmetric) and G_j (4x4 symmetric) of the subsystem QCLE in u variables."""
    b = np.asarray(b, float)
    Om = np.zeros((4, 4))
    Om[1:, 1:] = (2.0 / hbar) * np.array([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])
    Gs = []
    for f, a, t in zip(f_list, a_list, t_list):
        G = (a + t) * np.eye(4)
        G[0, 1:] = f
        G[1:, 0] = f
        Gs.append(G)
    return Om, np.array(Gs)


def _g1(kmax: int) -> np.ndarray:
    x, w = np.polynomial.hermite.hermgauss(40)
    w = w / np.sqrt(np.pi)
    He = [np.ones_like(x), x.copy()]
    for k in range(1, kmax):
        He.append(x * He[k] - k * He[k - 1])
    He = np.array(He[:kmax + 1])
    return (He * w) @ He.T


class Sector:
    def __init__(self, source_root):
        src = str(Path(source_root) / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from mqcle.hermite.operator import (active_modes, hermite_T_matrices, force_matrix,
                                            rotation_matrix, real_hamiltonian)
        from mqcle.hermite.frame import physical_frame_matrix, hermite_metric, weighted_pseudoinverse
        self._fm, self._rm, self._rh = force_matrix, rotation_matrix, real_hamiltonian
        self.modes = active_modes(2, 2, "even")
        self.M = len(self.modes)
        self.T = hermite_T_matrices(self.modes)
        B = physical_frame_matrix(2, self.modes)
        self.Wd = hermite_metric(self.modes).astype(float)
        D = weighted_pseudoinverse(B, self.Wd)
        P = np.stack([0.5 * s.reshape(-1) for s in (np.eye(2), SX, SY, SZ)], axis=1)
        Bu, Du = B @ P, np.linalg.solve(P, D)
        assert np.abs(Bu.imag).max() == 0 and np.abs(Du.imag).max() < 1e-15
        self.Bu, self.DuW = Bu.real.copy(), Du.real.copy()
        g = _g1(2)
        G = np.ones((self.M, self.M))
        for i, m in enumerate(self.modes):
            for j, n in enumerate(self.modes):
                G[i, j] = np.prod([g[a, c] for a, c in zip(m, n)])
        self.G = G
        self.Lg = np.linalg.cholesky(G)            # ||c||_G = ||Lg^T c||
        self.Lgi = np.linalg.inv(self.Lg.T)        # c = Lgi y
        self.DuG = np.linalg.solve(self.Bu.T @ G @ self.Bu, self.Bu.T @ G)
        e0 = np.zeros(self.M)
        e0[0] = 1.0
        self.e0 = e0
        Y = np.concatenate([(self.Lg.T @ e0)[:, None], self.Lg.T @ self.Bu], axis=1)
        U, _, _ = np.linalg.svd(Y, full_matrices=True)
        self.Ccoh = self.Lgi @ U[:, Y.shape[1]:]   # six G-orthonormal coherence directions
        self.PG_phys = self.Bu @ self.DuG
        self.PW_phys = self.Bu @ self.DuW
        self.PG_vac = np.outer(e0, e0 @ G) / (e0 @ G @ e0)
        self.PG_coh = np.eye(self.M) - self.PG_phys - self.PG_vac

    # ---- generators at one bath point --------------------------------------------------------------
    def hermite(self, b, f_list, a_list, t_list, tr: float = 0.0, hbar: float = 1.0, convention: str = "full"):
        """(R_H, [G_H,j]) from the submitted rotation_matrix / force_matrix."""
        h = tr * np.eye(2) + b[0] * SX + b[1] * SY + b[2] * SZ
        if convention == "traceless":
            h = h - tr * np.eye(2)
        R = self._rm(self._rh(h[None]), hbar, self.modes)[0].real
        Gs = []
        for f, a, t in zip(f_list, a_list, t_list):
            dh = f[0] * SX + f[1] * SY + f[2] * SZ
            if convention == "full":
                dh, dvb = dh + t * np.eye(2), a
            elif convention == "traceless":
                dvb = a + t
            else:
                raise ValueError(convention)
            Gs.append(self._fm(np.array([dvb]), self._rh(dh[None]), self.T, self.modes)[0].real)
        return R, np.array(Gs)

    def to_G(self, A: np.ndarray) -> np.ndarray:
        """Matrix in G-orthonormal coordinates: Lg^T A Lg^-T (symmetric/antisymmetric for G_H / R_H)."""
        return self.Lg.T @ A @ self.Lgi

    def from_G(self, A: np.ndarray) -> np.ndarray:
        return self.Lgi @ A @ self.Lg.T

    # ---- metrics of coefficient fields c (M, ...) ---------------------------------------------------
    def normG(self, c) -> float:
        c = np.asarray(c).reshape(self.M, -1)
        return float(np.sqrt(np.einsum("in,ij,jn->", c, self.G, c)))

    def normW(self, c) -> float:
        c = np.asarray(c).reshape(self.M, -1)
        return float(np.sqrt(np.einsum("in,i,in->", c, self.Wd, c)))

    def eps_phys(self, c, metric: str = "G") -> float:
        c = np.asarray(c).reshape(self.M, -1)
        if metric == "G":
            r = c - self.PG_phys @ c
            return self.normG(r) / max(self.normG(c), 1e-300)
        r = c - self.PW_phys @ c
        return self.normW(r) / max(self.normW(c), 1e-300)


def skew_exp_batched(Hh: np.ndarray, tau: float) -> np.ndarray:
    """exp(i tau Hh) for a batch of Hermitian matrices Hh (..., n, n) via eigh (unitary to roundoff)."""
    lam, V = np.linalg.eigh(Hh)
    return np.einsum("...ik,...k,...jk->...ij", V, np.exp(1j * tau * lam), V.conj(), optimize=True)
