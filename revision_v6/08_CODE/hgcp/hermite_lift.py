r"""Read-only bridge to the submitted code's physical Gaussian-Hermite sector.

Nothing here reconstructs B: the frame matrix, Hermite metric, readout and the
11 x 11 generator matrices are imported from the submitted package
``mqcle`` (repository root ``D:\Paper_SNN_MQCLE``, ``src/mqcle/hermite``).

Pauli coordinates (internal computational coordinates of rho_W, V6 policy):

    rho_W = 1/2 (u0 I + ux sx + uy sy + uz sz),   vec(rho_W) = P u  (row-major vec),

so the physical lift in these coordinates is B_u = B P (real) and the readout
D_u = P^{-1} D with D = (B^dag W B)^{-1} B^dag W.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

__all__ = ["PhysicalSector", "pauli_matrices"]


def pauli_matrices():
    s0 = np.eye(2, dtype=complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    return s0, sx, sy, sz


class PhysicalSector:
    def __init__(self, source_root: str | Path):
        src = str(Path(source_root) / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from mqcle.hermite.operator import (active_modes, hermite_T_matrices, force_matrix,
                                            rotation_matrix, real_hamiltonian)
        from mqcle.hermite.frame import physical_frame_matrix, hermite_metric, weighted_pseudoinverse
        self._force_matrix = force_matrix
        self._rotation_matrix = rotation_matrix
        self._real_hamiltonian = real_hamiltonian
        self.modes = active_modes(2, 2, "even")
        self.T = hermite_T_matrices(self.modes)
        self.B = physical_frame_matrix(2, self.modes)
        self.W = hermite_metric(self.modes)
        self.D = weighted_pseudoinverse(self.B, self.W)
        paulis = pauli_matrices()
        self.P = np.stack([0.5 * s.reshape(-1) for s in paulis], axis=1)
        Bu = self.B @ self.P
        Du = np.linalg.solve(self.P, self.D)
        self.imag_B = float(np.abs(Bu.imag).max())
        self.imag_D = float(np.abs(Du.imag).max())
        self.Bu = Bu.real.copy()
        self.Du = Du.real.copy()

    @staticmethod
    def h_from_pauli(b, trace_part: float = 0.0) -> np.ndarray:
        s0, sx, sy, sz = pauli_matrices()
        return trace_part * s0 + b[0] * sx + b[1] * sy + b[2] * sz

    def G_H(self, F, scalar_gradient, trace_gradient=None, convention: str = "traceless"):
        """11 x 11 force matrices G_H,j from the submitted ``force_matrix``.

        h(R) = (tr(R)) I + b(R).sigma; F[:, j] = d_j b, trace_gradient[j] = d_j tr,
        scalar_gradient[j] = d_j V_b (bare).  'traceless' uses h-bar with V_b + tr;
        'untraced' uses the full h with bare V_b (both must agree on the sector).
        """
        F = np.asarray(F, float)
        d = F.shape[1]
        g = np.asarray(scalar_gradient, float)
        t = np.zeros(d) if trace_gradient is None else np.asarray(trace_gradient, float)
        out = []
        for j in range(d):
            if convention == "traceless":
                dh = self.h_from_pauli(F[:, j])
                dVb = g[j] + t[j]
            elif convention == "untraced":
                dh = self.h_from_pauli(F[:, j], t[j])
                dVb = g[j]
            else:
                raise ValueError(convention)
            GH = self._force_matrix(np.array([dVb]), self._real_hamiltonian(dh[None]), self.T, self.modes)[0]
            out.append(GH)
        return np.array(out)

    def R_H(self, b, trace_part: float = 0.0, hbar: float = 1.0):
        h = self.h_from_pauli(b, trace_part)
        return self._rotation_matrix(self._real_hamiltonian(h[None]), hbar, self.modes)[0]

    @staticmethod
    def Omega(b, hbar: float = 1.0) -> np.ndarray:
        bx, by, bz = b
        Om = np.zeros((4, 4))
        Om[1:, 1:] = (2.0 / hbar) * np.array([[0, -bz, by], [bz, 0, -bx], [-by, bx, 0]])
        return Om
