"""Analytical reference formulas for ONE quartic-anharmonic two-state CI model.

This module is NOT a QCLE solver, a full quantum propagator, or performance evidence.
All functions use explicit nuclear x,y,p_x,p_y and distinguish density OBJECTS in docs.
"""
from __future__ import annotations

import numpy as np

SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


def electronic_h(x: float, y: float, kappa: float, lam: float) -> np.ndarray:
    """Diabatic electronic Hamiltonian h(x,y), NOT full quantum density."""
    return kappa * x * SIGMA_Z + lam * y * SIGMA_X


def gradients_h(kappa: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    return kappa * SIGMA_Z, lam * SIGMA_X


def scalar_potential(x: float, y: float, M: float, omega: float, eta: float) -> float:
    return 0.5 * M * omega**2 * (x*x+y*y) + eta * (x**4+y**4)


def scalar_gradient(x: float, y: float, M: float, omega: float, eta: float) -> tuple[float, float]:
    return M*omega**2*x + 4*eta*x**3, M*omega**2*y + 4*eta*y**3


def gaussian_partial_wigner_matrix(x: float, y: float, px: float, py: float,
                                   x0: float, y0: float, px0: float, py0: float,
                                   sx: float, sy: float, hbar: float = 1.0) -> np.ndarray:
    """Analytical Wigner matrix of normalized 2D Gaussian |psi><psi| ⊗ |1><1|.

    This INITIAL matrix equals the exact-full-quantum partial-Wigner matrix AND
    the QCLE initial matrix; their later time evolutions generally DIFFER.
    """
    if min(sx, sy, hbar) <= 0:
        raise ValueError('Gaussian widths and hbar must be positive')
    exponent = (-0.5*((x-x0)/sx)**2 -0.5*((y-y0)/sy)**2
                -2*(sx*(px-px0)/hbar)**2 -2*(sy*(py-py0)/hbar)**2)
    value = float(np.exp(exponent) / (np.pi * hbar)**2)
    return np.diag([value, 0.0]).astype(complex)


def gaussian_wigner_momentum_third(x: float, y: float, px: float, py: float,
                                    x0: float, y0: float, px0: float, py0: float,
                                    sx: float, sy: float, hbar: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact d^3/dpx^3 and d^3/dpy^3 of the INITIAL partial-Wigner matrix."""
    w = gaussian_partial_wigner_matrix(x, y, px, py, x0,y0,px0,py0,sx,sy,hbar)
    spx = hbar/(2*sx); spy = hbar/(2*sy)
    qx = px-px0; qy = py-py0
    d3x = (3*qx/spx**4-qx**3/spx**6)*w
    d3y = (3*qy/spy**4-qy**3/spy**6)*w
    return d3x, d3y


def exact_quantum_minus_qcle_generator_initial(x: float, y: float, px: float, py: float,
                                                x0: float, y0: float, px0: float, py0: float,
                                                sx: float, sy: float, eta: float,
                                                hbar: float = 1.0) -> np.ndarray:
    """(L_full-Wigner - L_QCLE)[W(0)] for chosen quartic scalar potential.

    This is a GENERATOR discrepancy, NOT a measured observable error and NOT
    a time-evolved full quantum, QCLE or PBME density.
    """
    d3px, d3py = gaussian_wigner_momentum_third(x,y,px,py,x0,y0,px0,py0,sx,sy,hbar)
    return -hbar*hbar*eta*(x*d3px+y*d3py)
