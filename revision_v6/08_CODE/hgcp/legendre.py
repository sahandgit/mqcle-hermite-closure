r"""Orthonormal Legendre basis on [-1, 1], Gauss rules and two-scale matrices.

phi_a(xi) = sqrt((2a+1)/2) P_a(xi),  int_{-1}^{1} phi_a phi_b dxi = delta_ab.

On a cell [c - h/2, c + h/2] the physical basis is psi_a(P) = sqrt(2/h) phi_a(xi),
xi = 2 (P - c)/h, which is orthonormal in L^2(dP).  Tensor products give an
orthonormal basis on rectangles, so the DG mass matrix is the identity.

Two-scale relation (Alpert multiwavelets, scaling part): the parent space of
degree p on [-1,1] is contained in the space of piecewise degree-p functions on
the children [-1,0] and [0,1].  ``two_scale(p)`` returns H_L, H_R with
phi_a = sum_b (H_L)_{ab} phi^L_b on the left child and similarly on the right,
phi^L_b(xi) = sqrt(2) phi_b(2 xi + 1).  Prolongation (parent -> children) is
exact; restriction (children -> parent) is its transpose, the L^2-orthogonal
projection.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.polynomial import legendre as npleg

__all__ = ["gauss", "basis", "edge_values", "derivative_matrix",
           "derivative_matrix_quadrature", "two_scale"]


@lru_cache(maxsize=None)
def gauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """n-point Gauss-Legendre nodes and weights on [-1,1] (exact to degree 2n-1)."""
    if n < 1:
        raise ValueError("gauss: n >= 1")
    x, w = npleg.leggauss(n)
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


def _norm(p: int) -> np.ndarray:
    return np.sqrt((2.0 * np.arange(p + 1) + 1.0) / 2.0)


def basis(p: int, x) -> tuple[np.ndarray, np.ndarray]:
    """Values V[i,a]=phi_a(x_i) and derivatives D[i,a]=phi_a'(x_i), a=0..p."""
    x = np.asarray(x, dtype=float)
    V = npleg.legvander(x, p)
    Dv = np.zeros_like(V)
    for a in range(1, p + 1):
        c = np.zeros(a + 1)
        c[a] = 1.0
        Dv[..., a] = npleg.legval(x, npleg.legder(c))
    s = _norm(p)
    return V * s, Dv * s


@lru_cache(maxsize=None)
def edge_values(p: int) -> tuple[np.ndarray, np.ndarray]:
    """(phi_a(-1), phi_a(+1)) for a = 0..p."""
    s = _norm(p)
    a = np.arange(p + 1)
    left = s * (-1.0) ** a
    right = s.copy()
    left.setflags(write=False)
    right.setflags(write=False)
    return left, right


@lru_cache(maxsize=None)
def derivative_matrix(p: int) -> np.ndarray:
    """Dref[a,c] = int_{-1}^{1} phi_a'(xi) phi_c(xi) dxi in closed form.

    P_a' = sum_{c<a, a-c odd} (2c+1) P_c gives Dref[a,c] = 2 s_a s_c for c < a with
    a - c odd and 0 otherwise (s_a = sqrt((2a+1)/2)).  Written as 2 s_a s_c, the
    integration-by-parts identity Dref + Dref^T = r r^T - l l^T holds bit for bit
    with the edge values of ``edge_values`` (r_a = s_a, l_a = (-1)^a s_a).
    ``derivative_matrix_quadrature`` is the independent Gauss-rule version.
    """
    s = _norm(p)
    out = np.zeros((p + 1, p + 1))
    for a in range(p + 1):
        for c in range(a):
            if (a - c) % 2 == 1:
                out[a, c] = 2.0 * (s[a] * s[c])
    out.setflags(write=False)
    return out


def derivative_matrix_quadrature(p: int) -> np.ndarray:
    """Same matrix from Gauss quadrature of the numpy Legendre derivative (cross-check)."""
    x, w = gauss(p + 1)
    V, Dv = basis(p, x)
    return (Dv * w[:, None]).T @ V


@lru_cache(maxsize=None)
def two_scale(p: int) -> tuple[np.ndarray, np.ndarray]:
    """H_L[a,b] = int_{-1}^{0} phi_a(xi) phi^L_b(xi) dxi, H_R likewise on [0,1].

    phi^L_b(xi) = sqrt(2) phi_b(2 xi + 1), phi^R_b(xi) = sqrt(2) phi_b(2 xi - 1).
    Computed with p+1 Gauss points per child (integrand degree 2p).
    """
    x, w = gauss(p + 1)
    out = []
    for shift in (-1.0, +1.0):              # child centre at -1/2 or +1/2
        xi = 0.5 * x + 0.5 * shift          # child points in parent coordinates
        Vp, _ = basis(p, xi)                # parent basis at those points
        Vc, _ = basis(p, x)                 # child reference basis
        # int_child phi_a(xi) sqrt(2) phi_b(child coord) dxi, dxi = dx/2
        H = (Vp * (0.5 * w)[:, None]).T @ (np.sqrt(2.0) * Vc)
        H.setflags(write=False)
        out.append(H)
    return out[0], out[1]
