"""Exact two-state physical Hermite-sector combined nuclear force symbol.

This provides verification kernels, not an adaptive QCLE solver.

rho_W = 1/2 (u0 I + ux sx + uy sy + uz sz).
F shape (3, d): columns are gradients of traceless electronic b(R).
Fourier convention exp(-i k·P) gives a +i force multiplier.
"""
from __future__ import annotations
import numpy as np


def physical_force_matrices(F: np.ndarray, scalar_gradient: np.ndarray | None = None) -> np.ndarray:
    """Return real symmetric G_j of shape (d,4,4)."""
    F = np.asarray(F, dtype=float)
    if F.ndim != 2 or F.shape[0] != 3:
        raise ValueError('F must have shape (3, number_nuclear_dimensions)')
    d = F.shape[1]
    if scalar_gradient is None:
        scalar_gradient = np.zeros(d)
    scalar_gradient = np.asarray(scalar_gradient, dtype=float)
    if scalar_gradient.shape != (d,):
        raise ValueError('scalar_gradient length must equal nuclear dimension')
    matrices = np.zeros((d,4,4),dtype=float)
    for j in range(d):
        matrices[j] = np.eye(4)*scalar_gradient[j]
        matrices[j,0,1:] += F[:,j]
        matrices[j,1:,0] += F[:,j]
    return matrices


def combined_symbol(F: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Hermitian 4x4 non-scalar joint force symbol A(k)."""
    F=np.asarray(F,dtype=float)
    k=np.asarray(k,dtype=float)
    if F.ndim!=2 or F.shape[0]!=3 or k.shape!=(F.shape[1],):
        raise ValueError('Expected F (3,d) and k (d,)')
    q=F@k
    A=np.zeros((4,4),dtype=float)
    A[0,1:]=q
    A[1:,0]=q
    return A


def joint_force_multiplier(F: np.ndarray, k: np.ndarray, tau: float,
                           scalar_gradient: np.ndarray | None = None) -> np.ndarray:
    """Exact frozen-R multiplier in real Pauli coordinates; 4x4 unitary complex.

    Uses A^3=||F k||^2 A; no eigenvalue division at q=0.
    """
    A=combined_symbol(F,k)
    q=np.linalg.norm(A[0,1:])
    if scalar_gradient is None:
        phase=1.0+0j
    else:
        s=np.asarray(scalar_gradient,dtype=float)
        if s.shape!=np.asarray(k).shape:
            raise ValueError('scalar_gradient and k must have equal shape')
        phase=np.exp(1j*tau*np.dot(k,s))
    # sin(tau q)/q = tau*sinc(tau q/pi), evaluated safely at q=0.
    a=tau*np.sinc(tau*q/np.pi)
    # (cos(tau q)-1)/q^2 = -0.5*tau^2*sinc(tau*q/(2pi))^2.
    b=-.5*tau*tau*np.sinc(tau*q/(2*np.pi))**2
    return phase*(np.eye(4,dtype=complex)+1j*a*A+b*(A@A))


def truncated_svd(F: np.ndarray, rank: int) -> np.ndarray:
    """Return best rank-r Frobenius/2-norm approximation of F."""
    F=np.asarray(F,dtype=float)
    if F.ndim!=2 or F.shape[0]!=3:
        raise ValueError('F must be 3 x d')
    if not 0 <= rank <= min(F.shape):
        raise ValueError('rank outside permitted range')
    U,s,Vt=np.linalg.svd(F,full_matrices=False)
    return (U[:,:rank]*s[:rank])@Vt[:rank,:]


def rank_symbol_error_bound(F: np.ndarray, F_approx: np.ndarray,
                            k: np.ndarray, tau: float) -> float:
    """Pointwise rigorous Duhamel bound for two exact unitary multipliers."""
    delta=np.asarray(F,dtype=float)-np.asarray(F_approx,dtype=float)
    k=np.asarray(k,dtype=float)
    if delta.ndim!=2 or delta.shape[0]!=3 or k.shape!=(delta.shape[1],):
        raise ValueError('Inconsistent F and k shapes')
    return float(abs(tau)*np.linalg.norm(delta@k))
