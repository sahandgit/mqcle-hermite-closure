"""Algebra-only QCLE matrix force kernels; NOT a complete numerical solver.

Density generator: d rho/dt = V'(R) d_P rho + {h'(R),d_P rho}/2.
Momentum FT convention: rho_hat(k) = integral exp(-ik P) rho(P) dP.
"""
from __future__ import annotations
import numpy as np


def validate_hermitian(a: np.ndarray, tol=1e-12) -> np.ndarray:
    a=np.asarray(a, dtype=complex)
    if a.ndim!=2 or a.shape[0]!=a.shape[1]:
        raise ValueError('expected square matrix')
    if not np.allclose(a, a.conj().T, atol=tol, rtol=tol):
        raise ValueError('matrix must be Hermitian')
    return a


def exp_hermitian(a: np.ndarray, factor: complex) -> np.ndarray:
    """Return exp(factor*a), spectral method valid for Hermitian a."""
    a=validate_hermitian(a)
    ev,q=np.linalg.eigh(a)
    return (q*np.exp(factor*ev))@q.conj().T


def jordan(a: np.ndarray, c: np.ndarray) -> np.ndarray:
    a=validate_hermitian(a)
    return (a@c+c@a)/2


def exact_force_fourier(c: np.ndarray, hprime: np.ndarray,
                        vprime: float, k: float, dt: float) -> np.ndarray:
    """Frozen-R isolated force: e^(ikV'dt) U C U, U=e^(ik h' dt/2).

    Note U on BOTH sides, not U^dagger (anticommutator generator).
    c may be a complex non-Hermitian Fourier coefficient at k != 0.
    """
    U=exp_hermitian(hprime, 0.5j*k*dt)
    return np.exp(1j*k*vprime*dt)*(U@c@U)


def spectral_channels(c: np.ndarray, hprime: np.ndarray, vprime: float,
                      degeneracy_tolerance: float=1e-12):
    """Return pairwise average (positive-gradient) velocities and matrix amplitudes.

    Group genuinely degenerate spectral eigenvalues to avoid arbitrary eigenvectors.
    Each channel translates a delta packet to P_new=P_old-dt*velocity.
    """
    hprime=validate_hermitian(hprime)
    lam,q=np.linalg.eigh(hprime)
    n=len(lam)
    groups=[]
    for i in range(n):
        if not groups or abs(lam[i]-groups[-1][0])>degeneracy_tolerance:
            groups.append((float(lam[i]),[i]))
        else:
            groups[-1][1].append(i)
    ps=[]
    for eigen, ids in groups:
        u=q[:,ids]
        ps.append((eigen,u@u.conj().T))
    channels=[]
    for s,(es,qs) in enumerate(ps):
        for t,(et,qt) in enumerate(ps):
            channel=qs@c@qt
            if np.linalg.norm(channel)>1e-15:
                channels.append((float(vprime+0.5*(es+et)), channel))
    return channels


def force_fourier_by_branches(c,hprime,vprime,k,dt):
    """Independent spectral expansion of Fourier force, usable as test oracle."""
    result=np.zeros_like(np.asarray(c,dtype=complex))
    for velocity, amplitude in spectral_channels(c,hprime,vprime):
        result+=np.exp(1j*k*velocity*dt)*amplitude
    return result


def combined_electronic_force_fourier(c,h,grad_h,grad_v,k_vec,dt,hbar=1.):
    """Exact frozen-R QCLE electronic+force factor (submitted SI S6.4 generalization).

    A=h/hbar - sum k_a(V_a I+dh_a)/2, B=h/hbar + same.
    rho -> e^(-i A dt) rho e^(+i B dt).
    """
    h=validate_hermitian(h)
    k=np.atleast_1d(np.asarray(k_vec,dtype=float))
    hh=np.asarray(grad_h,dtype=complex)
    vv=np.atleast_1d(np.asarray(grad_v,dtype=float))
    if hh.shape != (len(k),)+h.shape or vv.shape!=(len(k),):
        raise ValueError('grad_h shape must be (d,N,N) and grad_v shape (d,)')
    f=np.zeros_like(h)
    for idx in range(len(k)):
        f += k[idx]*(validate_hermitian(hh[idx])+vv[idx]*np.eye(len(h)))/2
    A=h/hbar-f; B=h/hbar+f
    return exp_hermitian(A,-1j*dt)@c@exp_hermitian(B,1j*dt)


def lvc_force_unitary(kx,ky,kappa,lam,dt):
    """Analytic 2-state LVC force exponential; stable at Omega -> 0."""
    sx=np.array([[0,1],[1,0]],dtype=complex)
    sz=np.array([[1,0],[0,-1]],dtype=complex)
    S=kappa*kx*sz+lam*ky*sx
    om=np.hypot(kappa*kx,lam*ky)
    theta=0.5*dt*om
    sinc=np.sinc(theta/np.pi)   # numpy sinc(x) = sin(pi x)/(pi x)
    return np.cos(theta)*np.eye(2)+1j*(dt/2)*sinc*S


def jordan_commutator(a,b,c):
    return jordan(a,jordan(b,c))-jordan(b,jordan(a,c))
