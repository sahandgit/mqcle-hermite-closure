"""Reproducible isolated-force validation for HG-CP-ABRT local Chebyshev propagator.

NOT a complete adaptive DG tree. Tests matrix-free sparse local force propagation
against both an independent full-grid semidiscrete Fourier solution and the exact
continuum Fourier symbol. Two-state 2D conical-intersection constant force.
"""
from __future__ import annotations
import json
import time
import argparse
from pathlib import Path
import numpy as np
from scipy.special import jv
from scipy.stats import poisson


def force_operator(u: np.ndarray, dx: float, kappa: float, lam: float) -> np.ndarray:
    """Real skew-adjoint central-stencil combined Hermite force operator.

    shape (4, n_x, n_y), u=(trace, x, y, z) in Pauli coordinates.
    Zero exterior values on finite patch (no periodic wrapping).
    """
    def derivative(a: np.ndarray, axis: int) -> np.ndarray:
        res = np.zeros_like(a)
        if axis == 0:
            res[1:-1, :] = (a[2:, :] - a[:-2, :])/(2*dx)
            res[0, :] = a[1, :]/(2*dx)
            res[-1, :] = -a[-2, :]/(2*dx)
        else:
            res[:, 1:-1] = (a[:, 2:] - a[:, :-2])/(2*dx)
            res[:, 0] = a[:, 1]/(2*dx)
            res[:, -1] = -a[:, -2]/(2*dx)
        return res
    out = np.zeros_like(u)
    out[0] = lam*derivative(u[1],1) + kappa*derivative(u[3],0)
    out[1] = lam*derivative(u[0],1)
    out[3] = kappa*derivative(u[0],0)
    return out


def cheb_order(z: float, tolerance: float = 1.e-12) -> tuple[int, float]:
    cap = max(64, int(np.ceil(3*z+80)))
    j = np.abs(jv(np.arange(cap+1), z))
    # Rigorous bound for all orders > cap via |J_n(z)| <= (|z|/2)^n/n!
    a = abs(z)/2
    remainder = float(2*np.exp(a)*poisson.sf(cap,a))
    # tail_after[m] bounds 2*sum_{n=m+1}^infty |J_n(z)|
    tail_after = 2*np.cumsum(j[::-1])[::-1] + remainder
    for m in range(cap-2):
        if tail_after[m+1] < tolerance:
            return m, float(tail_after[m+1])
    raise RuntimeError('No sufficiently small certified tail; increase cap')


def cheb_local_wave(u: np.ndarray, dx: float, kappa: float, lam: float,
                    tau: float, m: int | None = None, atol: float=1.e-12) -> tuple[np.ndarray, int, float]:
    # A=-i L is Hermitian. Bound on the operator norm on the finite box.
    # Each centered difference has operator norm <=1/dx.
    Lambda = (abs(kappa)+abs(lam))/dx
    z = tau*Lambda
    if m is None:
        m, tail = cheb_order(z, atol)
    else:
        cap=max(100, m+150, int(np.ceil(3*z+80)))
        a=abs(z)/2
        remainder=float(2*np.exp(a)*poisson.sf(cap,a))
        tail = float(2*np.sum(np.abs(jv(np.arange(m+1,cap+1),z)))+remainder)
    # Using complex coefficients for the Hermitian Chebyshev recurrence.
    # The exact result is real; imaginary part is round-off only.
    def Av(x):
        return (-1j/Lambda)*force_operator(x, dx, kappa, lam)
    t0=u.astype(np.complex128)
    result=jv(0,z)*t0
    if m>=1:
        t1=Av(t0)
        result += 2*1j*jv(1,z)*t1
        for k in range(2,m+1):
            t2=2*Av(t1)-t0
            result += 2*(1j**k)*jv(k,z)*t2
            t0,t1=t1,t2
    return result.real, m, tail


def exact_fourier_initial_trace(u0: np.ndarray, dx: float, kappa: float,
                                lam: float, tau: float, semidiscrete: bool) -> np.ndarray:
    """Exact Fourier force update for initial (u0,0,0,0)."""
    nx,ny=u0.shape
    kx=2*np.pi*np.fft.fftfreq(nx,d=dx)[:,None]
    ky=2*np.pi*np.fft.fftfreq(ny,d=dx)[None,:]
    if semidiscrete:
        kx=np.sin(kx*dx)/dx
        ky=np.sin(ky*dx)/dx
    qx=lam*ky
    qz=kappa*kx
    q=np.sqrt(qx*qx+qz*qz)
    f=np.fft.fft2(u0)
    sinc=np.zeros_like(q)
    np.divide(np.sin(tau*q),q,out=sinc,where=q>0)
    sinc[q==0]=tau
    out=np.zeros((4,nx,ny),dtype=np.float64)
    out[0]=np.fft.ifft2(np.cos(tau*q)*f).real
    out[1]=np.fft.ifft2(1j*sinc*qx*f).real
    out[3]=np.fft.ifft2(1j*sinc*qz*f).real
    return out


def run(output_dir: Path, N: int=128, tau: float=.08, sigma:float=.16,
        kappa:float=1., lam:float=.8) -> dict:
    output_dir.mkdir(parents=True,exist_ok=True)
    length=8.0
    dx=length/N
    x=(np.arange(N)-N//2)*dx
    X,Y=np.meshgrid(x,x,indexing='ij')
    r=np.hypot(X,Y)
    # C_infty compact bump, exactly zero outside radius 0.50.
    R=.50
    bump=np.zeros((N,N))
    mask=r<R
    bump[mask]=np.exp(-r[mask]**2/(2*sigma**2))*np.exp(1-(1-r[mask]**2/R**2)**(-1))
    bump/=np.sum(bump)*dx*dx
    initial=np.zeros((4,N,N),dtype=float)
    initial[0]=bump
    z=tau*(abs(kappa)+abs(lam))/dx
    m,tail=cheb_order(z,1e-12)
    nonzero=np.argwhere(np.abs(bump)>0)
    low=nonzero.min(0); high=nonzero.max(0)+1
    pad=m+1
    lo=np.maximum(0,low-pad);hi=np.minimum(N,high+pad)
    # If a physical periodic boundary is approached, patch must be enlarged or shifted.
    if np.any(lo==0) or np.any(hi==N):
        raise RuntimeError('Patch touches global boundary; enlarge domain or reduce tau.')
    patch=initial[:,lo[0]:hi[0],lo[1]:hi[1]]
    t0=time.perf_counter()
    local,_,_=cheb_local_wave(patch,dx,kappa,lam,tau,m=m)
    local_time=time.perf_counter()-t0
    embedded=np.zeros_like(initial)
    embedded[:,lo[0]:hi[0],lo[1]:hi[1]]=local
    t0=time.perf_counter()
    global_polynomial,_,_=cheb_local_wave(initial,dx,kappa,lam,tau,m=m)
    full_time=time.perf_counter()-t0
    exact_h=exact_fourier_initial_trace(bump,dx,kappa,lam,tau,semidiscrete=True)
    exact_c=exact_fourier_initial_trace(bump,dx,kappa,lam,tau,semidiscrete=False)
    norm=lambda a:np.sqrt(np.sum(np.abs(a)**2)*dx*dx)
    patch_global_err=norm(embedded-global_polynomial)/norm(global_polynomial)
    poly_err=norm(global_polynomial-exact_h)/norm(exact_h)
    spatial_err=norm(exact_h-exact_c)/norm(exact_c)
    total_err=norm(embedded-exact_c)/norm(exact_c)
    mass_before=np.sum(initial[0])*dx*dx
    mass_after=np.sum(embedded[0])*dx*dx
    norm_ratio=norm(embedded)/norm(initial)
    # Hermite sector reconstruction: fixed B maps any real 4-vector to physical 11 coefficients.
    # No explicit 11-vector needed for this test.
    result={
        'N':N,'dx':dx,'tau':tau,'kappa':kappa,'lambda':lam,
        'Chebyshev_degree':m,'Chebyshev_Bessel_tail_bound':tail,
        'patch_shape':list(patch.shape[1:]),
        'patch_grid_points':int(np.prod(patch.shape[1:])),
        'full_grid_points':N*N,
        'active_fraction':float(np.prod(patch.shape[1:])/(N*N)),
        'patch_vs_global_polynomial_relative_L2':patch_global_err,
        'polynomial_vs_exact_semidiscrete_relative_L2':poly_err,
        'semidiscrete_vs_exact_continuum_relative_L2':spatial_err,
        'patch_vs_exact_continuum_relative_L2':total_err,
        'trace_integral_initial':float(mass_before),
        'trace_integral_after_polynomial':float(mass_after),
        'L2_norm_ratio':norm_ratio,
        'runtime_patch_seconds':local_time,
        'runtime_global_polynomial_seconds':full_time,
        'note':'Local patch Chebyshev is only a uniform-stencil proof of concept; adaptive multiwavelet/DG not implemented.',
    }
    (output_dir/'prototype_metrics.json').write_text(json.dumps(result,indent=2))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,3,figsize=(11.7,3.35),constrained_layout=True)
        extent=[x.min(),x.max(),x.min(),x.max()]
        for a,arr,title in zip(ax,[initial[0],exact_c[0],embedded[0]],
                               ['Initial electronic trace','Exact combined Fourier force','Local Chebyshev (no FFT)']):
            im=a.imshow(arr.T,extent=extent,origin='lower',cmap='RdBu_r')
            a.set_title(title,fontsize=10)
            a.set_xlim(-1.25,1.25);a.set_ylim(-1.25,1.25)
            a.set_xlabel('$p_x$');a.set_ylabel('$p_y$')
            fig.colorbar(im,ax=a,shrink=.75)
        fig.savefig(output_dir/'prototype_force_comparison.png',dpi=180)
        plt.close(fig)
    except ImportError: pass
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='.')
    ap.add_argument('--N',type=int,default=128)
    ap.add_argument('--tau',type=float,default=.08)
    args=ap.parse_args()
    run(Path(args.out),N=args.N,tau=args.tau)
