"""Deterministic algebraic correctness checks for the local Hermite wave step."""
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply
from local_wave_prototype import force_operator,cheb_local_wave


def check():
    nx=7;ny=6;h=.19;kappa=1.15;lam=.73;tau=.17
    rng=np.random.default_rng(20261110)
    u=rng.normal(size=(4,nx,ny))
    v=rng.normal(size=(4,nx,ny))
    Lu=force_operator(u,h,kappa,lam)
    Lv=force_operator(v,h,kappa,lam)
    skew_defect=abs(np.vdot(u,Lv)+np.vdot(Lu,v))/(np.linalg.norm(u)*np.linalg.norm(v))
    D=lambda n:sparse.diags([-np.ones(n-1),np.ones(n-1)],[-1,1],shape=(n,n),format='csr')/(2*h)
    Ix=sparse.eye(nx,format='csr');Iy=sparse.eye(ny,format='csr')
    Dx=sparse.kron(D(nx),Iy,format='csr');Dy=sparse.kron(Ix,D(ny),format='csr')
    Gx=np.zeros((4,4));Gx[0,3]=kappa;Gx[3,0]=kappa
    Gy=np.zeros((4,4));Gy[0,1]=lam;Gy[1,0]=lam
    L=sparse.kron(Gx,Dx,format='csr')+sparse.kron(Gy,Dy,format='csr')
    matrix_defect=np.linalg.norm((L@sparse.eye(L.shape[0],format='csr')).toarray()@u.ravel()-Lu.ravel())/np.linalg.norm(u)
    reference=expm_multiply(tau*L,u.ravel()).reshape(u.shape)
    numerical,m,tail=cheb_local_wave(u,h,kappa,lam,tau,atol=1e-13)
    err=np.linalg.norm(numerical-reference)/np.linalg.norm(reference)
    norm_exact=np.linalg.norm(reference)/np.linalg.norm(u)
    report={'skew_inner_product_relative_defect':float(skew_defect),
            'sparse_matrix_vs_stencil_relative_defect':float(matrix_defect),
            'chebyshev_vs_sparse_expm_relative_L2':float(err),
            'chebyshev_degree':int(m),'bessel_tail_bound':float(tail),
            'exact_discrete_L2_norm_ratio':float(norm_exact)}
    assert skew_defect<1e-12
    assert matrix_defect<1e-12
    assert err<1e-11 and err<=2*tail+1e-13
    assert abs(norm_exact-1)<1e-12
    path=Path(__file__).parent/'validation_suite.json'
    path.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__': check()
