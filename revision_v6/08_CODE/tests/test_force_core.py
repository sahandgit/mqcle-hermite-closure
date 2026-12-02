"""Tiny algebra tests. Run: python -m unittest discover -s 08_CODE/tests -v

Passing these tests is NOT a validated T or F QCLE solver.
"""
import pathlib
import sys
import unittest
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from force_kernels import (exact_force_fourier,force_fourier_by_branches,
                           combined_electronic_force_fourier,lvc_force_unitary,
                           exp_hermitian,jordan_commutator)

class ForceTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(20261109)
        m=self.rng.normal(size=(2,2))+1j*self.rng.normal(size=(2,2))
        self.h=(m+m.conj().T)/2
        self.c=self.rng.normal(size=(2,2))+1j*self.rng.normal(size=(2,2))
    def test_branch_fourier_versus_exponential_complex(self):
        for k in (-2.3,0.,0.71):
            a=exact_force_fourier(self.c,self.h,0.3,k,0.19)
            b=force_fourier_by_branches(self.c,self.h,0.3,k,0.19)
            np.testing.assert_allclose(a,b,atol=3e-14)
    def test_degenerate_gradient_single_velocity(self):
        h=0.75*np.eye(2)
        k=1.3; dt=0.27; v=-0.21
        output=force_fourier_by_branches(self.c,h,v,k,dt)
        np.testing.assert_allclose(output,np.exp(1j*k*dt*(v+0.75))*self.c,atol=1e-14)
    def test_sign_of_delta_packet_force_shift(self):
        # Fourier transform of delta(P-[P0-dt*b]) is exp(-ik P0)*exp(+ik dt b).
        c=np.diag([1.,0.]).astype(complex)
        h=np.diag([0.4,-0.7])
        k=0.83; dt=0.12; v=0.16; P0=1.45
        predicted=np.exp(-1j*k*(P0-dt*(v+0.4)))*c
        got=np.exp(-1j*k*P0)*exact_force_fourier(c,h,v,k,dt)
        np.testing.assert_allclose(got,predicted,atol=1e-14)
    def test_combined_electronic_force_infinitesimal(self):
        v=np.array([.37]); gr=np.array([self.h]); h=0.6*self.h
        k=np.array([1.2]); dt=1e-7
        got=combined_electronic_force_fourier(self.c,h,gr,v,k,dt)
        expected=self.c+dt*(-1j*(h@self.c-self.c@h)+
                            1j*k[0]*(v[0]*self.c+(self.h@self.c+self.c@self.h)/2))
        np.testing.assert_allclose(got,expected,atol=2e-13)
    def test_lvc_closed_unitary_and_zero(self):
        sx=np.array([[0,1],[1,0]],complex); sz=np.diag([1,-1]).astype(complex)
        for kx,ky in [(0.,0.),(0.3,-1.4),(-0.6,0.8)]:
            exact=exp_hermitian(0.8*kx*sz+0.2*ky*sx,0.5j*0.32)
            got=lvc_force_unitary(kx,ky,.8,.2,.32)
            np.testing.assert_allclose(got,exact,atol=2e-15)
    def test_jordan_commutator_noncommuting_force(self):
        sx=np.array([[0,1],[1,0]],complex); sz=np.diag([1,-1]).astype(complex)
        lhs=jordan_commutator(sz,sx,self.c)
        comm=sz@sx-sx@sz
        rhs=(comm@self.c-self.c@comm)/4
        np.testing.assert_allclose(lhs,rhs,atol=1e-14)
    def test_fourier_symmetry(self):
        c=(self.c+self.c.conj().T)/2
        outplus=exact_force_fourier(c,self.h,.2,.67,.1)
        outminus=exact_force_fourier(c,self.h,.2,-.67,.1)
        np.testing.assert_allclose(outplus.conj().T,outminus,atol=1e-14)

if __name__ == '__main__': unittest.main()
