"""Analytic smoke tests, NOT a successful conical-intersection dynamics benchmark."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from anharmonic_ci_model import (SIGMA_Y, electronic_h, gradients_h,
    scalar_potential, scalar_gradient, gaussian_partial_wigner_matrix,
    gaussian_wigner_momentum_third, exact_quantum_minus_qcle_generator_initial)

ARGS = dict(x0=-1.0,y0=.3,px0=.8,py0=-.2,sx=.55,sy=.7,hbar=1.)

class TestAnharmonicCIAnalytic(unittest.TestCase):
    def test_gradient_commutator(self):
        hx,hy = gradients_h(.4,.7)
        self.assertTrue(np.allclose(hx@hy-hy@hx,2j*.4*.7*SIGMA_Y,atol=1e-14))

    def test_hermitian_h(self):
        h=electronic_h(-1.3,.22,.7,.8)
        self.assertTrue(np.allclose(h,h.conj().T,atol=1e-14))

    def test_anharmonic_derivatives(self):
        M,om,eta=2.2,.71,.34; x,y=.61,-1.1; e=1e-5
        px,py=scalar_gradient(x,y,M,om,eta)
        nx=(scalar_potential(x+e,y,M,om,eta)-scalar_potential(x-e,y,M,om,eta))/(2*e)
        ny=(scalar_potential(x,y+e,M,om,eta)-scalar_potential(x,y-e,M,om,eta))/(2*e)
        self.assertAlmostEqual(px,nx,places=8); self.assertAlmostEqual(py,ny,places=8)

    def test_initial_wigner_matrix_hermitian(self):
        w=gaussian_partial_wigner_matrix(-.8,.5,1.25,.1,**ARGS)
        self.assertTrue(np.allclose(w,w.conj().T))
        self.assertGreater(w[0,0].real,0); self.assertEqual(w[1,1].real,0)

    def test_moyal_remainder_vanishes_harmonic(self):
        r=exact_quantum_minus_qcle_generator_initial(-.8,.5,1.25,.1,eta=0.,**ARGS)
        self.assertTrue(np.array_equal(r,np.zeros((2,2),complex)))

    def test_moyal_remainder_nonzero_quartic(self):
        r=exact_quantum_minus_qcle_generator_initial(-.8,.5,1.25,.1,eta=.3,**ARGS)
        self.assertGreater(np.linalg.norm(r),1e-8)
        self.assertTrue(np.allclose(r,r.conj().T))

    def test_gaussian_third_derivative_numerically(self):
        x,y,px,py=-.8,.5,1.25,.1
        analytic,_=gaussian_wigner_momentum_third(x,y,px,py,**ARGS)
        # Four-point centered 3rd derivative: [f(p+2h)-2f(p+h)+2f(p-h)-f(p-2h)]/(2h^3).
        h=.01
        f=lambda a: gaussian_partial_wigner_matrix(x,y,a,py,**ARGS)
        central=(f(px+2*h)-2*f(px+h)+2*f(px-h)-f(px-2*h))/(2*h**3)
        self.assertTrue(np.allclose(analytic,central,rtol=5e-3,atol=1e-5))

if __name__=='__main__': unittest.main()
