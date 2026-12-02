"""Algebra tests for Hermite physical force symbol; not a full QCLE test."""
import pathlib,sys
import numpy as np
from scipy.linalg import expm
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from hermite_force_symbol import (combined_symbol,physical_force_matrices,
    joint_force_multiplier,truncated_svd,rank_symbol_error_bound)


def test_full_symbol_and_unitarity():
    rng=np.random.default_rng(20261110)
    for d in [1,2,3,5]:
        for _ in range(30):
            F=rng.normal(size=(3,d));k=rng.normal(size=d);v=rng.normal(size=d)
            tau=.1+rng.random()
            A=combined_symbol(F,k);q=F@k
            np.testing.assert_allclose(A@A@A,np.dot(q,q)*A,atol=1e-12)
            got=joint_force_multiplier(F,k,tau,v)
            expected=expm(1j*tau*(A+np.eye(4)*np.dot(k,v)))
            np.testing.assert_allclose(got,expected,atol=4e-13,rtol=4e-13)
            np.testing.assert_allclose(got.conj().T@got,np.eye(4),atol=4e-13)
            np.testing.assert_allclose(joint_force_multiplier(F,-k,tau,v),got.conj(),atol=4e-13)


def test_force_matrix_symmetry_and_joint_construction():
    F=np.array([[.2,-.4],[0.7,.3],[-.15,.5]])
    s=np.array([.23,-.21]); k=np.array([.3,-.8]); G=physical_force_matrices(F,s)
    assert G.shape==(2,4,4)
    np.testing.assert_allclose(G,G.transpose(0,2,1))
    np.testing.assert_allclose(np.tensordot(k,G,axes=(0,0)),
                               combined_symbol(F,k)+np.eye(4)*np.dot(k,s))
    # Noncommuting joint forces: makes directional eigenchannel splitting invalid.
    assert np.linalg.norm(G[0]@G[1]-G[1]@G[0])>1.e-4


def test_rank_bound_and_rank_one():
    rng=np.random.default_rng(910)
    F=rng.normal(size=(3,2)); k=rng.normal(size=2); tau=.31
    R=truncated_svd(F,1)
    err=np.linalg.norm(joint_force_multiplier(F,k,tau)-joint_force_multiplier(R,k,tau),ord=2)
    assert err<=rank_symbol_error_bound(F,R,k,tau)+1e-12
    zero=np.zeros_like(F)
    np.testing.assert_allclose(joint_force_multiplier(zero,k,tau),np.eye(4))
    assert rank_symbol_error_bound(F,R,k,tau)>=0


def test_constant_rank_zero_and_analytic_limit():
    F=np.zeros((3,2));k=np.array([1.e-15,2.e-15])
    U=joint_force_multiplier(F,k,2.0)
    np.testing.assert_allclose(U,np.eye(4),atol=0)
    F=np.array([[1.e-14,0],[0,0],[0,0.]])
    U=joint_force_multiplier(F,k,2.0)
    assert np.isfinite(U).all()
