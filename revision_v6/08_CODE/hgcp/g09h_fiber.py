r"""G09-H fiber machinery: exact frozen-R PBME / Zeno-projected PBME / exact MQCLE propagators on V_2 (even).

Representation (submitted convention): rho_W(z) = q(z) phi(z), q = sum_n c_n He_n(z), z = (r_1, r_2, p_1, p_2) sqrt(2/hbar),
phi = (2 pi)^-2 exp(-|z|^2/2), W = diag(n!).  Eleven even modes of total order <= 2 (submitted ordering).

At a frozen bath point with h = b.sigma (+ trace), d_j h = t_j I + f_j.sigma, d_j V_b = a_j (traceless convention for PBME):
  mapping drift   z' = K z,  K = J Hbar (antisymmetric),  Hbar = real form of b.sigma
  PBME force      Gbar_j(z) = s_j + z^T D_j z / 4,  s_j = a_j + t_j,  D_j = real form of f_j.sigma (traceless)
PBME characteristics: z(s) = e^{Ks} z0,  P(t) = P0 - Q(z0, t),  Q_j = t s_j + z0^T S_j(t) z0 / 4,
S_j(t) = int_0^t e^{K^T s} D_j e^{K s} ds.  With rho^(k) = int e^{-i k.P} rho dP the projected coefficients obey
c(k, t) = M(k, t) c(k, 0) exactly (final projection is free for degree<=2 observables), where
  M_mn(k, tau) = e^{i tau k.s} det(A)^{-1/2} (1/m!) E_Sigma[ He_m(U z) He_n(z) ],  A = I - (i/2) S_k,  Sigma = A^-1,
U = e^{K tau}, S_k = sum_j k_j S_j(tau); E_Sigma is the complex Gaussian (Wick/Isserlis) expectation.
PBME = M(k, t); Zeno-projected PBME = M(k, t/n)^n; exact MQCLE = exp(t (R_H + i sum_j k_j G_H,j)) on V_2.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

from .g09g_sector import SX, SY, SZ, Sector, u_form

__all__ = ["ladders", "Fiber", "drift_K", "real_form_vec", "s_integrals", "wick_M", "u_propagate", "fft_grid",
           "he_vec"]


def ladders(modes):
    """raise_a (He_n -> He_{n+e_a}) and lower_a (He_n -> n_a He_{n-e_a}) on a mode list (out-of-set targets dropped)."""
    idx = {tuple(n): i for i, n in enumerate(modes)}
    d, M = len(modes[0]), len(modes)
    up = np.zeros((d, M, M))
    dn = np.zeros((d, M, M))
    for j, n in enumerate(modes):
        for a in range(d):
            m = list(n)
            m[a] += 1
            i = idx.get(tuple(m))
            if i is not None:
                up[a, i, j] = 1.0
            if n[a] > 0:
                m = list(n)
                m[a] -= 1
                i = idx.get(tuple(m))
                if i is not None:
                    dn[a, i, j] = n[a]
    return up, dn


def real_form_vec(v, tr=0.0):
    from mqcle.hermite.operator import real_hamiltonian
    h = tr * np.eye(2) + v[0] * SX + v[1] * SY + v[2] * SZ
    return real_hamiltonian(h[None])[0].real


def drift_K(b, hbar=1.0):
    from mqcle.hermite.operator import symplectic_J
    return symplectic_J(2) @ real_form_vec(b) / hbar


def s_integrals(K, D, tau):
    """S(tau) = int_0^tau e^{K^T s} D e^{K s} ds by Van Loan: expm([[-K^T, D], [0, K]] tau) = [[., F], [0, e^{K tau}]],
    F = int_0^tau e^{-K^T (tau - s)} D e^{K s} ds, so S = e^{K^T tau} F."""
    n = K.shape[0]
    Z = np.zeros((2 * n, 2 * n))
    Z[:n, :n], Z[:n, n:], Z[n:, n:] = -K.T, D, K
    E = expm(Z * tau)
    return expm(K.T * tau) @ E[:n, n:], E[n:, n:]


def he_vec(modes, z):
    """He_n(z) for all modes; z shape (S, 4) -> (S, M)."""
    kmax = max(max(n) for n in modes)
    He = [np.ones_like(z), z.copy()]
    for k in range(1, kmax):
        He.append(z * He[k] - k * He[k - 1])
    He = np.stack(He[:kmax + 1])
    out = np.ones((z.shape[0], len(modes)))
    for i, n in enumerate(modes):
        for a, c in enumerate(n):
            if c:
                out[:, i] *= He[c, :, a]
    return out


class Fiber:
    """V_2 (even) objects for one frozen bath point."""

    def __init__(self, src):
        self.sec = Sector(src)
        from mqcle.hermite.operator import active_modes
        self.modes = self.sec.modes
        self.M = len(self.modes)
        self.Bu, self.DuW, self.Wd = self.sec.Bu, self.sec.DuW, self.sec.Wd
        self.inv_fact = 1.0 / np.array([float(np.prod([math.factorial(c) for c in n])) for n in self.modes])
        self.deg = np.array([sum(n) for n in self.modes])
        d2 = self.deg == 2
        B2, W2 = self.Bu[d2], np.diag(self.Wd[d2])
        S = np.zeros((4, self.M))
        S[:, d2] = np.linalg.solve(B2.T @ W2 @ B2, B2.T @ W2)
        self.S_sym = S                                   # standard PBME (Weyl-symbol) readout, ignores c_0
        assert np.abs(S @ self.Bu - np.eye(4)).max() < 1e-13
        self.Pphys = self.Bu @ self.DuW                  # W-orthogonal projector onto the physical sector
        allm = active_modes(2, 2)
        self._ev = [allm.index(m) for m in self.modes]
        upa, dna = ladders(allm)
        self._up2 = np.einsum("amk,bkn->abmn", upa, upa)[:, :, self._ev][:, :, :, self._ev]
        big = active_modes(2, 4)
        upb, dnb = ladders(big)
        mult = upb + dnb
        sel = [big.index(m) for m in self.modes]
        self._zz = np.einsum("amk,bkn->abmn", mult, mult)[:, :, sel][:, :, :, sel]
        # degree-2 pair structure for the Wick formula
        self._pairs = []
        for n in self.modes:
            ax = [a for a, c in enumerate(n) for _ in range(c)]
            self._pairs.append(tuple(ax))
        assert self._pairs[0] == () and all(len(p_) == 2 for p_ in self._pairs[1:])
        self._ia = np.array([p_[0] for p_ in self._pairs[1:]])
        self._ib = np.array([p_[1] for p_ in self._pairs[1:]])
        self._dab = (self._ia == self._ib).astype(float)

    # ---- operators on V_2 --------------------------------------------------------------------------
    def ops(self, b, f_list, a_list, t_list, conv="traceless"):
        """R_H, [G_H,j] (exact), [G^A_j] = P2 (PBME force) P2, [U_j] = P2 (1/4 dH:a+a+) P2 (vacuum -> degree 2)."""
        RH, GH = self.sec.hermite(b, f_list, a_list, t_list, tr=0.0, convention=conv)
        GA, U = [], []
        for f, a, t in zip(f_list, a_list, t_list):
            if conv == "traceless":
                dH, dvb = real_form_vec(f), a + t
            else:
                dH, dvb = real_form_vec(f, tr=t), a
            zz = np.einsum("ab,abmn->mn", dH, self._zz) - np.trace(dH) * np.eye(self.M)
            GA.append(dvb * np.eye(self.M) + 0.25 * zz)
            U.append(0.25 * np.einsum("ab,abmn->mn", dH, self._up2))
        GA, U = np.array(GA), np.array(U)
        assert np.abs(GA - GH - U).max() < 1e-12            # Zeno generator identity on V_2
        return RH, GH, GA, U

    # ---- closed-form PBME fiber matrix -------------------------------------------------------------
    def wick_M(self, kvec, tau, K, D_list, s_list, chunk=8192):
        """M(k, tau) for k of shape (nk, nd); returns (nk, 11, 11) complex."""
        kvec = np.atleast_2d(np.asarray(kvec, float))
        nk = kvec.shape[0]
        Sj, U = [], None
        for D in D_list:
            S, U = s_integrals(K, D, tau)
            Sj.append(S)
        Sj = np.array(Sj)                                   # (nd, 4, 4)
        s_arr = np.asarray(s_list, float)
        out = np.empty((nk, self.M, self.M), complex)
        I4 = np.eye(4)
        for c0 in range(0, nk, chunk):
            kk = kvec[c0:c0 + chunk]
            Sk = np.einsum("kj,jab->kab", kk, Sj)
            lam, V = np.linalg.eigh(Sk)                     # real symmetric
            fac = 1.0 - 0.5j * lam                          # eigenvalues of A
            pref = np.exp(1j * tau * (kk @ s_arr)) * np.prod(fac ** -0.5, axis=1)
            Sig = np.einsum("kab,kb,kcb->kac", V, 1.0 / fac, V)          # A^-1 (complex symmetric)
            Gyy = np.einsum("ab,kbc,dc->kad", U, Sig, U)
            Gyz = np.einsum("ab,kbc->kac", U, Sig)
            Gzz = Sig
            E = np.empty((kk.shape[0], self.M, self.M), complex)
            A_, B_ = self._ia, self._ib                                  # degree-2 modes: axes (a, b)
            gyy = Gyy[:, A_, B_] - self._dab[None, :]                   # (nk, 10)
            gzz = Gzz[:, A_, B_] - self._dab[None, :]
            E[:, 0, 0] = 1.0
            E[:, 0, 1:] = gzz
            E[:, 1:, 0] = gyy
            E[:, 1:, 1:] = (gyy[:, :, None] * gzz[:, None, :]
                            + Gyz[:, A_[:, None], A_[None, :]] * Gyz[:, B_[:, None], B_[None, :]]
                            + Gyz[:, A_[:, None], B_[None, :]] * Gyz[:, B_[:, None], A_[None, :]])
            out[c0:c0 + chunk] = pref[:, None, None] * self.inv_fact[None, :, None] * E
        return out

    # ---- readouts ------------------------------------------------------------------------------------
    def read_sym(self, c):
        return np.einsum("um,...m->...u", self.S_sym, c)

    def read_W(self, c):
        return np.einsum("um,...m->...u", self.DuW, c)


def u_propagate(kvec, t, Om, G_list, u0hat, chunk=65536):
    """Exact subsystem QCLE at frozen R in Fourier space: u(k,t) = exp(t (Om + i sum_j k_j G_j)) u(k,0)."""
    kvec = np.atleast_2d(kvec)
    out = np.empty(u0hat.shape, complex)
    for c0 in range(0, kvec.shape[0], chunk):
        kk = kvec[c0:c0 + chunk]
        Hh = -1j * Om[None] + np.einsum("kj,jab->kab", kk, np.asarray(G_list))     # Hermitian: X = i Hh
        lam, V = np.linalg.eigh(Hh)
        out[c0:c0 + chunk] = np.einsum("kab,kb,kcb,kc->ka", V, np.exp(1j * t * lam), V.conj(), u0hat[c0:c0 + chunk])
    return out


def fft_grid(N, L):
    """P grid P_m = -L + m dP (m < N) in 2-D and the matching angular wavenumbers (fft order)."""
    dP = 2 * L / N
    P = -L + dP * np.arange(N)
    k = 2 * np.pi * np.fft.fftfreq(N, d=dP)
    return P, k, dP


def to_P(fhat, k1, k2, L, dP):
    """Inverse continuous FT on the grid: f(P_m) = (1/(2pi)^2) int e^{i k.P} fhat dk  (fhat on fft-ordered k grid)."""
    ph = np.exp(-1j * L * k1)[:, None] * np.exp(-1j * L * k2)[None, :]
    return np.fft.ifft2(fhat * ph, axes=(0, 1)) / dP ** 2
