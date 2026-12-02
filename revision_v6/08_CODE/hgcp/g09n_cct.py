r"""G09-N track N2: closure-corrected trajectories (CCT) on the frozen-R toy.

PBME trajectories at frozen R: z(t) = e^{tB} z0 (B = J H0), P_j(t) = P0_j - t a_j - (1/4) z0^T Dbar_j(t) z0 with
Dbar_j(t) = int_0^t e^{s B^T} D_j e^{s B} ds (traceless D_j = d_j HH).  Observables psi_a(z) e^{-i k.P} with the W-dual
readout psi_a.  CCT adds the first-order Dyson term in the closure excess operator, moved to the observable side:
    delta u_a(k,t) = int_0^t ds E_traj[(L_ex^dag O_{t-s})(x_s)],  L_ex^dag = +(1/4) sum_j D_j,ik d_zi d_zk d_Pj.
Expectations over z0 ~ phi p0 are evaluated analytically (complex-covariance Gaussian, products of <= 3 quadratic forms)
or by Monte Carlo trajectories with signed weights p0(z0).  Exact reference: four-field symbol exponential.
"""
from __future__ import annotations

import numpy as np

from hgcp.g09g_sector import u_form

J4 = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
A_SCAL = np.array([0.15, -0.10])
SIG = 0.75
DX = np.diag([1.0, -1.0, 1.0, -1.0])
DY = np.zeros((4, 4))
DY[0, 1] = DY[1, 0] = DY[2, 3] = DY[3, 2] = 0.5
D = np.array([DX, DY])
FVEC = [np.array([0.0, 0.0, 1.0]), np.array([0.5, 0.0, 0.0])]
U0 = np.array([1.0, 0.0, 0.0, 1.0])
# initial physical amplitude p0 = z1^2 + z3^2 - 1 (u0 = (1,0,0,1)); W-dual readout quadratic forms (A, c)
AP, CP = np.diag([1.0, 0.0, 1.0, 0.0]), -1.0


def _sym(M):
    return 0.5 * (M + np.swapaxes(M, -1, -2))


def readout_forms():
    A0 = np.eye(4) / 4
    Ax = np.zeros((4, 4)); Ax[0, 1] = Ax[1, 0] = Ax[2, 3] = Ax[3, 2] = 0.25
    Ay = np.zeros((4, 4)); Ay[0, 3] = Ay[3, 0] = 0.25; Ay[1, 2] = Ay[2, 1] = -0.25
    Az = np.diag([0.25, -0.25, 0.25, -0.25])
    return [(A0, -1.0), (Ax, 0.0), (Ay, 0.0), (Az, 0.0)]


def h_real(b):
    h = np.array([[b[2], b[0]], [b[0], -b[2]]])
    return np.block([[h, np.zeros((2, 2))], [np.zeros((2, 2)), h]])


class Rot:
    """B = J H0 (skew); e^{sB} and Dbar_j(s) exactly via the eigen-decomposition of B."""

    def __init__(self, b):
        self.B = J4 @ h_real(b)
        w, V = np.linalg.eig(self.B)
        self.w, self.V, self.Vi = w, V, np.linalg.inv(V)

    def expB(self, s):
        return (self.V * np.exp(self.w * s)) @ self.Vi

    def Dbar(self, t):
        out = []
        for Dj in D:
            # e^{sB^T} = e^{-sB} for skew B;  int_0^t e^{-sB} Dj e^{sB} ds
            W = self.Vi @ Dj @ self.V
            dw = self.w[None, :] - self.w[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                f = np.where(np.abs(dw) < 1e-14, t, (np.exp(dw * t) - 1.0) / dw)
            out.append(np.real(self.V @ (W * f) @ self.Vi))
        return np.array(out)


def gauss_moments(Qbar):
    """Normaliser N = E_phi[e^{(i/4) z^T Qbar z}] and covariance Sigma of the tilted Gaussian, batch (B,4,4)."""
    Lam = np.eye(4)[None] - 0.5j * Qbar
    ev = np.linalg.eigvalsh(Qbar)
    N = np.prod((1.0 - 0.5j * ev) ** -0.5, axis=1)
    return N, np.linalg.inv(Lam)


def _tr(A, B=None):
    return np.trace(A, axis1=-2, axis2=-1) if B is None else np.einsum("...ij,...ji->...", A, B)


def E1(A, c, S):
    return _tr(A @ S) + c


def E2(A1, c1, A2, c2, S):
    return E1(A1, c1, S) * E1(A2, c2, S) + 2 * _tr(A1 @ S, A2 @ S)


def E3(A1, c1, A2, c2, A3, c3, S):
    m1, m2, m3 = E1(A1, c1, S), E1(A2, c2, S), E1(A3, c3, S)
    T12, T13, T23 = _tr(A1 @ S, A2 @ S), _tr(A1 @ S, A3 @ S), _tr(A2 @ S, A3 @ S)
    return m1 * m2 * m3 + 2 * (m1 * T23 + m2 * T13 + m3 * T12) + 8 * _tr(A1 @ S @ A2 @ S @ A3 @ S)


def kgrid(L, dk):
    x = np.arange(-L, L + dk / 2, dk)
    KX, KY = np.meshgrid(x, x, indexing="ij")
    return np.stack([KX.ravel(), KY.ravel()], 1)


def ghat(k, sig=SIG):
    return np.exp(-0.5 * sig ** 2 * np.sum(k * k, 1))


def exact(k, t, b):
    """u^(k,t) = exp(t (Omega + i k.G)) u0 ghat(k), via eigh of the Hermitian -i(Omega + i k.G)."""
    Om, G = u_form(b, FVEC, list(A_SCAL), [0.0, 0.0])
    Hk = -1j * Om[None] + k[:, 0, None, None] * G[0] + k[:, 1, None, None] * G[1]
    lam, V = np.linalg.eigh(Hk)
    c = np.einsum("kba,b->ka", V.conj(), U0.astype(complex))
    return (np.einsum("kab,kb->ka", V, np.exp(1j * t * lam) * c) * ghat(k)[:, None])


def pbme_cct(k, t, b, ns=16):
    """Analytic PBME and PBME + first-order CCT readouts (Nk, 4) at time t."""
    rot = Rot(b)
    Q = np.einsum("kj,jab->kab", k, D)
    Dt = rot.Dbar(t)
    Qt = np.einsum("kj,jab->kab", k, Dt)
    N, S = gauss_moments(Qt)
    Et = rot.expB(t).real
    pref = ghat(k) * np.exp(1j * t * (k @ A_SCAL)) * N
    forms = readout_forms()
    pb = np.empty((len(k), 4), complex)
    cc = np.zeros((len(k), 4), complex)
    xg, wg = np.polynomial.legendre.leggauss(ns)
    ss, ws = 0.5 * t * (xg + 1), 0.5 * t * wg
    for a, (Aa, ca) in enumerate(forms):
        Apsi = Et.T @ Aa @ Et                              # psi_a(e^{tB} z) = z^T Apsi z + ca
        pb[:, a] = E2(AP, CP, Apsi, ca, S)
        Ha = 2 * Aa
        acc = np.zeros(len(k), complex)
        for s, w in zip(ss, ws):
            tau = t - s
            Es, Etau = rot.expB(s).real, rot.expB(tau).real
            Qbt = np.einsum("kj,jab->kab", k, rot.Dbar(tau))
            Ht = Etau.T @ Ha @ Etau
            S1 = Es.T[None] @ _sym(Ht[None] @ Q @ Qbt) @ Es[None]
            S2 = Es.T[None] @ (Qbt @ Q @ Qbt) @ Es[None]
            term = (_tr(Q @ Ht[None]) * E1(AP, CP, S) + 1j * E2(AP, CP, S1, 0.0, S)
                    + 0.5j * _tr(Q @ Qbt) * E2(AP, CP, Apsi, ca, S) - 0.25 * E3(AP, CP, Apsi, ca, S2, 0.0, S))
            acc += w * term
        cc[:, a] = -0.25j * acc
    return pb * pref[:, None], (pb + cc) * pref[:, None]


def rel(a, ref):
    return float(np.sqrt(np.sum(np.abs(a - ref) ** 2) / np.sum(np.abs(ref) ** 2)))


def mc_b0(k, t, N, seed, chunk=25000):
    """Monte Carlo trajectories at b = 0: z ~ N(0, I), signed weights p0(z); returns {'pb','cc': (mean, var)} with
    mean (Nk, 4) readouts and var the variance of the sample mean.  |e^{i phase}| = 1, so second moments need no k-sum;
    the CCT correction is a polynomial in k with per-trajectory coefficients (14 monomials up to cubic order)."""
    rng = np.random.default_rng(seed)
    forms = readout_forms()
    trQH = np.array([[np.trace(D[j] @ (2 * Aa)) for j in range(2)] for Aa, _ in forms])     # (4, 2)
    trQQ = np.array([[np.trace(D[i] @ D[j]) for j in range(2)] for i in range(2)])
    DD = np.einsum("aij,bjk->abik", D, D)
    DDD = np.einsum("abij,cjk->abcik", DD, D)
    kx, ky = k[:, 0], k[:, 1]
    K = np.array([kx, ky] + [k[:, a] * k[:, b] for a in range(2) for b in range(2)]
                 + [k[:, a] * k[:, b] * k[:, c] for a in range(2) for b in range(2) for c in range(2)])   # (14, Nk)
    kap = np.vstack([np.ones(len(k)), K])                                                   # (15, Nk)
    S1 = np.zeros((4, len(k), 15), complex)
    G2 = np.zeros((4, 15, 15), complex)
    P1 = np.zeros((4, len(k)), complex)
    P2 = np.zeros(4)
    done = 0
    while done < N:
        n = min(chunk, N - done)
        z = rng.standard_normal((n, 4))
        w = z[:, 0] ** 2 + z[:, 2] ** 2 - 1.0
        qj = np.einsum("ni,jik,nk->nj", z, D, z)
        ph = np.exp(0.25j * t * (qj @ k.T))                                                 # (n, Nk)
        zq3 = np.einsum("ni,abcik,nk->nabc", z, DDD, z).reshape(n, 8)
        for a, (Aa, ca) in enumerate(forms):
            psi = np.einsum("ni,ik,nk->n", z, Aa, z) + ca
            zHq2 = np.einsum("ni,ij,abjk,nk->nab", z, 2 * Aa, DD, z).reshape(n, 4)
            g = np.empty((n, 15), complex)
            g[:, 0] = psi
            g[:, 1:3] = (-0.25j * t) * trQH[a][None, :]
            g[:, 3:7] = -0.25j * (0.5j * t ** 2 * zHq2 + 0.25j * t ** 2 * psi[:, None] * trQQ.reshape(1, 4))
            g[:, 7:15] = -0.25j * (-t ** 3 / 12.0) * psi[:, None] * zq3
            wg = w[:, None] * g
            S1[a] += ph.T @ wg
            G2[a] += wg.T @ np.conj(wg)
            P1[a] += ph.T @ (w * psi)
            P2[a] += np.sum((w * psi) ** 2)
        done += n
    pref = ghat(k) * np.exp(1j * t * (k @ A_SCAL))
    out = {}
    m_pb = (P1 / N).T
    v_pb = np.broadcast_to(((P2 / N)[None, :] - np.abs(m_pb) ** 2) / N, m_pb.shape)
    m_cc = np.einsum("akm,mk->ka", S1, kap) / N
    e2 = np.real(np.einsum("mk,amn,nk->ka", kap, G2, kap)) / N
    v_cc = (e2 - np.abs(m_cc) ** 2) / N
    out["pb"] = (m_pb * pref[:, None], v_pb * np.abs(pref[:, None]) ** 2)
    out["cc"] = (m_cc * pref[:, None], v_cc * np.abs(pref[:, None]) ** 2)
    return out
