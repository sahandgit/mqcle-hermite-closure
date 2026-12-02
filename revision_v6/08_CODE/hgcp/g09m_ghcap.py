r"""G09-M (GHCAP) research helper: regraded mapping-Hermite grades, ladder and symmetric-power representations,
nuclear Hermite jets with grade-conditioned births, and an independent Fourier reference (frozen R).

Conventions (runbook S20261115-01): z = (r1, r2, p1, p2); y = sqrt(2) z; chi_n(y) = prod He_{n_l}(y_l)/sqrt(n_l!)
is orthonormal in L^2(mu), mu = phi^2 / int phi^2 (Hilbert-Schmidt); grade K = |n|.  Force on amplitudes (source form,
decided in M-A): a_j + Gamma_K(H_j)/2; rotation Gamma_K(B).  Nuclear functions Phi_nu(P; c, w) are orthonormal
physicists' Hermite functions; D_j[mu, nu] = <Phi_mu, d_Pj Phi_nu>.  Standalone: the submitted package is not imported.
"""
from __future__ import annotations

import itertools
import math
from functools import lru_cache

import numpy as np
from numpy.polynomial import hermite_e as HE
import scipy.sparse as sps
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

A_SCAL = np.array([0.15, -0.10])
W0 = 0.75
J4 = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
HX = np.diag([1.0, -1.0, 1.0, -1.0])
HY = np.zeros((4, 4))
HY[0, 1] = HY[1, 0] = HY[2, 3] = HY[3, 2] = 0.5


# ------------------------------------------------------------------------------------------------ grades and ladders
@lru_cache(None)
def grade_modes(K: int, d: int = 4):
    return tuple(sorted((m for m in itertools.product(range(K + 1), repeat=d) if sum(m) == K), reverse=True))


def all_modes(Kmax: int, d: int = 4):
    return [m for K in range(Kmax + 1) for m in grade_modes(K, d)]


def gamma(C, K: int, d: int = 4):
    """Gamma_K(C) = sum_il C_il b_i^dag b_l on grade K (normalised occupation basis, ladder formula)."""
    C = np.asarray(C)
    modes = grade_modes(K, d)
    ix = {m: i for i, m in enumerate(modes)}
    G = np.zeros((len(modes), len(modes)), dtype=np.result_type(C.dtype, float))
    for c, nu in enumerate(modes):
        for l in range(d):
            if nu[l] == 0:
                continue
            for i in range(d):
                mu = list(nu)
                mu[l] -= 1
                mu[i] += 1
                G[ix[tuple(mu)], c] += C[i, l] * math.sqrt(nu[l] * (nu[i] + 1 - (i == l)))
    return G


@lru_cache(None)
def _perm_data(K: int, d: int = 4):
    modes = grade_modes(K, d)
    occ = [tuple(i for i in range(d) for _ in range(m[i])) for m in modes]
    fac = np.array([math.prod(math.factorial(x) for x in m) for m in modes], float)
    P = np.array(list(itertools.permutations(range(K))), int).reshape(-1, K) if K else np.zeros((1, 0), int)
    return occ, fac, P


def sym_power(M, K: int, d: int = 4):
    """Sym^K(M)_{mu nu} = perm M[mu, nu] / sqrt(mu! nu!) (normalised symmetric tensor power)."""
    M = np.asarray(M, complex)
    occ, fac, P = _perm_data(K, d)
    n = len(occ)
    S = np.zeros((n, n), complex)
    if K == 0:
        S[0, 0] = 1.0
        return S
    r = np.arange(K)[None, :]
    for a in range(n):
        for b in range(n):
            sub = M[np.ix_(occ[a], occ[b])]
            S[a, b] = np.prod(sub[r, P], axis=1).sum()
    return S / np.sqrt(np.outer(fac, fac))


# ------------------------------------------------------------------------------------------------ He(z) -> chi(y)
def scale_closed(nmax: int):
    """He_n(y/sqrt2) = sum_m s[n, m] He_m(y): closed-form scaling formula."""
    s = np.zeros((nmax + 1, nmax + 1))
    for n in range(nmax + 1):
        for k in range(n // 2 + 1):
            s[n, n - 2 * k] = (2.0 ** (-(n - 2 * k) / 2) * (-0.5) ** k * math.factorial(n)
                               / (math.factorial(k) * math.factorial(n - 2 * k) * 2 ** k))
    return s


def scale_numeric(nmax: int):
    """Same via numpy HermiteE <-> power-basis conversion."""
    s = np.zeros((nmax + 1, nmax + 1))
    for n in range(nmax + 1):
        e = np.zeros(n + 1)
        e[n] = 1.0
        py = HE.herme2poly(e) * 2.0 ** (-np.arange(n + 1) / 2)
        h = HE.poly2herme(py)
        s[n, :len(h)] = h
    return s


def T_matrix(src_modes, dst_modes, s):
    """q = T c: coefficients on chi_m(y) (m in dst_modes) of sum_n c_n He_n(z) (n in src_modes)."""
    T = np.zeros((len(dst_modes), len(src_modes)))
    for b, n in enumerate(src_modes):
        for a, m in enumerate(dst_modes):
            v = 1.0
            for nl, ml in zip(n, m):
                v *= s[nl, ml] * math.sqrt(math.factorial(ml)) if ml <= nl else 0.0
                if v == 0.0:
                    break
            T[a, b] = v
    return T


def poly_z_to_he(poly: dict, nvar: int = 4):
    """{z-monomial exponent: coeff} -> {He_n(z) multi-index: coeff} (exact for these degrees, numpy HermiteE)."""
    out = {}
    for m, c in poly.items():
        acc = {(): c}
        for l in range(nvar):
            e = np.zeros(m[l] + 1)
            e[m[l]] = 1.0
            h = HE.poly2herme(e)
            acc = {key + (k,): v * hk for key, v in acc.items() for k, hk in enumerate(h) if hk != 0}
        for key, v in acc.items():
            out[key] = out.get(key, 0.0) + v
    return out


def grade_slices(Kmax: int):
    sl, i = {}, 0
    for K in range(Kmax + 1):
        sl[K] = slice(i, i + math.comb(K + 3, 3))
        i += math.comb(K + 3, 3)
    return sl


# ------------------------------------------------------------------------------------------------ physical sector
def B2_from_polys(src_modes, T, K2slice):
    """Columns E0, Ex, Ey, Ez (spec Sec. 3) expanded in He_n(z) on src_modes and regraded; returns (B2, grade-0 rows)."""
    def mono(*idx):
        m = [0, 0, 0, 0]
        for i in idx:
            m[i] += 1
        return tuple(m)
    E = [{mono(0, 0): .5, mono(1, 1): .5, mono(2, 2): .5, mono(3, 3): .5, (0, 0, 0, 0): -1.0},
         {mono(0, 1): 1.0, mono(2, 3): 1.0},
         {mono(0, 3): 1.0, mono(1, 2): -1.0},
         {mono(0, 0): .5, mono(2, 2): .5, mono(1, 1): -.5, mono(3, 3): -.5}]
    ix = {m: i for i, m in enumerate(src_modes)}
    C = np.zeros((len(src_modes), 4))
    for a, p in enumerate(E):
        for key, v in poly_z_to_he(p).items():
            C[ix[key], a] += v
    Q = T @ C
    return Q[K2slice], Q


def A_u(f):
    A = np.zeros((4, 4))
    A[0, 1:] = f
    A[1:, 0] = f
    return A


# ------------------------------------------------------------------------------------------------ nuclear jets
def hfun(nmax: int, x):
    x = np.asarray(x, float)
    out = np.zeros((nmax + 1,) + x.shape)
    out[0] = np.pi ** -0.25 * np.exp(-x ** 2 / 2)
    if nmax >= 1:
        out[1] = np.sqrt(2.0) * x * out[0]
    for n in range(1, nmax):
        out[n + 1] = np.sqrt(2.0 / (n + 1)) * x * out[n] - np.sqrt(n / (n + 1)) * out[n - 1]
    return out


def d_elem(mu, nu, j: int, w: float) -> float:
    o = 1 - j
    if mu[o] != nu[o]:
        return 0.0
    if mu[j] == nu[j] - 1:
        return math.sqrt(nu[j]) / (math.sqrt(2.0) * w)
    if mu[j] == nu[j] + 1:
        return -math.sqrt(nu[j] + 1) / (math.sqrt(2.0) * w)
    return 0.0


def dmats(rows, cols, w: float):
    return [np.array([[d_elem(m, n, j, w) for n in cols] for m in rows]).reshape(len(rows), len(cols)) for j in (0, 1)]


def jet_ft(k, A, c, w: float):
    """hat Phi_nu(k; c, w) for nu in A, k (Nk, 2); hat f(k) = int exp(-i k.P) f dP."""
    nmax = max(max(nu) for nu in A)
    hx, hy = hfun(nmax, w * k[:, 0]), hfun(nmax, w * k[:, 1])
    ph = w * 2 * np.pi * np.exp(-1j * (k @ np.asarray(c, float)))
    return np.array([ph * (-1j) ** (nu[0] + nu[1]) * hx[nu[0]] * hy[nu[1]] for nu in A])


def jet_integral(A, w: float):
    h0 = hfun(max(max(nu) for nu in A), np.zeros(1))[:, 0]
    return np.array([(w * 2 * np.pi * (-1j) ** (nu[0] + nu[1]) * h0[nu[0]] * h0[nu[1]]).real for nu in A])


def shell(M: int, kind: str = "total"):
    rng = range(M + 1)
    return [(i, j) for i in rng for j in rng if (i + j <= M if kind == "total" else True)]


class Jets:
    """One mapping block (grade K or the four-field u space) on a moving nuclear Hermite basis, centre c(t) = c0 + v t."""

    def __init__(self, F, a, v, w, A, Q, R=None, norm_scale=1.0, sparse=False):
        self.F = [np.asarray(f, float) for f in F]
        self.d = self.F[0].shape[0]
        self.a, self.v, self.w = np.asarray(a, float), np.asarray(v, float), float(w)
        self.A = [tuple(x) for x in A]
        self.Q = np.array(Q, float).reshape(len(self.A), self.d)
        self.R = None if R is None else np.asarray(R, float)
        self.ns = norm_scale
        self.sparse = sparse
        self.X = [(self.a[j] + self.v[j]) * np.eye(self.d) + self.F[j] for j in (0, 1)]
        self.t, self._ver, self._cache = 0.0, 0, {}

    def gen(self, A=None, sparse=None):
        A = self.A if A is None else A
        D = dmats(A, A, self.w)
        if self.sparse if sparse is None else sparse:
            L = sps.kron(sps.csr_matrix(D[0]), sps.csr_matrix(self.X[0])) + sps.kron(sps.csr_matrix(D[1]),
                                                                                  sps.csr_matrix(self.X[1]))
            if self.R is not None:
                L = L + sps.kron(sps.identity(len(A)), sps.csr_matrix(self.R))
            return sps.csr_matrix(L)
        L = np.kron(D[0], self.X[0]) + np.kron(D[1], self.X[1])
        if self.R is not None:
            L = L + np.kron(np.eye(len(A)), self.R)
        return L

    def candidates(self):
        S, C = set(self.A), []
        for nu in self.A:
            for j in (0, 1):
                for s in (1, -1):
                    mu = list(nu)
                    mu[j] += s
                    mu = tuple(mu)
                    if min(mu) >= 0 and mu not in S and mu not in C:
                        C.append(mu)
        return C

    def residual(self, mu):
        r = np.zeros(self.d)
        for b, nu in enumerate(self.A):
            for j in (0, 1):
                dj = d_elem(mu, nu, j, self.w)
                if dj:
                    r += dj * (self.X[j] @ self.Q[b])
        return r

    def norm(self):
        return float(np.linalg.norm(self.Q))

    def add(self, mu):
        self.A.append(tuple(mu))
        self.Q = np.vstack([self.Q, np.zeros(self.d)])
        self._ver += 1

    def remove(self, idx):
        keep = [i for i in range(len(self.A)) if i not in set(idx)]
        lost = float(np.sum(self.Q[list(idx)] ** 2)) if idx else 0.0
        self.A = [self.A[i] for i in keep]
        self.Q = self.Q[keep]
        self._ver += 1
        return lost

    def prop(self, dt):
        key = (self._ver, dt)
        if key not in self._cache:
            self._cache = {key: expm(dt * self.gen())}
        return self._cache[key]

    def step(self, dt):
        if self.sparse:
            key = ("L", self._ver)
            if key not in self._cache:
                self._cache = {key: self.gen()}
            self.Q = expm_multiply(dt * self._cache[key], self.Q.reshape(-1)).reshape(self.Q.shape)
        else:
            self.Q = (self.prop(dt) @ self.Q.reshape(-1)).reshape(self.Q.shape)
        self.t += dt

    def two_level(self, mu, dt):
        """(actual ||e^{dt L+} J q - J e^{dt L} q||, bound dt||D q|| + dt^2/2 ||D L||_op ||q||) for candidate mu.
        D = L+ J - J L is non-zero only in the rows of mu (Galerkin entries depend on the index pair only)."""
        A, Ap = self.A, self.A + [tuple(mu)]
        L, Lp = self.gen(A, sparse=True), self.gen(Ap, sparse=True)
        n = len(A) * self.d
        q = self.Q.reshape(-1)
        x1 = expm_multiply(dt * Lp, np.concatenate([q, np.zeros(self.d)]))
        x2 = expm_multiply(dt * L, q)
        act = np.linalg.norm(x1 - np.concatenate([x2, np.zeros(self.d)]))
        Dn = Lp[n:, :n]
        bnd = dt * np.linalg.norm(Dn @ q) + dt ** 2 / 2 * np.linalg.norm((Dn @ L).toarray(), 2) * np.linalg.norm(q)
        return float(act), float(bnd)


def run_adaptive(jet: Jets, dt: float, T: float, tol: float, rule: str = "a", remove_tol=None, bound_log=None,
                 callback=None, stats=None):
    """Births before each step (t = n dt): rule a = arg-max above tol (one per step); b = all above tol;
    c = arg-max of the actual two-level difference above tol; none = fixed set.  Returns the birth log."""
    nst = int(round(T / dt))
    log = []
    for s in range(nst):
        if rule != "none":
            C = jet.candidates()
            ind = [dt * jet.ns * np.linalg.norm(jet.residual(mu)) for mu in C]
            if rule == "c" or bound_log is not None:
                tl = [jet.two_level(mu, dt) for mu in C]
                if bound_log is not None:
                    bound_log += [(jet.ns * a_, jet.ns * b_) for a_, b_ in tl]
                    if stats is not None and C:
                        stats["top1_agree"] = stats.get("top1_agree", 0) + int(np.argmax(ind) == np.argmax([x[0] for x in tl]))
                        stats["decisions"] = stats.get("decisions", 0) + 1
            if rule == "a" and ind and max(ind) > tol:
                i = int(np.argmax(ind))
                log.append((s * dt, C[i], ind[i]))
                jet.add(C[i])
            elif rule == "b":
                for i in [i for i in range(len(C)) if ind[i] > tol]:
                    log.append((s * dt, C[i], ind[i]))
                    jet.add(C[i])
            elif rule == "c" and C:
                act = [jet.ns * x[0] for x in tl]
                i = int(np.argmax(act))
                if act[i] > tol:
                    log.append((s * dt, C[i], ind[i], act[i]))
                    jet.add(C[i])
        jet.step(dt)
        if remove_tol is not None:
            nrm = np.linalg.norm(jet.Q, axis=1) * jet.ns
            idx = [i for i in range(len(jet.A)) if nrm[i] < remove_tol and jet.A[i] != (0, 0)]
            if idx:
                n2 = float(np.sum(jet.Q ** 2))
                lost = jet.remove(idx)
                log.append((round((s + 1) * dt, 12), "remove", len(idx), lost))
                if stats is not None:
                    stats["removed_norm2"] = stats.get("removed_norm2", 0.0) + lost
                    stats["ledger"] = max(stats.get("ledger", 0.0), abs(n2 - lost - float(np.sum(jet.Q ** 2))))
        if callback is not None:
            callback(jet, s + 1)
    return log


# ------------------------------------------------------------------------------------------------ Fourier reference
def kgrid(L: float, dk: float):
    x = np.arange(-L, L + dk / 2, dk)
    KX, KY = np.meshgrid(x, x, indexing="ij")
    return np.stack([KX.ravel(), KY.ravel()], 1)


def fourier_ref(k, F, a, q0, w, T, R=None, method="expm", chunk=4096):
    """hat q(k, T) = e^{iTk.a} expm(T (R + i sum k_j F_j)) q0 hat Phi_00(k; 0, w); returns (d, Nk)."""
    q0 = np.asarray(q0, complex)
    phi0 = jet_ft(k, [(0, 0)], np.zeros(2), w)[0]
    out = np.empty((len(q0), len(k)), complex)
    out_m = [np.empty((len(q0), len(k)), complex) for _ in np.atleast_1d(T)]

    if method == "expm":
        for i, kk in enumerate(k):
            M = 1j * (kk[0] * F[0] + kk[1] * F[1])
            if R is not None:
                M = M + R
            out[:, i] = expm(T * M) @ q0
    else:
        for s in range(0, len(k), chunk):
            kk = k[s:s + chunk]
            Hk = (kk[:, 0, None, None] * F[0] + kk[:, 1, None, None] * F[1]).astype(complex)
            if R is not None:
                Hk = Hk - 1j * np.asarray(R)[None]      # R real skew: R + i k.F = i (k.F - i R), Hermitian
            lam, V = np.linalg.eigh(Hk)
            c = np.einsum("kba,b->ka", V.conj(), q0)
            Ts = np.atleast_1d(T)
            for it, t in enumerate(Ts):
                blk = np.einsum("kab,kb->ak", V, np.exp(1j * t * lam) * c)
                if np.ndim(T) == 0:
                    out[:, s:s + chunk] = blk
                else:
                    out_m[it][:, s:s + chunk] = blk
    if method != "expm" and np.ndim(T) == 1:
        return [o * (np.exp(1j * t * (k @ np.asarray(a, float))) * phi0)[None, :] for o, t in zip(out_m, T)]
    return out * (np.exp(1j * T * (k @ np.asarray(a, float))) * phi0)[None, :]


def jets_ft(k, jet: Jets):
    return jet.Q.T @ jet_ft(k, jet.A, jet.v * jet.t, jet.w)


def rel_err(approx, ref):
    return float(np.sqrt(np.sum(np.abs(approx - ref) ** 2) / np.sum(np.abs(ref) ** 2)))
