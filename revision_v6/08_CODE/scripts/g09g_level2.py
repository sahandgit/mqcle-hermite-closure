#!/usr/bin/env python3
"""G09-G Level II: the full composition (stream + rotation + combined force) on a 1-D linear vibronic model.

Model (M = omega = hbar = 1): H = P^2/2 + R^2/2 + c1 R + (g R + eps) sz + Delta sx, i.e. h(R) = c1 R I + b(R).sigma,
b = (Delta, 0, g R + eps).  H is quadratic in (R, P) and the coupling is linear in R, so the QCLE is exact: the
partial Wigner transform of the exact quantum density obeys it.  Initial state: coherent state (R0, P0) on diabat 0.

Discretization (common nuclear mesh for every component): Fourier collocation in R on [-LR, LR) (Nyquist
derivative removed) x Legendre DG in P on [-LP, LP) (orthonormal basis, central flux, periodic, nonuniform h and p).
Semi-discrete operator (4 fields u, Euclidean-skew):
    L_h = -(1/M) D_R (x) X_P + sum_i e_i e_i^T (x) [Omega(R_i) (x) I + G(R_i) (x) S_P],
X_P the Galerkin matrix of multiplication by P; the 11-field Hermite lift uses R_H, G_H (G-skew; propagated in
G-orthonormal coordinates y = Lg^T c).  Exact substeps: stream = per-Gauss-node Fourier shift (X_P is diagonal in
the Gauss nodes of each cell); rotation+force = per (R_i, eigenvalue i mu of S_P) small exponentials.
Propagators: strangA = stream(dt/2) RF(dt) stream(dt/2) (recommended); strangB = stream(dt/2) rot(dt/2) F(dt) rot(dt/2)
stream(dt/2) (the specification's composition); lie = stream(dt) RF(dt); yoshida4 = strangA triple jump; cheb =
unsplit Chebyshev-Bessel of L_h (semi-discrete exact to 1e-12).
Reference: exact quantum dynamics in a harmonic-oscillator basis, partial Wigner transform by quadrature, L2
projection onto the DG space at every collocation node.
Parts: ref | timeR | timeU | spaceP | spaceR | equiv | adapt
Usage: g09g_level2.py OUTDIR PART [--src SUBMITTED_ROOT]
v2: the rotation+force substep and the unsplit operator use real GEMMs and batched matmul instead of complex
GEMMs and einsum (same operations up to roundoff; about 5x faster in the VM).  v1: superseded/g09g_level2_v1.py.
"""
import sys
sys.dont_write_bytecode = True          # never write caches into the submitted package
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
from hgcp import legendre as lg  # noqa: E402
from hgcp.chebyshev import cheb_expm_skew, choose_degree  # noqa: E402
from hgcp.g09g_sector import Sector, skew_exp_batched, u_form  # noqa: E402

PAR = dict(c1=0.3, g=0.6, eps=0.2, Delta=0.4, R0=1.0, P0=0.5)
T_END = 2 * np.pi
LR = LP = 8.0
NHO = 100


# ----------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------
def model_at(R):
    """b (3,), f (3,), a = dV_b/dR, t = d(tr h / 2)/dR, tr = tr h / 2 at a scalar R."""
    p = PAR
    return (np.array([p["Delta"], 0.0, p["g"] * R + p["eps"]]), np.array([0.0, 0.0, p["g"]]), R, p["c1"], p["c1"] * R)


# ----------------------------------------------------------------------------------------------
# exact quantum reference
# ----------------------------------------------------------------------------------------------
def ho_hamiltonian(n):
    p = PAR
    a = np.diag(np.sqrt(np.arange(1, n)), 1)
    X = (a + a.T) / np.sqrt(2.0)
    Hosc = np.diag(np.arange(n) + 0.5)
    I2, In = np.eye(2), np.eye(n)
    sz, sx = np.diag([1.0, -1.0]), np.array([[0.0, 1.0], [1.0, 0.0]])
    return (np.kron(I2, Hosc) + p["c1"] * np.kron(I2, X) + np.kron(sz, p["g"] * X + p["eps"] * In)
            + p["Delta"] * np.kron(sx, In))


def coherent(n, R0, P0):
    al = (R0 + 1j * P0) / np.sqrt(2.0)
    c = np.zeros(n, complex)
    c[0] = np.exp(-abs(al) ** 2 / 2)
    for k in range(1, n):
        c[k] = c[k - 1] * al / np.sqrt(k)
    return c


class Quantum:
    def __init__(self, n=NHO):
        self.n = n
        H = ho_hamiltonian(n)
        self.E, self.V = np.linalg.eigh(H)
        psi0 = np.concatenate([coherent(n, PAR["R0"], PAR["P0"]), np.zeros(n)])
        self.a0 = self.V.T @ psi0

    def coeffs(self, t):
        return (self.V @ (np.exp(-1j * self.E * t) * self.a0)).reshape(2, self.n)

    def populations(self, t):
        c = self.coeffs(t)
        return (np.abs(c) ** 2).sum(axis=1)

    @staticmethod
    def psi_at(c, x):
        """sum_n c_n chi_n(x) by the stable Hermite-function recurrence (memory O(len(x)))."""
        x = np.asarray(x, float)
        h0 = np.pi ** -0.25 * np.exp(-x * x / 2)
        h1 = np.sqrt(2.0) * x * h0
        out = c[0] * h0 + c[1] * h1
        for k in range(1, len(c) - 1):
            h0, h1 = h1, np.sqrt(2.0 / (k + 1)) * x * h1 - np.sqrt(k / (k + 1)) * h0
            out = out + c[k + 1] * h1
        return out

    def wigner_u(self, t, Rn, Pq, dy=0.05, Y=24.0):
        """u = (u0, ux, uy, uz) of the partial Wigner transform at (Rn x Pq), shape (4, nR, nq)."""
        c = self.coeffs(t)
        y = np.arange(-Y, Y + dy / 2, dy)
        Xm = (Rn[:, None] - y[None, :] / 2).ravel()
        Xp = (Rn[:, None] + y[None, :] / 2).ravel()
        sh = (len(Rn), len(y))
        pm = [self.psi_at(c[s], Xm).reshape(sh) for s in range(2)]
        pp = [self.psi_at(c[s], Xp).reshape(sh) for s in range(2)]
        E = np.exp(1j * np.outer(y, Pq)) * (dy / (2 * np.pi))
        rho = {(a, b): (pm[a] * np.conj(pp[b])) @ E for a in range(2) for b in range(2)}
        u0 = (rho[0, 0] + rho[1, 1]).real
        uz = (rho[0, 0] - rho[1, 1]).real
        return np.stack([u0, 2 * rho[0, 1].real, -2 * rho[0, 1].imag, uz]), \
            max(np.abs(rho[0, 0].imag).max(), np.abs(rho[1, 1].imag).max())


# ----------------------------------------------------------------------------------------------
# discretization
# ----------------------------------------------------------------------------------------------
class PMesh:
    """1-D periodic DG mesh on [-LP, LP): edges e_0 < ... < e_n (e_n = e_0 + 2 LP), degrees p_K, parent ids."""

    def __init__(self, edges, degs, ids=None, parent_of=None):
        self.e = np.asarray(edges, float)
        self.p = np.asarray(degs, int)
        self.nc = len(self.p)
        self.h = np.diff(self.e)
        self.c = 0.5 * (self.e[1:] + self.e[:-1])
        self.off = np.concatenate([[0], np.cumsum(self.p + 1)]).astype(int)
        self.n = int(self.off[-1])
        self.ids = list(range(self.nc)) if ids is None else list(ids)
        self.parent_of = {} if parent_of is None else dict(parent_of)    # child id -> parent id (split tree)

    @classmethod
    def uniform(cls, ncell, p, lp=None):
        lp = LP if lp is None else lp
        return cls(np.linspace(-lp, lp, ncell + 1), [p] * ncell)

    def S(self):
        """Central-flux derivative (test index = row), skew."""
        S = np.zeros((self.n, self.n))
        for K in range(self.nc):
            p, h = int(self.p[K]), self.h[K]
            l, r = lg.edge_values(p)
            D0 = -lg.derivative_matrix(p) + 0.5 * (np.outer(r, r) - np.outer(l, l))
            sK = slice(self.off[K], self.off[K + 1])
            S[sK, sK] += (2.0 / h) * D0
            Kp = (K + 1) % self.nc
            pp, hp = int(self.p[Kp]), self.h[Kp]
            lp, _ = lg.edge_values(pp)
            sKp = slice(self.off[Kp], self.off[Kp + 1])
            blk = np.outer(r, lp) / np.sqrt(h * hp)
            S[sK, sKp] += blk
            S[sKp, sK] -= blk.T
        return S

    def nodes(self):
        """Block-orthogonal Q (u_nodes = u @ Q) and node positions (eigen-decomposition of X_P)."""
        Q = np.zeros((self.n, self.n))
        Pn = np.zeros(self.n)
        for K in range(self.nc):
            p = int(self.p[K])
            x, w = lg.gauss(p + 1)
            V, _ = lg.basis(p, x)
            sK = slice(self.off[K], self.off[K + 1])
            Q[sK, sK] = V.T * np.sqrt(w)[None, :]
            Pn[sK] = self.c[K] + 0.5 * self.h[K] * x
        return Q, Pn

    def X(self):
        Q, Pn = self.nodes()
        return (Q * Pn[None, :]) @ Q.T

    def quad(self, extra=8):
        """Quadrature nodes per cell and the projection matrix Pi (n x nq): coefficients = values @ Pi^T."""
        pts, rows = [], []
        Pi_blocks = []
        for K in range(self.nc):
            p = int(self.p[K])
            x, w = lg.gauss(p + extra)
            V, _ = lg.basis(p, x)
            pts.append(self.c[K] + 0.5 * self.h[K] * x)
            Pi_blocks.append(np.sqrt(0.5 * self.h[K]) * (V * w[:, None]).T)    # (p+1, nq_K)
        pts = np.concatenate(pts)
        Pi = np.zeros((self.n, len(pts)))
        q0 = 0
        for K, B in enumerate(Pi_blocks):
            Pi[self.off[K]:self.off[K + 1], q0:q0 + B.shape[1]] = B
            q0 += B.shape[1]
        return pts, Pi

    def avg_weights(self):
        w = np.zeros(self.n)
        w[self.off[:-1]] = np.sqrt(self.h)
        return w


def transfer(src: PMesh, dst: PMesh) -> np.ndarray:
    """L2 projection V(src) -> V(dst) for nested meshes (either direction), exact Gauss rules."""
    T = np.zeros((dst.n, src.n))
    for Kd in range(dst.nc):
        for Ks in range(src.nc):
            a, b = max(dst.e[Kd], src.e[Ks]), min(dst.e[Kd + 1], src.e[Ks + 1])
            if b - a <= 1e-14 * (dst.h[Kd] + src.h[Ks]):
                continue
            pd, ps = int(dst.p[Kd]), int(src.p[Ks])
            x, w = lg.gauss(max(pd, ps) + 1)
            s = 0.5 * (a + b) + 0.5 * (b - a) * x
            Vd = lg.basis(pd, (2 * (s - dst.c[Kd]) / dst.h[Kd]))[0] * np.sqrt(2 / dst.h[Kd])
            Vs = lg.basis(ps, (2 * (s - src.c[Ks]) / src.h[Ks]))[0] * np.sqrt(2 / src.h[Ks])
            T[dst.off[Kd]:dst.off[Kd + 1], src.off[Ks]:src.off[Ks + 1]] = 0.5 * (b - a) * (Vd * w[:, None]).T @ Vs
    return T


class Disc:
    """Fourier(R) x DG(P) discretization for nc components with per-node matrices Om[i], G[i] (Euclidean-skew)."""

    def __init__(self, nR, pmesh: PMesh, Om, G, lr=None):
        lr = LR if lr is None else lr
        self.nR, self.pm = nR, pmesh
        self.dR = 2 * lr / nR
        self.R = -lr + self.dR * np.arange(nR)
        k = 2 * np.pi * np.fft.fftfreq(nR, d=self.dR)
        if nR % 2 == 0:
            k[nR // 2] = 0.0
        self.k = k
        self.Om, self.G = np.asarray(Om), np.asarray(G)           # (nR, nc, nc)
        self.nc = self.Om.shape[1]
        self.set_mesh(pmesh)

    def set_mesh(self, pmesh):
        import scipy.sparse as sps
        self.pm = pmesh
        self.SP = pmesh.S()
        self.SPs = sps.csr_matrix(self.SP)
        mu, V = np.linalg.eigh(-1j * self.SP)
        self.mu, self.V = mu, V
        self.Vr, self.Vi = np.ascontiguousarray(V.real), np.ascontiguousarray(V.imag)
        self.VrT, self.ViT = np.ascontiguousarray(V.real.T), np.ascontiguousarray(V.imag.T)
        self.Q, self.Pn = pmesh.nodes()
        self.Xp = pmesh.X()
        self.Xps = sps.csr_matrix(np.where(np.abs(self.Xp) > 1e-15 * np.abs(self.Xp).max(), self.Xp, 0.0))
        self._cache = {}

    # ---- exact substeps -----------------------------------------------------------------------
    def stream(self, u, tau):
        un = u @ self.Q                                              # (nc, nR, nP) nodal in P
        F = np.fft.fft(un, axis=1)
        F *= np.exp(-1j * tau * self.k[:, None] * self.Pn[None, :])[None]
        return np.fft.ifft(F, axis=1).real @ self.Q.T

    def _E(self, kind, tau):
        key = (kind, round(tau, 15))
        E = self._cache.get(key)
        if E is None:
            mu = self.mu
            if kind == "RF":
                Hh = -1j * self.Om[:, None] + mu[None, :, None, None] * self.G[:, None]
                E = skew_exp_batched(Hh, tau)                        # (nR, nP, nc, nc)
            elif kind == "F":
                Hh = mu[None, :, None, None] * self.G[:, None]
                E = skew_exp_batched(Hh.astype(complex), tau)
            elif kind == "rot":
                E = skew_exp_batched(-1j * self.Om, tau).real        # (nR, nc, nc)
            self._cache[key] = E
        return E

    def rf(self, u, tau, kind="RF"):
        """exp(tau (Om (x) I + G (x) S_P)) per collocation node: V^H, small exponentials, V (real GEMMs)."""
        E = self._E(kind, tau)
        nc, nR, nP = u.shape
        U = u.reshape(-1, nP)
        uh = (U @ self.Vr - 1j * (U @ self.Vi)).reshape(nc, nR, nP)          # u V^*
        y = np.matmul(E, np.ascontiguousarray(uh.transpose(1, 2, 0))[..., None])[..., 0]   # (nR, nP, nc)
        Y = y.transpose(2, 0, 1).reshape(-1, nP)
        return (np.ascontiguousarray(Y.real) @ self.VrT - np.ascontiguousarray(Y.imag) @ self.ViT).reshape(nc, nR, nP)

    def rot(self, u, tau):
        return np.matmul(self._E("rot", tau), u.transpose(1, 0, 2)).transpose(1, 0, 2)

    def step(self, u, dt, scheme):
        if scheme == "strangA":
            return self.stream(self.rf(self.stream(u, dt / 2), dt), dt / 2)
        if scheme == "strangB":
            u = self.rot(self.stream(u, dt / 2), dt / 2)
            return self.stream(self.rot(self.rf(u, dt, "F"), dt / 2), dt / 2)
        if scheme == "lie":
            return self.rf(self.stream(u, dt), dt)
        if scheme == "yoshida4":
            c1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
            c0 = 1.0 - 2.0 * c1
            for c in (c1, c0, c1):
                u = self.step(u, c * dt, "strangA")
            return u
        raise ValueError(scheme)

    def run(self, u, T, nsteps, scheme):
        dt = T / nsteps
        for _ in range(nsteps):
            u = self.step(u, dt, scheme)
        return u

    # ---- unsplit operator ------------------------------------------------------------------------
    def apply_L(self, u):
        nc, nR, nP = u.shape
        ud = np.fft.ifft(1j * self.k[None, :, None] * np.fft.fft(u, axis=1), axis=1).real
        out = -(self.Xps @ ud.reshape(-1, nP).T).T.reshape(u.shape)
        out += np.matmul(self.Om, u.transpose(1, 0, 2)).transpose(1, 0, 2)
        su = (self.SPs @ u.reshape(-1, nP).T).T.reshape(u.shape)
        out += np.matmul(self.G, su.transpose(1, 0, 2)).transpose(1, 0, 2)
        return out

    def lam(self):
        st = np.abs(self.k).max() * np.abs(self.Pn).max()
        rf = max(np.linalg.norm(self.Om[i], 2) + np.linalg.norm(self.G[i], 2) * np.abs(self.mu).max()
                 for i in range(self.nR))
        return float(st + rf)

    def cheb(self, u, T, tol=1e-13, zmax=200.0):
        """Unsplit exp(T L_h) u by Chebyshev-Bessel substeps with z = tau Lambda <= zmax (certified tail per
        substep <= tol relative, so the total propagation error is <= nsub * tol in the Euclidean norm)."""
        lam = self.lam()
        nsub = int(np.ceil(T * lam / zmax))
        z = T * lam / nsub
        m = choose_degree(z, tol)[0]
        sh = u.shape
        out = u.reshape(-1).copy()
        for _ in range(nsub):
            out = cheb_expm_skew(lambda v: (self.apply_L(v.reshape(sh)) / lam).reshape(-1), out, z, m)
        return out.reshape(sh), m * nsub

    # ---- functionals --------------------------------------------------------------------------------
    def norm(self, u):
        return float(np.sqrt(self.dR * np.sum(u ** 2)))

    def trace(self, u0):
        return float(self.dR * np.sum(u0 @ self.pm.avg_weights()))


def physical_mats(R):
    Om, G = [], []
    for r in R:
        b, f, a, t, tr = model_at(r)
        o, g = u_form(b, [f], [a], [t])
        Om.append(o)
        G.append(g[0])
    return np.array(Om), np.array(G)


def hermite_mats(sec, R, convention="full"):
    """R_H, G_H in G-orthonormal coordinates (Euclidean-skew / symmetric)."""
    Om, G = [], []
    for r in R:
        b, f, a, t, tr = model_at(r)
        RH, GH = sec.hermite(b, [f], [a], [t], tr=tr, convention=convention)
        Om.append(sec.to_G(RH))
        G.append(sec.to_G(GH[0]))
    return np.array(Om), np.array(G)


def rgrid(nR, lr=None):
    lr = LR if lr is None else lr
    return -lr + (2 * lr / nR) * np.arange(nR)


def reference_dg(q: Quantum, t, R, pm: PMesh):
    pts, Pi = pm.quad()
    U, imag = q.wigner_u(t, R, pts)
    return U @ Pi.T, imag


def rel(a, b, d):
    return float(d.norm(a - b) / max(d.norm(b), 1e-300))


def orders(errs, hs):
    return [float(np.log(e1 / e2) / np.log(h1 / h2)) if e2 > 0 else None
            for e1, e2, h1, h2 in zip(errs[:-1], errs[1:], hs[:-1], hs[1:])]


# ----------------------------------------------------------------------------------------------
# parts
# ----------------------------------------------------------------------------------------------
def part_ref(sec):
    q, q2 = Quantum(NHO), Quantum(NHO + 40)
    out = {"basis_convergence": float(max(np.abs(q.coeffs(t)[:, :NHO] - q2.coeffs(t)[:, :NHO]).max()
                                          for t in (0, T_END / 2, T_END))),
           "tail_weight_T": float(np.sum(np.abs(q2.coeffs(T_END)[:, NHO:]) ** 2))}
    pm = PMesh.uniform(32, 4)
    nR = 64
    d = Disc(nR, pm, *physical_mats(rgrid(nR)))
    pts, Pi = pm.quad()
    U, imag = q.wigner_u(0.0, d.R, pts)
    RR, PP = np.meshgrid(d.R, pts, indexing="ij")
    an = np.exp(-(RR - PAR["R0"]) ** 2 - (PP - PAR["P0"]) ** 2) / np.pi
    out["wigner_t0_maxerr_vs_analytic"] = float(max(np.abs(U[0] - an).max(), np.abs(U[3] - an).max(),
                                                    np.abs(U[1]).max(), np.abs(U[2]).max()))
    out["wigner_imag_diag_max"] = imag
    pops = []
    for t in np.linspace(0, T_END, 9):
        Ut, _ = reference_dg(q, t, d.R, pm)
        p0 = 0.5 * (d.trace(Ut[0]) + d.trace(Ut[3]))
        Uq, _ = q.wigner_u(t, d.R, pm.quad()[0])
        lam_min = float((0.5 * (Uq[0] - np.sqrt(Uq[1] ** 2 + Uq[2] ** 2 + Uq[3] ** 2))).min())
        pops.append({"t": float(t), "P0_quantum": float(q.populations(t)[0]), "P0_wigner_dg": p0,
                     "trace_wigner_dg": d.trace(Ut[0]), "min_eig_rhoW": lam_min,
                     "max_eig_rhoW": float((0.5 * (Uq[0] + np.sqrt(Uq[1] ** 2 + Uq[2] ** 2 + Uq[3] ** 2))).max())})
    out["populations"] = pops
    out["max_pop_diff_wigner_vs_psi"] = max(abs(p["P0_quantum"] - p["P0_wigner_dg"]) for p in pops)
    out["PASS"] = bool(out["basis_convergence"] < 1e-12 and out["wigner_t0_maxerr_vs_analytic"] < 1e-12
                       and out["max_pop_diff_wigner_vs_psi"] < 1e-10)
    return out


def part_time(sec, cfg):
    """Temporal convergence against the unsplit semi-discrete exponential on one mesh.
    cfg 'R': resolved mesh (32 cells, p = 5, nR = 48; spatial error ~6e-6);
    cfg 'U': under-resolved mesh (32 cells, p = 4, nR = 64; spatial error ~2e-3)."""
    q = Quantum()
    nc, p, nR = {"R": (32, 5, 48), "U": (32, 4, 64)}[cfg]
    pm = PMesh.uniform(nc, p)
    R = rgrid(nR)
    d = Disc(nR, pm, *physical_mats(R))
    u0, _ = reference_dg(q, 0.0, R, pm)
    uref, _ = reference_dg(q, T_END, R, pm)
    t0 = time.perf_counter()
    usd, m = d.cheb(u0, T_END)
    out = {"config": cfg, "nR": nR, "ncell": nc, "p": p, "cheb_degree_total": m, "cheb_wall": time.perf_counter() - t0,
           "lambda": d.lam(), "semi_discrete_err_vs_quantum": rel(usd, uref, d),
           "cheb_norm_change": d.norm(usd) / d.norm(u0) - 1}
    plans = {"lie": [16, 32, 64, 128, 256], "strangA": [16, 32, 64, 128, 256], "strangB": [16, 32, 64, 128, 256],
             "yoshida4": [8, 16, 32, 64, 128]}
    res = {}
    for scheme, nlist in plans.items():
        rows = []
        prev = None
        for n in nlist:
            t0 = time.perf_counter()
            u = d.run(u0, T_END, n, scheme)
            wall = time.perf_counter() - t0
            row = {"nsteps": n, "dt": T_END / n, "err_vs_semidiscrete": rel(u, usd, d),
                   "err_vs_quantum": rel(u, uref, d), "norm_change": d.norm(u) / d.norm(u0) - 1,
                   "trace_change": d.trace(u[0]) - d.trace(u0[0]), "wall": wall,
                   "dt_times_lambda": T_END / n * d.lam()}
            if prev is not None:
                row["successive_diff"] = rel(prev, u, d)
            prev = u
            rows.append(row)
        errs = [r["err_vs_semidiscrete"] for r in rows]
        res[scheme] = {"rows": rows, "orders": orders(errs, [r["dt"] for r in rows])}
        po = {"lie": 1, "strangA": 2, "strangB": 2, "yoshida4": 4}[scheme]
        est = rows[-1]["successive_diff"] * 2 ** po / (2 ** po - 1)
        res[scheme]["richardson_estimate_vs_true_second_finest"] = [est, rows[-2]["err_vs_semidiscrete"]]
    out["schemes"] = res
    # structural checks only; observed orders are reported, not asserted
    ok = all(abs(r["norm_change"]) < 1e-11 and abs(r["trace_change"]) < 1e-12 for s in res.values() for r in s["rows"])
    out["PASS"] = bool(ok and abs(out["cheb_norm_change"]) < 1e-10)
    return out


def part_space(sec, sub):
    q = Quantum()
    out = {"sub": sub}
    rows = []
    if sub == "P":
        cfgs = [("h", nc, 3, 64, LP, LR) for nc in (8, 16, 32, 64)] + [("p", 16, p, 64, LP, LR) for p in range(1, 7)]
    else:
        cfgs = [("R", 32, 5, nR, LP, LR) for nR in (24, 32, 48, 64)] + [("box", 40, 5, 60, 10.0, 10.0)]
    for kind, nc, p, nR, lp, lr in cfgs:
        pm = PMesh.uniform(nc, p, lp)
        R = rgrid(nR, lr)
        d = Disc(nR, pm, *physical_mats(R), lr=lr)
        u0, _ = reference_dg(q, 0.0, R, pm)
        uref, _ = reference_dg(q, T_END, R, pm)
        t0 = time.perf_counter()
        usd, m = d.cheb(u0, T_END)
        rows.append({"kind": kind, "ncell": nc, "p": p, "nR": nR, "LP": lp, "LR": lr, "hP": 2 * lp / nc,
                     "ndof": 4 * nR * pm.n, "err_rel": rel(usd, uref, d), "cheb_degree_total": m,
                     "wall": time.perf_counter() - t0, "norm_change": d.norm(usd) / d.norm(u0) - 1,
                     "trace_change": d.trace(usd[0]) - d.trace(u0[0])})
    out["rows"] = rows
    if sub == "P":
        for p in (3,):
            rs = [r for r in rows if r["kind"] == "h" and r["p"] == p]
            out["h_orders_p3"] = orders([r["err_rel"] for r in rs], [r["hP"] for r in rs])
    out["PASS"] = bool(all(abs(r["norm_change"]) < 1e-10 and abs(r["trace_change"]) < 1e-11 for r in rows))
    return out


def part_equiv(sec):
    q = Quantum()
    nR, pm = 64, PMesh.uniform(32, 4)
    R = rgrid(nR)
    d4 = Disc(nR, pm, *physical_mats(R))
    dH = {cv: Disc(nR, pm, *hermite_mats(sec, R, cv)) for cv in ("full", "traceless")}
    u0, _ = reference_dg(q, 0.0, R, pm)
    uref, _ = reference_dg(q, T_END, R, pm)
    Bu, Lg = sec.Bu, sec.Lg
    to_y = lambda c: np.einsum("ab,bij->aij", Lg.T, c)            # noqa: E731
    to_c = lambda y: np.einsum("ab,bij->aij", sec.Lgi, y)         # noqa: E731
    c0 = np.einsum("ab,bij->aij", Bu, u0)
    out = {"nR": nR, "ncell": pm.nc, "p": 4}
    nst = 64
    dt = T_END / nst
    u, y = u0.copy(), {cv: to_y(c0) for cv in dH}
    rows = []
    t4 = t11 = 0.0
    W = sec.Wd
    for s in range(1, nst + 1):
        a = time.perf_counter()
        u = d4.step(u, dt, "strangA")
        t4 += time.perf_counter() - a
        a = time.perf_counter()
        y["full"] = dH["full"].step(y["full"], dt, "strangA")
        t11 += time.perf_counter() - a
        y["traceless"] = dH["traceless"].step(y["traceless"], dt, "strangA")
        if s % 8 == 0:
            c = to_c(y["full"])
            ct = to_c(y["traceless"])
            cflat = c.reshape(sec.M, -1)
            rows.append({"t": s * dt, "c_minus_Bu_u_rel": float(np.linalg.norm(c - np.einsum("ab,bij->aij", Bu, u))
                                                               / np.linalg.norm(c)),
                         "traceless_minus_full_rel": float(np.linalg.norm(ct - c) / np.linalg.norm(c)),
                         "eps_phys_G": sec.eps_phys(cflat, "G"),
                         "normG": float(np.sqrt(d4.dR) * sec.normG(cflat)),
                         "normW": float(np.sqrt(d4.dR * np.einsum("in,i,in->", cflat, W, cflat))),
                         "norm_u": d4.norm(u), "trace_u": d4.trace(u[0]),
                         "trace_DuG": d4.trace((np.einsum("ab,bij->aij", sec.DuG, c))[0]),
                         "err_vs_quantum": rel(u, uref, d4) if s == nst else None})
    out["rows"] = rows
    out["wall_4"], out["wall_11"], out["wall_ratio"] = t4, t11, t11 / t4
    g0 = {"normG": float(np.sqrt(d4.dR) * sec.normG(c0.reshape(sec.M, -1))),
          "normW": float(np.sqrt(d4.dR * np.einsum("in,i,in->", c0.reshape(sec.M, -1), W, c0.reshape(sec.M, -1)))),
          "norm_u": d4.norm(u0), "trace": d4.trace(u0[0])}
    out["initial"] = g0
    out["W_norm_range_rel"] = [min(r["normW"] for r in rows) / g0["normW"], max(r["normW"] for r in rows) / g0["normW"]]
    # unsplit Chebyshev, 11 vs 4
    u_c, m4 = d4.cheb(u0, T_END)
    y_c, m11 = dH["full"].cheb(to_y(c0), T_END)
    out["cheb"] = {"m4": m4, "m11": m11, "lam4": d4.lam(), "lam11": dH["full"].lam(),
                   "c_minus_Bu_u_rel": float(np.linalg.norm(to_c(y_c) - np.einsum("ab,bij->aij", Bu, u_c))
                                             / np.linalg.norm(to_c(y_c)))}
    # positivity of the numerical density at the collocation / Gauss nodes
    un = u @ d4.Q
    lam_min = 0.5 * (un[0] - np.sqrt(un[1] ** 2 + un[2] ** 2 + un[3] ** 2))
    out["min_eig_rhoW_numerical_nodes"] = float(lam_min.min())
    out["PASS"] = bool(all(r["c_minus_Bu_u_rel"] < 1e-12 and r["traceless_minus_full_rel"] < 1e-12
                           and r["eps_phys_G"] < 1e-12 and abs(r["normG"] / g0["normG"] - 1) < 1e-11
                           and abs(r["norm_u"] / g0["norm_u"] - 1) < 1e-11 and abs(r["trace_u"] - g0["trace"]) < 1e-12
                           for r in rows) and out["cheb"]["c_minus_Bu_u_rel"] < 1e-11)
    return out


# ---- adaptivity -------------------------------------------------------------------------------------
def tails(pm: PMesh, X, metric):
    """Top-mode energy per cell (all collocation nodes), components combined with the given metric."""
    t = np.zeros(pm.nc)
    tot = np.zeros(pm.nc)
    for K in range(pm.nc):
        sK = slice(pm.off[K], pm.off[K + 1])
        top = X[:, :, pm.off[K + 1] - 1]                      # (nc, nR) top Legendre mode
        t[K] = float(np.einsum("ar,ab,br->", top, metric, top))
        blk = X[:, :, sK]
        tot[K] = float(np.einsum("arm,ab,brm->", blk, metric, blk))
    return t, tot


def adapt_mesh(pm: PMesh, t, tot, tol_r, tol_c, pmin=1, pmax=6, max_dofs=400, hmin=2 * LP / 128, buffer=1):
    """hp decision on the common mesh: refine (p+1, or split in two at pmax) where t > tol_r * total, plus a
    safety layer of `buffer` neighbouring cells; p-coarsen where t < tol_c * total; merge two sibling cells (same
    parent in the split tree) at pmin whose tails are both below tol_c * total.  Growth is capped by max_dofs
    and hmin (recorded as 'capped')."""
    total = tot.sum()
    flag = t > tol_r * total
    for _ in range(buffer):                                  # safety layer: neighbours of flagged cells
        flag = flag | np.roll(flag, 1) | np.roll(flag, -1)
    edges, degs, ids = [pm.e[0]], [], []
    parent_of = dict(pm.parent_of)
    nxt = max(list(pm.ids) + list(parent_of.keys()) + list(parent_of.values()) + [0]) + 1
    actions = {"p_up": 0, "split": 0, "p_down": 0, "merge": 0, "capped": 0}
    budget = max_dofs - pm.n
    K = 0
    while K < pm.nc:
        p, cid = int(pm.p[K]), pm.ids[K]
        grow = 1 if p < pmax else p + 1
        if flag[K] and (budget < grow or (p >= pmax and pm.h[K] / 2 < hmin)):
            actions["capped"] += 1
            edges.append(pm.e[K + 1]); degs.append(p); ids.append(cid)
            K += 1
            continue
        if flag[K]:
            budget -= grow
            if p < pmax:
                edges.append(pm.e[K + 1]); degs.append(p + 1); ids.append(cid); actions["p_up"] += 1
            else:
                a, b = nxt, nxt + 1
                nxt += 2
                parent_of[a] = parent_of[b] = cid
                edges += [pm.c[K], pm.e[K + 1]]; degs += [p, p]; ids += [a, b]; actions["split"] += 1
            K += 1
            continue
        if (K + 1 < pm.nc and cid in parent_of and pm.ids[K + 1] in parent_of
                and parent_of[cid] == parent_of[pm.ids[K + 1]] and p == pmin and int(pm.p[K + 1]) == pmin
                and t[K] < tol_c * total and t[K + 1] < tol_c * total and not flag[K + 1]):
            par = parent_of.pop(cid)
            parent_of.pop(pm.ids[K + 1])
            edges.append(pm.e[K + 2]); degs.append(p); ids.append(par); actions["merge"] += 1
            K += 2
            continue
        if t[K] < tol_c * total and p > pmin:
            edges.append(pm.e[K + 1]); degs.append(p - 1); ids.append(cid); actions["p_down"] += 1
        else:
            edges.append(pm.e[K + 1]); degs.append(p); ids.append(cid)
        K += 1
    return PMesh(edges, degs, ids, parent_of), actions


def initial_mesh(q, R, pm, tol_r, tol_c, maxit=8, buffer=1):
    """Adapt the starting mesh to the exact initial data (projected afresh after every change)."""
    for _ in range(maxit):
        u0, _ = reference_dg(q, 0.0, R, pm)
        t, tot = tails(pm, u0, np.eye(4))
        new, act = adapt_mesh(pm, t, tot, tol_r, tol_c, buffer=buffer)
        if new.n == pm.n and np.array_equal(new.p, pm.p) and np.allclose(new.e, pm.e):
            break
        pm = new
    return pm


def run_adaptive(d: Disc, x0, metric, T, nsteps, every, tol_r, tol_c, scheme="yoshida4", buffer=1):
    pm = d.pm
    x = x0.copy()
    dt = T / nsteps
    hist, ledger = [], 0.0
    meshes = []
    for s in range(nsteps):
        if s % every == 0:
            t, tot = tails(pm, x, metric)
            new, act = adapt_mesh(pm, t, tot, tol_r, tol_c, buffer=buffer)
            if new.n != pm.n or not (np.array_equal(new.p, pm.p) and np.allclose(new.e, pm.e)):
                Tm = transfer(pm, new)
                xn = x @ Tm.T
                ledger += float(d.dR * (np.einsum("arm,ab,brm->", x, metric, x)
                                        - np.einsum("arm,ab,brm->", xn, metric, xn)))
                x = xn
                pm = new
                d.set_mesh(pm)
            hist.append({"step": s, "ncell": pm.nc, "ndof_P": pm.n, **act})
            meshes.append((pm.e.copy(), pm.p.copy()))
        x = d.step(x, dt, scheme)
    return x, pm, hist, ledger, meshes


def part_adapt(sec):
    q = Quantum()
    nR = 64
    R = rgrid(nR)
    Om4, G4 = physical_mats(R)
    OmH, GH = hermite_mats(sec, R, "full")
    nst, every = 64, 2
    tol_r, tol_c = 2e-6, 2e-9
    pm0 = initial_mesh(q, R, PMesh.uniform(16, 2), tol_r, tol_c)
    out = {"nR": nR, "start_mesh_ncell": pm0.nc, "start_mesh_ndof_P": pm0.n, "nsteps": nst, "scheme": "yoshida4",
           "adapt_every": every, "tol_r": tol_r, "tol_c": tol_c}
    u0, _ = reference_dg(q, 0.0, R, pm0)
    # 4 fields, Euclidean metric
    d4 = Disc(nR, pm0, Om4, G4)
    t0 = time.perf_counter()
    u, pmu, hist_u, led_u, mesh_u = run_adaptive(d4, u0, np.eye(4), T_END, nst, every, tol_r, tol_c)
    out["wall_4"] = time.perf_counter() - t0
    uref, _ = reference_dg(q, T_END, R, pmu)
    out["adaptive_4"] = {"final_ncell": pmu.nc, "final_ndof_P": pmu.n, "mean_ndof_P": float(np.mean([h["ndof_P"] for h in hist_u])),
                         "err_vs_quantum": rel(u, uref, d4), "ledger_sq": led_u,
                         "trace_change": d4.trace(u[0]) - Disc(nR, pm0, Om4, G4).trace(u0[0]),
                         "norm_sq_change": d4.norm(u) ** 2 - float(d4.dR * np.sum(u0 ** 2)),
                         "history": hist_u[::4], "final_degrees": pmu.p.tolist(), "final_edges": pmu.e.round(6).tolist()}
    # 11 fields with the G metric (indicator = half the u indicator): identical decisions expected
    c0 = np.einsum("ab,bij->aij", sec.Bu, u0)
    y0 = np.einsum("ab,bij->aij", sec.Lg.T, c0)
    dHd = Disc(nR, pm0, OmH, GH)
    t0 = time.perf_counter()
    y, pmy, hist_y, led_y, mesh_y = run_adaptive(dHd, y0, 2.0 * np.eye(sec.M), T_END, nst, every, tol_r, tol_c)
    out["wall_11"] = time.perf_counter() - t0
    c = np.einsum("ab,bij->aij", sec.Lgi, y)
    same_meshes = len(mesh_u) == len(mesh_y) and all(np.array_equal(a[1], b[1]) and np.allclose(a[0], b[0])
                                                    for a, b in zip(mesh_u, mesh_y))
    out["adaptive_11_G"] = {"same_mesh_sequence_as_4": bool(same_meshes),
                            "c_minus_Bu_u_rel": float(np.linalg.norm(c - np.einsum("ab,bij->aij", sec.Bu, u)) / np.linalg.norm(c))
                            if same_meshes else None,
                            "eps_phys_G": sec.eps_phys(c.reshape(sec.M, -1), "G"), "ledger_sq_over_2": led_y / 2}
    # 11 fields with the Euclidean metric on c (indicator weights B_u^T B_u = diag(2,2,2,1))
    dHe = Disc(nR, pm0, OmH, GH)
    Me = sec.Lgi.T @ sec.Lgi                      # c^T c = y^T Lgi^T Lgi y
    # thresholds relative to the total, so the overall scale of the metric does not matter
    y2, pme, hist_e, led_e, mesh_e = run_adaptive(dHe, y0, Me, T_END, nst, every, tol_r, tol_c)
    c2 = np.einsum("ab,bij->aij", sec.Lgi, y2)
    same_e = len(mesh_u) == len(mesh_e) and all(np.array_equal(a[1], b[1]) and np.allclose(a[0], b[0])
                                               for a, b in zip(mesh_u, mesh_e))
    uref_e, _ = reference_dg(q, T_END, R, pme)
    de = Disc(nR, pme, Om4, G4)
    out["adaptive_11_euclid"] = {"same_mesh_sequence_as_4": bool(same_e), "final_ndof_P": pme.n,
                                 "eps_phys_G": sec.eps_phys(c2.reshape(sec.M, -1), "G"),
                                 "err_vs_quantum": rel(np.einsum("ab,bij->aij", sec.DuG, c2), uref_e, de)}
    # tolerance sweep (4 fields): error vs mean dof count of the adaptive runs
    sweep = []
    for tr_, tc_, buf in ((2e-6, 2e-9, 1), (2e-7, 2e-10, 1), (2e-8, 2e-11, 1), (2e-7, 2e-10, 0), (2e-7, 2e-10, 2)):
        pms = initial_mesh(q, R, PMesh.uniform(16, 2), tr_, tc_, buffer=buf)
        us0, _ = reference_dg(q, 0.0, R, pms)
        ds = Disc(nR, pms, Om4, G4)
        us, pmf, hs, ls, _ = run_adaptive(ds, us0, np.eye(4), T_END, nst, every, tr_, tc_, buffer=buf)
        urs, _ = reference_dg(q, T_END, R, pmf)
        sweep.append({"tol_r": tr_, "tol_c": tc_, "buffer": buf, "mean_ndof_P": float(np.mean([h["ndof_P"] for h in hs])),
                      "final_ndof_P": pmf.n, "err_vs_quantum": rel(us, urs, ds), "ledger_sq": ls,
                      "capped_events": int(sum(h["capped"] for h in hs))})
    out["adaptive_sweep_4"] = sweep
    # uniform comparisons at similar cost
    uni = []
    for nc, p in ((16, 2), (16, 3), (24, 3), (32, 3), (32, 4), (48, 4)):
        pm = PMesh.uniform(nc, p)
        d = Disc(nR, pm, Om4, G4)
        uu0, _ = reference_dg(q, 0.0, R, pm)
        ur, _ = reference_dg(q, T_END, R, pm)
        uu = d.run(uu0, T_END, nst, "yoshida4")
        uni.append({"ncell": nc, "p": p, "ndof_P": pm.n, "err_vs_quantum": rel(uu, ur, d)})
    out["uniform"] = uni
    ok = (out["adaptive_11_G"]["same_mesh_sequence_as_4"] and out["adaptive_11_G"]["c_minus_Bu_u_rel"] < 1e-11
          and out["adaptive_11_G"]["eps_phys_G"] < 1e-12 and out["adaptive_11_euclid"]["eps_phys_G"] < 1e-12
          and abs(out["adaptive_4"]["trace_change"]) < 1e-12 and out["adaptive_4"]["norm_sq_change"] <= 1e-13
          and abs(out["adaptive_4"]["norm_sq_change"] + out["adaptive_4"]["ledger_sq"]) < 1e-10)
    out["PASS"] = bool(ok)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("part", choices=["ref", "timeR", "timeU", "spaceP", "spaceR", "equiv", "adapt"])
    ap.add_argument("--src", default=str(ROOT.parent), help="root of the submitted package (contains src/mqcle)")
    a = ap.parse_args()
    t0 = time.time()
    sec = Sector(a.src)
    res = {"part": a.part, "model": PAR, "T": T_END, "box": {"R": [-LR, LR], "P": [-LP, LP]}, "NHO": NHO}
    fn = {"ref": part_ref, "timeR": lambda s: part_time(s, "R"), "timeU": lambda s: part_time(s, "U"),
          "equiv": part_equiv, "adapt": part_adapt,
          "spaceP": lambda s: part_space(s, "P"), "spaceR": lambda s: part_space(s, "R")}[a.part]
    res.update(fn(sec))
    res["seconds"] = round(time.time() - t0, 2)
    out = pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"g09g_level2_{a.part}.json").write_text(json.dumps(res, indent=1, default=lambda o: np.asarray(o).tolist()))
    print(a.part, "PASS", res["PASS"], f"({res['seconds']} s)")


if __name__ == "__main__":
    main()
