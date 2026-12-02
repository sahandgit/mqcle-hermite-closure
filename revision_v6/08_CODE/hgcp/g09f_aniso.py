r"""G09-F: locally refined anisotropic rectangle DG on the periodic momentum torus (standalone).

G06-G09 modules are imported read-only and are not modified.

Geometry.  The torus [x0, x0+L)^2 carries an integer lattice of NX x NY units.  A cell is an
axis-aligned rectangle [ix0, ix1) x [iy0, iy1) in units with its own degrees (px, py).  Cells
tile the torus.  Refinement may split a cell in P_x only, in P_y only or in both (any integer
ratio), so a face can be hanging in either direction at any ratio, and the degrees can differ
between directions and across faces.

Basis.  psi_ab = psi_a^x(P_x) psi_b^y(P_y), orthonormal Legendre on each interval; local index
a*(py+1) + b (P_x outer).  M = I.

Operator.  Central flux; scalar matrices with (S_j u, w) = -sum_K (u, d_j w)_K
+ sum_F int_F {u} [w] n_j, and L = sum_j G_j (x) S_j (component-major vectors).

Mortars.  A face between the high edge of cell A and the low edge of cell B is cut into the
segments where A's and B's tangential integer intervals intersect (integer arithmetic, no
tolerance; coverage of every edge is asserted).  Each segment integral of psi^A psi^B uses
n = max(qA, qB) + 1 Gauss points, exact for the degree qA + qB integrand.  A segment that is
a cell's whole edge uses T = I exactly (orthonormal basis); a face whose two tangential
intervals coincide uses the exact rectangular identity for the coupling block.  Quadrature
blocks have their structural zeros' roundoff residue (|T_ab| < 1e-14 max|T|) set to zero,
which keeps the sparsity pattern exact without changing any other entry.

Galerkin identity (exact arithmetic).  If V0 c V* (every V* cell lies in one V0 cell, degrees
not lower), b*(v,w) = b0(v,w) for v, w in V0: (i) the volume integrals add up; (ii) V* faces
inside a V0 cell carry zero jumps of V0 functions; (iii) V* faces on a V0 face carry the same
traces as in V0 and every segment rule is exact.  Hence L0 = J^T L* J.

Certified spectral bound.  Every cell is a union of cells of the uniform (h_x,min, h_y,min,
p_x,max, p_y,max) mesh (asserted), so ||S_j|| <= sigma_j = 2 rho(p_j,max)/h_j,min (G06
nested-space argument).  For Pauli G_j = a_j I + A(f_j):
    ||L|| <= sum_j |a_j| sigma_j + ||C||,  C^T C = sum_jk Gamma_jk S_j^T S_k,  Gamma = F^T F.
basis-free:  ||C||^2 <= sigma^T |Gamma| sigma          (no eigenvectors; continuous in F)
G06 form:    ||C||^2 <= sum_r gamma_r (sum_j |w_rj| sigma_j)^2   (eigenpairs of Gamma)
Since |Gamma_jk| = |sum_r w_jr gamma_r w_kr| <= sum_r |w_jr| gamma_r |w_kr|, the basis-free
bound is never larger.  The G06 form depends on the eigenbasis, which is not unique when
gamma_1 = gamma_2, and jumps by up to sqrt(2) in the force part across that point.  On a
uniform tensor mesh the basis-free force part is exact: S_x, S_y commute with joint spectrum
i[-sigma_x, sigma_x] x i[-sigma_y, sigma_y], and mu^T Gamma mu is convex, so its maximum
over the box is attained at a corner, giving sigma^T |Gamma| sigma.
"""
from __future__ import annotations

import time
from bisect import bisect_right

import numpy as np
import scipy.sparse as sp

from . import legendre as lg
from .chebyshev import cheb_coefficients, choose_degree
from .dg import reference_symbol_norm
from .reference import _E_factor

__all__ = ["AMesh", "assemble", "injection", "force_op", "Op4", "sigma_cert", "lam_cert", "project_trig",
           "Prop", "timeit", "expand4"]


class AMesh:
    """Rectangular cells with integer bounds tiling the torus [x0, x0+L)^2 (NX x NY units)."""

    def __init__(self, L, NX, NY, cells, x0=None):
        c = np.asarray(cells, dtype=np.int64).reshape(-1, 6)
        self.L, self.NX, self.NY = float(L), int(NX), int(NY)
        self.x0 = -0.5 * self.L if x0 is None else float(x0)
        self.ux, self.uy = self.L / self.NX, self.L / self.NY
        self.ix0, self.ix1, self.iy0, self.iy1, self.px, self.py = (c[:, i].copy() for i in range(6))
        self.ncell = len(c)
        if self.ncell == 0:
            raise ValueError("empty mesh")
        if ((self.ix0 < 0) | (self.ix1 > self.NX) | (self.ix0 >= self.ix1) | (self.iy0 < 0) |
                (self.iy1 > self.NY) | (self.iy0 >= self.iy1) | (self.px < 0) | (self.py < 0)).any():
            raise ValueError("invalid cell bounds or degrees")
        self.nloc = (self.px + 1) * (self.py + 1)
        self.offsets = np.concatenate([[0], np.cumsum(self.nloc)]).astype(np.int64)
        self.ndof = int(self.offsets[-1])
        self.hx = (self.ix1 - self.ix0) * self.ux
        self.hy = (self.iy1 - self.iy0) * self.uy
        self.xc = self.x0 + 0.5 * (self.ix0 + self.ix1) * self.ux
        self.yc = self.x0 + 0.5 * (self.iy0 + self.iy1) * self.uy
        self._owner = None
        self.owner()                                   # partition check

    def cells(self) -> np.ndarray:
        return np.stack([self.ix0, self.ix1, self.iy0, self.iy1, self.px, self.py], axis=1)

    @classmethod
    def uniform(cls, L, Nx, Ny, px, py, ux=1, uy=1):
        i, j = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing="ij")
        i, j = i.ravel(), j.ravel()
        cells = np.stack([i * ux, (i + 1) * ux, j * uy, (j + 1) * uy,
                          np.full_like(i, px), np.full_like(i, py)], axis=1)
        return cls(L, Nx * ux, Ny * uy, cells)

    def owner(self) -> np.ndarray:
        """Cell index of every lattice unit; raises unless the cells tile the torus exactly."""
        if self._owner is None:
            O = np.full((self.NX, self.NY), -1, dtype=np.int64)
            for k in range(self.ncell):
                blk = O[self.ix0[k]:self.ix1[k], self.iy0[k]:self.iy1[k]]
                if (blk != -1).any():
                    raise ValueError("overlapping cells")
                blk[...] = k
            if (O < 0).any():
                raise ValueError("cells do not cover the torus")
            self._owner = O
        return self._owner

    def refine(self, actions: dict) -> "AMesh":
        """actions[k] = (sx, sy, dpx, dpy): split cell k into sx x sy equal pieces, raise degrees."""
        out = []
        for k in range(self.ncell):
            sx, sy, dpx, dpy = actions.get(k, (1, 1, 0, 0))
            wx, wy = int(self.ix1[k] - self.ix0[k]), int(self.iy1[k] - self.iy0[k])
            if wx % sx or wy % sy:
                raise ValueError("split needs an integer number of units per piece")
            for a in range(sx):
                for b in range(sy):
                    out.append([self.ix0[k] + a * wx // sx, self.ix0[k] + (a + 1) * wx // sx,
                                self.iy0[k] + b * wy // sy, self.iy0[k] + (b + 1) * wy // sy,
                                self.px[k] + dpx, self.py[k] + dpy])
        return AMesh(self.L, self.NX, self.NY, out, self.x0)

    def dofs(self, k) -> np.ndarray:
        return np.arange(self.offsets[k], self.offsets[k + 1])

    def trace_weights(self) -> np.ndarray:
        """t(u) = int u = sum_K sqrt(hx hy) u_{K,00}."""
        tw = np.zeros(self.ndof)
        tw[self.offsets[:-1]] = np.sqrt(self.hx * self.hy)
        return tw

    def segments(self, axis: int) -> list:
        """Mortar segments (minus, plus, s0, s1): minus's high edge meets plus's low edge on [s0, s1)."""
        if axis == 0:
            lo, hi, t0, t1, N = self.ix0, self.ix1, self.iy0, self.iy1, self.NX
        else:
            lo, hi, t0, t1, N = self.iy0, self.iy1, self.ix0, self.ix1, self.NY
        left = {}
        for k in range(self.ncell):
            left.setdefault(int(lo[k]) % N, []).append((int(t0[k]), int(t1[k]), k))
        starts = {}
        for X, lst in left.items():
            lst.sort()
            starts[X] = [e[0] for e in lst]
        segs = []
        cov_m = np.zeros(self.ncell, np.int64)
        cov_p = np.zeros(self.ncell, np.int64)
        for k in range(self.ncell):
            X = int(hi[k]) % N
            lst, st = left.get(X, []), starts.get(X, [])
            a, b = int(t0[k]), int(t1[k])
            i = max(bisect_right(st, a) - 1, 0)
            while i < len(lst) and lst[i][0] < b:
                s0, s1 = max(a, lst[i][0]), min(b, lst[i][1])
                if s1 > s0:
                    segs.append((k, lst[i][2], s0, s1))
                    cov_m[k] += s1 - s0
                    cov_p[lst[i][2]] += s1 - s0
                i += 1
        if not (np.array_equal(cov_m, t1 - t0) and np.array_equal(cov_p, t1 - t0)):
            raise RuntimeError("mortar segments do not tile the cell edges")
        return segs


def _tang(qA, a0, a1, qB, b0, b1, s0, s1, ut, nq):
    """T[a,b] = int_{s0}^{s1} psi^A_a psi^B_b dt; intervals in units (relative ints), unit length ut."""
    x, w = lg.gauss(nq)
    s = 0.5 * (s0 + s1) + 0.5 * (s1 - s0) * x
    VA = lg.basis(qA, (2.0 * s - (a0 + a1)) / (a1 - a0))[0] * np.sqrt(2.0 / ((a1 - a0) * ut))
    VB = lg.basis(qB, (2.0 * s - (b0 + b1)) / (b1 - b0))[0] * np.sqrt(2.0 / ((b1 - b0) * ut))
    ws = 0.5 * (s1 - s0) * ut * w
    return _clean((VA * ws[:, None]).T @ VB)


def _clean(T):
    """Zero the roundoff residue of structural zeros (|T_ab| < 1e-14 max|T|); all other entries untouched."""
    T = np.array(T, dtype=float)
    T[np.abs(T) < 1e-14 * np.abs(T).max()] = 0.0
    return T


def _eye_rect(qa, qb):
    """int psi^A_a psi^B_b over a common interval = delta_ab (orthonormal bases, any degrees)."""
    return np.eye(qa + 1, qb + 1)


def _kron_face(ax, e_test, e_trial, T):
    if ax == 0:                                  # normal = P_x (outer index), tangential = P_y
        return np.kron(np.outer(e_test, e_trial), T)
    return np.kron(T, np.outer(e_test, e_trial))


def _edge(p, h, high):
    left, right = lg.edge_values(int(p))
    return (right if high else left) * np.sqrt(2.0 / h)


class _Blocks:
    """Collect identical dense blocks by object and emit only their nonzero pattern (bounded memory)."""

    def __init__(self, shape):
        self.shape = shape
        self.groups = {}

    def add(self, r0, c0, B):
        g = self.groups.get(id(B))
        if g is None:
            ri, ci = np.nonzero(B)
            g = self.groups[id(B)] = (B, ri.astype(np.int64), ci.astype(np.int64), B[ri, ci].copy(), [], [])
        g[4].append(r0)
        g[5].append(c0)

    def csr(self):
        rows, cols, vals = [], [], []
        for B, ri, ci, vv, r0, c0 in self.groups.values():
            r0, c0 = np.asarray(r0, np.int64), np.asarray(c0, np.int64)
            rows.append(np.add.outer(r0, ri).ravel())
            cols.append(np.add.outer(c0, ci).ravel())
            vals.append(np.tile(vv, r0.size))
        S = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=self.shape).tocsr()
        S.sum_duplicates()
        S.eliminate_zeros()
        S.sort_indices()
        return S


def assemble(mesh: AMesh, nq_delta: int = 0, stats: dict | None = None) -> list:
    """Scalar central-flux matrices [S_x, S_y] (test index = row).

    nq_delta < 0 under-integrates every mortar segment (negative control only).
    """
    unit = (mesh.ux, mesh.uy)
    deg = (mesh.px, mesh.py)
    lo_n = (mesh.ix0, mesh.iy0)
    hi_n = (mesh.ix1, mesh.iy1)
    lo_t = (mesh.iy0, mesh.ix0)
    hi_t = (mesh.iy1, mesh.ix1)
    off = mesh.offsets
    out = []
    nseg = [0, 0]
    nhang = [0, 0]
    for ax in (0, 1):
        blocks = _Blocks((mesh.ndof, mesh.ndof))
        cache = {}

        def emit(r, c, B):
            blocks.add(int(off[r]), int(off[c]), B)

        pn, pt = deg[ax], deg[1 - ax]
        for k in range(mesh.ncell):
            nlen = int(hi_n[ax][k] - lo_n[ax][k])
            key = ("vol", int(pn[k]), int(pt[k]), nlen)
            B = cache.get(key)
            if B is None:
                h = nlen * unit[ax]
                Dr = lg.derivative_matrix(int(pn[k]))
                I = np.eye(int(pt[k]) + 1)
                B = -(2.0 / h) * (np.kron(Dr, I) if ax == 0 else np.kron(I, Dr))
                B.setflags(write=False)
                cache[key] = B
            emit(k, k, B)
        segs = mesh.segments(ax)
        nseg[ax] = len(segs)
        ut = unit[1 - ax]
        for km, kp, s0, s1 in segs:
            a0, a1 = int(lo_t[ax][km]), int(hi_t[ax][km])
            b0, b1 = int(lo_t[ax][kp]), int(hi_t[ax][kp])
            full_m, full_p = (s0 == a0 and s1 == a1), (s0 == b0 and s1 == b1)
            nhang[ax] += int(not (full_m and full_p))
            nm, np_ = int(hi_n[ax][km] - lo_n[ax][km]), int(hi_n[ax][kp] - lo_n[ax][kp])
            pnm, pnp, qm, qp = int(pn[km]), int(pn[kp]), int(pt[km]), int(pt[kp])
            key = ("face", pnm, pnp, qm, qp, nm, np_, a1 - a0, b0 - a0, b1 - a0, s0 - a0, s1 - a0)
            blk = cache.get(key)
            if blk is None:
                hm, hp = nm * unit[ax], np_ * unit[ax]
                em, ep = _edge(pnm, hm, True), _edge(pnp, hp, False)
                nq = max(1, max(qm, qp) + 1 + nq_delta)
                rel = (0, a1 - a0, b0 - a0, b1 - a0, s0 - a0, s1 - a0)
                Tmm = np.eye(qm + 1) if full_m else _tang(qm, rel[0], rel[1], qm, rel[0], rel[1], rel[4], rel[5], ut, nq)
                Tpp = np.eye(qp + 1) if full_p else _tang(qp, rel[2], rel[3], qp, rel[2], rel[3], rel[4], rel[5], ut, nq)
                if full_m and full_p and nq_delta == 0:     # same tangential interval: exact identity
                    Tmp = _eye_rect(qm, qp)
                else:
                    Tmp = _tang(qm, rel[0], rel[1], qp, rel[2], rel[3], rel[4], rel[5], ut, nq)
                Bmm = 0.5 * _kron_face(ax, em, em, Tmm)
                Bmp = 0.5 * _kron_face(ax, em, ep, Tmp)
                Bpm = -Bmp.T.copy()                        # skew coupling by construction
                Bpp = -0.5 * _kron_face(ax, ep, ep, Tpp)
                for B in (Bmm, Bmp, Bpm, Bpp):
                    B.setflags(write=False)
                blk = (Bmm, Bmp, Bpm, Bpp)
                cache[key] = blk
            Bmm, Bmp, Bpm, Bpp = blk
            emit(km, km, Bmm)
            emit(km, kp, Bmp)
            emit(kp, km, Bpm)
            emit(kp, kp, Bpp)
        out.append(blocks.csr())
    if stats is not None:
        stats.update({"segments": nseg, "nonconforming_segments": nhang})
    return out


def injection(coarse: AMesh, fine: AMesh) -> sp.csr_matrix:
    """Scalar isometric injection J: V(coarse) -> V(fine); requires nesting (raises otherwise)."""
    if (coarse.NX, coarse.NY, coarse.L, coarse.x0) != (fine.NX, fine.NY, fine.L, fine.x0):
        raise ValueError("meshes must share the lattice")
    O = coarse.owner()
    par = O[fine.ix0, fine.iy0]
    inside = ((coarse.ix0[par] <= fine.ix0) & (fine.ix1 <= coarse.ix1[par]) &
              (coarse.iy0[par] <= fine.iy0) & (fine.iy1 <= coarse.iy1[par]))
    if not inside.all():
        raise ValueError("a fine cell is not contained in one coarse cell")
    if ((fine.px < coarse.px[par]) | (fine.py < coarse.py[par])).any():
        raise ValueError("degrees must not decrease under nesting")
    cache = {}

    def X1(pf, pc, f0, f1, c0, c1):
        f0, f1, c1, c0 = f0 - c0, f1 - c0, c1 - c0, 0       # relative integers: no cancellation
        key = (pf, pc, f1 - f0, c1, f0)
        M = cache.get(key)
        if M is None:
            x, w = lg.gauss(pf + 1)                    # integrand degree pf + pc <= 2 pf
            s = 0.5 * (f0 + f1) + 0.5 * (f1 - f0) * x
            Vf = lg.basis(pf, x)[0]
            Vc = lg.basis(pc, (2.0 * s - (c0 + c1)) / (c1 - c0))[0]
            M = np.eye(pf + 1, pc + 1) if (f0, f1) == (c0, c1) else \
                _clean(np.sqrt((f1 - f0) / (c1 - c0)) * ((Vf * w[:, None]).T @ Vc))
            cache[key] = M
        return M

    blocks = _Blocks((fine.ndof, coarse.ndof))
    kcache = {}
    for f in range(fine.ncell):
        c = int(par[f])
        ax_ = (int(fine.px[f]), int(coarse.px[c]), int(fine.ix0[f]), int(fine.ix1[f]), int(coarse.ix0[c]), int(coarse.ix1[c]))
        ay_ = (int(fine.py[f]), int(coarse.py[c]), int(fine.iy0[f]), int(fine.iy1[f]), int(coarse.iy0[c]), int(coarse.iy1[c]))
        kk = (ax_[0], ax_[1], ax_[3] - ax_[2], ax_[5] - ax_[4], ax_[2] - ax_[4],
              ay_[0], ay_[1], ay_[3] - ay_[2], ay_[5] - ay_[4], ay_[2] - ay_[4])
        B = kcache.get(kk)
        if B is None:
            B = kcache[kk] = np.kron(X1(*ax_), X1(*ay_))
        blocks.add(int(fine.offsets[f]), int(coarse.offsets[c]), B)
    return blocks.csr()


def expand4(J: sp.spmatrix) -> sp.csr_matrix:
    return sp.kron(sp.eye(4), J, format="csr")


def force_op(S: list, G) -> sp.csr_matrix:
    return sum(sp.kron(sp.csr_matrix(Gj), Sj, format="csr") for Gj, Sj in zip(G, S)).tocsr()


class Op4:
    """Matrix-free L v = sum_j (G_j (x) S_j) v for component-major v (memory: the scalar S_j only)."""

    def __init__(self, S: list, G, scale: float = 1.0):
        self.S = [Sj.tocsr() for Sj in S]
        self.G = np.asarray(G, float) * scale
        self.n = self.S[0].shape[0]
        self.shape = (4 * self.n, 4 * self.n)
        self.nnz_scalar = int(sum(Sj.nnz for Sj in self.S))

    def __matmul__(self, v):
        V = np.asarray(v).reshape(4, self.n)
        out = np.zeros_like(V, dtype=float)
        for Gj, Sj in zip(self.G, self.S):
            out += Gj @ (Sj @ V.T).T
        return out.reshape(np.shape(v))


def sigma_cert(mesh: AMesh) -> np.ndarray:
    """sigma_j = 2 rho(p_j,max)/h_j,min, valid because the mesh is nested in that uniform mesh."""
    wx, wy = int((mesh.ix1 - mesh.ix0).min()), int((mesh.iy1 - mesh.iy0).min())
    if (mesh.ix0 % wx).any() or (mesh.ix1 % wx).any() or (mesh.iy0 % wy).any() or (mesh.iy1 % wy).any() \
            or mesh.NX % wx or mesh.NY % wy:
        raise ValueError("mesh is not nested in the uniform (h_min, p_max) mesh")
    return np.array([2.0 * reference_symbol_norm(int(mesh.px.max())) / (wx * mesh.ux),
                     2.0 * reference_symbol_norm(int(mesh.py.max())) / (wy * mesh.uy)])


def lam_cert(sig, F, a) -> tuple[float, float]:
    """(basis-free bound, G06 eigenbasis bound) for ||sum_j G_j (x) S_j||, ||S_j|| <= sig_j."""
    F = np.asarray(F, float)
    a = np.asarray(a, float)
    sig = np.asarray(sig, float)
    Gam = F.T @ F
    base = float(np.abs(a) @ sig)
    bf = base + float(np.sqrt(sig @ np.abs(Gam) @ sig))
    gam, Wv = np.linalg.eigh(Gam)
    gam = np.clip(gam, 0.0, None)
    g06 = base + float(np.sqrt(np.sum(gam * (np.abs(Wv).T @ sig) ** 2)))
    return bf, g06


def project_trig(mesh: AMesh, Uhat: np.ndarray, N: int, x0: float, drop_below: float = 1e-20):
    """Exact L2 projection of the trigonometric interpolant (numpy FFT layout, Nyquist dropped)."""
    k = 2 * np.pi * np.fft.fftfreq(N, d=mesh.L / N)
    keep = np.ones(N, bool)
    keep[N // 2] = False
    A = np.abs(Uhat)
    amax = A.max()
    kx_keep = keep & (A.max(axis=(0, 2)) > drop_below * amax)
    ky_keep = keep & (A.max(axis=(0, 1)) > drop_below * amax)
    U = Uhat[:, kx_keep][:, :, ky_keep] / (N * N)
    kx, ky = k[kx_keep], k[ky_keep]
    nc = U.shape[0]
    out = np.zeros((nc, mesh.ndof))
    cy, cx = {}, {}
    imag = 0.0
    for c in range(mesh.ncell):
        keyY = (int(mesh.iy0[c]), int(mesh.iy1[c]), int(mesh.py[c]))
        if keyY not in cy:
            Ey = _E_factor(ky, mesh.yc[c], mesh.hy[c], x0, int(mesh.py[c]))
            cy[keyY] = np.einsum("cxy,yb->cxb", U, Ey, optimize=True)
        keyX = (int(mesh.ix0[c]), int(mesh.ix1[c]), int(mesh.px[c]))
        if keyX not in cx:
            cx[keyX] = _E_factor(kx, mesh.xc[c], mesh.hx[c], x0, int(mesh.px[c]))
        C = np.einsum("xa,cxb->cab", cx[keyX], cy[keyY], optimize=True)
        imag = max(imag, float(np.abs(C.imag).max()))
        out[:, mesh.offsets[c]:mesh.offsets[c + 1]] = C.real.reshape(nc, -1)
    return out, imag


class Prop:
    """Certified Chebyshev-Bessel action of exp(tau L) with the operator pre-scaled by 1/Lambda."""

    def __init__(self, L, lam: float, tau: float, tol: float = 1e-12):
        self.X = Op4(L.S, L.G, 1.0 / lam) if isinstance(L, Op4) else (L * (1.0 / lam)).tocsr()
        self.lam, self.tau = float(lam), float(tau)
        self.z = self.tau * self.lam
        self.m, self.tail = choose_degree(self.z, tol)
        self.a = cheb_coefficients(self.z, self.m)
        self.nnz = int(L.nnz) if sp.issparse(L) else None

    def __call__(self, v: np.ndarray) -> np.ndarray:
        X, a = self.X, self.a
        c_prev = np.array(v, dtype=float, copy=True)
        res = a[0] * c_prev
        if self.m == 0:
            return res
        c_cur = X @ c_prev
        res += a[1] * c_cur
        for l in range(2, self.m + 1):
            c_next = 2.0 * (X @ c_cur) + c_prev
            res += a[l] * c_next
            c_prev, c_cur = c_cur, c_next
        return res


def timeit(fn, min_total: float = 0.2, min_rep: int = 7, max_rep: int = 20000) -> dict:
    """Wall times of repeated calls after one warm-up, until >= min_rep calls and >= min_total s."""
    fn()
    ts = []
    while True:
        t0 = time.perf_counter_ns()
        fn()
        ts.append((time.perf_counter_ns() - t0) * 1e-9)
        if (len(ts) >= min_rep and sum(ts) >= min_total) or len(ts) >= max_rep:
            break
    ts = np.asarray(ts)
    q1, med, q3 = np.percentile(ts, [25, 50, 75])
    return {"median": float(med), "q1": float(q1), "q3": float(q3), "min": float(ts.min()),
            "max": float(ts.max()), "n": int(ts.size), "total": float(ts.sum()),
            "rel_iqr": float((q3 - q1) / med) if med > 0 else None}
