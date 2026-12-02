r"""Central-flux DG discretization of the frozen-R combined force generator.

Continuum (V6 01_THEORY/EXACT_HERMITE_FORCE_STRUCTURE.md, force substep at frozen R):

    d_t u = sum_j G_j d_{P_j} u,   G_j = G_j^T  (4x4 Pauli coordinates of rho_W).

Weak form on leaf K with central flux {u} = (u^- + u^+)/2 (dossier Eq. 10):

    (d_t u, v)_K = -(G_j u, d_j v)_K + < G_n {u}, v^- >_{dK}.

Because the G_j do not depend on P (frozen R), the bilinear form factorizes,

    B(u, v) = sum_j G_j (x) b_j,
    b_j(u, v) = - sum_K (u, d_j v)_K + sum_F int_F n_j [v] {u},   [v] = v^- - v^+,

so the assembled operator is  S = sum_j G_j (x) S_j  with SCALAR matrices
S_j[test, trial] = b_j(trial, test), and  L_h = (I (x) M)^{-1} S.

Skew-adjointness.  b_j(u,v) + b_j(v,u) = 0 for every pair of broken
polynomials, on any h/p-nonconforming mesh, provided (i) volume integrals are
exact, (ii) every face integral is taken over mortar segments on which both
traces are single polynomials and is exact, and (iii) boundary segments use the
zero exterior state ({u} = u^-/2) or periodic identification.  Proof: the volume
terms integrate to -sum_K int_dK n_j u v; on a segment
[v]{u} + [u]{v} = u^- v^- - u^+ v^+, which cancels them; at a zero-exterior
boundary segment the face term is n_j u v, which cancels the volume remainder.
Consequently S_j^T = -S_j and, with symmetric G_j,  S^T = -S, i.e.
L_h^T M_h + M_h L_h = 0  with  M_h = I (x) M.  The orthonormal Legendre basis
gives M = I; a non-orthonormal basis is supported through ``transformed_basis``.

Locality facts used by halo patches: the diagonal (self) block of a leaf is
    -(d_j v, u)_K + 1/2 int_dK n_j v u,
which does not depend on whether a neighbour exists.  Hence the principal
submatrix of S on any set of leaves equals the operator assembled on that set
alone with zero exterior state.  (Tested in tests_g06/test_locality.py.)

Negative control.  ``negative_control="coarse_face_quadrature"`` integrates the
coarse-side coupling of every hanging segment with the Gauss rule of the whole
coarse edge applied to the indicator of the segment (a common implementation
error).  It must break skew-symmetry; the tests require that it does.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from . import legendre as lg
from .mesh import QuadMesh
from functools import lru_cache as _lru_path

__all__ = ["DGSpace", "ForceOperator", "pauli_force_matrices", "prolongation",
           "reference_symbol_norm"]

_BLOCK_CACHE: dict = {}          # mesh family -> canonical block cache (assemble_cached)


def pauli_force_matrices(F: np.ndarray, scalar_gradient=None) -> np.ndarray:
    """G_j = (d_j V_b) I_4 + [[0, f_j^T], [f_j, 0]],  F = [f_1 ... f_d] of shape (3, d)."""
    F = np.asarray(F, dtype=float)
    d = F.shape[1]
    s = np.zeros(d) if scalar_gradient is None else np.asarray(scalar_gradient, float)
    G = np.zeros((d, 4, 4))
    for j in range(d):
        G[j] = s[j] * np.eye(4)
        G[j, 0, 1:] += F[:, j]
        G[j, 1:, 0] += F[:, j]
    return G


@dataclass
class DGSpace:
    mesh: QuadMesh

    def __post_init__(self):
        self.mesh.check_partition()
        g = self.mesh.geometry()
        self.geo = g
        self.p = g["p"]
        self.nloc = (self.p + 1) ** 2
        self.offsets = np.concatenate([[0], np.cumsum(self.nloc)])
        self.ndof = int(self.offsets[-1])
        self.ncell = len(self.p)

    # ------------------------------------------------------------- helpers
    def dofs(self, k: int) -> np.ndarray:
        return np.arange(self.offsets[k], self.offsets[k + 1])

    def dofs_of(self, cells) -> np.ndarray:
        cells = np.asarray(sorted(set(int(c) for c in cells)), dtype=int)
        if cells.size == 0:
            return np.zeros(0, dtype=int)
        return np.concatenate([self.dofs(k) for k in cells])

    def _tangential(self, axis, kA, kB, lo, hi, nq=None):
        """T[b,d] = int_lo^hi psi^A_b(s) psi^B_d(s) ds along the tangential coordinate."""
        g = self.geo
        t = 1 - axis
        cA, hA = (g["yc"][kA], g["hy"][kA]) if t == 1 else (g["xc"][kA], g["hx"][kA])
        cB, hB = (g["yc"][kB], g["hy"][kB]) if t == 1 else (g["xc"][kB], g["hx"][kB])
        pA, pB = self.p[kA], self.p[kB]
        if kA == kB and abs(lo - (cA - 0.5 * hA)) <= 1e-15 * hA and abs(hi - (cA + 0.5 * hA)) <= 1e-15 * hA:
            return np.eye(pA + 1)                               # full edge, orthonormal basis
        n = nq if nq is not None else max(pA, pB) + 1          # exact for degree pA+pB
        x, w = lg.gauss(n)
        s = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
        ws = 0.5 * (hi - lo) * w
        VA = lg.basis(pA, 2.0 * (s - cA) / hA)[0] * np.sqrt(2.0 / hA)
        VB = lg.basis(pB, 2.0 * (s - cB) / hB)[0] * np.sqrt(2.0 / hB)
        return (VA * ws[:, None]).T @ VB

    def _tangential_bad(self, axis, kC, kF, lo, hi):
        """Negative control: coarse edge Gauss rule applied to indicator(segment)*psi^C psi^F."""
        g = self.geo
        t = 1 - axis
        cC, hC = (g["yc"][kC], g["hy"][kC]) if t == 1 else (g["xc"][kC], g["hx"][kC])
        cF, hF = (g["yc"][kF], g["hy"][kF]) if t == 1 else (g["xc"][kF], g["hx"][kF])
        pC, pF = self.p[kC], self.p[kF]
        x, w = lg.gauss(pC + 1)
        s = cC + 0.5 * hC * x
        ws = 0.5 * hC * w * ((s >= lo) & (s <= hi))
        VC = lg.basis(pC, 2.0 * (s - cC) / hC)[0] * np.sqrt(2.0 / hC)
        VF = lg.basis(pF, 2.0 * (s - cF) / hF)[0] * np.sqrt(2.0 / hF)
        return (VC * ws[:, None]).T @ VF

    def _edge(self, axis, k, side):
        """Normal trace values psi_a at the low (side=-1) or high (side=+1) edge of leaf k."""
        h = self.geo["hx"][k] if axis == 0 else self.geo["hy"][k]
        left, right = lg.edge_values(int(self.p[k]))
        return (right if side > 0 else left) * np.sqrt(2.0 / h)

    # ------------------------------------------------------------- assembly
    def assemble(self, negative_control: str | None = None) -> list[sp.csr_matrix]:
        """Scalar skew matrices [S_x, S_y] (test index = row)."""
        blocks = [dict(), dict()]

        def add(axis, r, c, B):
            key = (r, c)
            d = blocks[axis]
            d[key] = d[key] + B if key in d else B.copy()

        g = self.geo
        for k in range(self.ncell):
            p = int(self.p[k])
            Dr = lg.derivative_matrix(p)
            I = np.eye(p + 1)
            add(0, k, k, -(2.0 / g["hx"][k]) * np.kron(Dr, I))
            add(1, k, k, -(2.0 / g["hy"][k]) * np.kron(I, Dr))

        for f in self.mesh.faces():
            ax = f.axis
            km = f.minus

            def kron_face(e_test, e_trial, T):
                # local index (a,b): a along P_x, b along P_y
                if ax == 0:
                    return np.kron(np.outer(e_test, e_trial), T)
                return np.kron(T, np.outer(e_test, e_trial))

            if f.plus < 0:                          # boundary, zero exterior state
                e = self._edge(ax, km, f.normal)
                T = self._tangential(ax, km, km, f.lo, f.hi)
                add(ax, km, km, 0.5 * f.normal * kron_face(e, e, T))
                continue
            kp = f.plus
            em = self._edge(ax, km, +1)             # high edge of minus
            ep = self._edge(ax, kp, -1)             # low edge of plus
            T_mm = self._tangential(ax, km, km, f.lo, f.hi)
            T_pp = self._tangential(ax, kp, kp, f.lo, f.hi)
            T_mp = self._tangential(ax, km, kp, f.lo, f.hi)
            T_pm = T_mp.T.copy()
            if negative_control == "coarse_face_quadrature":
                g_len = lambda k: g["hy"][k] if ax == 0 else g["hx"][k]
                if g_len(km) > g_len(kp) * (1 + 1e-12):     # minus is coarse: corrupt minus-test row
                    T_mp = self._tangential_bad(ax, km, kp, f.lo, f.hi)
                elif g_len(kp) > g_len(km) * (1 + 1e-12):   # plus is coarse: corrupt plus-test row
                    T_pm = self._tangential_bad(ax, kp, km, f.lo, f.hi)
            elif negative_control is not None:
                raise ValueError(f"unknown negative_control {negative_control!r}")
            add(ax, km, km, +0.5 * kron_face(em, em, T_mm))
            add(ax, km, kp, +0.5 * kron_face(em, ep, T_mp))
            add(ax, kp, km, -0.5 * kron_face(ep, em, T_pm))
            add(ax, kp, kp, -0.5 * kron_face(ep, ep, T_pp))

        out = []
        for ax in (0, 1):
            rows, cols, vals = [], [], []
            for (r, c), B in blocks[ax].items():
                rr = self.dofs(r)
                cc = self.dofs(c)
                R, C = np.meshgrid(rr, cc, indexing="ij")
                rows.append(R.ravel())
                cols.append(C.ravel())
                vals.append(B.ravel())
            S = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(self.ndof, self.ndof)).tocsr()
            S.sum_duplicates()
            S.eliminate_zeros()
            S.sort_indices()
            out.append(S)
        return out

    def assemble_cached(self) -> list[sp.csr_matrix]:
        """Same scalar matrices as ``assemble()``, built from cached canonical blocks (G07).

        Blocks depend only on degrees, integer cell sizes and the relative integer
        position of a mortar segment, so they are computed once per mesh family
        (box, base, max_level) in translated coordinates and reused.  Identical to
        ``assemble()`` up to roundoff (tested); exact transposition of the coupling
        blocks keeps S_j^T = -S_j structurally.
        """
        mesh = self.mesh
        fam = (tuple(mesh.box), tuple(mesh.base), int(mesh.max_level))
        cache = _BLOCK_CACHE.setdefault(fam, {})
        Xt, Yt = mesh.int_extent()
        unit = ((mesh.box[1] - mesh.box[0]) / Xt, (mesh.box[3] - mesh.box[2]) / Yt)
        ib = [mesh.int_bounds(lf) for lf in mesh.leaves]
        P = self.p
        groups = [dict(), dict()]          # axis -> shape -> (r0 list, c0 list, blocks list)

        def emit(ax, r, c, B):
            g = groups[ax].setdefault(B.shape, ([], [], []))
            g[0].append(int(self.offsets[r]))
            g[1].append(int(self.offsets[c]))
            g[2].append(B)

        def kron_face(ax, e_test, e_trial, T):
            if ax == 0:
                return np.kron(np.outer(e_test, e_trial), T)
            return np.kron(T, np.outer(e_test, e_trial))

        def tang(pA, cA, hA, pB, cB, hB, lo, hi):
            n = max(pA, pB) + 1
            x, w = lg.gauss(n)
            s = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
            ws = 0.5 * (hi - lo) * w
            VA = lg.basis(pA, 2.0 * (s - cA) / hA)[0] * np.sqrt(2.0 / hA)
            VB = lg.basis(pB, 2.0 * (s - cB) / hB)[0] * np.sqrt(2.0 / hB)
            return (VA * ws[:, None]).T @ VB

        def edge(p, h, side):
            left, right = lg.edge_values(int(p))
            return (right if side > 0 else left) * np.sqrt(2.0 / h)

        for k in range(self.ncell):
            a, b, c, d = ib[k]
            pk = int(P[k])
            for ax in (0, 1):
                nlen = (b - a) if ax == 0 else (d - c)
                key = ("vol", ax, pk, nlen)
                B = cache.get(key)
                if B is None:
                    h = nlen * unit[ax]
                    Dr = lg.derivative_matrix(pk)
                    I = np.eye(pk + 1)
                    B = -(2.0 / h) * (np.kron(Dr, I) if ax == 0 else np.kron(I, Dr))
                    B.setflags(write=False)
                    cache[key] = B
                emit(ax, k, k, B)

        for f in mesh.faces():
            ax = f.axis
            ut = unit[1 - ax]
            km = f.minus
            bm = ib[km]
            nlen_m = (bm[1] - bm[0]) if ax == 0 else (bm[3] - bm[2])
            tlo_m, tlen_m = ((bm[2], bm[3] - bm[2]) if ax == 0 else (bm[0], bm[1] - bm[0]))
            pm = int(P[km])
            if f.plus < 0:
                key = ("bf", ax, pm, nlen_m, tlen_m, f.ilo - tlo_m, f.ihi - tlo_m, int(f.normal))
                B = cache.get(key)
                if B is None:
                    h = nlen_m * unit[ax]
                    e = edge(pm, h, f.normal)
                    if f.ilo - tlo_m == 0 and f.ihi - tlo_m == tlen_m:
                        T = np.eye(pm + 1)
                    else:
                        T = tang(pm, 0.5 * tlen_m * ut, tlen_m * ut, pm, 0.5 * tlen_m * ut, tlen_m * ut,
                                 (f.ilo - tlo_m) * ut, (f.ihi - tlo_m) * ut)
                    B = 0.5 * f.normal * kron_face(ax, e, e, T)
                    B.setflags(write=False)
                    cache[key] = B
                emit(ax, km, km, B)
                continue
            kp = f.plus
            bp = ib[kp]
            nlen_p = (bp[1] - bp[0]) if ax == 0 else (bp[3] - bp[2])
            tlo_p, tlen_p = ((bp[2], bp[3] - bp[2]) if ax == 0 else (bp[0], bp[1] - bp[0]))
            pp = int(P[kp])
            key = ("if", ax, pm, pp, nlen_m, nlen_p, tlen_m, tlen_p, tlo_p - tlo_m,
                   f.ilo - tlo_m, f.ihi - tlo_m)
            blk = cache.get(key)
            if blk is None:
                hm, hp = nlen_m * unit[ax], nlen_p * unit[ax]
                em, ep = edge(pm, hm, +1), edge(pp, hp, -1)
                cm, hmt = 0.5 * tlen_m * ut, tlen_m * ut
                cp, hpt = (tlo_p - tlo_m + 0.5 * tlen_p) * ut, tlen_p * ut
                lo, hi = (f.ilo - tlo_m) * ut, (f.ihi - tlo_m) * ut
                full_m = (f.ilo - tlo_m == 0 and f.ihi - tlo_m == tlen_m)
                full_p = (f.ilo - tlo_p == 0 and f.ihi - tlo_p == tlen_p)
                T_mm = np.eye(pm + 1) if full_m else tang(pm, cm, hmt, pm, cm, hmt, lo, hi)
                T_pp = np.eye(pp + 1) if full_p else tang(pp, cp, hpt, pp, cp, hpt, lo, hi)
                T_mp = tang(pm, cm, hmt, pp, cp, hpt, lo, hi)
                Bmm = 0.5 * kron_face(ax, em, em, T_mm)
                Bmp = 0.5 * kron_face(ax, em, ep, T_mp)
                Bpm = -Bmp.T.copy()                       # exact transposition: skew by construction
                Bpp = -0.5 * kron_face(ax, ep, ep, T_pp)
                for B in (Bmm, Bmp, Bpm, Bpp):
                    B.setflags(write=False)
                blk = (Bmm, Bmp, Bpm, Bpp)
                cache[key] = blk
            Bmm, Bmp, Bpm, Bpp = blk
            emit(ax, km, km, Bmm)
            emit(ax, km, kp, Bmp)
            emit(ax, kp, km, Bpm)
            emit(ax, kp, kp, Bpp)

        out = []
        for ax in (0, 1):
            rows, cols, vals = [], [], []
            for (nr, nc), (r0, c0, blocks) in groups[ax].items():
                r0 = np.asarray(r0)[:, None, None]
                c0 = np.asarray(c0)[:, None, None]
                R = r0 + np.arange(nr)[None, :, None]
                C = c0 + np.arange(nc)[None, None, :]
                R, C = np.broadcast_arrays(R, C)
                rows.append(R.ravel())
                cols.append(C.ravel())
                vals.append(np.stack(blocks).ravel())
            S = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(self.ndof, self.ndof)).tocsr()
            S.sum_duplicates()
            S.eliminate_zeros()
            S.sort_indices()
            out.append(S)
        return out

    def mass(self, nq_extra: int = 1) -> sp.csr_matrix:
        """Mass matrix computed by quadrature (verification that the basis is orthonormal)."""
        blocks = []
        g = self.geo
        for k in range(self.ncell):
            p = int(self.p[k])
            x, w = lg.gauss(p + 1 + nq_extra)
            V = lg.basis(p, x)[0]
            M1x = (V * w[:, None]).T @ V          # (2/h)(h/2) factors cancel
            blocks.append(np.kron(M1x, M1x))
        return sp.block_diag(blocks, format="csr")

    # ------------------------------------------------------- functionals
    def trace_weights(self) -> np.ndarray:
        """w with int f dP = w . coeffs  (only the constant mode of each leaf)."""
        w = np.zeros(self.ndof)
        area = self.geo["hx"] * self.geo["hy"]
        w[self.offsets[:-1]] = np.sqrt(area)
        return w

    def project(self, f, nq: int | None = None) -> np.ndarray:
        """L2 projection of f(Px, Py) (vectorized) onto the space; returns coeffs (ndof,)."""
        out = np.zeros(self.ndof)
        g = self.geo
        for k in range(self.ncell):
            p = int(self.p[k])
            n = nq if nq is not None else p + 8
            x, w = lg.gauss(n)
            V = lg.basis(p, x)[0]
            X = g["xc"][k] + 0.5 * g["hx"][k] * x
            Y = g["yc"][k] + 0.5 * g["hy"][k] * x
            FX = f(X[:, None], Y[None, :])
            # coeff_ab = int psi_a(x) psi_b(y) f = (hx hy / 4) sum w w (2/sqrt(hx hy)) phi phi f
            fac = 0.5 * np.sqrt(g["hx"][k] * g["hy"][k])
            C = fac * (V * w[:, None]).T @ FX @ (V * w[:, None])
            out[self.dofs(k)] = C.ravel()
        return out

    def evaluate(self, coeffs: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Point values of a broken polynomial (points must lie in the box)."""
        X = np.asarray(X, float).ravel()
        Y = np.asarray(Y, float).ravel()
        g = self.geo
        out = np.zeros_like(X)
        for k in range(self.ncell):
            m = (X >= g["xlo"][k]) & (X < g["xhi"][k]) & (Y >= g["ylo"][k]) & (Y < g["yhi"][k])
            if not m.any():
                continue
            p = int(self.p[k])
            Vx = lg.basis(p, 2 * (X[m] - g["xc"][k]) / g["hx"][k])[0] * np.sqrt(2 / g["hx"][k])
            Vy = lg.basis(p, 2 * (Y[m] - g["yc"][k]) / g["hy"][k])[0] * np.sqrt(2 / g["hy"][k])
            C = coeffs[self.dofs(k)].reshape(p + 1, p + 1)
            out[m] = np.einsum("ia,ab,ib->i", Vx, C, Vy)
        return out

    def transformed_basis(self, seed: int = 0, strength: float = 0.4):
        """Random block-diagonal change of basis phi' = phi T (tests the M != I path).

        Returns T (csr) with coefficients transforming as c = T c'.  In the new
        basis M' = T^T T and S'_j = T^T S_j T.
        """
        rng = np.random.default_rng(seed)
        blocks = []
        for k in range(self.ncell):
            n = int(self.nloc[k])
            A = np.eye(n) + strength * rng.normal(size=(n, n)) / np.sqrt(n)
            A *= rng.uniform(0.5, 2.0)
            blocks.append(A)
        return sp.block_diag(blocks, format="csr")


def _path_matrix_1d(p_c: int, p_f: int, bits) -> np.ndarray:
    return _path_matrix_1d_cached(int(p_c), int(p_f), tuple(int(b) for b in bits))


@_lru_path(maxsize=None)
def _path_matrix_1d_cached(p_c: int, p_f: int, bits: tuple) -> np.ndarray:
    """Coefficients (degree p_f) on a descendant interval of a degree-p_c parent function.

    bits[s] = 0/1 selects the left/right child at refinement step s.  Uses the
    degree-p_f two-scale matrices restricted to the first p_c+1 parent modes
    (a degree-p_c polynomial has no higher modes on any subinterval).
    """
    M = np.eye(p_f + 1)[:, : p_c + 1]                  # degree elevation (zero padding)
    HL, HR = lg.two_scale(p_f)
    for b in bits:
        M = (HR.T if b else HL.T) @ M
    M.setflags(write=False)
    return M


def prolongation(coarse: "DGSpace", fine: "DGSpace") -> sp.csr_matrix:
    """Exact injection P: coeffs on a coarse h/p mesh -> coeffs on a nested finer mesh.

    Requires every fine leaf to lie inside one coarse leaf with p_fine >= p_coarse.
    With orthonormal bases P^T P = I and R = P^T is the L2-orthogonal projection.
    """
    mc, mf = coarse.mesh, fine.mesh
    owner = {}
    for kc, lc in enumerate(mc.leaves):
        owner[(lc.level, lc.i, lc.j)] = kc
    rows, cols, vals = [], [], []
    for kf, lf in enumerate(mf.leaves):
        kc = None
        for up in range(lf.level + 1):
            key = (lf.level - up, lf.i >> up, lf.j >> up)
            if key in owner:
                kc = owner[key]
                d = up
                break
        if kc is None:
            raise ValueError("meshes are not nested")
        pc, pf = int(coarse.p[kc]), int(fine.p[kf])
        if pf < pc:
            raise ValueError("fine degree must be >= coarse degree")
        bx = [(lf.i >> (d - 1 - s)) & 1 for s in range(d)]
        by = [(lf.j >> (d - 1 - s)) & 1 for s in range(d)]
        Mloc = np.kron(_path_matrix_1d(pc, pf, bx), _path_matrix_1d(pc, pf, by))
        r = fine.dofs(kf)
        c = coarse.dofs(kc)
        R_, C_ = np.meshgrid(r, c, indexing="ij")
        rows.append(R_.ravel())
        cols.append(C_.ravel())
        vals.append(Mloc.ravel())
    P = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(fine.ndof, coarse.ndof)).tocsr()
    P.eliminate_zeros()
    return P


def reference_symbol_norm(p: int, ntheta: int = 4096) -> float:
    r"""Certified sup_theta ||S_hat(theta)||_2 of the 1D uniform central-flux DG operator, h = 2.

    S_hat(theta) = D0 + (1/2) r l^T e^{i theta} - (1/2) l r^T e^{-i theta},
    D0 = -Dref + (1/2)(r r^T - l l^T).  Grid maximum plus the Lipschitz bound
    ||d S_hat/d theta|| <= ||r|| ||l|| times half the grid spacing.
    """
    return _symbol_norm_cached(int(p), int(ntheta))


from functools import lru_cache as _lru


@_lru(maxsize=None)
def _symbol_norm_cached(p: int, ntheta: int) -> float:
    Dr = lg.derivative_matrix(p)
    l, r = lg.edge_values(p)
    D0 = -Dr + 0.5 * (np.outer(r, r) - np.outer(l, l))
    th = np.linspace(-np.pi, np.pi, ntheta, endpoint=False)
    E = np.exp(1j * th)[:, None, None]
    S = D0[None] + 0.5 * np.outer(r, l)[None] * E - 0.5 * np.outer(l, r)[None] * np.conj(E)
    best = float(np.max(np.linalg.norm(S, ord=2, axis=(1, 2))))
    lip = float(np.linalg.norm(r) * np.linalg.norm(l))
    return best + lip * (np.pi / ntheta)


class ForceOperator:
    """L u = sum_j G_j (x) M^{-1} S_j acting on U of shape (ncomp, ndof); M = I here."""

    def __init__(self, S_list, G, mesh_info: dict | None = None):
        self.S = list(S_list)
        self.G = np.asarray(G, dtype=float)
        if self.G.shape[0] != len(self.S):
            raise ValueError("one G_j per nuclear direction")
        self.ncomp = self.G.shape[1]
        self.ndof = self.S[0].shape[0]
        self.napply = 0
        self.mesh_info = mesh_info          # {'h_min': (hx_min, hy_min), 'p_max': int}

    @classmethod
    def on_space(cls, space, S_list, G):
        g = space.geo
        info = {"h_min": (float(g["hx"].min()), float(g["hy"].min())), "p_max": int(g["p"].max())}
        return cls(S_list, G, info)

    def certified_lambda(self) -> float:
        r"""Certified ||L||_2 bound from the uniform-mesh symbol (nested-space argument).

        For any h/p-adaptive leaf set with finest sizes h_j and max degree p,
        V_adaptive is a subspace of the uniform (h_j, p) space, b_j agrees on it,
        and the finite zero-exterior or periodic uniform operator is a principal
        submatrix / sampling of the infinite one, so ||S_j||_2 <= sigma_j =
        2 rho(p)/h_j.  For Pauli G_j = a_j I + [[0,f_j^T],[f_j,0]]:
        ||L|| <= sum_j |a_j| sigma_j + ||Q||,  Q^T Q = sum_jk (f_j.f_k) S_j^T S_k,
        ||Q||^2 <= sum_r gamma_r (sum_j |w_rj| sigma_j)^2  (Gamma = F^T F = sum gamma w w^T).
        Non-Pauli G_j fall back to sum_j ||G_j||_2 sigma_j.
        """
        if self.mesh_info is None:
            return self.lambda_bound()
        rho = reference_symbol_norm(self.mesh_info["p_max"])
        sig = np.array([2.0 * rho / h for h in self.mesh_info["h_min"]])
        G = self.G
        pauli = (self.ncomp == 4 and all(
            np.allclose(Gj[1:, 1:], Gj[0, 0] * np.eye(3), atol=0, rtol=0) and
            np.array_equal(Gj[0, 1:], Gj[1:, 0]) for Gj in G))
        if not pauli:
            return float(sum(np.linalg.norm(Gj, 2) * s for Gj, s in zip(G, sig)))
        a = np.array([Gj[0, 0] for Gj in G])
        F = np.stack([Gj[1:, 0] for Gj in G], axis=1)          # (3, d)
        gam, Wv = np.linalg.eigh(F.T @ F)
        gam = np.clip(gam, 0.0, None)
        q2 = float(np.sum(gam * (np.abs(Wv).T @ sig) ** 2))
        return float(np.sum(np.abs(a) * sig) + np.sqrt(q2))

    def apply(self, U: np.ndarray) -> np.ndarray:
        self.napply += 1
        out = np.zeros_like(U)
        for Gj, Sj in zip(self.G, self.S):
            out += Gj @ (Sj @ U.T).T
        return out

    def matrix(self) -> sp.csr_matrix:
        return sum(sp.kron(sp.csr_matrix(Gj), Sj, format="csr") for Gj, Sj in zip(self.G, self.S)).tocsr()

    def lambda_bound(self) -> float:
        """Certified ||L||_2 <= sum_j ||G_j||_2 ||S_j||_inf  (S_j skew => ||S_j||_2 <= ||S_j||_inf)."""
        tot = 0.0
        for Gj, Sj in zip(self.G, self.S):
            inf = float(np.max(np.abs(Sj).sum(axis=1))) if Sj.nnz else 0.0
            tot += np.linalg.norm(Gj, 2) * inf
        return tot

    def restricted(self, dofs: np.ndarray) -> "ForceOperator":
        """Principal-submatrix operator on a DOF subset (patch); the norm bound is inherited."""
        return ForceOperator([Sj[dofs][:, dofs].tocsr() for Sj in self.S], self.G, self.mesh_info)
