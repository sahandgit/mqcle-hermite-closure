r"""Quantitative G06 acceptance checks.  Each function returns a JSON-serializable dict.

Used by tests_g06 (asserts) and scripts/g06_evidence.py (recorded numbers).
Tiny problems only (a few hundred to ~2000 unknowns); dense references allowed.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

from . import legendre as lg
from .chebyshev import bessel_tail, cheb_expm_skew, choose_degree
from .dg import DGSpace, ForceOperator, pauli_force_matrices
from .locality import halo, support_cells
from .mesh import QuadMesh

EPS = np.finfo(float).eps
SKEW_TOL = 1e-13          # relative ||S + S^T||_max / ||S||_max (scale-aware)


def _rel(a, b):
    nb = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / nb) if nb > 0 else float(np.linalg.norm(a))


def ci_force(kappa=1.0, lam=0.8):
    """h = kappa R_x sigma_z + lambda R_y sigma_x  ->  f_x = (0,0,kappa), f_y = (lambda,0,0)."""
    return np.array([[0.0, lam], [0.0, 0.0], [kappa, 0.0]])


def generic_force(seed=20261112):
    """Random F (3x2) with all three Pauli rows (including sigma_y, i.e. complex h) and V_b'."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(3, 2)), rng.normal(size=2)


# ------------------------------------------------------------------- meshes
def mesh_cases() -> dict[str, QuadMesh]:
    box = (-1.0, 1.0, -1.0, 1.0)
    cases = {}
    cases["uniform_p2"] = QuadMesh.uniform(box, (2, 2), 1, p=2)
    cases["h_2to1"] = QuadMesh.uniform(box, (2, 2), 0, p=2).refine(lambda lf, b: b[0] < 0 and b[2] < 0)
    m = QuadMesh.uniform(box, (2, 2), 0, p=2).refine(lambda lf, b: b[0] < 0 and b[2] < 0)
    cases["h_4to1"] = m.refine(lambda lf, b: lf.level == 1 and b[1] <= 0 and b[3] <= 0 and b[1] == 0.0)
    cases["p_nonconforming"] = QuadMesh.uniform(box, (2, 2), 1, p=1).with_degrees(
        lambda lf, b: 1 + (lf.i + 2 * lf.j) % 4)
    cases["hp_mixed"] = QuadMesh.uniform(box, (2, 2), 1, p=3).refine(
        lambda lf, b: b[0] < 0 and b[2] < 0).with_degrees(lambda lf, b: 1 + (lf.i + lf.j) % 3)
    cases["periodic_hp"] = QuadMesh.uniform(box, (3, 2), 1, p=2, periodic=(True, True)).refine(
        lambda lf, b: b[0] > 0.3 and b[2] > 0).with_degrees(lambda lf, b: 1 + (lf.i % 2))
    cases["anisotropic"] = QuadMesh.uniform((-1.0, 2.0, -0.5, 0.5), (3, 1), 1, p=2).refine(
        lambda lf, b: b[0] > 0.5).with_degrees(lambda lf, b: 2 + (lf.level % 2))
    return cases


def mesh_stats(mesh: QuadMesh) -> dict:
    faces = mesh.faces()
    g = mesh.geometry()
    hang = 0
    for f in faces:
        if f.plus >= 0:
            t = "hy" if f.axis == 0 else "hx"
            if not (math.isclose(g[t][f.minus], f.hi - f.lo) and math.isclose(g[t][f.plus], f.hi - f.lo)):
                hang += 1
    pfaces = sum(1 for f in faces if f.plus >= 0 and g["p"][f.minus] != g["p"][f.plus])
    return {"leaves": len(mesh.leaves), "levels": sorted(set(int(x) for x in g["level"])),
            "degrees": sorted(set(int(x) for x in g["p"])), "segments": len(faces),
            "hanging_segments": hang, "p_nonconforming_segments": pfaces,
            "periodic": list(mesh.periodic)}


# -------------------------------------------------------------- 1. two-scale
def check_two_scale(pmax: int = 6, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    out = {"PtP_minus_I": 0.0, "pointwise_refine_error": 0.0, "trace_change": 0.0, "norm_change": 0.0}
    for p in range(pmax + 1):
        HL, HR = lg.two_scale(p)
        P1 = np.vstack([HL.T, HR.T])                         # children <- parent (1D)
        out["PtP_minus_I"] = max(out["PtP_minus_I"], float(np.abs(P1.T @ P1 - np.eye(p + 1)).max()))
        c = rng.normal(size=p + 1)
        cl, cr = HL.T @ c, HR.T @ c
        x = rng.uniform(-1, 1, 50)
        V = lg.basis(p, x)[0]
        parent = V @ c
        xl, xr = 0.5 * (x - 1), 0.5 * (x + 1)                  # child-reference x mapped to parent
        left = np.sqrt(2.0) * (lg.basis(p, x)[0] @ cl)
        right = np.sqrt(2.0) * (lg.basis(p, x)[0] @ cr)
        Vl = lg.basis(p, xl)[0] @ c
        Vr = lg.basis(p, xr)[0] @ c
        out["pointwise_refine_error"] = max(out["pointwise_refine_error"],
                                            float(np.abs(left - Vl).max()), float(np.abs(right - Vr).max()))
        # trace: int = sqrt(2) * c_0 on [-1,1]; children each sqrt(1) * sqrt(2) c_0' ... compare integrals
        intp = np.sqrt(2.0) * c[0]
        intc = (cl[0] + cr[0])                               # child basis phi^L_0 = sqrt(2)/sqrt(2)... = 1 on half
        out["trace_change"] = max(out["trace_change"], float(abs(intp - intc)))
        out["norm_change"] = max(out["norm_change"], float(abs(np.linalg.norm(c) - np.hypot(np.linalg.norm(cl), np.linalg.norm(cr)))))
    out["pass"] = all(v < 1e-13 for k, v in out.items() if k != "pass")
    return out


# ------------------------------------------------------------- 2. skewness
def check_skew(seed: int = 20261112) -> dict:
    F, g = generic_force(seed)
    G = pauli_force_matrices(F, g)
    res = {}
    ok = True
    for name, mesh in mesh_cases().items():
        sp_ = DGSpace(mesh)
        Sx, Sy = sp_.assemble()
        M = sp_.mass()
        op = ForceOperator.on_space(sp_, [Sx, Sy], G)
        L = op.matrix()
        Mfull = sp.kron(sp.eye(4), M, format="csr")
        LtM = (L.T @ Mfull + Mfull @ L)
        r = {
            "stats": mesh_stats(mesh),
            "ndof_scalar": sp_.ndof,
            "skew_Sx_rel": float(abs(Sx + Sx.T).max() / abs(Sx).max()),
            "skew_Sy_rel": float(abs(Sy + Sy.T).max() / abs(Sy).max()),
            "LtM_plus_ML_rel": float(abs(LtM).max() / abs(L).max()),
            "mass_minus_I": float(abs(M - sp.eye(sp_.ndof)).max()),
            "commutator_Gx_Gy": float(np.linalg.norm(G[0] @ G[1] - G[1] @ G[0])),
        }
        # non-orthonormal basis: M' = T^T T, S' = T^T S T, L' = M'^{-1} S'
        T = sp_.transformed_basis(seed=seed)
        Tf = sp.kron(sp.eye(4), T, format="csr")
        Mp = (Tf.T @ Tf).toarray()
        Sp = (Tf.T @ L @ Tf).toarray()
        Lp = np.linalg.solve(Mp, Sp)
        r["transformed_LtM_plus_ML_rel"] = float(np.abs(Lp.T @ Mp + Mp @ Lp).max() / (np.abs(Sp).max()))
        r["transformed_mass_cond"] = float(np.linalg.cond(Mp))
        r["pass"] = (max(r["skew_Sx_rel"], r["skew_Sy_rel"], r["LtM_plus_ML_rel"]) < SKEW_TOL
                     and r["mass_minus_I"] < 1e-13 and r["transformed_LtM_plus_ML_rel"] < 1e-11)
        ok &= r["pass"]
        res[name] = r
    res["threshold_relative"] = SKEW_TOL
    res["pass"] = bool(ok)
    return res


def check_negative_control() -> dict:
    out = {}
    for name in ("h_2to1", "hp_mixed", "h_4to1"):
        mesh = mesh_cases()[name]
        sp_ = DGSpace(mesh)
        Sx, Sy = sp_.assemble("coarse_face_quadrature")
        out[name] = {"skew_Sx_rel": float(abs(Sx + Sx.T).max() / abs(Sx).max()),
                     "skew_Sy_rel": float(abs(Sy + Sy.T).max() / abs(Sy).max())}
    worst = min(min(v.values()) for v in out.values())
    out["min_detected_residual"] = worst
    out["pass"] = bool(worst > 1e-3)          # the inconsistent mortar MUST be detected
    return out


# ------------------------------------------------------------ 3. consistency
def check_consistency() -> dict:
    """DG derivative of a global polynomial (degree <= p_min) is exact on interior leaves."""
    out = {}
    ok = True
    poly = lambda X, Y: 0.3 + 0.7 * X - 1.1 * Y + 0.5 * X * Y - 0.2 * X ** 2
    dpx = lambda X, Y: 0.7 + 0.5 * Y - 0.4 * X
    dpy = lambda X, Y: -1.1 + 0.5 * X + 0 * Y
    for name in ("uniform_p2", "h_2to1", "h_4to1", "hp_mixed", "anisotropic"):
        mesh = mesh_cases()[name].with_degrees(lambda lf, b: max(2, lf.p))
        sp_ = DGSpace(mesh)
        Sx, Sy = sp_.assemble()
        u = sp_.project(poly)
        g = sp_.geo
        x0, x1, y0, y1 = mesh.box
        interior = [k for k in range(sp_.ncell) if g["xlo"][k] > x0 and g["xhi"][k] < x1
                    and g["ylo"][k] > y0 and g["yhi"][k] < y1]
        idx = sp_.dofs_of(interior)
        ex = sp_.project(dpx)
        ey = sp_.project(dpy)
        ax = float(np.abs((Sx @ u)[idx] - ex[idx]).max())
        ay = float(np.abs((Sy @ u)[idx] - ey[idx]).max())
        bnd = np.setdiff1d(np.arange(sp_.ndof), idx)
        out[name] = {"interior_leaves": len(interior), "max_err_dx_interior": ax, "max_err_dy_interior": ay,
                     "boundary_leaf_deviation_dx": float(np.abs((Sx @ u)[bnd] - ex[bnd]).max())}
        ok &= max(ax, ay) < 1e-11
    out["pass"] = bool(ok)
    return out


# ---------------------------------------------------- 4. symbolic assembly
def check_symbolic() -> dict:
    """Exact sympy assembly of b_x, b_y on a hand-specified 5-leaf h/p-nonconforming mesh.

    The face list below is written by hand (not taken from mesh.faces()) and every
    integral is exact polynomial integration in sympy.
    """
    import sympy as s

    X, Y = s.symbols("X Y", real=True)
    R = s.Rational
    # (xlo, xhi, ylo, yhi, p)
    cells = [(0, 1, 0, 1, 1),
             (1, R(3, 2), 0, R(1, 2), 2), (1, R(3, 2), R(1, 2), 1, 1),
             (R(3, 2), 2, 0, R(1, 2), 2), (R(3, 2), 2, R(1, 2), 1, 1)]

    def pn(a, t):
        return s.sqrt(R(2 * a + 1, 2)) * s.legendre(a, t)

    def basis(c):
        xl, xh, yl, yh, p = c
        xl, xh, yl, yh = (s.Rational(v) for v in (xl, xh, yl, yh))   # exact (no int/int floats)
        hx, hy = xh - xl, yh - yl
        xi = 2 * (X - (xl + xh) / 2) / hx
        eta = 2 * (Y - (yl + yh) / 2) / hy
        return [s.expand(s.sqrt(2 / hx) * s.sqrt(2 / hy) * pn(a, xi) * pn(b, eta))
                for a in range(p + 1) for b in range(p + 1)]

    B = [basis(c) for c in cells]
    off = np.concatenate([[0], np.cumsum([len(b) for b in B])])
    n = int(off[-1])
    # segments: (axis, minus, plus, position, lo, hi); plus=-1 boundary with normal sign
    segs = [(0, 0, 1, 1, 0, R(1, 2)), (0, 0, 2, 1, R(1, 2), 1),
            (0, 1, 3, R(3, 2), 0, R(1, 2)), (0, 2, 4, R(3, 2), R(1, 2), 1),
            (1, 1, 2, R(1, 2), 1, R(3, 2)), (1, 3, 4, R(1, 2), R(3, 2), 2)]
    bsegs = [(0, 0, -1, 0, 0, 1), (0, 3, +1, 2, 0, R(1, 2)), (0, 4, +1, 2, R(1, 2), 1),
             (1, 0, -1, 0, 0, 1), (1, 1, -1, 0, 1, R(3, 2)), (1, 3, -1, 0, R(3, 2), 2),
             (1, 0, +1, 1, 0, 1), (1, 2, +1, 1, 1, R(3, 2)), (1, 4, +1, 1, R(3, 2), 2)]
    Smats = []
    for axis in (0, 1):
        var = X if axis == 0 else Y
        S = s.zeros(n, n)
        for k, c in enumerate(cells):
            xl, xh, yl, yh = (s.Rational(v) for v in c[:4])
            for i, v in enumerate(B[k]):
                dv = s.diff(v, var)
                for jj, u in enumerate(B[k]):
                    S[off[k] + i, off[k] + jj] += -s.integrate(s.integrate(u * dv, (X, xl, xh)), (Y, yl, yh))

        def trace(expr, pos, t, ax):
            return expr.subs(X, pos) if ax == 0 else expr.subs(Y, pos)

        tvar = lambda ax: Y if ax == 0 else X
        for ax, km, kp, pos, lo, hi in segs:
            if ax != axis:
                continue
            tv = tvar(ax)
            for i, v in enumerate(B[km]):          # test on minus: + n [v]{u}, n=+1, [v]=v^-
                vt = trace(v, pos, tv, ax)
                for jj, u in enumerate(B[km]):
                    S[off[km] + i, off[km] + jj] += R(1, 2) * s.integrate(vt * trace(u, pos, tv, ax), (tv, lo, hi))
                for jj, u in enumerate(B[kp]):
                    S[off[km] + i, off[kp] + jj] += R(1, 2) * s.integrate(vt * trace(u, pos, tv, ax), (tv, lo, hi))
            for i, v in enumerate(B[kp]):          # test on plus: [v] = -v^+
                vt = trace(v, pos, tv, ax)
                for jj, u in enumerate(B[km]):
                    S[off[kp] + i, off[km] + jj] -= R(1, 2) * s.integrate(vt * trace(u, pos, tv, ax), (tv, lo, hi))
                for jj, u in enumerate(B[kp]):
                    S[off[kp] + i, off[kp] + jj] -= R(1, 2) * s.integrate(vt * trace(u, pos, tv, ax), (tv, lo, hi))
        for ax, k, nrm, pos, lo, hi in bsegs:
            if ax != axis:
                continue
            tv = tvar(ax)
            for i, v in enumerate(B[k]):
                vt = trace(v, pos, tv, ax)
                for jj, u in enumerate(B[k]):
                    S[off[k] + i, off[k] + jj] += R(nrm, 2) * s.integrate(vt * trace(u, pos, tv, ax), (tv, lo, hi))
        resid = (S + S.T).evalf(60)
        Smats.append((np.array(S.evalf(30).tolist(), dtype=float), float(max(abs(v) for v in resid))))
    exact_skew = [r for _, r in Smats]               # S + S^T evaluated to 60 digits
    Smats = [Sm for Sm, _ in Smats]
    # numeric assembly of the same mesh
    mesh = QuadMesh.uniform((0.0, 2.0, 0.0, 1.0), (2, 1), 0, p=1).refine(lambda lf, b: b[0] >= 1.0)
    pmap = {(float(c[0]), float(c[2])): c[4] for c in cells}
    mesh = mesh.with_degrees(lambda lf, b: pmap[(b[0], b[2])])
    sp_ = DGSpace(mesh)
    Sn = sp_.assemble()
    g = sp_.geo
    order = [next(k for k in range(sp_.ncell) if math.isclose(g["xlo"][k], float(c[0])) and
                  math.isclose(g["ylo"][k], float(c[2]))) for c in cells]
    perm = np.concatenate([sp_.dofs(k) for k in order])
    diffs = [float(np.abs(Sn[a].toarray()[np.ix_(perm, perm)] - Smats[a]).max()) for a in (0, 1)]
    scale = [float(np.abs(Sm).max()) for Sm in Smats]
    out = {"n_dof": n, "symbolic_skew_residual": exact_skew, "numeric_vs_symbolic_max_abs": diffs,
           "entry_scale": scale}
    out["pass"] = bool(max(diffs) < 1e-13 * max(scale) * 10 and max(exact_skew) < 1e-25)
    return out


# --------------------------------------------------------- 5. Chebyshev
def check_chebyshev(seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    F, g = generic_force(seed)
    G = pauli_force_matrices(F, g)
    out = {"cases": []}
    ok = True
    for name in ("hp_mixed", "h_4to1", "periodic_hp"):
        mesh = mesh_cases()[name]
        sp_ = DGSpace(mesh)
        S = sp_.assemble()
        op = ForceOperator.on_space(sp_, S, G)
        L = op.matrix()
        Ld = L.toarray()
        n2 = float(np.linalg.norm(Ld, 2))
        lam_c = op.certified_lambda()
        lam_inf = op.lambda_bound()
        H = -1j * Ld
        ev, Q = np.linalg.eigh(H)
        for tau in (0.004, 0.02, -0.013):
            for tol in (1e-8, 1e-13):
                z = tau * lam_c
                m, tail = choose_degree(z, tol)
                U0 = rng.normal(size=(4, sp_.ndof))
                op.napply = 0
                W = cheb_expm_skew(lambda V: op.apply(V) / lam_c, U0, z, m)
                ref_expm = (expm(tau * Ld) @ U0.ravel()).reshape(U0.shape)
                ref_eig = (Q @ (np.exp(1j * tau * ev) * (Q.conj().T @ U0.ravel()))).real.reshape(U0.shape)
                ref_em = expm_multiply(tau * L, U0.ravel()).reshape(U0.shape)
                e1 = _rel(W, ref_expm)
                rec = {"mesh": name, "tau": tau, "tol": tol, "Lambda_cert": lam_c, "Lambda_inf": lam_inf,
                       "norm2_L": n2, "z": z, "degree": m, "applies": op.napply, "tail_bound": tail,
                       "err_vs_expm": e1, "err_vs_eigh": _rel(W, ref_eig), "err_vs_expm_multiply": _rel(W, ref_em),
                       "expm_vs_eigh": _rel(ref_expm, ref_eig),
                       "norm_ratio_minus_1": float(np.linalg.norm(W) / np.linalg.norm(U0) - 1.0),
                       "degree_with_inf_bound": choose_degree(tau * lam_inf, tol)[0]}
                # certified: ||W - exp|| <= tail ||v||; allow roundoff growth ~ m eps
                rec["bound_respected"] = bool(e1 <= tail + 50 * (m + 1) * EPS)
                ok &= rec["bound_respected"] and lam_c >= n2
                out["cases"].append(rec)
    out["pass"] = bool(ok)
    return out


# ------------------------------------------------------------- 6. locality
def locality_mesh() -> QuadMesh:
    box = (-2.0, 2.0, -2.0, 2.0)
    m = QuadMesh.uniform(box, (4, 4), 1, p=2)
    m = m.refine(lambda lf, b: -1.0 <= b[0] and b[1] <= 0.5 and -1.0 <= b[2] and b[3] <= 1.0)
    m = m.refine(lambda lf, b: lf.level == 2 and -0.5 <= b[0] and b[1] <= 0.0 and -0.5 <= b[2] and b[3] <= 0.5)
    return m.with_degrees(lambda lf, b: 1 + (lf.i + lf.j + lf.level) % 3)


def check_locality(seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    mesh = locality_mesh()
    sp_ = DGSpace(mesh)
    S = sp_.assemble()
    G = pauli_force_matrices(ci_force(1.0, 0.8), [0.15, -0.05])
    op = ForceOperator.on_space(sp_, S, G)
    adj = mesh.adjacency()
    g = sp_.geo
    seed_cell = int(np.argmin((g["xc"] + 0.25) ** 2 + (g["yc"] - 0.0) ** 2))
    U0 = np.zeros((4, sp_.ndof))
    U0[:, sp_.dofs(seed_cell)] = rng.normal(size=(4, int(sp_.nloc[seed_cell])))
    lam = op.certified_lambda()
    out = {"stats": mesh_stats(mesh), "seed_cell": seed_cell, "cases": []}
    ok = True
    for m_deg in (2, 4, 6):
        z = 0.9 * m_deg / 2.0          # modest z so that degree m_deg is meaningful
        full = cheb_expm_skew(lambda V: op.apply(V) / lam, U0, z, m_deg)
        H = halo(adj, [seed_cell], m_deg)
        touches_boundary = bool(np.any((g["xlo"][H] <= mesh.box[0]) | (g["xhi"][H] >= mesh.box[1]) |
                                       (g["ylo"][H] <= mesh.box[2]) | (g["yhi"][H] >= mesh.box[3])))
        dofs = sp_.dofs_of(H)
        sub = op.restricted(dofs)
        loc = cheb_expm_skew(lambda V: sub.apply(V) / lam, U0[:, dofs], z, m_deg)
        emb = np.zeros_like(U0)
        emb[:, dofs] = loc
        supp = support_cells(sp_, full, tol=0.0)
        # independent assembly on the patch alone (zero exterior) == principal submatrix?
        subspace = DGSpace(mesh.subset(H))
        Ssub = subspace.assemble()
        assembly_diff = max(float(abs(Ssub[a] - S[a][dofs][:, dofs]).max()) for a in (0, 1))
        # halo one hop too small must fail
        Hs = halo(adj, [seed_cell], m_deg - 1)
        dofs_s = sp_.dofs_of(Hs)
        sub_s = op.restricted(dofs_s)
        loc_s = cheb_expm_skew(lambda V: sub_s.apply(V) / lam, U0[:, dofs_s], z, m_deg)
        emb_s = np.zeros_like(U0)
        emb_s[:, dofs_s] = loc_s
        rec = {"degree": m_deg, "halo_cells": int(len(H)), "total_cells": sp_.ncell,
               "patch_vs_global_max_abs": float(np.abs(emb - full).max()),
               "support_within_halo": bool(set(supp.tolist()) <= set(H.tolist())),
               "support_cells": int(len(supp)), "halo_touches_boundary": touches_boundary,
               "patch_assembly_vs_principal_submatrix": assembly_diff,
               "short_halo_error_rel": _rel(emb_s, full)}
        rec["pass"] = (rec["patch_vs_global_max_abs"] <= 1e-14 * np.abs(full).max() and rec["support_within_halo"]
                       and assembly_diff < 1e-13 and rec["short_halo_error_rel"] > 1e-8)
        ok &= rec["pass"]
        out["cases"].append(rec)
    out["pass"] = bool(ok)
    return out


# ------------------------------------------------------- 7. trace / boundary
def check_trace(seed: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    G = pauli_force_matrices(*generic_force(seed))
    # periodic: the trace functional is an exact left null vector of L
    mp = mesh_cases()["periodic_hp"]
    spp = DGSpace(mp)
    opp = ForceOperator.on_space(spp, spp.assemble(), G)
    wt = np.concatenate([spp.trace_weights(), np.zeros(3 * spp.ndof)])
    out["periodic_LT_trace_rel"] = float(np.abs(opp.matrix().T @ wt).max() / (abs(opp.matrix()).max() * np.abs(wt).max()))
    # closed box: interior-supported data, Chebyshev with halo inside
    mesh = locality_mesh()
    sp_ = DGSpace(mesh)
    op = ForceOperator.on_space(sp_, sp_.assemble(), G)
    adj = mesh.adjacency()
    g = sp_.geo
    seed_cell = int(np.argmin((g["xc"] + 0.25) ** 2 + g["yc"] ** 2))
    U0 = np.zeros((4, sp_.ndof))
    U0[:, sp_.dofs(seed_cell)] = rng.normal(size=(4, int(sp_.nloc[seed_cell])))
    w = sp_.trace_weights()
    lam = op.certified_lambda()
    from scipy.special import jv
    recs = []
    for m_deg, z in ((3, 1.5), (4, 2.0), (6, 3.5)):        # m = 6 reaches the box boundary
        H = halo(adj, [seed_cell], m_deg)
        inside = not np.any((g["xlo"][H] <= mesh.box[0]) | (g["xhi"][H] >= mesh.box[1]) |
                            (g["ylo"][H] <= mesh.box[2]) | (g["yhi"][H] >= mesh.box[3]))
        t0 = float(w @ U0[0])
        W1 = cheb_expm_skew(lambda V: op.apply(V) / lam, U0, z, m_deg)
        W2 = cheb_expm_skew(lambda V: op.apply(V) / lam, U0, z, m_deg, trace_exact=True)
        first_even = m_deg + 1 if (m_deg + 1) % 2 == 0 else m_deg + 2
        pred = -2.0 * float(np.sum(jv(np.arange(first_even, first_even + 400, 2), z))) * t0
        recs.append({"degree": m_deg, "z": z, "halo_inside_box": bool(inside),
                     "tail_bound": bessel_tail(z, m_deg),
                     "trace_change_standard": float(w @ W1[0] - t0),
                     "trace_change_predicted_even_tail": pred,
                     "trace_change_trace_exact": float(w @ W2[0] - t0), "trace_initial": t0})
    out["closed_box"] = recs
    # discrete balance law: t(L u) = (1/2) sum over boundary segments int n.(G u)_0
    U = rng.normal(size=(4, sp_.ndof))
    lhs = float(w @ op.apply(U)[0])
    rhs = 0.0
    for f in mesh.faces():
        if f.plus >= 0:
            continue
        k = f.minus
        xg, wg = lg.gauss(int(g["p"][k]) + 2)
        sg = 0.5 * (f.lo + f.hi) + 0.5 * (f.hi - f.lo) * xg
        wg = 0.5 * (f.hi - f.lo) * wg
        if f.axis == 0:
            Px = np.full_like(sg, g["xhi"][k] if f.normal > 0 else g["xlo"][k])
            Py = sg
        else:
            Px, Py = sg, np.full_like(sg, g["yhi"][k] if f.normal > 0 else g["ylo"][k])
        # evaluate u at the trace (points on the closed edge of leaf k)
        p = int(g["p"][k])
        Vx = lg.basis(p, np.clip(2 * (Px - g["xc"][k]) / g["hx"][k], -1, 1))[0] * np.sqrt(2 / g["hx"][k])
        Vy = lg.basis(p, np.clip(2 * (Py - g["yc"][k]) / g["hy"][k], -1, 1))[0] * np.sqrt(2 / g["hy"][k])
        vals = np.array([np.einsum("ia,ab,ib->i", Vx, U[c, sp_.dofs(k)].reshape(p + 1, p + 1), Vy) for c in range(4)])
        Gn = f.normal * G[f.axis]
        rhs += 0.5 * float(np.sum(wg * (Gn @ vals)[0]))
    out["balance_lhs_tLu"] = lhs
    out["balance_rhs_half_boundary_flux"] = rhs
    out["balance_rel_error"] = float(abs(lhs - rhs) / max(abs(lhs), 1e-300))
    scale = max(1.0, float(np.linalg.norm(U0)))
    inside = [r for r in recs if r["halo_inside_box"]]
    out["note"] = ("cases whose m-hop halo reaches the box boundary are diagnostics: the zero-exterior "
                   "closure then transmits half of the boundary flux, so trace is not conserved there")
    out["pass"] = bool(out["periodic_LT_trace_rel"] < 1e-14 and out["balance_rel_error"] < 1e-12 and
                       len(inside) >= 2 and
                       all(abs(r["trace_change_trace_exact"]) < 1e-14 * scale and
                           abs(r["trace_change_standard"] - r["trace_change_predicted_even_tail"]) < 1e-14 * scale
                           for r in inside))
    return out


# -------------------------------------------------------- 8. Hermite sector
def check_sector(source_root: str, seed: int = 3) -> dict:
    from .hermite_lift import PhysicalSector
    rng = np.random.default_rng(seed)
    ps = PhysicalSector(source_root)
    out = {"imag_Bu": ps.imag_B, "imag_Du": ps.imag_D,
           "DuBu_minus_I": float(np.abs(ps.Du @ ps.Bu - np.eye(4)).max()),
           "DB_minus_I_complex": float(np.abs(ps.D @ ps.B - np.eye(4)).max()),
           "BuT_W_Bu": np.round(ps.Bu.T @ np.diag(ps.W) @ ps.Bu, 14).tolist()}
    worst = {"G_traceless": 0.0, "G_untraced": 0.0, "R_traceless": 0.0, "R_untraced": 0.0}
    for _ in range(20):
        F = rng.normal(size=(3, 2))
        g = rng.normal(size=2)
        t = rng.normal(size=2)
        Gu = pauli_force_matrices(F, g + t)
        for conv in ("traceless", "untraced"):
            GH = ps.G_H(F, g, t, conv)
            worst["G_" + conv] = max(worst["G_" + conv], float(max(np.abs(GH[j] @ ps.Bu - ps.Bu @ Gu[j]).max() for j in range(2))))
        b = rng.normal(size=3)
        tr = rng.normal()
        Om = ps.Omega(b)
        worst["R_traceless"] = max(worst["R_traceless"], float(np.abs(ps.R_H(b, 0.0) @ ps.Bu - ps.Bu @ Om).max()))
        worst["R_untraced"] = max(worst["R_untraced"], float(np.abs(ps.R_H(b, tr) @ ps.Bu - ps.Bu @ Om).max()))
    out["intertwining_max_abs"] = worst
    # discrete: L11 (B_u x I) = (B_u x I) L4, and lifted Chebyshev propagation stays in the sector
    F = rng.normal(size=(3, 2))
    g = rng.normal(size=2)
    t = rng.normal(size=2)
    mesh = mesh_cases()["hp_mixed"]
    sp_ = DGSpace(mesh)
    S = sp_.assemble()
    op4 = ForceOperator.on_space(sp_, S, pauli_force_matrices(F, g + t))
    GH = ps.G_H(F, g, t, "traceless").real
    op11 = ForceOperator(S, GH)
    U0 = rng.normal(size=(4, sp_.ndof))
    C0 = ps.Bu @ U0
    out["discrete_intertwining_rel"] = _rel(op11.apply(C0), ps.Bu @ op4.apply(U0))
    lam = op4.certified_lambda()
    z = 0.02 * lam
    m, tail = choose_degree(z, 1e-13)
    W4 = cheb_expm_skew(lambda V: op4.apply(V) / lam, U0, z, m)
    W11 = cheb_expm_skew(lambda V: op11.apply(V) / lam, C0, z, m)
    w = ps.W[:, None]
    resid = W11 - ps.Bu @ (ps.Du @ W11)
    out["propagated_phys_residual_W"] = float(np.sqrt(np.sum(w * resid ** 2) / np.sum(w * W11 ** 2)))
    out["readout_vs_4comp_rel"] = _rel(ps.Du @ W11, W4)
    out["lift_vs_11comp_rel"] = _rel(W11, ps.Bu @ W4)
    out["degree"] = m
    out["pass"] = bool(max(worst.values()) < 1e-14 and out["DuBu_minus_I"] < 1e-14 and ps.imag_B == 0.0
                       and out["discrete_intertwining_rel"] < 1e-14 and out["propagated_phys_residual_W"] < 1e-13
                       and out["readout_vs_4comp_rel"] < 1e-13)
    return out


# --------------------------------- 10. Galerkin consistency of the mortar
def check_galerkin(seed: int = 13) -> dict:
    """S_adaptive = P^T S_uniform_fine P  (nested spaces; uniform fine mesh is conforming).

    An independent test of every hanging and p-nonconforming segment: the
    adaptive operator must be the exact Galerkin restriction of the conforming
    finest-level, maximal-degree operator.  Also: P^T P = I, trace and L2 norm
    preserved by prolongation, and the L2 projection R = P^T preserves leaf
    integrals (the trace mode is never discarded by DG coarsening).
    """
    rng = np.random.default_rng(seed)
    out = {}
    ok = True
    for name in ("h_2to1", "h_4to1", "hp_mixed", "periodic_hp", "anisotropic"):
        mesh = mesh_cases()[name]
        g = mesh.geometry()
        Lmax, pmax = int(g["level"].max()), int(g["p"].max())
        fine = QuadMesh.uniform(mesh.box, mesh.base, Lmax, p=pmax, periodic=mesh.periodic)
        sa, sf = DGSpace(mesh), DGSpace(fine)
        Sa, Sf = sa.assemble(), sf.assemble()
        from .dg import prolongation
        P = prolongation(sa, sf)
        PtP = (P.T @ P).toarray()
        rec = {"ndof_adaptive": sa.ndof, "ndof_fine": sf.ndof,
               "PtP_minus_I": float(np.abs(PtP - np.eye(sa.ndof)).max())}
        for a, lab in ((0, "x"), (1, "y")):
            G = (P.T @ Sf[a] @ P).toarray()
            rec[f"galerkin_residual_rel_{lab}"] = float(np.abs(G - Sa[a].toarray()).max() / np.abs(Sa[a]).max())
        c = rng.normal(size=sa.ndof)
        rec["trace_prolongation_change"] = float(abs(sf.trace_weights() @ (P @ c) - sa.trace_weights() @ c))
        u = rng.normal(size=sf.ndof)
        rec["trace_restriction_change"] = float(abs(sa.trace_weights() @ (P.T @ u) - sf.trace_weights() @ u))
        rec["pass"] = (rec["PtP_minus_I"] < 1e-13 and rec["galerkin_residual_rel_x"] < 1e-13 and
                       rec["galerkin_residual_rel_y"] < 1e-13 and rec["trace_prolongation_change"] < 1e-12 and
                       rec["trace_restriction_change"] < 1e-12)
        ok &= rec["pass"]
        out[name] = rec
    out["pass"] = bool(ok)
    return out


# ----------------------------------------------- 9. noncommuting directions
def check_noncommuting(seed: int = 9) -> dict:
    """Combined exponential vs directional splitting: the splitting error is O(tau^2 [Lx, Ly])."""
    rng = np.random.default_rng(seed)
    mesh = mesh_cases()["hp_mixed"]
    sp_ = DGSpace(mesh)
    Sx, Sy = sp_.assemble()
    G = pauli_force_matrices(ci_force(1.0, 0.8))
    Lx = sp.kron(G[0], Sx).toarray()
    Ly = sp.kron(G[1], Sy).toarray()
    U0 = rng.normal(size=4 * sp_.ndof)
    out = {"comm_norm": float(np.linalg.norm(Lx @ Ly - Ly @ Lx, 2)), "taus": [], "lie_err": [], "strang_err": []}
    for tau in (0.02, 0.01, 0.005):
        ex = expm(tau * (Lx + Ly)) @ U0
        lie = expm(tau * Lx) @ (expm(tau * Ly) @ U0)
        strang = expm(0.5 * tau * Lx) @ (expm(tau * Ly) @ (expm(0.5 * tau * Lx) @ U0))
        out["taus"].append(tau)
        out["lie_err"].append(_rel(lie, ex))
        out["strang_err"].append(_rel(strang, ex))
    out["lie_order"] = float(np.log2(out["lie_err"][1] / out["lie_err"][2]))
    out["strang_order"] = float(np.log2(out["strang_err"][1] / out["strang_err"][2]))
    out["pass"] = bool(out["comm_norm"] > 1.0)
    return out
