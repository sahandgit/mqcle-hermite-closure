r"""G07 experiment set-up: initial data, torus reference, initial adaptive mesh, error measures.

The problem is posed on the periodic momentum box (a torus) so that the exact
continuum solution is the Fourier multiplier evolution of the same periodic data
(hgcp.reference); there is no physical boundary and no boundary flux.  The
difference between the torus and R^2 problems is a separate, reported quantity
(energy within one root cell of the box edge, the "periodization indicator").
"""
from __future__ import annotations

import numpy as np

from .dg import DGSpace, pauli_force_matrices
from .mesh import Leaf, QuadMesh
from .reference import exact_force_fourier, project_trig_poly, trig_grid

__all__ = ["bump", "gaussian", "Reference", "initial_mesh", "errors_vs_reference", "edge_energy"]


def bump(X, Y, sigma=0.35, Rc=1.0):
    r2 = X * X + Y * Y
    out = np.zeros(np.broadcast(X, Y).shape)
    m = r2 < Rc * Rc
    rr = np.broadcast_to(r2, out.shape)[m]
    out[m] = np.exp(-rr / (2 * sigma ** 2)) * np.exp(1 - 1 / (1 - rr / Rc ** 2))
    return out


def gaussian(X, Y, sigma=0.3):
    return np.exp(-(X * X + Y * Y) / (2 * sigma ** 2)) + 0.0 * X * Y


class Reference:
    """Exact continuum solution on the torus for initial data profile(P - c0) * w (4-vector)."""

    def __init__(self, box, N, profile, center, weights, F, g):
        xs, ys, kx, ky, dx = trig_grid(box, N)
        self.box, self.N, self.kx, self.ky, self.dx = box, N, kx, ky, dx
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        Lx, Ly = box[1] - box[0], box[3] - box[2]
        # periodic minimal-image coordinates relative to the centre
        Xr = (X - center[0] - box[0]) % Lx + box[0]
        Yr = (Y - center[1] - box[2]) % Ly + box[2]
        f = profile(Xr, Yr)
        f = f / (f.sum() * dx * dx)
        w = np.asarray(weights, float)
        U0 = np.fft.fft2(f)[None] * w[:, None, None]
        U0[:, N // 2, :] = 0
        U0[:, :, N // 2] = 0
        self.U0 = U0
        self.F, self.g = np.asarray(F, float), np.asarray(g, float)
        self.edge_frac0 = None

    def at(self, t):
        return exact_force_fourier(self.U0, self.kx, self.ky, self.F, self.g, t)

    def norm2(self, Uhat):
        return float(np.sum(np.abs(Uhat) ** 2) * self.dx * self.dx / (self.N * self.N))

    def project(self, space, Uhat):
        c, imag = project_trig_poly(space, Uhat, self.box, self.N)
        return c, imag


def targets(space: DGSpace, E: np.ndarray, cfg, dist_fn):
    Etot = float(E.sum())
    S = np.nonzero(E >= cfg.sig_frac * Etot)[0]
    d = dist_fn(space, S)
    tl = np.where(d <= cfg.r_buf, cfg.L_max, np.where(d <= cfg.r_buf2, max(cfg.L_min, cfg.L_max - 1), cfg.L_min))
    tp = np.where(d <= cfg.r_buf, cfg.p_hi, cfg.p_lo)
    return tl, tp


def initial_mesh(box, base, max_level, cfg, ref: Reference, dist_fn, max_iter=8, periodic=True):
    """Refine-only fit of the initial data: repeat (project, mark, refine) until stable."""
    per = (bool(periodic), bool(periodic))
    mesh = QuadMesh.uniform(box, base, cfg.L_min, p=cfg.p_lo, periodic=per)
    mesh.max_level = max_level
    for it in range(max_iter):
        space = DGSpace(mesh)
        U, _ = ref.project(space, ref.U0)
        E = np.add.reduceat((U * U).sum(axis=0), space.offsets[:-1])
        tl, tp = targets(space, E, cfg, dist_fn)
        lev = space.geo["level"]
        changed = False
        out = []
        for k, lf in enumerate(mesh.leaves):
            L = max(int(tl[k]), lf.level)
            q = max(int(tp[k]), lf.p)
            if L > lf.level:
                s = L - lf.level
                changed = True
                for a in range(1 << s):
                    for b in range(1 << s):
                        out.append(Leaf(L, (lf.i << s) + a, (lf.j << s) + b, q))
            else:
                changed |= q != lf.p
                out.append(Leaf(lf.level, lf.i, lf.j, q))
        mesh = QuadMesh(box, base, out, per, max_level)
        if not changed:
            break
    space = DGSpace(mesh)
    U, imag = ref.project(space, ref.U0)
    return mesh, space, U, it


def errors_vs_reference(space: DGSpace, U: np.ndarray, ref: Reference, t: float) -> dict:
    Ut = ref.at(t)
    n2 = ref.norm2(Ut)
    c, imag = ref.project(space, Ut)
    e_dyn2 = float(np.sum((U - c) ** 2))
    e_proj2 = max(n2 - float(np.sum(c * c)), 0.0)
    comp = [float(np.sqrt(np.sum((U[a] - c[a]) ** 2) / max(np.sum(c[a] ** 2), 1e-300))) for a in range(U.shape[0])]
    return {"t": t, "e_tot": np.sqrt((e_dyn2 + e_proj2) / n2), "e_dyn": np.sqrt(e_dyn2 / n2),
            "e_proj": np.sqrt(e_proj2 / n2), "ref_norm": np.sqrt(n2), "imag_residue": imag,
            "e_dyn_by_component": comp}


def edge_energy(space: DGSpace, U: np.ndarray, width: float) -> float:
    """Fraction of the energy within `width` of the box edge (periodization indicator)."""
    g = space.geo
    x0, x1, y0, y1 = space.mesh.box
    near = ((g["xlo"] < x0 + width) | (g["xhi"] > x1 - width) | (g["ylo"] < y0 + width) | (g["yhi"] > y1 - width))
    E = np.add.reduceat((U * U).sum(axis=0), space.offsets[:-1])
    return float(E[near].sum() / max(E.sum(), 1e-300))


# ----------------------------------------------------------------------------- Test E
def local_error_analysis(space, v, Wstd, G, tau, cheb_tol=1e-13):
    """Actual one-step spatial error (overresolved: h/2 and p+2) vs the p-enrichment estimate.

    Both are measured from the same pre-step state v on the current adaptive mesh.
    Returns global numbers and per-leaf class statistics (front / newly active /
    coarse-fine interface / bulk).  Empirical diagnostics only.
    """
    from .chebyshev import cheb_expm_skew, choose_degree
    from .dg import DGSpace, ForceOperator, prolongation
    from .locality import halo
    from .transfer import refine_coarsen

    mesh = space.mesh

    def propagate(sp_, V):
        S = sp_.assemble_cached()
        op = ForceOperator.on_space(sp_, S, G)
        lam = op.certified_lambda()
        z = tau * lam
        m, tail = choose_degree(z, cheb_tol)
        act = np.nonzero(np.add.reduceat((V * V).sum(0), sp_.offsets[:-1]) > 0)[0]
        H = halo(sp_.mesh.adjacency(), act, m)
        d = sp_.dofs_of(H)
        sub = op.restricted(d)
        out = np.zeros_like(V)
        out[:, d] = cheb_expm_skew(lambda X: sub.apply(X) / lam, V[:, d], z, m, trace_exact=True)
        return out, m

    fine = refine_coarsen(mesh, {k: lf.level + 1 for k, lf in enumerate(mesh.leaves)},
                          {k: lf.p + 2 for k, lf in enumerate(mesh.leaves)}, set())
    sf = DGSpace(fine)
    Pf = prolongation(space, sf)
    Wf, mf = propagate(sf, (Pf @ v.T).T)
    act_vec = Wf - (Pf @ Wstd.T).T
    enr = QuadMesh(mesh.box, mesh.base, [Leaf(lf.level, lf.i, lf.j, lf.p + 2) for lf in mesh.leaves],
                   mesh.periodic, mesh.max_level)
    se = DGSpace(enr)
    Pe = prolongation(space, se)
    We, me = propagate(se, (Pe @ v.T).T)
    est_vec = We - (Pe @ Wstd.T).T
    # per original leaf
    kidx = mesh.key_index()
    owner = np.array([kidx[(lf.level - 1, lf.i >> 1, lf.j >> 1)] for lf in fine.leaves])
    a2f = np.add.reduceat((act_vec ** 2).sum(0), sf.offsets[:-1])
    act2 = np.zeros(space.ncell)
    np.add.at(act2, owner, a2f)
    est2 = np.add.reduceat((est_vec ** 2).sum(0), se.offsets[:-1])
    Ev = np.add.reduceat((v * v).sum(0), space.offsets[:-1])
    Ew = np.add.reduceat((Wstd * Wstd).sum(0), space.offsets[:-1])
    adj = mesh.adjacency()
    lev = space.geo["level"]
    p = space.p
    interface = np.array([any(lev[n] != lev[k] or p[n] != p[k] for n in adj[k]) for k in range(space.ncell)])
    newly = (Ev == 0) & (Ew > 0)
    dE = np.abs(Ew - Ev)
    active = (Ew > 0)
    thr = np.quantile(dE[active], 0.9) if active.any() else 0.0
    front = active & (dE >= thr) & ~newly
    classes = {"front": front, "newly_active": newly, "interface": interface & active & ~front & ~newly}
    classes["bulk"] = active & ~front & ~newly & ~classes["interface"]
    floor = 1e-3 * np.sqrt(act2.max()) if act2.max() > 0 else 0.0
    stats = {}
    for name, mask in classes.items():
        a, e = act2[mask].sum(), est2[mask].sum()
        sig = mask & (np.sqrt(act2) > floor)
        under = np.sqrt(est2[sig]) < 0.5 * np.sqrt(act2[sig])
        stats[name] = {"leaves": int(mask.sum()), "actual": float(np.sqrt(a)), "estimate": float(np.sqrt(e)),
                       "effectivity": float(np.sqrt(e / a)) if a > 0 else None,
                       "leaves_above_floor": int(sig.sum()),
                       "underestimated_by_2x": int(under.sum())}
    tot_a, tot_e = float(np.sqrt(act2.sum())), float(np.sqrt(est2.sum()))
    return {"actual_one_step": tot_a, "estimate_one_step": tot_e,
            "effectivity": tot_e / tot_a if tot_a > 0 else None,
            "cheb_degree_fine": mf, "cheb_degree_enriched": me, "ndof_fine": sf.ndof, "classes": stats}
