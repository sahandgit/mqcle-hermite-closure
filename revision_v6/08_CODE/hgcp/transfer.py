r"""Conservative transfers between h/p-adapted DG spaces (G07).

All meshes of one family share box, base grid and max_level, so any two leaf
sets A and B have a *common refinement* C: in every region the finer of the two
leaves, with degree max(p_A, p_B).  V_A, V_B subset V_C, and with the exact
isometric injections P_A: V_A -> V_C, P_B: V_B -> V_C (``dg.prolongation``,
P^T P = I) the transfer is the L2-orthogonal projection onto V_B:

    T_{B<-A} = P_B^T P_A,        u_B = T u_A,
    d = (I - P_B P_B^T) P_A u_A  (discarded part, computed as a vector in V_C),
    ||u_B||^2 + ||d||^2 = ||u_A||^2                      (Pythagoras, exact).

Consequences, all tested in tests_g07:
  * refinement / p-enrichment regions: d = 0 there (exact injection);
  * coarsening / p-reduction regions: ||u_B|| <= ||u_A||;
  * every polynomial of degree <= p_B on a B-leaf is reproduced, so each
    B-leaf integral and all moments up to degree p_B of all four Pauli
    components are conserved, in particular Tr rho_W integrated per leaf;
  * the discarded energy is a computed vector norm, not a difference of norms.

Deactivation (setting chosen leaves to zero) is the orthogonal projection onto
the subspace without those leaves; its discarded energy and the lost integrals
of each component are returned exactly.  It is the only operation that changes
integrals, and it is budgeted by the caller.
"""
from __future__ import annotations

import numpy as np

from .dg import DGSpace, prolongation
from .mesh import Leaf, QuadMesh

__all__ = ["common_refinement", "transfer", "deactivate", "leaf_integrals", "refine_coarsen"]


def common_refinement(ma: QuadMesh, mb: QuadMesh) -> QuadMesh:
    if (tuple(ma.box), tuple(ma.base), ma.max_level, tuple(ma.periodic)) != \
            (tuple(mb.box), tuple(mb.base), mb.max_level, tuple(mb.periodic)):
        raise ValueError("meshes are not of the same family")
    ka = {(lf.level, lf.i, lf.j): lf for lf in ma.leaves}
    kb = {(lf.level, lf.i, lf.j): lf for lf in mb.leaves}
    out = []
    for key, la in ka.items():                       # A leaf inside (or equal to) a B leaf
        L, i, j = key
        for up in range(L + 1):
            anc = (L - up, i >> up, j >> up)
            if anc in kb:
                out.append(Leaf(L, i, j, max(la.p, kb[anc].p)))
                break
    for key, lb in kb.items():                       # B leaf strictly inside an A leaf
        L, i, j = key
        for up in range(1, L + 1):
            anc = (L - up, i >> up, j >> up)
            if anc in ka:
                out.append(Leaf(L, i, j, max(lb.p, ka[anc].p)))
                break
    mc = QuadMesh(ma.box, ma.base, out, ma.periodic, ma.max_level)
    return mc


def transfer(sa: DGSpace, Ua: np.ndarray, sb: DGSpace, return_detail: bool = False):
    """Project Ua (ncomp, ndof_A) onto the space of sb; returns (Ub, info)."""
    mc = common_refinement(sa.mesh, sb.mesh)
    sc = DGSpace(mc)
    Pa = prolongation(sa, sc)
    Pb = prolongation(sb, sc)
    X = (Pa @ Ua.T).T                     # exact embedding of u_A in V_C
    Ub = (Pb.T @ X.T).T                   # orthogonal projection coefficients on V_B
    D = X - (Pb @ Ub.T).T                 # discarded component, a vector in V_C
    info = {"discarded_norm": float(np.linalg.norm(D)),
            "norm_in": float(np.linalg.norm(Ua)), "norm_out": float(np.linalg.norm(Ub)),
            "ndof_common": sc.ndof}
    if return_detail:
        info.update({"space_common": sc, "Pa": Pa, "Pb": Pb, "discarded": D})
    return Ub, info


def leaf_integrals(space: DGSpace, U: np.ndarray) -> np.ndarray:
    """Integrals of every component over every leaf, shape (ncomp, ncell)."""
    area = np.sqrt(space.geo["hx"] * space.geo["hy"])
    return U[:, space.offsets[:-1]] * area[None, :]


def deactivate(space: DGSpace, U: np.ndarray, cells) -> tuple[np.ndarray, dict]:
    cells = np.asarray(sorted(set(int(c) for c in cells)), dtype=int)
    V = U.copy()
    if cells.size == 0:
        return V, {"discarded_norm": 0.0, "integral_loss": np.zeros(U.shape[0]).tolist(), "n": 0}
    idx = space.dofs_of(cells)
    lost = U[:, idx]
    integ = leaf_integrals(space, U)[:, cells].sum(axis=1)
    V[:, idx] = 0.0
    return V, {"discarded_norm": float(np.linalg.norm(lost)), "integral_loss": integ.tolist(),
               "n": int(cells.size)}


def refine_coarsen(mesh: QuadMesh, target_level: dict, target_p: dict, coarsen_ok: set) -> QuadMesh:
    """New leaf set from per-leaf targets.

    target_level[k] > level: split recursively down to the target (children get target_p[k]).
    Families (four sibling leaves) whose parent key is in ``coarsen_ok`` merge into the parent,
    which gets the maximal target degree of its children.  Other leaves keep their level and
    take target_p[k].
    """
    ki = mesh.key_index()
    out = []
    merged = set()
    for k, lf in enumerate(mesh.leaves):
        parent = (lf.level - 1, lf.i >> 1, lf.j >> 1)
        if lf.level > 0 and parent in coarsen_ok:
            if parent in merged:
                continue
            kids = [ki.get((lf.level, 2 * parent[1] + a, 2 * parent[2] + b)) for a in (0, 1) for b in (0, 1)]
            if any(c is None for c in kids):
                raise ValueError("coarsening requires four sibling leaves")
            out.append(Leaf(parent[0], parent[1], parent[2], max(target_p[c] for c in kids)))
            merged.add(parent)
            continue
        tl, tp = target_level[k], target_p[k]
        if tl > lf.level:
            s = tl - lf.level
            for a in range(1 << s):
                for b in range(1 << s):
                    out.append(Leaf(tl, (lf.i << s) + a, (lf.j << s) + b, tp))
        else:
            out.append(Leaf(lf.level, lf.i, lf.j, tp))
    return QuadMesh(mesh.box, mesh.base, out, mesh.periodic, mesh.max_level)
