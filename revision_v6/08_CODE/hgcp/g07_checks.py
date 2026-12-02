r"""G07 Test A and operator-structure checks on dynamically adapted meshes (tiny problems).

Every function returns a JSON-serializable dict with a ``pass`` flag.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .adaptive import family_parent, p_reduction_loss
from .chebyshev import cheb_expm_skew
from .dg import DGSpace, ForceOperator, pauli_force_matrices, prolongation
from .locality import halo
from .mesh import Leaf, QuadMesh
from .transfer import common_refinement, deactivate, leaf_integrals, refine_coarsen, transfer


def random_adaptation_sequence(seed: int = 0, nsteps: int = 6, periodic=(True, True)):
    """Meshes produced by random refine / coarsen / p-change decisions (p in {2, 4})."""
    rng = np.random.default_rng(seed)
    box = (-2.0, 2.0, -2.0, 2.0)
    mesh = QuadMesh.uniform(box, (4, 4), 0, p=2, periodic=periodic)
    mesh.max_level = 6
    seq = [mesh]
    for _ in range(nsteps):
        ki = mesh.key_index()
        tl, tp = {}, {}
        for k, lf in enumerate(mesh.leaves):
            r = rng.random()
            tl[k] = lf.level + 1 if (r < 0.25 and lf.level < 3) else lf.level
            tp[k] = 4 if rng.random() < 0.4 else (2 if rng.random() < 0.5 else lf.p)
        parents = sorted({(lf.level - 1, lf.i >> 1, lf.j >> 1) for lf in mesh.leaves if lf.level > 0})
        ok = set()
        for par in parents:
            kids = [ki.get((par[0] + 1, 2 * par[1] + a, 2 * par[2] + b)) for a in (0, 1) for b in (0, 1)]
            if all(c is not None for c in kids) and rng.random() < 0.35:
                ok.add(par)
                for c in kids:
                    tl[c] = mesh.leaves[c].level
        mesh = refine_coarsen(mesh, tl, tp, ok)
        seq.append(mesh)
    return seq


def check_transfer_identities(seed: int = 1, nseq: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    worst = {"PtP_minus_I": 0.0, "pythagoras_rel": 0.0, "leaf_integral_abs": 0.0, "leaf_moment2_abs": 0.0,
             "global_integral_abs": 0.0, "norm_increase": 0.0, "refine_only_loss": 0.0,
             "coarsen_only_coisometry": 0.0, "quadratic_reproduction": 0.0, "deact_integral_exact": 0.0,
             "family_loss_vs_transfer": 0.0}
    n_transfers = 0
    poly = lambda X, Y: 0.3 + 0.7 * X - 0.2 * Y + 0.5 * X * Y - 0.4 * X ** 2 + 0.1 * Y ** 2
    for s in range(nseq):
        seq = random_adaptation_sequence(seed + 10 * s)
        for ma, mb in zip(seq[:-1], seq[1:]):
            sa, sb = DGSpace(ma), DGSpace(mb)
            U = rng.normal(size=(4, sa.ndof))
            Ub, info = transfer(sa, U, sb, return_detail=True)
            Pa, Pb, sc, D = info["Pa"], info["Pb"], info["space_common"], info["discarded"]
            n_transfers += 1
            worst["PtP_minus_I"] = max(worst["PtP_minus_I"],
                                       float(abs(Pa.T @ Pa - sp.eye(sa.ndof)).max()),
                                       float(abs(Pb.T @ Pb - sp.eye(sb.ndof)).max()))
            pyth = abs(np.sum(Ub ** 2) + np.sum(D ** 2) - np.sum(U ** 2)) / np.sum(U ** 2)
            worst["pythagoras_rel"] = max(worst["pythagoras_rel"], float(pyth))
            worst["norm_increase"] = max(worst["norm_increase"], float(np.linalg.norm(Ub) - np.linalg.norm(U)))
            # per-B-leaf integrals and second moments of all four components, computed in V_C
            X = (Pa @ U.T).T
            intC = leaf_integrals(sc, X)
            intB = leaf_integrals(sb, Ub)
            kb = sb.mesh.key_index()
            owner = np.empty(sc.ncell, dtype=int)
            for kc, lf in enumerate(sc.mesh.leaves):
                for up in range(lf.level + 1):
                    key = (lf.level - up, lf.i >> up, lf.j >> up)
                    if key in kb:
                        owner[kc] = kb[key]
                        break
            agg = np.zeros_like(intB)
            np.add.at(agg.T, owner, intC.T)
            worst["leaf_integral_abs"] = max(worst["leaf_integral_abs"], float(np.abs(agg - intB).max()))
            worst["global_integral_abs"] = max(worst["global_integral_abs"],
                                               float(np.abs(leaf_integrals(sa, U).sum(1) - intB.sum(1)).max()))
            # second moments  int (Px^a Py^b) u  for a+b <= 2 per B leaf (all B leaves have p >= 2)
            for fx in (lambda x, y: x, lambda x, y: y, lambda x, y: x * y, lambda x, y: x * x, lambda x, y: y * y):
                wC = sc.project(lambda x, y: fx(x, y) + 0 * x * y)
                wB = sb.project(lambda x, y: fx(x, y) + 0 * x * y)
                mC = np.zeros((4, sb.ncell))
                for c in range(4):
                    contrib = np.add.reduceat(wC * X[c], sc.offsets[:-1])
                    np.add.at(mC[c], owner, contrib)
                mB = np.array([np.add.reduceat(wB * Ub[c], sb.offsets[:-1]) for c in range(4)])
                worst["leaf_moment2_abs"] = max(worst["leaf_moment2_abs"], float(np.abs(mC - mB).max()))
            # global quadratic reproduction
            q = np.vstack([sa.project(poly)] * 4)
            qb, _ = transfer(sa, q, sb)
            worst["quadratic_reproduction"] = max(worst["quadratic_reproduction"],
                                                  float(np.abs(qb - np.vstack([sb.project(poly)] * 4)).max()))
            # deactivation: exact integral loss
            cells = rng.choice(sb.ncell, size=min(5, sb.ncell), replace=False)
            V, dinf = deactivate(sb, Ub, cells)
            lost = leaf_integrals(sb, Ub)[:, cells].sum(axis=1)
            worst["deact_integral_exact"] = max(worst["deact_integral_exact"],
                                                float(np.abs(np.array(dinf["integral_loss"]) - lost).max()),
                                                float(abs(np.sum(V ** 2) + dinf["discarded_norm"] ** 2 - np.sum(Ub ** 2))))
    # refinement-only transfer is an isometry; coarsening-only transfer is a co-isometry
    m0 = QuadMesh.uniform((-1.0, 1.0, -1.0, 1.0), (2, 2), 1, p=2, periodic=(True, True))
    m0.max_level = 6
    s0 = DGSpace(m0)
    m1 = refine_coarsen(m0, {k: lf.level + 1 for k, lf in enumerate(m0.leaves)},
                        {k: 4 for k in range(len(m0.leaves))}, set())
    s1 = DGSpace(m1)
    U = rng.normal(size=(4, s0.ndof))
    U1, inf1 = transfer(s0, U, s1)
    worst["refine_only_loss"] = inf1["discarded_norm"] / np.linalg.norm(U)
    T = prolongation(s0, s1)
    worst["coarsen_only_coisometry"] = float(abs(T.T @ T - sp.eye(s0.ndof)).max())
    # family merge loss computed locally == discarded norm of the global transfer
    ki = m1.key_index()
    par = (m0.leaves[0].level, m0.leaves[0].i, m0.leaves[0].j)
    kids = [ki[(par[0] + 1, 2 * par[1] + a, 2 * par[2] + b)] for a in (0, 1) for b in (0, 1)]
    W = rng.normal(size=(4, s1.ndof))
    ch = [(m1.leaves[c].i & 1, m1.leaves[c].j & 1, 4, W[:, s1.dofs(c)]) for c in kids]
    _, loss = family_parent(ch, 2)
    tl = {k: m1.leaves[k].level for k in range(s1.ncell)}
    tp = {k: m1.leaves[k].p for k in range(s1.ncell)}
    for c in kids:
        tp[c] = 2
    m2 = refine_coarsen(m1, tl, tp, {par})
    Wmask = np.zeros_like(W)
    for c in kids:
        Wmask[:, s1.dofs(c)] = W[:, s1.dofs(c)]
    _, inf2 = transfer(s1, Wmask, DGSpace(m2))
    worst["family_loss_vs_transfer"] = abs(loss - inf2["discarded_norm"]) / max(loss, 1e-300)
    worst["p_reduction_loss_check"] = abs(p_reduction_loss(W[:, s1.dofs(kids[0])], 4, 2) -
                                          np.linalg.norm(W[:, s1.dofs(kids[0])].reshape(4, 5, 5)[:, :, :][
                                              :, np.ones((5, 5), bool) & ~np.pad(np.ones((3, 3), bool),
                                                                                 ((0, 2), (0, 2)))]))
    out = {"transfers_tested": n_transfers, "worst": worst}
    out["pass"] = bool(worst["PtP_minus_I"] < 1e-13 and worst["pythagoras_rel"] < 1e-13 and
                       worst["leaf_integral_abs"] < 1e-12 and worst["leaf_moment2_abs"] < 1e-11 and
                       worst["global_integral_abs"] < 1e-11 and worst["norm_increase"] < 1e-12 and
                       worst["refine_only_loss"] < 1e-13 and worst["coarsen_only_coisometry"] < 1e-13 and
                       worst["quadratic_reproduction"] < 1e-12 and worst["deact_integral_exact"] < 1e-12 and
                       worst["family_loss_vs_transfer"] < 1e-12 and worst["p_reduction_loss_check"] < 1e-13)
    return out


def check_adapted_operators(seed: int = 2) -> dict:
    """Skew, cached == verified assembly, Galerkin restriction and certified Lambda on adapted meshes."""
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(3, 2))
    G = pauli_force_matrices(F, rng.normal(size=2))
    recs = []
    ok = True
    for periodic in ((True, True), (False, False)):
        for m in random_adaptation_sequence(seed, nsteps=4, periodic=periodic)[1:]:
            s = DGSpace(m)
            A = s.assemble()
            B = s.assemble_cached()
            g = m.geometry()
            fine = QuadMesh.uniform(m.box, m.base, int(g["level"].max()), p=int(g["p"].max()), periodic=m.periodic)
            fine.max_level = m.max_level
            sf = DGSpace(fine)
            Sf = sf.assemble_cached()
            P = prolongation(s, sf)
            op = ForceOperator.on_space(s, B, G)
            L = op.matrix()
            n2 = float(np.linalg.norm(L.toarray(), 2)) if L.shape[0] <= 3500 else float("nan")
            r = {"periodic": periodic[0], "leaves": s.ncell, "ndof": s.ndof,
                 "levels": sorted(set(int(x) for x in g["level"])), "degrees": sorted(set(int(x) for x in g["p"])),
                 "skew_rel": max(float(abs(B[a] + B[a].T).max() / abs(B[a]).max()) for a in (0, 1)),
                 "cached_vs_verified_rel": max(float(abs(A[a] - B[a]).max() / abs(A[a]).max()) for a in (0, 1)),
                 "galerkin_rel": max(float(abs(P.T @ Sf[a] @ P - B[a]).max() / abs(B[a]).max()) for a in (0, 1)),
                 "Lambda_cert": op.certified_lambda(), "norm2_L": n2}
            r["pass"] = bool(r["skew_rel"] < 1e-13 and r["cached_vs_verified_rel"] < 1e-13 and r["galerkin_rel"] < 1e-13
                             and (np.isnan(n2) or r["Lambda_cert"] >= n2))
            ok &= r["pass"]
            recs.append(r)
    return {"meshes": recs, "pass": bool(ok)}


def check_periodic_patch_locality(seed: int = 4) -> dict:
    """m-hop halo patches (incl. wrap-around) reproduce the global polynomial exactly."""
    rng = np.random.default_rng(seed)
    m = random_adaptation_sequence(seed, nsteps=4, periodic=(True, True))[-1]
    s = DGSpace(m)
    S = s.assemble_cached()
    G = pauli_force_matrices(rng.normal(size=(3, 2)), rng.normal(size=2))
    op = ForceOperator.on_space(s, S, G)
    lam = op.certified_lambda()
    adj = m.adjacency()
    g = s.geo
    recs = []
    ok = True
    # seed leaves at the box corner so that the halo wraps around both periodic directions
    corner = int(np.argmin(np.hypot(g["xc"] - m.box[0], g["yc"] - m.box[2])))
    for seeds, mdeg in (([corner], 2), ([corner], 4), (list(rng.choice(s.ncell, 3, replace=False)), 3)):
        U0 = np.zeros((4, s.ndof))
        for c in seeds:
            U0[:, s.dofs(c)] = rng.normal(size=(4, int(s.nloc[c])))
        z = 0.4 * mdeg
        full = cheb_expm_skew(lambda V: op.apply(V) / lam, U0, z, mdeg, trace_exact=True)
        H = halo(adj, seeds, mdeg)
        dofs = s.dofs_of(H)
        sub = op.restricted(dofs)
        loc = cheb_expm_skew(lambda V: sub.apply(V) / lam, U0[:, dofs], z, mdeg, trace_exact=True)
        emb = np.zeros_like(U0)
        emb[:, dofs] = loc
        patch = DGSpace(m.subset(H))
        Sp = patch.assemble_cached()
        adiff = max(float(abs(Sp[a] - S[a][dofs][:, dofs]).max()) for a in (0, 1))
        wraps = bool(np.any(g["xhi"][H] >= m.box[1]) and np.any(g["xlo"][H] <= m.box[0]))
        r = {"degree": mdeg, "halo_leaves": int(H.size), "leaves": s.ncell, "wraps_around": wraps,
             "patch_vs_global_maxabs": float(np.abs(emb - full).max()),
             "subset_assembly_vs_principal": adiff}
        r["pass"] = bool(r["patch_vs_global_maxabs"] <= 1e-14 * np.abs(full).max() and adiff < 1e-13)
        ok &= r["pass"]
        recs.append(r)
    return {"cases": recs, "pass": bool(ok and any(r["wraps_around"] for r in recs))}
