r"""Adaptive h/p DG propagation of the frozen-R combined force step (V6 gate G07).

One accepted step n -> n+1 (force only; no drift, no electronic rotation):

  1. Marking from the current state u_n on mesh T_n (per-leaf energies E_K):
     significant set S = {K : E_K >= sig_frac * E_tot}; leaves within physical
     distance r_buf of S get target (L_max, p_hi), within r_buf2 (L_max-1, p_lo),
     otherwise (L_min, p_lo).  Distances use the periodic minimal image.
  2. Budgeted coarsening: every candidate (sibling family -> parent, p_hi -> p_lo)
     has its exact projection loss computed; candidates are accepted in order of
     increasing loss while the quadrature sum stays within the per-step allowance
     eps_proj * ||u_0|| * tau / T.  Refinement and p-enrichment are always exact.
  3. Transfer u -> T_{n+1} by the orthogonal projection of transfer.py
     (discarded energy computed as a vector norm in the common refinement).
  4. Budgeted deactivation of leaves with E_K < off_frac * E_tot outside r_buf2
     (exact energy and per-component integral losses, per-step allowances).
  5. Certified spectral bound Lambda (dg.ForceOperator.certified_lambda on the
     whole mesh: valid for every principal submatrix), degree m with certified
     Chebyshev tail <= cheb_tol, m-hop halo H of the active leaves, principal
     submatrix of the cached assembly on H, real Chebyshev-Bessel action
     (trace-exact constant coefficient by default).
  6. Optional p-enrichment estimate (p -> p+2 on the same leaves) of the one-step
     spatial error; if it exceeds a per-step allowance the leaves carrying most of
     it are refined and the step is redone from the pre-step state (rollback).

Error ledger per step (certified vs exactly computed vs empirical):
  eta_cheb   = c * delta_m(z) * ||v_n||      certified (c = 2 for the trace-exact variant)
  eta_proj   = ||(I - Pi_{n+1}) u_n||         exactly computed (coarsening)
  eta_deact  = ||u_n restricted to deactivated leaves||   exactly computed
  eta_bdry   = 0 for a periodic box (the problem is posed on the torus); for a closed
               box the halo is checked against the boundary layer and the run stops
  eta_space  = p-enrichment estimate                        EMPIRICAL (not a bound)

Norm-stability identity (certified): with v_n = Pi_{n+1} u_n,
  ||v_n||^2 = ||u_n||^2 - eta_proj^2 - eta_deact^2        (exact, Pythagoras)
  | ||u_{n+1}|| - ||v_n|| | <= eta_cheb                     (||W - e^{tau L}|| <= c delta, e^{tau L} isometric)
so ||u_N|| <= prod_n (1 + c delta_n) ||u_0|| and the ideal adaptive scheme z_{n+1} =
e^{tau L_{n+1}} Pi_{n+1} z_n (same meshes) obeys ||u_N - z_N|| <= sum_n eta_cheb,n.
"""
from __future__ import annotations

import resource
import time
from dataclasses import dataclass, field, asdict

import numpy as np

from . import legendre as lg
from .chebyshev import cheb_expm_skew, choose_degree
from .dg import DGSpace, ForceOperator, _path_matrix_1d, prolongation
from .locality import halo
from .mesh import Leaf, QuadMesh
from .transfer import deactivate, leaf_integrals, refine_coarsen, transfer

__all__ = ["AdaptConfig", "AdaptivePropagator", "leaf_energies", "dist_to_set"]


@dataclass
class AdaptConfig:
    L_min: int = 0
    L_max: int = 2
    p_lo: int = 2
    p_hi: int = 4
    sig_frac: float = 1e-8
    r_buf: float = 0.4
    r_buf2: float = 0.8
    off_frac: float = 1e-22
    eps_proj: float = 1e-5          # total coarsening budget (relative to ||u_0||) over [0, T]
    eps_deact: float = 1e-6         # total deactivation budget (relative)
    eps_integral: float = 1e-9      # total |integral| loss budget per component (relative to |int u_0| scale)
    cheb_tol: float = 1e-12
    trace_exact: bool = True
    estimator_every: int = 0        # p-enrichment estimate every k steps (0: never)
    est_allowance: float | None = None   # per-step spatial allowance (relative to ||u_0||); None: diagnose only
    max_retries: int = 2
    verify_every: int = 0           # patch-vs-global polynomial comparison every k steps
    sector_source_root: str | None = None   # track the 11-mode lifted state with the submitted G_H
    adapt_every: int = 1            # mesh adaptation frequency (steps)


def leaf_energies(space: DGSpace, U: np.ndarray) -> np.ndarray:
    return np.add.reduceat((U * U).sum(axis=0), space.offsets[:-1])


def dist_to_set(space: DGSpace, S: np.ndarray) -> np.ndarray:
    """Box-to-box distance of every leaf to the leaf set S (periodic minimal image)."""
    g = space.geo
    x0, x1, y0, y1 = space.mesh.box
    Lx, Ly = x1 - x0, y1 - y0
    out = np.full(space.ncell, np.inf)
    if S.size == 0:
        return out
    xs, ys, hxs, hys = g["xc"][S], g["yc"][S], g["hx"][S], g["hy"][S]
    for lo in range(0, space.ncell, 2048):
        sl = slice(lo, min(space.ncell, lo + 2048))
        dx = np.abs(g["xc"][sl, None] - xs[None, :])
        dy = np.abs(g["yc"][sl, None] - ys[None, :])
        if space.mesh.periodic[0]:
            dx = np.minimum(dx, Lx - dx)
        if space.mesh.periodic[1]:
            dy = np.minimum(dy, Ly - dy)
        gx = np.maximum(0.0, dx - 0.5 * (g["hx"][sl, None] + hxs[None, :]))
        gy = np.maximum(0.0, dy - 0.5 * (g["hy"][sl, None] + hys[None, :]))
        out[sl] = np.sqrt(gx * gx + gy * gy).min(axis=1)
    return out


def _pad(C: np.ndarray, p: int, r: int) -> np.ndarray:
    """Tensor zero padding of (ncomp, (p+1)^2) coefficients to degree r >= p."""
    if r == p:
        return C
    nc = C.shape[0]
    out = np.zeros((nc, r + 1, r + 1))
    out[:, : p + 1, : p + 1] = C.reshape(nc, p + 1, p + 1)
    return out.reshape(nc, -1)


def family_parent(children, q: int):
    """Orthogonal projection of four sibling leaves onto the parent space of degree q.

    children: list of (bit_x, bit_y, p_child, C (ncomp, (p_child+1)^2)).
    Returns parent coefficients and the exact discarded norm.
    """
    acc = None
    mats = []
    for bx, by, pc, C in children:
        r = max(q, pc)
        M = np.kron(_path_matrix_1d(q, r, [bx]), _path_matrix_1d(q, r, [by]))   # child(r) <- parent(q)
        Cp = _pad(C, pc, r)
        mats.append((M, Cp))
        term = Cp @ M
        acc = term if acc is None else acc + term
    loss2 = 0.0
    for M, Cp in mats:
        R = Cp - acc @ M.T
        loss2 += float(np.sum(R * R))
    return acc, np.sqrt(loss2)


def p_reduction_loss(C: np.ndarray, p: int, q: int) -> float:
    nc = C.shape[0]
    A = C.reshape(nc, p + 1, p + 1)
    mask = np.ones((p + 1, p + 1), bool)
    mask[: q + 1, : q + 1] = False
    return float(np.sqrt(np.sum(A[:, mask] ** 2)))


class AdaptivePropagator:
    def __init__(self, mesh: QuadMesh, U0: np.ndarray, G: np.ndarray, tau: float, T: float,
                 cfg: AdaptConfig, GH: np.ndarray | None = None, sector=None):
        self.cfg = cfg
        self.mesh = mesh
        self.space = DGSpace(mesh)
        self.U = np.array(U0, dtype=float)
        self.G = np.asarray(G, float)
        self.tau, self.T = float(tau), float(T)
        self.nsteps_planned = int(round(T / tau))
        self.norm0 = float(np.linalg.norm(self.U))
        I0 = np.abs(leaf_integrals(self.space, self.U).sum(axis=1))
        self.int_scale = float(max(I0.max(), 1e-300))
        self.ledger: list[dict] = []
        self.n = 0
        self.t = 0.0
        self.applies = 0
        self.periodic = all(mesh.periodic)
        # optional 11-mode lifted state (physical Hermite sector tracking)
        self.GH = GH
        self.sector = sector
        self.C11 = (sector.Bu @ self.U) if sector is not None else None
        self.cum = {"cheb": 0.0, "proj": 0.0, "deact": 0.0, "space_est": 0.0,
                    "integral_loss": np.zeros(self.U.shape[0])}

    # ------------------------------------------------------------ geometry
    def _dist_to_set(self, space: DGSpace, S: np.ndarray) -> np.ndarray:
        return dist_to_set(space, S)

    # ------------------------------------------------------------ adaptation
    def adapt(self, extra_refine: set | None = None) -> dict:
        cfg, sp_, U = self.cfg, self.space, self.U
        mesh = sp_.mesh
        E = leaf_energies(sp_, U)
        Etot = float(E.sum())
        S = np.nonzero(E >= cfg.sig_frac * Etot)[0]
        dist = self._dist_to_set(sp_, S)
        lev = sp_.geo["level"]
        p = sp_.p
        tl, tp = {}, {}
        for k in range(sp_.ncell):
            if dist[k] <= cfg.r_buf:
                tl[k], tp[k] = cfg.L_max, cfg.p_hi
            elif dist[k] <= cfg.r_buf2:
                tl[k], tp[k] = max(cfg.L_min, cfg.L_max - 1), cfg.p_lo
            else:
                tl[k], tp[k] = cfg.L_min, cfg.p_lo
        if extra_refine:
            for k in extra_refine:
                if lev[k] < cfg.L_max:
                    tl[k] = max(tl[k], int(lev[k]) + 1)
                tp[k] = cfg.p_hi
        # refinement is never reduced below the current level by tl alone: coarsening is a
        # separate, budgeted operation
        allow = cfg.eps_proj * self.norm0 * self.tau * max(cfg.adapt_every, 1) / self.T
        ki = mesh.key_index()
        cands = []                                   # (loss, kind, payload)
        seen, in_family = set(), set()
        for k, lf in enumerate(mesh.leaves):
            if lf.level > tl[k] and lf.level > 0:
                par = (lf.level - 1, lf.i >> 1, lf.j >> 1)
                if par in seen:
                    continue
                seen.add(par)
                kids = [ki.get((lf.level, 2 * par[1] + a, 2 * par[2] + b)) for a in (0, 1) for b in (0, 1)]
                if any(c is None for c in kids) or any(lev[c] <= tl[c] for c in kids):
                    continue
                q = max(tp[c] for c in kids)
                ch = [((mesh.leaves[c].i & 1), (mesh.leaves[c].j & 1), int(p[c]), U[:, sp_.dofs(c)]) for c in kids]
                _, loss = family_parent(ch, q)
                cands.append((loss, "merge", par, kids))
                in_family.update(kids)
        for k, lf in enumerate(mesh.leaves):
            if k not in in_family and tl[k] <= lf.level and tp[k] < lf.p:
                loss = p_reduction_loss(U[:, sp_.dofs(k)], int(lf.p), int(tp[k]))
                cands.append((loss, "preduce", k, None))
        cands.sort(key=lambda c: c[0])
        acc2, accepted_merge, n_rej, n_pred = 0.0, set(), 0, 0
        merged_kids = set()
        for loss, kind, payload, kids in cands:
            if acc2 + loss * loss <= allow * allow:
                acc2 += loss * loss
                if kind == "merge":
                    accepted_merge.add(payload)
                    merged_kids.update(kids)
                else:
                    n_pred += 1
            else:
                n_rej += 1
                if kind == "preduce":
                    tp[payload] = int(p[payload])        # rejected: keep degree
                else:
                    for c in kids:                        # rejected merge: children keep level and degree
                        tl[c] = int(lev[c])
                        tp[c] = max(tp[c], int(p[c]))
        # p-reductions inside accepted merges are part of the merge projection; leaves that are
        # refined keep at least their degree (refinement must be exact, no hidden reduction)
        for k in range(sp_.ncell):
            if tl[k] < lev[k] and k not in merged_kids:
                tl[k] = int(lev[k])
            if tl[k] > lev[k]:
                tp[k] = max(tp[k], int(p[k]))
        new_mesh = refine_coarsen(mesh, tl, tp, accepted_merge)
        new_space = DGSpace(new_mesh)
        Unew, tinfo = transfer(sp_, U, new_space)
        info = {"proj_discarded": tinfo["discarded_norm"], "proj_budget_check": float(np.sqrt(acc2)),
                "n_merge": len(accepted_merge), "n_preduce": n_pred, "n_rejected": n_rej,
                "n_refined": int(sum(1 for k in range(sp_.ncell) if tl[k] > lev[k])),
                "n_penrich": int(sum(1 for k in range(sp_.ncell) if tp[k] > p[k])),
                "n_significant": int(S.size)}
        # deactivation on the new mesh
        E2 = leaf_energies(new_space, Unew)
        d2 = self._dist_to_set(new_space, np.nonzero(E2 >= cfg.sig_frac * Etot)[0])
        cand = np.nonzero((E2 > 0) & (E2 < cfg.off_frac * Etot) & (d2 > cfg.r_buf2))[0]
        allow_d = cfg.eps_deact * self.norm0 * self.tau * max(cfg.adapt_every, 1) / self.T
        allow_i = cfg.eps_integral * self.int_scale * self.tau * max(cfg.adapt_every, 1) / self.T
        integ = np.abs(leaf_integrals(new_space, Unew))
        order = cand[np.argsort(E2[cand])]
        acc_d, acc_i, chosen = 0.0, np.zeros(Unew.shape[0]), []
        for k in order:
            if acc_d + E2[k] <= allow_d ** 2 and np.all(acc_i + integ[:, k] <= allow_i):
                acc_d += E2[k]
                acc_i += integ[:, k]
                chosen.append(int(k))
        Unew2, dinfo = deactivate(new_space, Unew, chosen)
        info.update({"deact_discarded": dinfo["discarded_norm"], "deact_integral_loss": dinfo["integral_loss"],
                     "n_deactivated": dinfo["n"], "n_deact_candidates": int(cand.size)})
        if self.C11 is not None:
            C11, _ = transfer(sp_, self.C11, new_space)
            C11, _ = deactivate(new_space, C11, chosen)
            self.C11 = C11
        self.mesh, self.space, self.U = new_mesh, new_space, Unew2
        return info

    # ------------------------------------------------------------ propagation
    def _operator(self, space: DGSpace):
        S = space.assemble_cached()
        return S, ForceOperator.on_space(space, S, self.G)

    def _propagate(self, space: DGSpace, U: np.ndarray, verify: bool = False, C11=None):
        cfg = self.cfg
        S, op = self._operator(space)
        lam = op.certified_lambda()
        z = self.tau * lam
        m, tail = choose_degree(z, cfg.cheb_tol)
        active = np.nonzero(leaf_energies(space, U) > 0)[0]
        H = halo(space.mesh.adjacency(), active, m)
        dofs = space.dofs_of(H)
        sub = op.restricted(dofs)
        W = cheb_expm_skew(lambda V: sub.apply(V) / lam, U[:, dofs], z, m, trace_exact=cfg.trace_exact)
        out = np.zeros_like(U)
        out[:, dofs] = W
        self.applies += m
        info = {"Lambda": lam, "z": z, "m": m, "tail": tail, "halo_leaves": int(H.size),
                "active_leaves": int(active.size), "ndof_patch": int(dofs.size)}
        if not self.periodic:
            # closed box: the zero-exterior closure is energy neutral but not transparent.  With
            # d = hop distance from the support to the boundary layer, the box-closed semidiscrete
            # evolution differs from the unbounded one by at most z * delta_{d-1}(z) * ||v||
            # (Duhamel + polynomial graph locality; valid for d > z).
            from .chebyshev import bessel_tail
            from .locality import graph_distance
            g = space.geo
            x0, x1, y0, y1 = space.mesh.box
            bl = np.nonzero((g["xlo"] <= x0) | (g["xhi"] >= x1) | (g["ylo"] <= y0) | (g["yhi"] >= y1))[0]
            dist = graph_distance(space.mesh.adjacency(), active)
            d_b = float(dist[bl].min()) if bl.size else np.inf
            vnorm = float(np.linalg.norm(U))
            bound = (z * bessel_tail(z, int(d_b) - 1) * vnorm) if (np.isfinite(d_b) and d_b - 1 > z) else np.inf
            info["boundary_hops"] = d_b
            info["eta_bdry_bound"] = float(bound)
            info["halo_touches_box_boundary"] = bool(np.isin(bl, H).any())
        if verify:
            Wg = cheb_expm_skew(lambda V: op.apply(V) / lam, U, z, m, trace_exact=cfg.trace_exact)
            outside = np.setdiff1d(np.arange(space.ndof), dofs)
            info["verify_patch_vs_global_maxabs"] = float(np.abs(Wg - out).max())
            info["verify_global_outside_halo_maxabs"] = float(np.abs(Wg[:, outside]).max()) if outside.size else 0.0
            info["verify_scale"] = float(np.abs(Wg).max())
        if C11 is not None:
            sub11 = ForceOperator([Sj[dofs][:, dofs].tocsr() for Sj in S], self.GH)
            W11 = cheb_expm_skew(lambda V: sub11.apply(V) / lam, C11[:, dofs], z, m, trace_exact=cfg.trace_exact)
            C11o = np.zeros_like(C11)
            C11o[:, dofs] = W11
            info["C11"] = C11o
        return out, info

    def _estimate(self, space: DGSpace, V: np.ndarray, Wstd: np.ndarray):
        """p-enrichment (p -> p+2) one-step estimate from the pre-step state V."""
        m_e = QuadMesh(space.mesh.box, space.mesh.base,
                       [Leaf(lf.level, lf.i, lf.j, lf.p + 2) for lf in space.mesh.leaves],
                       space.mesh.periodic, space.mesh.max_level)
        se = DGSpace(m_e)
        Pe = prolongation(space, se)
        Ve = (Pe @ V.T).T
        We, inf = self._propagate(se, Ve)
        diff = We - (Pe @ Wstd.T).T
        est = float(np.linalg.norm(diff))
        local = np.sqrt(leaf_energies(se, diff))
        return est, local, inf

    def step(self, hook=None) -> dict:
        """One accepted step.  hook(space, v, Unew, rec) is called after propagation, before commit."""
        cfg = self.cfg
        t0 = time.perf_counter()
        rec = {"n": self.n + 1, "t": self.t + self.tau}
        pre_norm = float(np.linalg.norm(self.U))
        pre_int = leaf_integrals(self.space, self.U).sum(axis=1)
        a_info = {}
        if cfg.adapt_every and (self.n % cfg.adapt_every == 0):
            prev_active = set(np.nonzero(leaf_energies(self.space, self.U) > 0)[0].tolist())
            a_info = self.adapt()
        t1 = time.perf_counter()
        v_norm = float(np.linalg.norm(self.U))
        v_int = leaf_integrals(self.space, self.U).sum(axis=1)
        verify = bool(cfg.verify_every and ((self.n + 1) % cfg.verify_every == 0))
        retries, est, est_hist = 0, None, []
        while True:
            Unew, p_info = self._propagate(self.space, self.U, verify=verify, C11=self.C11)
            t2 = time.perf_counter()
            do_est = cfg.estimator_every and ((self.n + 1) % cfg.estimator_every == 0)
            if not do_est:
                break
            est, local, e_inf = self._estimate(self.space, self.U, Unew)
            est_hist.append(est)
            if cfg.est_allowance is None or est <= cfg.est_allowance * self.norm0 or retries >= cfg.max_retries:
                break
            # rollback: refine the leaves carrying the largest local estimates (Doerfler 50 %) and redo
            order = np.argsort(local)[::-1]
            cum, mark = 0.0, set()
            for k in order:
                mark.add(int(k))
                cum += local[k] ** 2
                if cum >= 0.5 * est * est:
                    break
            lev = self.space.geo["level"]
            refinable = {k for k in mark if lev[k] < cfg.L_max or self.space.p[k] < cfg.p_hi}
            if not refinable:
                rec["estimator_failure_unrefinable"] = True
                break
            tl = {k: int(lev[k]) + (1 if (k in refinable and lev[k] < cfg.L_max) else 0)
                  for k in range(self.space.ncell)}
            tp = {k: (cfg.p_hi if k in refinable else int(self.space.p[k])) for k in range(self.space.ncell)}
            new_mesh = refine_coarsen(self.space.mesh, tl, tp, set())
            new_space = DGSpace(new_mesh)
            self.U, tr = transfer(self.space, self.U, new_space)          # refinement only: exact
            if self.C11 is not None:
                self.C11, _ = transfer(self.space, self.C11, new_space)
            rec.setdefault("rollback_refine_discarded", []).append(tr["discarded_norm"])
            self.mesh, self.space = new_mesh, new_space
            retries += 1
        if hook is not None:
            hook(self.space, self.U, Unew, rec)
        # commit
        c = 2.0 if cfg.trace_exact else 1.0
        eta_cheb = c * p_info["tail"] * v_norm
        self.cum["cheb"] += eta_cheb
        self.cum["proj"] += a_info.get("proj_discarded", 0.0)
        self.cum["deact"] += a_info.get("deact_discarded", 0.0)
        if a_info:
            self.cum["integral_loss"] += np.abs(np.asarray(a_info["deact_integral_loss"]))
        if est is not None:
            self.cum["space_est"] += est
        newly = None
        if a_info:
            post_active = set(np.nonzero(leaf_energies(self.space, Unew) > 0)[0].tolist())
            newly = len(post_active) - len(prev_active)
        C11 = p_info.pop("C11", None)
        self.U = Unew
        if C11 is not None:
            self.C11 = C11
        post_norm = float(np.linalg.norm(self.U))
        post_int = leaf_integrals(self.space, self.U).sum(axis=1)
        g = self.space.geo
        rec.update(a_info)
        rec.update({k: v for k, v in p_info.items()})
        rec.update({
            "leaves": self.space.ncell, "ndof": int(self.space.ndof),
            "levels": np.bincount(g["level"], minlength=self.cfg.L_max + 1).tolist(),
            "degrees": {int(q): int(np.sum(self.space.p == q)) for q in np.unique(self.space.p)},
            "eta_cheb": eta_cheb, "norm_pre": pre_norm, "norm_after_adapt": v_norm, "norm_post": post_norm,
            "norm_identity_residual": float((pre_norm ** 2 - a_info.get("proj_discarded", 0.0) ** 2
                                             - a_info.get("deact_discarded", 0.0) ** 2) - v_norm ** 2),
            "norm_step_change": post_norm - v_norm,
            "integral_pre": pre_int.tolist(), "integral_after_adapt": v_int.tolist(), "integral_post": post_int.tolist(),
            "retries": retries, "estimate": est, "estimate_history": est_hist,
            "newly_active_leaves_net": newly,
            "t_adapt_s": t1 - t0, "t_step_s": time.perf_counter() - t1,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "cum_cheb": self.cum["cheb"], "cum_proj": self.cum["proj"], "cum_deact": self.cum["deact"],
            "cum_space_est": self.cum["space_est"],
        })
        if self.C11 is not None and self.sector is not None:
            w = self.sector.W[:, None]
            R = self.C11 - self.sector.Bu @ (self.sector.Du @ self.C11)
            den = float(np.sqrt(np.sum(w * self.C11 ** 2)))
            rec["sector_residual_W"] = float(np.sqrt(np.sum(w * R ** 2)) / den) if den > 0 else 0.0
            rec["sector_readout_vs_4comp"] = float(np.linalg.norm(self.sector.Du @ self.C11 - self.U) /
                                                    max(np.linalg.norm(self.U), 1e-300))
        self.n += 1
        self.t += self.tau
        self.ledger.append(rec)
        return rec
