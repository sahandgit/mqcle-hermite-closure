#!/usr/bin/env python3
r"""G07 diagnostic B: is the full-mesh halo intrinsic?  Certified alternatives vs actual leakage.

    python3 g07_locality_diag.py --run-json RUN.json --state FINAL.npz --out OUT.json [--tau T]

For a saved adaptive state v (M = I, L skew) and one step tau:
  hop      exact polynomial support N_m(S) of W_m(tau L) v                         [identity]
  bessel   N_d(S) with z*delta_{d-1}(z)*||v|| <= eps (G06 truncation bound)      [certified]
  majorant interaction picture, L = D + O (D block-diagonal skew):
           ||(e^{sL}v)_K|| <= (e^{sN}a)_K, N_KK' >= ||O_KK'||_2 (Frobenius), a_K = ||v_K||;
           patch error <= tau * ||N_{out,P} (e^{tau N} a)_P||_2 (Duhamel)          [certified]
  ct       Combes-Thomas: phi = mu*d_w(.,S), d_w with edge weights 1/N_KK';
           ||e^{phi} e^{sL} e^{-phi}|| <= e^{s||B||}, ||B|| <= Schur(N (e^{mu/N}-1));
           patch error <= tau*||N_{out,dP}||_F * e^{-mu min_{dP} d_w} e^{tau||B||} ||v|| [certified]
  actual   empirical: smallest N_d(S) holding all but eps of W_m(tau L) v_S        [empirical]
S = {K : ||v_K|| >= theta max_K ||v_K||}; the dropped part ||v - v_S|| is reported separately (exact).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import norm as spnorm
from scipy.sparse.csgraph import dijkstra
from scipy.stats import poisson

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hgcp.chebyshev import bessel_tail, cheb_expm_skew, choose_degree  # noqa: E402
from hgcp.dg import DGSpace, ForceOperator, pauli_force_matrices  # noqa: E402
from hgcp.locality import graph_distance  # noqa: E402
from g07_local_error import load_state, leaf_sums  # noqa: E402


def block_bounds(space, S_list, G):
    """N_KK' >= ||L_KK'||_2 for K != K' (sum_j ||G_j|| ||(S_j)_KK'||_F); zero diagonal."""
    tot = None
    for Gj, Sj in zip(G, S_list):
        C = Sj.tocoo()
        lr = np.searchsorted(space.offsets, C.row, "right") - 1
        lc = np.searchsorted(space.offsets, C.col, "right") - 1
        m = lr != lc
        B = sp.coo_matrix((C.data[m] ** 2, (lr[m], lc[m])), shape=(space.ncell, space.ncell)).tocsr()
        B.data = np.sqrt(B.data) * np.linalg.norm(Gj, 2)
        tot = B if tot is None else tot + B
    return tot.tocsr()


def expN_upper(N, a, tau):
    """Certified entrywise upper bound of e^{tau N} a for N >= 0 (Taylor sum + Poisson tail)."""
    x = tau * float(abs(N).sum(axis=1).max())
    K = int(np.ceil(x + 12 * np.sqrt(x + 1) + 60))
    term, out = a.copy(), a.copy()
    for k in range(1, K + 1):
        term = tau * (N @ term) / k
        out += term
    return out + float(a.max()) * np.exp(x) * poisson.sf(K, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-json", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau", type=float, default=None)
    a = ap.parse_args()
    R = json.loads(pathlib.Path(a.run_json).read_text())
    tau = a.tau or R["args"]["tau"]
    mesh, U, _ = load_state(a.state)
    space = DGSpace(mesh)
    S_list = space.assemble_cached()
    G = pauli_force_matrices(np.array(R["F"]), np.array(R["scalar_gradient"]))
    op = ForceOperator.on_space(space, S_list, G)
    Lam = op.certified_lambda()
    z = tau * Lam
    m, _ = choose_degree(z, 1e-12)
    adj = mesh.adjacency()
    nv = float(np.linalg.norm(U))
    an = np.sqrt(leaf_sums(space, U))
    N = block_bounds(space, S_list, G)
    out = {"state": a.state, "tau": tau, "z": z, "m": m, "leaves": space.ncell, "ndof": space.ndof,
           "norm_v": nv, "cases": []}
    dof = np.diff(space.offsets)
    for theta in (1e-4, 1e-8, 0.0):
        Sset = np.nonzero(an > theta * an.max())[0]
        vS = np.zeros_like(U)
        idx = space.dofs_of(Sset)
        vS[:, idx] = U[:, idx]
        drop = float(np.linalg.norm(U - vS))
        hop = graph_distance(adj, Sset)
        rec = {"theta": theta, "S_leaves": int(len(Sset)), "dropped_norm_rel": drop / nv,
               "hop_eccentricity": float(hop[np.isfinite(hop)].max()),
               "hop_halo_frac": float(np.mean(hop <= m))}
        w = cheb_expm_skew(lambda V: op.apply(V) / Lam, vS, z, m, trace_exact=False)
        wn = np.sqrt(leaf_sums(space, w))
        Wgt = N.copy()
        Wgt.data = 1.0 / Wgt.data
        dw = dijkstra(Wgt, indices=Sset, min_only=True)
        aS = np.where(np.isin(np.arange(space.ncell), Sset), an, 0.0)
        M = expN_upper(N, aS, tau)
        for eps in (1e-12, 1e-8):
            e_abs = eps * nv
            # actual (empirical): smallest hop ball holding all but eps
            outside = [float(np.sqrt(np.sum(wn[hop > d] ** 2))) for d in range(int(hop.max()) + 1)]
            d_act = next(d for d, o in enumerate(outside) if o <= e_abs)
            # bessel-certified hops
            d_bes = next(d for d in range(1, 10 * m + 50) if z * bessel_tail(z, d - 1) * nv <= e_abs)
            # majorant-certified: threshold sweep
            best_maj = space.ncell
            for thr in np.logspace(np.log10(max(M.max(), 1e-300)), -320, 200):
                P = M >= thr
                if P.all():
                    break
                eta = tau * float(np.linalg.norm(N[~P][:, P] @ M[P])) + float(np.linalg.norm(aS[~P]))
                if eta <= e_abs:
                    best_maj = int(P.sum())
                    break
            # Combes-Thomas: grid over mu, smallest certified ball in d_w
            best_ct = (space.ncell, None)
            for mu in np.logspace(-1, 3, 25):
                Bm = N.copy()
                Bm.data = Bm.data * np.expm1(np.minimum(mu / Bm.data, 700))
                nb = float(abs(Bm).sum(axis=1).max())
                if tau * nb > 700:
                    continue
                for D in np.unique(np.quantile(dw[np.isfinite(dw)], np.linspace(0, 1, 101))):
                    P = dw <= D
                    if P.all():
                        break
                    cross = N[~P][:, P]
                    bnd = np.unique(cross.indices)
                    if bnd.size == 0:
                        continue
                    Pidx = np.nonzero(P)[0][bnd]
                    eta = tau * spnorm(cross) * np.exp(-mu * dw[Pidx].min() + tau * nb) * nv
                    if eta <= e_abs:
                        if P.sum() < best_ct[0]:
                            best_ct = (int(P.sum()), float(mu))
                        break
            rec[f"eps{eps:g}"] = {
                "actual_halo_frac": float(np.mean(hop <= d_act)), "actual_hops": d_act,
                "actual_dof_frac": float(dof[hop <= d_act].sum() / space.ndof),
                "bessel_hops": d_bes, "bessel_halo_frac": float(np.mean(hop <= d_bes)),
                "majorant_halo_frac": best_maj / space.ncell, "majorant_max": float(M.max() / max(aS.max(), 1e-300)),
                "ct_halo_frac": best_ct[0] / space.ncell, "ct_mu": best_ct[1]}
        out["cases"].append(rec)
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:1500])


if __name__ == "__main__":
    main()
