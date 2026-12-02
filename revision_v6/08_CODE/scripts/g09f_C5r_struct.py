#!/usr/bin/env python3
"""G09-F C5-r: structural checks of the locally refined anisotropic DG (tiny meshes, dense, independent).

Meshes have x-only, y-only and mixed splits, 2:1 and 4:1 hanging faces (also across the periodic
wrap) and per-direction degrees that differ across faces.  Checks:
  mortar vs brute-force assembly (unit-lattice face pieces, 10-point Gauss, no segment logic);
  Galerkin J^T S* J = S0 against the conforming uniform finest mesh, with an under-integrated
  negative control; J^T J = I; skewness; trace rows; certified sigma_j and Lambda (basis-free and
  G06 forms) vs dense norms; Chebyshev vs expm; residual decomposition; the intrinsic capture
  identity J_a*^T r* = (L_a J_0a - J_0a L_0) v; the Task A two-level bound; near-degenerate and
  near-rank-one force geometry; physical Hermite-sector intertwining with the submitted generators.
Usage: g09f_C5r_struct.py OUTDIR [--src SUBMITTED_ROOT]
"""
import sys

sys.dont_write_bytecode = True          # never write caches into the submitted package

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.linalg import expm  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
from hgcp import legendre as lg  # noqa: E402
from hgcp.chebyshev import choose_degree  # noqa: E402
from hgcp.dg import pauli_force_matrices  # noqa: E402
from hgcp.g09f_aniso import (AMesh, Prop, assemble, expand4, force_op, injection, lam_cert,  # noqa: E402
                             sigma_cert)

A_GRAD = np.array([0.3, 0.2])
FORCES = {"anisotropic": [[1, 0], [0, 0], [0, .1]], "near_isotropic": [[1, 0], [0, 0], [0, .8]],
          "near_degenerate_axis": [[1, 0], [0, 0], [0, .999]], "near_degenerate_rot": [[1, 1e-3], [0, 0], [0, 1]],
          "near_rank1": [[1, 1], [0, 0], [0, 1e-3]]}


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def relmax(D, R):
    return float(np.abs(D).max() / max(np.abs(R).max(), 1e-300))


def dense(M):
    return M.toarray() if sp.issparse(M) else np.asarray(M)


def brute(mesh: AMesh, nq: int = 10):
    """Independent S_x, S_y: volume by tensor Gauss quadrature, faces summed over unit-lattice pieces."""
    n = mesh.ndof
    S = [np.zeros((n, n)), np.zeros((n, n))]
    x, w = lg.gauss(nq)
    for k in range(mesh.ncell):
        px, py, hx, hy = int(mesh.px[k]), int(mesh.py[k]), mesh.hx[k], mesh.hy[k]
        Vx, Dx = lg.basis(px, x)
        Vy, Dy = lg.basis(py, x)
        Mx, My = (Vx * w[:, None]).T @ Vx, (Vy * w[:, None]).T @ Vy
        Kx, Ky = (2 / hx) * (Dx * w[:, None]).T @ Vx, (2 / hy) * (Dy * w[:, None]).T @ Vy
        d = mesh.dofs(k)
        S[0][np.ix_(d, d)] -= np.kron(Kx, My)
        S[1][np.ix_(d, d)] -= np.kron(Mx, Ky)
    O = mesh.owner()
    lo = (mesh.ix0, mesh.iy0)
    hi = (mesh.ix1, mesh.iy1)
    for ax in (0, 1):
        N, Nt = (mesh.NX, mesh.NY) if ax == 0 else (mesh.NY, mesh.NX)
        ut = mesh.uy if ax == 0 else mesh.ux

        def trace(K, high, t):
            if ax == 0:
                e = lg.edge_values(int(mesh.px[K]))[1 if high else 0] * np.sqrt(2 / mesh.hx[K])
                Vt = lg.basis(int(mesh.py[K]), (2 * t - (mesh.iy0[K] + mesh.iy1[K])) / (mesh.iy1[K] - mesh.iy0[K]))[0]
                Vt = Vt * np.sqrt(2 / mesh.hy[K])
                return (e[None, :, None] * Vt[:, None, :]).reshape(t.size, -1)
            e = lg.edge_values(int(mesh.py[K]))[1 if high else 0] * np.sqrt(2 / mesh.hy[K])
            Vt = lg.basis(int(mesh.px[K]), (2 * t - (mesh.ix0[K] + mesh.ix1[K])) / (mesh.ix1[K] - mesh.ix0[K]))[0]
            Vt = Vt * np.sqrt(2 / mesh.hx[K])
            return (Vt[:, :, None] * e[None, None, :]).reshape(t.size, -1)

        for X in range(N):
            for j in range(Nt):
                Ka, Kb = (O[(X - 1) % N, j], O[X, j]) if ax == 0 else (O[j, (X - 1) % N], O[j, X])
                if not (int(hi[ax][Ka]) % N == X and int(lo[ax][Kb]) == X):
                    continue                              # x = X is interior to a cell
                t = j + 0.5 * (x + 1.0)
                wt = 0.5 * w * ut
                PA, PB = trace(Ka, True, t), trace(Kb, False, t)
                dA, dB = mesh.dofs(Ka), mesh.dofs(Kb)
                S[ax][np.ix_(dA, dA)] += 0.5 * (PA * wt[:, None]).T @ PA
                S[ax][np.ix_(dA, dB)] += 0.5 * (PA * wt[:, None]).T @ PB
                S[ax][np.ix_(dB, dA)] -= 0.5 * (PB * wt[:, None]).T @ PA
                S[ax][np.ix_(dB, dB)] -= 0.5 * (PB * wt[:, None]).T @ PB
    return S


def meshes():
    out = {}
    b = AMesh.uniform(4.0, 2, 2, 2, 2, 4, 4)                       # cells k = 2 i + j
    m = b.refine({0: (2, 1, 0, 1), 1: (1, 2, 1, 0), 2: (2, 2, 1, -1)})
    out["mixed_aniso"] = m.refine({0: (1, 2, 1, 0)})               # x-split child split again in y
    out["ratio_4to1"] = AMesh.uniform(4.0, 2, 2, 2, 1, 4, 4).refine({0: (4, 1, 0, 1), 2: (1, 4, 1, 0)})
    rng = np.random.default_rng(5)
    c = AMesh.uniform(3.0, 3, 3, 1, 1, 1, 1).cells()
    c[:, 4], c[:, 5] = rng.integers(0, 5, 9), rng.integers(0, 5, 9)
    out["p_mortar"] = AMesh(3.0, 3, 3, c)
    acts = [(1, 1), (2, 1), (1, 2), (2, 2), (4, 1), (1, 4)]
    r = AMesh.uniform(3.0, 3, 3, 1, 1, 4, 4)
    m = r.refine({k: acts[int(rng.integers(len(acts)))] + (int(rng.integers(0, 3)), int(rng.integers(0, 3)))
                  for k in range(r.ncell)})
    second = {}
    for k in rng.choice(m.ncell, size=m.ncell // 3, replace=False):
        wx, wy = int(m.ix1[k] - m.ix0[k]), int(m.iy1[k] - m.iy0[k])
        if wx >= 2 and rng.random() < 0.5:
            second[int(k)] = (2, 1, 0, 0)
        elif wy >= 2:
            second[int(k)] = (1, 2, 0, 0)
    out["random_aniso"] = m.refine(second)
    return out


def finest(mesh, extra=0):
    return AMesh.uniform(mesh.L, mesh.NX, mesh.NY, int(mesh.px.max()) + extra, int(mesh.py.max()) + extra, 1, 1)


def mesh_checks(name, mesh):
    st = {}
    S = assemble(mesh, stats=st)
    Sb = brute(mesh)
    fine = finest(mesh)
    Sf = assemble(fine)
    J = injection(mesh, fine)
    Sneg = assemble(mesh, nq_delta=-1)
    tw = mesh.trace_weights()
    rec = {"ncell": mesh.ncell, "ndof": mesh.ndof, "segments": st["segments"],
           "nonconforming_segments": st["nonconforming_segments"],
           "aspect_max": float(max((mesh.hx / mesh.hy).max(), (mesh.hy / mesh.hx).max())),
           "JtJ_minus_I": float(np.abs(dense(J.T @ J) - np.eye(mesh.ndof)).max())}
    for a, lab in ((0, "x"), (1, "y")):
        Sd = dense(S[a])
        rec[f"brute_rel_{lab}"] = relmax(Sd - Sb[a], Sd)
        rec[f"galerkin_rel_{lab}"] = relmax(dense(J.T @ Sf[a] @ J) - Sd, Sd)
        rec[f"negative_control_galerkin_rel_{lab}"] = relmax(dense(J.T @ Sf[a] @ J) - dense(Sneg[a]), Sd)
        rec[f"skew_rel_{lab}"] = relmax(Sd + Sd.T, Sd)
        rec[f"trace_rows_rel_{lab}"] = float(np.abs(tw @ Sd).max() / (np.abs(Sd).max() * tw.max()))
        rec[f"sigma_cert_over_norm_{lab}"] = float(sigma_cert(mesh)[a] / np.linalg.norm(Sd, 2))
    rec["pass"] = bool(rec["JtJ_minus_I"] < 1e-13 and all(rec[f"{k}_{l}"] < 1e-13 for k in ("brute_rel", "galerkin_rel", "skew_rel", "trace_rows_rel") for l in "xy")
                       and max(rec["negative_control_galerkin_rel_x"], rec["negative_control_galerkin_rel_y"]) > 1e-8
                       and min(rec["sigma_cert_over_norm_x"], rec["sigma_cert_over_norm_y"]) >= 1.0)
    return rec, S


def operator_checks(mesh, S, F, tau=0.1, seed=0):
    G = pauli_force_matrices(np.asarray(F, float), A_GRAD)
    L = force_op(S, G)
    Ld = dense(L)
    nrm = float(np.linalg.norm(Ld, 2))
    bf, g06 = lam_cert(sigma_cert(mesh), F, A_GRAD)
    v = np.random.default_rng(seed).normal(size=L.shape[0])
    P = Prop(L, bf, tau, tol=1e-13)
    return {"norm_L": nrm, "lam_basis_free_over_norm": bf / nrm, "lam_g06_over_norm": g06 / nrm,
            "skew_rel": relmax(Ld + Ld.T, Ld), "cheb_vs_expm_rel": rel(P(v), expm(tau * Ld) @ v),
            "cheb_tail_bound": P.tail, "m": P.m}


def formulation_checks(mesh, F, seed=1):
    """V0 = mesh, Va = mesh with every other cell split in x (or y), V* = uniform finest (+2)."""
    rng = np.random.default_rng(seed)
    G = pauli_force_matrices(np.asarray(F, float), A_GRAD)
    acts = {}
    for k in range(mesh.ncell):
        if k % 2 == 0 and (mesh.ix1[k] - mesh.ix0[k]) % 2 == 0:
            acts[k] = (2, 1, 0, 0)
        elif (mesh.iy1[k] - mesh.iy0[k]) % 2 == 0:
            acts[k] = (1, 2, 0, 1)
    ma = mesh.refine(acts)
    ms = finest(ma, extra=1)
    S0, Sa, Ss = assemble(mesh), assemble(ma), assemble(ms)
    L0, La, Ls = (force_op(S, G) for S in (S0, Sa, Ss))
    J0a, J0s, Jas = (expand4(injection(c, f)) for c, f in ((mesh, ma), (mesh, ms), (ma, ms)))
    out = {"ndof0": L0.shape[0], "ndofa": La.shape[0], "ndofs": Ls.shape[0]}
    out["galerkin_L0_rel"] = relmax(dense(J0s.T @ Ls @ J0s) - dense(L0), dense(L0))
    out["galerkin_La_rel"] = relmax(dense(Jas.T @ Ls @ Jas) - dense(La), dense(La))
    out["nested_injection_rel"] = relmax(dense(Jas @ J0a - J0s), dense(J0s))
    worst = {"pyth_gap": 0.0, "P0r": 0.0, "capture_identity": 0.0}
    for _ in range(5):
        v = rng.normal(size=L0.shape[0])
        r = Ls @ (J0s @ v)
        r = r - J0s @ (J0s.T @ r)
        ga = Jas.T @ r
        g, ra = np.linalg.norm(ga), np.linalg.norm(r - Jas @ ga)
        d = La @ (J0a @ v) - J0a @ (L0 @ v)
        worst["pyth_gap"] = max(worst["pyth_gap"], abs(r @ r - g * g - ra * ra) / (r @ r))
        worst["P0r"] = max(worst["P0r"], float(np.linalg.norm(J0s.T @ r) / np.linalg.norm(r)))
        worst["capture_identity"] = max(worst["capture_identity"], float(np.linalg.norm(ga - d) / np.linalg.norm(r)))
    out.update(worst)
    # Task A two-level bound between V0 and Va (dense)
    L0d, Lad, Jd = dense(L0), dense(La), dense(J0a)
    D = Lad @ Jd - Jd @ L0d
    DL = float(np.linalg.norm(D @ L0d, 2))
    v = rng.normal(size=L0.shape[0])
    rows = []
    for tau in (0.1, 0.02, 0.004):
        E = float(np.linalg.norm(expm(tau * Lad) @ (Jd @ v) - Jd @ (expm(tau * L0d) @ v)))
        first = tau * float(np.linalg.norm(D @ v))
        bound = first + 0.5 * tau * tau * DL * float(np.linalg.norm(v))
        rows.append({"tau": tau, "E": E, "first_order": first, "bound": bound, "E_over_first": E / first,
                     "holds": E <= bound * (1 + 1e-12)})
    out["two_level"] = rows
    out["pass"] = bool(out["galerkin_L0_rel"] < 1e-13 and out["galerkin_La_rel"] < 1e-13 and out["nested_injection_rel"] < 1e-13
                       and out["pyth_gap"] < 1e-12 and out["P0r"] < 1e-12 and out["capture_identity"] < 1e-12
                       and all(x["holds"] for x in rows))
    return out


def degeneracy_checks(mesh, S):
    """Lambda bounds through exact degeneracy (s1 = s2) and near rank one, against dense ||L||."""
    out = {}
    sig = sigma_cert(mesh)
    for fam, mk in (("rotated_degenerate", lambda e: [[1, e], [0, 0], [0, 1]]),
                    ("near_rank1", lambda e: [[1, 1], [0, 0], [0, e]])):
        rows = []
        for e in (0.0, 1e-12, 1e-9, 1e-6, 1e-3, 1e-1):
            F = np.array(mk(e), float)
            s = np.linalg.svd(F, compute_uv=False)
            L = dense(force_op(S, pauli_force_matrices(F, A_GRAD)))
            nrm = float(np.linalg.norm(L, 2))
            bf, g06 = lam_cert(sig, F, A_GRAD)
            rows.append({"eps": e, "s1": float(s[0]), "s2": float(s[1]),
                         "g08_degenerate_flag": bool(s[0] > 0 and (s[0] - s[1]) <= 1e-6 * s[0]),
                         "norm_L": nrm, "lam_basis_free": bf, "lam_g06": g06,
                         "bf_over_norm": bf / nrm, "g06_over_norm": g06 / nrm,
                         "both_certified": bool(bf >= nrm * (1 - 1e-12) and g06 >= nrm * (1 - 1e-12)),
                         "bf_le_g06": bool(bf <= g06 * (1 + 1e-14))})
        out[fam] = rows
    rd = out["rotated_degenerate"]
    out["g06_jump_eps0_to_1e-12"] = rd[1]["lam_g06"] / rd[0]["lam_g06"]
    out["bf_jump_eps0_to_1e-12"] = rd[1]["lam_basis_free"] / rd[0]["lam_basis_free"]
    out["pass"] = bool(all(r["both_certified"] and r["bf_le_g06"] for f in ("rotated_degenerate", "near_rank1") for r in out[f])
                       and abs(out["bf_jump_eps0_to_1e-12"] - 1) < 1e-9)
    return out


def sector_checks(mesh, S, src, seed=3):
    from hgcp.hermite_lift import PhysicalSector
    rng = np.random.default_rng(seed)
    ps = PhysicalSector(src)
    out = {"imag_Bu": ps.imag_B, "DuBu_minus_I": float(np.abs(ps.Du @ ps.Bu - np.eye(4)).max())}
    worst = 0.0
    for _ in range(10):
        F, g, t = rng.normal(size=(3, 2)), rng.normal(size=2), rng.normal(size=2)
        Gu = pauli_force_matrices(F, g + t)
        GH = ps.G_H(F, g, t, "traceless")
        worst = max(worst, float(max(np.abs(GH[j] @ ps.Bu - ps.Bu @ Gu[j]).max() for j in range(2))))
    out["intertwining_max_abs"] = worst
    F, g, t = rng.normal(size=(3, 2)), rng.normal(size=2), rng.normal(size=2)
    Gu = pauli_force_matrices(F, g + t)
    GH = np.real(ps.G_H(F, g, t, "traceless"))
    L4, L11 = force_op(S, Gu), force_op(S, GH)
    n = mesh.ndof
    U0 = rng.normal(size=(4, n))
    C0 = ps.Bu @ U0
    out["discrete_intertwining_rel"] = rel((L11 @ C0.ravel()), (ps.Bu @ (L4 @ U0.ravel()).reshape(4, n)).ravel())
    lam = lam_cert(sigma_cert(mesh), F, g + t)[0]
    P4, P11 = Prop(L4, lam, 0.02, 1e-13), Prop(L11, lam, 0.02, 1e-13)
    W4 = P4(U0.ravel()).reshape(4, n)
    W11 = P11(C0.ravel()).reshape(11, n)
    wts = ps.W[:, None]
    resid = W11 - ps.Bu @ (ps.Du @ W11)
    out["propagated_phys_residual_W"] = float(np.sqrt(np.sum(wts * resid ** 2) / np.sum(wts * W11 ** 2)))
    out["readout_vs_4comp_rel"] = rel(ps.Du @ W11, W4)
    out["m"] = P4.m
    out["pass"] = bool(worst < 1e-14 and out["DuBu_minus_I"] < 1e-14 and ps.imag_B == 0.0 and
                       out["discrete_intertwining_rel"] < 1e-14 and out["propagated_phys_residual_W"] < 1e-13 and
                       out["readout_vs_4comp_rel"] < 1e-13)
    return out


def tensor_equivalence():
    """On uniform meshes the new assembly must equal the C5-validated g09f_tensor operator up to dof order."""
    from hgcp.g09f_tensor import TSpace
    out = {}
    for (Lb, Nx, Ny, px, py) in ((4.0, 3, 4, 3, 2), (8.0, 4, 2, 1, 4)):
        m = AMesh.uniform(Lb, Nx, Ny, px, py, 2, 3)
        t = TSpace(Lb, Nx, Ny, px, py)
        ny_t = Ny * (py + 1)
        perm = np.empty(m.ndof, dtype=np.int64)
        for k in range(m.ncell):
            i, j = int(m.ix0[k]) // 2, int(m.iy0[k]) // 3
            for a_ in range(px + 1):
                for b_ in range(py + 1):
                    perm[m.offsets[k] + a_ * (py + 1) + b_] = (i * (px + 1) + a_) * ny_t + j * (py + 1) + b_
        S = assemble(m)
        G = pauli_force_matrices(np.array(FORCES["near_degenerate_rot"], float), A_GRAD)
        L, Lt = force_op(S, G), t.op(G)
        P4 = np.concatenate([c * m.ndof + perm for c in range(4)])
        key = f"{Nx}x{Ny}_p{px}{py}"
        out[key] = {"S_x": relmax(dense(S[0]) - dense(t.S[0])[np.ix_(perm, perm)], dense(S[0])),
                    "S_y": relmax(dense(S[1]) - dense(t.S[1])[np.ix_(perm, perm)], dense(S[1])),
                    "L": relmax(dense(L) - dense(Lt)[np.ix_(P4, P4)], dense(L)), "nnz": [int(L.nnz), int(Lt.nnz)]}
    out["pass"] = bool(all(max(v["S_x"], v["S_y"], v["L"]) < 1e-14 and v["nnz"][0] == v["nnz"][1]
                           for k, v in out.items() if k != "pass"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--src", default=str(ROOT.parent), help="root of the submitted package (contains src/mqcle)")
    a = ap.parse_args()
    res = {"meshes": {}, "operators": {}, "formulation": {}}
    Ms = meshes()
    keepS = {}
    for name, mesh in Ms.items():
        rec, S = mesh_checks(name, mesh)
        keepS[name] = S
        res["meshes"][name] = rec
        print(name, {k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    for name in ("mixed_aniso", "ratio_4to1"):
        res["operators"][name] = {f: operator_checks(Ms[name], keepS[name], F) for f, F in FORCES.items()}
    for name in ("mixed_aniso", "random_aniso"):
        res["formulation"][name] = formulation_checks(Ms[name], FORCES["near_isotropic"])
        print("formulation", name, {k: v for k, v in res["formulation"][name].items() if k != "two_level"}, flush=True)
    res["tensor_equivalence"] = tensor_equivalence()
    print("tensor_equivalence", res["tensor_equivalence"], flush=True)
    res["degeneracy"] = degeneracy_checks(Ms["mixed_aniso"], keepS["mixed_aniso"])
    try:
        res["sector"] = sector_checks(Ms["random_aniso"], keepS["random_aniso"], a.src)
    except Exception as exc:                                   # recorded, never hidden
        res["sector"] = {"pass": False, "error": repr(exc)}
    ops = [x for m in res["operators"].values() for x in m.values()]
    res["operators_summary"] = {"max_skew_rel": max(x["skew_rel"] for x in ops),
                                "max_cheb_vs_expm": max(x["cheb_vs_expm_rel"] for x in ops),
                                "min_lam_bf_over_norm": min(x["lam_basis_free_over_norm"] for x in ops),
                                "max_lam_bf_over_norm": max(x["lam_basis_free_over_norm"] for x in ops),
                                "max_lam_g06_over_norm": max(x["lam_g06_over_norm"] for x in ops),
                                "pass": bool(all(x["skew_rel"] < 1e-13 and x["cheb_vs_expm_rel"] < 1e-11 and
                                                 x["lam_basis_free_over_norm"] >= 1.0 for x in ops))}
    res["pass"] = bool(all(r["pass"] for r in res["meshes"].values()) and res["operators_summary"]["pass"]
                       and all(r["pass"] for r in res["formulation"].values()) and res["degeneracy"]["pass"]
                       and res["tensor_equivalence"]["pass"]
                       and res["sector"]["pass"])
    pathlib.Path(a.outdir, "g09f_C5r_struct.json").write_text(json.dumps(res, indent=1, default=float))
    print("operators", res["operators_summary"], flush=True)
    print("degeneracy jump g06 %.4f bf %.6f pass %s" % (res["degeneracy"]["g06_jump_eps0_to_1e-12"],
                                                         res["degeneracy"]["bf_jump_eps0_to_1e-12"], res["degeneracy"]["pass"]))
    print("sector", {k: v for k, v in res["sector"].items()}, flush=True)
    print("ALL PASS", res["pass"])


if __name__ == "__main__":
    main()
