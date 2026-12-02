#!/usr/bin/env python3
"""G09 closure: exact displacement-index merging with electronic rotation (Strang R T R), verified in Fourier space.
    python3 g09c_merge.py --out DIR"""
import argparse, json, pathlib, sys, time
import numpy as np
from scipy.linalg import expm
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hgcp.translation import channels_for  # noqa: E402
from hgcp.rank_controller import symbol_propagator  # noqa: E402
from hgcp.reference import _E_factor  # noqa: E402
from hgcp.g07_experiment import Reference, gaussian, bump  # noqa: E402
from g09_evidence import uni, BOX, A_GRAD, F1, E1, WTS  # noqa: E402


def Omega(b):
    O = np.zeros((4, 4)); bx, by, bz = b
    O[1:, 1:] = 2 * np.array([[0, -bz, by], [bz, 0, -bx], [-by, bx, 0]])
    return O


def fourier_batch(sp, C, K):
    """Exact orthonormal Fourier coefficients of a batch of DG fields C (J, 4, ndof) for |k|_inf <= K."""
    L = BOX[1] - BOX[0]
    k = 2 * np.pi / L * np.arange(-int(K * L / (2 * np.pi)), int(K * L / (2 * np.pi)) + 1)
    g = sp.geo
    V = np.zeros(C.shape[:2] + (k.size, k.size), complex)
    for c in range(sp.ncell):
        p = int(sp.p[c])
        Ex, Ey = _E_factor(-k, g["xc"][c], g["hx"][c], 0.0, p), _E_factor(-k, g["yc"][c], g["hy"][c], 0.0, p)
        V += np.einsum("xa,jcab,yb->jcxy", Ex, C[:, :, sp.dofs(c)].reshape(C.shape[0], 4, p + 1, p + 1), Ey, optimize=True)
    return V / L, k


def run(prof, b, n, T=1.0, K=10):
    sp = uni(1, 4)
    ref = Reference(BOX, 512, prof, (0.75, -0.5), WTS, F1, A_GRAD)
    U0, _ = ref.project(sp, ref.U0)
    tau = T / n
    R = expm(0.5 * tau * Omega(b))
    ch = {lab: (Pi, g) for Pi, g, lab in channels_for(F1, A_GRAD)}
    sw = ch["+"][1] - A_GRAD                                  # s w with the channel sign convention
    t0 = time.perf_counter()
    C = {0: U0.copy()}
    for _ in range(n):                                        # c_j <- R(P+ R c_{j-1} + P0 R c_j + P- R c_{j+1})
        new = {}
        for j, c in C.items():
            Rc = R @ c
            for jj, lab in ((j + 1, "+"), (j, "0"), (j - 1, "-")):
                new[jj] = new.get(jj, 0.0) + ch[lab][0] @ Rc
        C = {j: R @ c for j, c in new.items()}
    t_merge = time.perf_counter() - t0
    J = sorted(C)
    Cs = np.stack([C[j] for j in J])
    V, k = fourier_batch(sp, Cs, K)
    V0, _ = fourier_batch(sp, U0[None], K)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    d = np.array([n * tau * A_GRAD + j * tau * sw for j in J])          # d_{n,j}
    ph = np.exp(1j * (d[:, 0][:, None, None] * KX + d[:, 1][:, None, None] * KY))
    fhat = np.einsum("jxy,jcxy->cxy", ph, V)
    O = Omega(b)
    split = np.zeros_like(fhat); exact = np.zeros_like(fhat)
    for ix in range(k.size):
        for iy in range(k.size):
            kk = np.array([k[ix], k[iy]])
            S = R @ symbol_propagator(F1, A_GRAD, kk, tau) @ R
            G = 1j * (np.dot(A_GRAD, kk) * np.eye(4) + np.array([[0, *(F1 @ kk)], *[[q] + [0] * 3 for q in F1 @ kk]], complex))
            split[:, ix, iy] = np.linalg.matrix_power(S, n) @ V0[0, :, ix, iy]
            exact[:, ix, iy] = expm(T * (O + G)) @ V0[0, :, ix, iy]
    nrm = np.sqrt(np.sum(np.abs(V0) ** 2))
    return {"profile": prof.__name__, "n": n, "tau": tau, "distinct_displacements": len(J), "bound_2n_plus_1": 2 * n + 1,
            "merge_vs_split_symbol": float(np.sqrt(np.sum(np.abs(fhat - split) ** 2)) / nrm),
            "split_vs_exact": float(np.sqrt(np.sum(np.abs(split - exact) ** 2)) / nrm),
            "norm_field_minus_initial": float((np.sum(np.abs(fhat) ** 2) - nrm ** 2) / nrm ** 2),
            "sum_coeff_norms_minus_field_norm": float((np.sum(Cs ** 2) - np.sum(U0 ** 2)) / np.sum(U0 ** 2)),
            "trace_change": float(abs(fhat[0, k.size // 2, k.size // 2] - V0[0, 0, k.size // 2, k.size // 2]) / nrm),
            "merge_seconds": t_merge, "stored_MB": Cs.nbytes / 2 ** 20, "captured_energy": float(nrm ** 2 / np.sum(U0 ** 2))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    perp = np.cross(E1, [1.0, 0.0, 0.0]); perp /= np.linalg.norm(perp)
    out = []
    for bname, b in (("commuting_b_parallel_e", 2 * E1), ("noncommuting_b_perp_e", 2 * perp)):
        for prof in (gaussian, bump):
            for n in (25, 50):
                r = run(prof, b, n); r["rotation"] = bname; out.append(r)
                print(bname, r["profile"], n, r["distinct_displacements"], "%.1e %.2e %.1e %.1fs" % (
                    r["merge_vs_split_symbol"], r["split_vs_exact"], r["norm_field_minus_initial"], r["merge_seconds"]), flush=True)
    (pathlib.Path(a.out) / "g09c_merge.json").write_text(json.dumps(out, indent=1, default=float))
