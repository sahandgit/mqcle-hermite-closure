#!/usr/bin/env python3
"""G09d: matrix-factorized moving channels c_j = M_j u0 (experimental; G09c untouched).
    python3 g09d_factorized.py --out DIR"""
import argparse, json, pathlib, sys, time
import numpy as np
from scipy.linalg import expm
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hgcp.translation import channels_for  # noqa: E402
from hgcp.rank_controller import symbol_propagator  # noqa: E402
from hgcp.g07_experiment import Reference, gaussian  # noqa: E402
from g09_evidence import uni, BOX, A_GRAD, F1, E1, WTS  # noqa: E402
from g09c_merge import Omega, fourier_batch  # noqa: E402


def mats(R, ch, n):
    M = {0: np.eye(4)}
    for _ in range(n):
        new = {}
        for j, m in M.items():
            Rm = R @ m
            for jj, lab in ((j + 1, "+"), (j, "0"), (j - 1, "-")):
                new[jj] = new.get(jj, 0.0) + ch[lab] @ Rm
        M = {j: R @ m for j, m in new.items()}
    return M


def fields(R, ch, n, U0):
    C = {0: U0.copy()}
    for _ in range(n):
        new = {}
        for j, c in C.items():
            Rc = R @ c
            for jj, lab in ((j + 1, "+"), (j, "0"), (j - 1, "-")):
                new[jj] = new.get(jj, 0.0) + ch[lab] @ Rc
        C = {j: R @ c for j, c in new.items()}
    return C


def mats_fft(R, ch, n):
    L = 2 * n + 1
    z = np.exp(2j * np.pi * np.arange(L) / L)
    S = np.stack([R @ (ch["+"] * zz + ch["0"] + ch["-"] / zz) @ R for zz in z])
    Mz = np.stack([np.linalg.matrix_power(s, n) for s in S])
    c = np.fft.fft(Mz, axis=0) / L                      # coefficient of z^j at index j mod L
    return {j: c[j % L].real for j in range(-n, n + 1)}, float(np.abs(c.imag).max())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    sp = uni(1, 4)
    ref = Reference(BOX, 512, gaussian, (0.75, -0.5), WTS, F1, A_GRAD)
    U0, _ = ref.project(sp, ref.U0)
    ch = {lab: Pi for Pi, g, lab in channels_for(F1, A_GRAD)}
    sw = channels_for(F1, A_GRAD)[0][1] - A_GRAD
    perp = np.cross(E1, [1.0, 0, 0]); perp /= np.linalg.norm(perp)
    res = {"cases": []}
    for bname, b in (("commuting", 2 * E1), ("noncommuting", 2 * perp)):
        for n in (25, 50, 100):
            tau = 1.0 / n
            R = expm(0.5 * tau * Omega(b))
            t0 = time.perf_counter(); M = mats(R, ch, n); tM = time.perf_counter() - t0
            t0 = time.perf_counter(); C = fields(R, ch, n, U0); tC = time.perf_counter() - t0
            t0 = time.perf_counter(); Mf, fimag = mats_fft(R, ch, n); tF = time.perf_counter() - t0
            J = sorted(M)
            eq = max(np.abs(C[j] - M[j] @ U0).max() for j in J) / np.abs(U0).max()
            eqf = max(np.abs(Mf[j] - M[j]).max() for j in J)
            Ms = np.stack([M[j] for j in J])
            para = max(np.abs(sum(Ms[i].T @ Ms[i + r] for i in range(max(0, -r), len(J) - max(0, r)))
                              - (np.eye(4) if r == 0 else 0)).max() for r in range(-len(J) + 1, len(J)))
            th = np.random.default_rng(0).uniform(0, 2 * np.pi, 20)
            unit = max(np.abs((W := sum(Ms[i] * np.exp(1j * t * J[i]) for i in range(len(J)))).conj().T @ W - np.eye(4)).max() for t in th)
            energy = (sum(np.sum((M[j] @ U0) ** 2) for j in J) - np.sum(U0 ** 2)) / np.sum(U0 ** 2)
            populated = sum(np.abs(M[j]).max() > 1e-12 for j in J)
            # readout of the physical field in Fourier space, |k| <= 8: factorized vs full-field vs Strang symbol
            t0 = time.perf_counter(); V0, k = fourier_batch(sp, U0[None], 8); KX, KY = np.meshgrid(k, k, indexing="ij")
            Z = np.exp(1j * tau * (sw[0] * KX + sw[1] * KY)); P0 = np.exp(1j * n * tau * (A_GRAD[0] * KX + A_GRAD[1] * KY))
            Mk = sum(Ms[i][:, :, None, None] * Z ** J[i] for i in range(len(J)))
            f_fact = P0 * np.einsum("abxy,bxy->axy", Mk, V0[0]); t_read_fact = time.perf_counter() - t0
            t0 = time.perf_counter(); V, _ = fourier_batch(sp, np.stack([C[j] for j in J]), 8)
            f_full = np.einsum("jxy,jcxy->cxy", P0 * Z ** np.array(J)[:, None, None], V); t_read_full = time.perf_counter() - t0
            Sk = np.zeros_like(f_fact)
            for ix in range(k.size):
                for iy in range(k.size):
                    kk = np.array([k[ix], k[iy]])
                    Sk[:, ix, iy] = np.linalg.matrix_power(R @ symbol_propagator(F1, A_GRAD, kk, tau) @ R, n) @ V0[0, :, ix, iy]
            nrm = np.sqrt(np.sum(np.abs(V0) ** 2))
            res["cases"].append({"rotation": bname, "n": n, "allocated_slots": len(J), "populated_gt_1e-12": int(populated),
                                 "field_vs_matrix": float(eq), "fft_vs_recurrence": float(eqf), "fft_imag": fimag,
                                 "paraunitary_max": float(para), "unitarity_on_circle_max": float(unit), "coeff_energy_minus_1": float(energy),
                                 "readout_fact_vs_full": float(np.sqrt(np.sum(np.abs(f_fact - f_full) ** 2)) / nrm),
                                 "readout_vs_strang_symbol": float(np.sqrt(np.sum(np.abs(f_fact - Sk) ** 2)) / nrm),
                                 "update_s": {"matrices": tM, "fields": tC, "fft": tF},
                                 "memory_MB": {"matrices_plus_source": (Ms.nbytes + U0.nbytes) / 2 ** 20,
                                               "fields": sum(c.nbytes for c in C.values()) / 2 ** 20},
                                 "readout_s": {"factorized": t_read_fact, "full_fields": t_read_full}})
            print(bname, n, len(J), populated, "%.1e %.1e %.1e %.1e %.1e" % (eq, eqf, para, unit, res["cases"][-1]["readout_vs_strang_symbol"]), flush=True)
    # two blocks with different rank-one directions: distinct accumulated displacements
    e2 = np.array([0.9, 0.1, -0.4]); F2 = 0.9 * np.outer(e2 / np.linalg.norm(e2), [0.8, -0.6])
    sw2 = channels_for(F2, A_GRAD)[0][1] - A_GRAD
    grow = []
    for n1, n2 in ((5, 5), (10, 10), (20, 20), (25, 25)):
        tau = 0.04
        d = {tuple(np.round(n1 * tau * A_GRAD + j * tau * sw + n2 * tau * A_GRAD + i * tau * sw2, 10))
             for j in range(-n1, n1 + 1) for i in range(-n2, n2 + 1)}
        dpar = {tuple(np.round(j * tau * sw + i * tau * 0.5 * sw, 10)) for j in range(-n1, n1 + 1) for i in range(-n2, n2 + 1)}
        grow.append({"n1": n1, "n2": n2, "distinct_general": len(d), "product_bound": (2 * n1 + 1) * (2 * n2 + 1),
                     "distinct_parallel_commensurate": len(dpar), "single_block_bound_2(n1+n2)+1": 2 * (n1 + n2) + 1})
    res["two_blocks"] = grow
    (pathlib.Path(a.out) / "g09d.json").write_text(json.dumps(res, indent=1, default=float))
    print("two_blocks", [(g["n1"], g["distinct_general"], g["distinct_parallel_commensurate"]) for g in grow])


if __name__ == "__main__":
    main()
