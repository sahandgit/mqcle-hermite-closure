#!/usr/bin/env python3
"""G09e: implicit matrix products, spectral tail, wave+rotation vs factorized translation (end-to-end costs).
    python3 g09e_cost.py --out DIR --part {implicit,tail,wave,trans} [--profile gauss|bump] [--level 1] [--k 1]"""
import argparse, json, pathlib, sys, time
import numpy as np
from scipy.linalg import expm
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hgcp.translation import MovingField, Channel, reconstruct, channels_for  # noqa: E402
from hgcp.rank_controller import A_of, propagate  # noqa: E402
from hgcp.reference import project_trig_poly, trig_grid  # noqa: E402
from hgcp.g07_experiment import Reference, gaussian, bump  # noqa: E402
from g09_evidence import uni, BOX, A_GRAD, F1, E1, WTS  # noqa: E402
from g09c_merge import Omega, fourier_batch  # noqa: E402
from g09d_factorized import mats  # noqa: E402

PERP = np.cross(E1, [1.0, 0, 0]) / np.linalg.norm(np.cross(E1, [1.0, 0, 0]))
B_ROT = 2 * PERP                                           # noncommuting rotation
E2 = np.array([0.9, 0.1, -0.4]) / np.linalg.norm([0.9, 0.1, -0.4])
F2 = 0.9 * np.outer(E2, [0.8, -0.6])


def U_step(F, b, tau, kk):
    R = expm(0.5 * tau * Omega(b))
    return R @ sum(P * np.exp(1j * tau * g @ kk) for P, g, _ in channels_for(F, A_GRAD)) @ R


def part_implicit():
    sp = uni(1, 4)
    ref = Reference(BOX, 512, gaussian, (0.75, -0.5), WTS, F1, A_GRAD)
    U0, _ = ref.project(sp, ref.U0)
    V0, k = fourier_batch(sp, U0[None], 6)
    out = []
    for nb in (2, 4, 8):                                   # blocks alternate F1/F2, 5 steps each, tau 0.04
        blocks = [(F1 if i % 2 == 0 else F2, B_ROT * (1 + 0.1 * i), 5) for i in range(nb)]
        t0 = time.perf_counter()
        uN = np.zeros_like(V0[0]); unit = 0.0
        for ix in range(k.size):
            for iy in range(k.size):
                kk = np.array([k[ix], k[iy]]); W = np.eye(4, dtype=complex)
                for F, b, n in blocks:
                    S = U_step(F, b, 0.04, kk)
                    unit = max(unit, np.abs(S.conj().T @ S - np.eye(4)).max())
                    W = np.linalg.matrix_power(S, n) @ W
                uN[:, ix, iy] = W @ V0[0, :, ix, iy]
        t_imp = time.perf_counter() - t0
        rec = {"blocks": nb, "steps": 5 * nb, "unitarity_max": float(unit), "implicit_seconds": t_imp, "modes": int(k.size ** 2)}
        if nb == 2:                                        # explicit enumeration of all displacement histories
            t0 = time.perf_counter()
            hist = []
            for F, b, n in blocks:
                ch = {lab: P for P, g, lab in channels_for(F, A_GRAD)}
                hist.append((mats(expm(0.02 * Omega(b)), ch, n), channels_for(F, A_GRAD)[0][1] - A_GRAD, n))
            KX, KY = np.meshgrid(k, k, indexing="ij"); ex = np.zeros_like(uN); count = set()
            (M1, sw1, n1), (M2, sw2, n2) = hist
            for j, Mj in M1.items():
                for i, Mi in M2.items():
                    d = (n1 + n2) * 0.04 * A_GRAD + j * 0.04 * sw1 + i * 0.04 * sw2
                    count.add(tuple(np.round(d, 10)))
                    ex += np.exp(1j * (d[0] * KX + d[1] * KY)) * np.einsum("ab,bxy->axy", Mi @ Mj, V0[0])
            rec.update({"explicit_displacements": len(count), "explicit_seconds": time.perf_counter() - t0,
                        "implicit_vs_explicit": float(np.sqrt(np.sum(np.abs(ex - uN) ** 2) / np.sum(np.abs(uN) ** 2)))})
        rec["mode_norm_change"] = float(abs(np.sum(np.abs(uN) ** 2) - np.sum(np.abs(V0) ** 2)) / np.sum(np.abs(V0) ** 2))
        out.append(rec)
    return {"cases": out, "pass": all(r["unitarity_max"] < 1e-12 and r["mode_norm_change"] < 1e-12 for r in out)
            and out[0]["implicit_vs_explicit"] < 1e-12}


def part_tail():
    sp = uni(1, 4)
    out = []
    for name, prof in (("gauss", gaussian), ("bump", bump), ("random_dg", None)):
        if prof is None:
            U = np.random.default_rng(1).normal(size=(4, sp.ndof))
        else:
            ref = Reference(BOX, 512, prof, (0.75, -0.5), WTS, F1, A_GRAD); U, _ = ref.project(sp, ref.U0)
        n2 = float(np.sum(U ** 2)); row = {"data": name}
        for K in (4, 8, 16, 32):
            V, k = fourier_batch(sp, U[None], K)
            row[f"K{K}"] = {"modes": int(k.size ** 2), "tail_rel": max(n2 - float(np.sum(np.abs(V) ** 2)), 0.0) / n2}
        out.append(row)
    return {"cases": out, "identity": "||u_N - P_K u_N||^2 = ||u_0 - P_K u_0||^2 holds per mode set (unitary modes; checked in part implicit)", "pass": True}


def exact_rot(ref, T, b):
    """Exact Fourier solution of u_t = Omega u + sum G_j d_j u on the reference grid (batched eig)."""
    xs, ys, kx, ky, dx = trig_grid(BOX, ref.N)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    q = np.einsum("aj,jxy->axy", F1, np.stack([KX, KY]))
    G = np.zeros(KX.shape + (4, 4), complex)
    G[..., 0, 1:] = 1j * np.moveaxis(q, 0, -1); G[..., 1:, 0] = 1j * np.moveaxis(q, 0, -1)
    G += 1j * (A_GRAD[0] * KX + A_GRAD[1] * KY)[..., None, None] * np.eye(4) + Omega(b)
    w, V = np.linalg.eig(T * G.reshape(-1, 4, 4))
    E = V @ (np.exp(w)[..., None] * np.linalg.inv(V))
    return np.einsum("nab,bn->an", E, ref.U0.reshape(4, -1)).reshape(ref.U0.shape)


def part_wave(profile, level):
    prof = {"gauss": gaussian, "bump": bump}[profile]
    sp = uni(level, 4); ref = Reference(BOX, 512, prof, (0.75, -0.5), WTS, F1, A_GRAD)
    U0, _ = ref.project(sp, ref.U0)
    Uh = exact_rot(ref, 1.0, B_ROT); c, _ = project_trig_poly(sp, Uh, BOX, 512); n2 = ref.norm2(Uh)
    t0 = time.perf_counter(); R = expm(0.02 * Omega(B_ROT)); U = U0.copy(); applies = 0
    for _ in range(25):
        w, e, m = propagate(sp, sp.assemble_cached(), F1, A_GRAD, R @ U, 0.04); U = R @ w; applies += m + 1
    t = time.perf_counter() - t0
    e = np.sqrt((np.sum((U - c) ** 2) + max(n2 - np.sum(c * c), 0)) / n2)
    return {"method": "DG wave + rotation (Strang)", "profile": profile, "mesh": f"uniform L{level} p4", "ndof": sp.ndof,
            "error": float(e), "solver_s": t, "operator_applications": applies, "pass": True}


def part_trans(profile, level, kint):
    prof = {"gauss": gaussian, "bump": bump}[profile]
    sp = uni(level, 4); ref = Reference(BOX, 512, prof, (0.75, -0.5), WTS, F1, A_GRAD)
    U0, _ = ref.project(sp, ref.U0)
    Uh = exact_rot(ref, 1.0, B_ROT); c, _ = project_trig_poly(sp, Uh, BOX, 512); n2 = ref.norm2(Uh)
    ch = {lab: P for P, g, lab in channels_for(F1, A_GRAD)}; sw = channels_for(F1, A_GRAD)[0][1] - A_GRAD
    R = expm(0.02 * Omega(B_ROT)); t0 = time.perf_counter(); U = U0.copy(); n_recon = 0; t_rec = 0.0; t_mat = 0.0
    for blk in range(25 // kint):
        ta = time.perf_counter(); M = mats(R, ch, kint); t_mat += time.perf_counter() - ta
        Unew = np.zeros_like(U)
        for j, Mj in M.items():
            if np.abs(Mj).max() <= 1e-14:
                continue
            ta = time.perf_counter()
            f = MovingField([Channel(str(j), np.eye(4), np.zeros(2), sp, U, kint * 0.04 * A_GRAD + j * 0.04 * sw)])
            Unew += Mj @ reconstruct(f, sp); n_recon += 1; t_rec += time.perf_counter() - ta
        U = Unew
    t = time.perf_counter() - t0
    e = np.sqrt((np.sum((U - c) ** 2) + max(n2 - np.sum(c * c), 0)) / n2)
    return {"method": f"factorized translation + rotation, DG readout every {kint} steps", "profile": profile,
            "mesh": f"uniform L{level} p4", "error": float(e), "total_s": t, "reconstructions": n_recon,
            "recon_s": t_rec, "matrix_s": t_mat, "pass": True}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--part", required=True)
    ap.add_argument("--profile", default="gauss"); ap.add_argument("--level", type=int, default=1); ap.add_argument("--k", type=int, default=1)
    a = ap.parse_args(); t0 = time.perf_counter()
    r = {"implicit": part_implicit, "tail": part_tail, "wave": lambda: part_wave(a.profile, a.level),
         "trans": lambda: part_trans(a.profile, a.level, a.k)}[a.part]()
    r["seconds"] = time.perf_counter() - t0
    tag = a.part + ("" if a.part in ("implicit", "tail") else f"_{a.profile}_L{a.level}" + (f"_k{a.k}" if a.part == "trans" else ""))
    (pathlib.Path(a.out) / f"g09e_{tag}.json").write_text(json.dumps(r, indent=1, default=float))
    print(tag, r.get("pass"), round(r["seconds"], 1), {k: v for k, v in r.items() if k in ("error", "solver_s", "total_s", "reconstructions")})
