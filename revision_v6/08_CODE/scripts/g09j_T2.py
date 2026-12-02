r"""G09-J Task 2: the coupled frozen-R electronic propagator exp(t M(R, k)), M = Omega + i sum_j k_j G_j.

Parts (all write JSON into the run directory):
  gen      M_H(k) = R_H + i sum k_j G_H,j from the submitted rotation_matrix / force_matrix (both conventions):
           intertwining M_H B_u = B_u M, restriction D_W M_H B_u = M, G-skewness of M_H on all of V_2.
  exp      two-sided SU(2) form, Newton matrix-polynomial form and eigh against scipy expm: random set, exact
           degeneracies (w = +-2b, b.w = 0, b = 0, k = 0, all zero), near-degenerate ladder; errors normalised by
           eps (1 + |t| rho(H0 + c.k)); frequencies |beta_+| +- |beta_-| against eig(-i M).
  inv      unitarity, reality U(-k) = conj U(k), k = 0 block, determinant, semigroup, reversibility, exponential
           intertwining expm(t M_H) B_u = B_u U on the Hermite space (both conventions).
  split    Strang splitting of rotation and force (what the unsplit form avoids): G09-H CI model, |k| = 1, 4, 16,
           T = 6, n = 6 ... 6000 steps; local and global errors.
  cost     2^20 k-points (1024^2 grid of the G09-H CI model, eps = 1/16): two-sided apply, G09-H u_propagate (eigh)
           and the polynomial form, wall time (median of 3, two threads) and mutual agreement.
Usage: g09j_T2.py RUN_DIR --src SOURCE_ROOT [--part all|gen|exp|inv|split|cost]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

from hgcp.g09g_sector import Sector, u_form  # noqa: E402
from hgcp.g09h_fiber import fft_grid, u_propagate  # noqa: E402
from hgcp.g09j_prop import (exp_eigh, freqs, generator, lift_check, poly_U, two_sided_U,  # noqa: E402
                            two_sided_apply)

EPS = float(np.finfo(float).eps)
SEED = 20261114
KAP, LAM, X0, Y0 = 0.6, 0.4, 0.3, -0.2          # G09-H frozen model
TILT = (0.10, 0.05)


def ci_model():
    b = np.array([LAM * Y0, 0.0, KAP * X0])
    F = np.array([[0.0, LAM], [0.0, 0.0], [KAP, 0.0]])
    return b, F, np.array(TILT)


def rand_case(rng):
    b = rng.normal(size=3) * rng.uniform(0, 2)
    F = rng.normal(size=(3, 2))
    c = rng.normal(size=2) * 0.5
    return b, F, c


def scale(b, F, c, k, t):
    _, mu2 = freqs(b, F, k)
    return EPS * (1.0 + abs(t) * (np.sqrt(mu2) + np.abs(k @ c)))


def part_gen(sec, rng, ncase=200, nk=16):
    out = {}
    Bu, DuW = sec.Bu, sec.DuW
    out["BuT_G_Bu_minus_half_I"] = float(np.abs(Bu.T @ sec.G @ Bu - 0.5 * np.eye(4)).max())
    out["DuW_Bu_minus_I"] = float(np.abs(DuW @ Bu - np.eye(4)).max())
    for conv in ("full", "traceless"):
        lift = restr = gskew = 0.0
        for _ in range(ncase):
            b, F, a = rand_case(rng)
            tt = rng.normal(size=2) * 0.3
            tr = float(rng.normal())
            RH, GH = sec.hermite(b, [F[:, 0], F[:, 1]], list(a), list(tt), tr=tr, convention=conv)
            k = rng.normal(size=(nk, 2)) * 3
            MH = RH[None] + 1j * np.einsum("kj,jab->kab", k, GH)
            M = generator(b, F, a + tt, k)
            lift = max(lift, lift_check(MH, Bu, M))
            restr = max(restr, float(np.abs(np.einsum("am,kmn,nb->kab", DuW, MH, Bu) - M).max()))
            MG = np.einsum("ij,kjl,lm->kim", sec.Lg.T, MH, sec.Lgi)
            gskew = max(gskew, float(np.abs(MG + np.conj(np.swapaxes(MG, 1, 2))).max()))
        out[conv] = {"intertwining_max": lift, "restriction_max": restr, "G_skew_max": gskew}
    # u_form (G09-G) equals the generator used here
    uf = 0.0
    for _ in range(ncase):
        b, F, a = rand_case(rng)
        tt = rng.normal(size=2) * 0.3
        Om, Gs = u_form(b, [F[:, 0], F[:, 1]], list(a), list(tt))
        k = rng.normal(size=(nk, 2)) * 3
        uf = max(uf, float(np.abs(Om[None] + 1j * np.einsum("kj,jab->kab", k, Gs) - generator(b, F, a + tt, k)).max()))
    out["u_form_vs_generator_max"] = uf
    out["n_cases"] = ncase
    out["n_k_per_case"] = nk
    out["PASS"] = bool(all(out[c]["intertwining_max"] < 1e-13 and out[c]["restriction_max"] < 1e-13
                           and out[c]["G_skew_max"] < 1e-13 for c in ("full", "traceless")) and uf < 1e-13
                       and out["BuT_G_Bu_minus_half_I"] < 1e-14)
    return out


def part_exp(rng, ntrial=300, nk=20):
    res = {"random": {}, "special": [], "near_degenerate": [], "freq": 0.0}
    worst = {m: [0.0, 0.0] for m in ("two_sided", "poly", "eigh")}
    for _ in range(ntrial):
        b, F, c = rand_case(rng)
        k = rng.normal(size=(nk, 2)) * rng.uniform(0.1, 5)
        t = float(rng.uniform(-6, 6) * rng.choice([1, 10]))
        M = generator(b, F, c, k)
        Ue = np.array([expm(t * m) for m in M])
        sc = scale(b, F, c, k, t)
        for name, U in (("two_sided", two_sided_U(b, F, c, k, t)), ("poly", poly_U(b, F, c, k, t)),
                        ("eigh", exp_eigh(M, t))):
            e = np.abs(U - Ue).max(axis=(1, 2))
            worst[name][0] = max(worst[name][0], float(e.max()))
            worst[name][1] = max(worst[name][1], float((e / sc).max()))
        lam = np.sort(np.linalg.eigvals(-1j * M).real, axis=1)
        wv = k @ F.T
        bp = np.linalg.norm(b[None] + 0.5 * wv, axis=1)
        bm = np.linalg.norm(b[None] - 0.5 * wv, axis=1)
        pred = np.sort(np.stack([bp + bm, bp - bm, -bp + bm, -bp - bm], 1) + (k @ c)[:, None], axis=1)
        res["freq"] = max(res["freq"], float(np.abs(lam - pred).max()))
    res["random"] = {m: {"abs_max": v[0], "max_over_eps_cond": v[1]} for m, v in worst.items()}
    res["random"]["n"] = ntrial * nk
    F = rng.normal(size=(3, 2))
    c = np.array([0.1, -0.2])
    k0 = np.array([0.7, -1.1])
    b = F @ k0 / 2
    v = F.T @ b
    kz = np.array([-v[1], v[0]]) * 1.7
    cases = [("w=+2b", b, k0), ("w=-2b", b, -k0), ("b.w=0", b, kz), ("b=0 (at CI)", np.zeros(3), k0),
             ("k=0", b, np.zeros(2)), ("b=0,k=0", np.zeros(3), np.zeros(2))]
    for t in (0.3, -2.0, 25.0, -60.0):
        for name, bb, kk in cases:
            kk = np.atleast_2d(kk)
            Ue = expm(t * generator(bb, F, c, kk)[0])
            mu1, mu2 = freqs(bb, F, kk)
            res["special"].append({"case": name, "t": t, "mu1": float(mu1[0]), "mu2": float(mu2[0]),
                                   "two_sided": float(np.abs(two_sided_U(bb, F, c, kk, t)[0] - Ue).max()),
                                   "poly": float(np.abs(poly_U(bb, F, c, kk, t)[0] - Ue).max()),
                                   "eigh": float(np.abs(exp_eigh(generator(bb, F, c, kk), t)[0] - Ue).max())})
    for dl in (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13):
        for t in (0.7, -25.0):
            kk = np.atleast_2d(k0 * (1 + dl) + np.array([0.0, dl]))
            Ue = expm(t * generator(b, F, c, kk)[0])
            mu1, mu2 = freqs(b, F, kk)
            res["near_degenerate"].append({"delta": dl, "t": t, "gap_rel": float((mu2[0] - mu1[0]) / mu2[0]),
                                           "two_sided": float(np.abs(two_sided_U(b, F, c, kk, t)[0] - Ue).max()),
                                           "poly": float(np.abs(poly_U(b, F, c, kk, t)[0] - Ue).max())})
    sp = max(max(r["two_sided"], r["poly"]) for r in res["special"] + res["near_degenerate"])
    res["special_max"] = sp
    res["PASS"] = bool(res["random"]["two_sided"]["max_over_eps_cond"] < 20
                       and res["random"]["poly"]["max_over_eps_cond"] < 20 and sp < 1e-12 and res["freq"] < 1e-12)
    return res


def part_inv(sec, rng, ncase=100, nk=12):
    r = {"unitarity": 0.0, "reality": 0.0, "k0_block": 0.0, "det": 0.0, "semigroup": 0.0, "reversibility": 0.0,
         "exp_intertwining_full": 0.0, "exp_intertwining_traceless": 0.0, "G_norm_drift": 0.0}
    for _ in range(ncase):
        b, F, a = rand_case(rng)
        tt = rng.normal(size=2) * 0.3
        c = a + tt
        k = rng.normal(size=(nk, 2)) * 3
        t1, t2 = rng.uniform(-4, 4, size=2)
        U = two_sided_U(b, F, c, k, t1)
        r["unitarity"] = max(r["unitarity"], float(np.abs(np.einsum("kba,kbc->kac", U.conj(), U) - np.eye(4)).max()))
        r["reality"] = max(r["reality"], float(np.abs(two_sided_U(b, F, c, -k, t1) - U.conj()).max()))
        U0 = two_sided_U(b, F, c, np.zeros((1, 2)), t1)[0]
        r["k0_block"] = max(r["k0_block"], float(np.abs(U0[0] - np.eye(4)[0]).max()),
                            float(np.abs(U0[:, 0] - np.eye(4)[:, 0]).max()))
        r["det"] = max(r["det"], float(np.abs(np.linalg.det(U) - np.exp(4j * t1 * (k @ c))).max()))
        U2 = two_sided_U(b, F, c, k, t2)
        U12 = two_sided_U(b, F, c, k, t1 + t2)
        r["semigroup"] = max(r["semigroup"], float(np.abs(np.einsum("kab,kbc->kac", U2, U) - U12).max()))
        Ub = two_sided_U(b, F, c, k, -t1)
        r["reversibility"] = max(r["reversibility"], float(np.abs(np.einsum("kab,kbc->kac", Ub, U) - np.eye(4)).max()))
        for conv in ("full", "traceless"):
            RH, GH = sec.hermite(b, [F[:, 0], F[:, 1]], list(a), list(tt), tr=float(rng.normal()), convention=conv)
            MH = RH[None] + 1j * np.einsum("kj,jab->kab", k[:4], GH)
            EH = np.array([expm(t1 * m) for m in MH])
            r["exp_intertwining_" + conv] = max(r["exp_intertwining_" + conv], float(np.abs(
                np.einsum("kmn,na->kma", EH, sec.Bu) - np.einsum("ma,kab->kmb", sec.Bu, U[:4])).max()))
            cv = rng.normal(size=(sec.M,)) + 1j * rng.normal(size=(sec.M,))
            n0 = np.sqrt(np.real(cv.conj() @ sec.G @ cv))
            for E in EH:
                cn = E @ cv
                r["G_norm_drift"] = max(r["G_norm_drift"], float(abs(np.sqrt(np.real(cn.conj() @ sec.G @ cn)) - n0) / n0))
    r["PASS"] = bool(max(r.values()) < 1e-12)
    r["n_cases"] = ncase
    return r


def strang(b, F, c, k, tau):
    Om = np.zeros((4, 4))
    Om[1:, 1:] = 2.0 * np.array([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])
    R2 = expm(0.5 * tau * Om)
    Fk = generator(np.zeros(3), F, c, np.atleast_2d(k))[0]
    return R2 @ expm(tau * Fk) @ R2


def part_split():
    b, F, c = ci_model()
    T = 6.0
    rows = []
    for kn in (1.0, 4.0, 16.0):
        k = kn * np.array([np.cos(0.7), np.sin(0.7)])
        Ue = two_sided_U(b, F, c, k, T)[0]
        for n in (6, 60, 600, 6000):
            S = np.linalg.matrix_power(strang(b, F, c, k, T / n), n)
            loc = np.abs(strang(b, F, c, k, T / n) - two_sided_U(b, F, c, k, T / n)[0]).max()
            rows.append({"|k|": kn, "n": n, "tau": T / n, "global_err": float(np.abs(S - Ue).max()),
                         "local_err": float(loc)})
    out = {"T": T, "rows": rows}
    for kn in (1.0, 4.0, 16.0):
        rr = [r for r in rows if r["|k|"] == kn and r["n"] >= 60]
        out[f"global_order_k{kn:g}"] = float(-np.polyfit(np.log([r["n"] for r in rr]),
                                                         np.log([r["global_err"] for r in rr]), 1)[0])
    return out


def timeit(fn, rep=3):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter()
        y = fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), y


def part_cost():
    b, F, c = ci_model()
    eps, T, L, N = 1.0 / 16, 6.0, 7.0, 1024
    _, kk, _ = fft_grid(N, L)
    K1, K2 = np.meshgrid(kk, kk, indexing="ij")
    kv = np.stack([K1.ravel(), K2.ravel()], axis=1)
    U0 = np.array([1.0, 0.0, 0.0, 1.0])
    gh = np.exp(-0.5 * eps ** 2 * np.sum(kv ** 2, axis=1))
    u0 = gh[:, None] * U0[None, :].astype(complex)
    Om, Gs = u_form(b, [F[:, 0], F[:, 1]], [0.0, 0.0], list(TILT))
    ch = 1 << 18

    def run_two():
        out = np.empty_like(u0)
        for s in range(0, kv.shape[0], ch):
            out[s:s + ch] = two_sided_apply(b, F, c, kv[s:s + ch], T, u0[s:s + ch])
        return out

    def run_eigh():
        return u_propagate(kv, T, Om, Gs, u0)

    def run_poly():
        out = np.empty_like(u0)
        for s in range(0, kv.shape[0], 1 << 16):
            out[s:s + (1 << 16)] = np.einsum("kab,kb->ka", poly_U(b, F, c, kv[s:s + (1 << 16)], T), u0[s:s + (1 << 16)])
        return out

    t2, y2 = timeit(run_two)
    te, ye = timeit(run_eigh)
    tp, yp = timeit(run_poly)
    sc = np.abs(ye).max()
    return {"nk": int(kv.shape[0]), "N": N, "L": L, "eps": eps, "T": T,
            "wall_s": {"two_sided_apply": t2, "eigh_u_propagate": te, "poly_matrix": tp},
            "speedup_two_sided_vs_eigh": te / t2, "speedup_poly_vs_eigh": te / tp,
            "max_rel_diff_two_vs_eigh": float(np.abs(y2 - ye).max() / sc),
            "max_rel_diff_poly_vs_eigh": float(np.abs(yp - ye).max() / sc),
            "flops_per_k_two_sided_estimate": "~1.5e2 real flops + 2 sqrt + 4 sin/cos + 1 complex exp",
            "threads": os.environ.get("OMP_NUM_THREADS", "unset")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--src", required=True)
    ap.add_argument("--part", default="all", choices=["all", "gen", "exp", "inv", "split", "cost"])
    a = ap.parse_args()
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    parts = ["gen", "exp", "inv", "split", "cost"] if a.part == "all" else [a.part]
    sec = Sector(a.src) if {"gen", "inv"} & set(parts) else None
    res = {"spec": "G09-J Task 2", "seed": SEED, "host": platform.node(), "python": platform.python_version(),
           "numpy": np.__version__}
    for p in parts:
        t0 = time.perf_counter()
        if p == "gen":
            res[p] = part_gen(sec, rng)
        elif p == "exp":
            res[p] = part_exp(rng)
        elif p == "inv":
            res[p] = part_inv(sec, rng)
        elif p == "split":
            res[p] = part_split()
        else:
            res[p] = part_cost()
        res[p]["elapsed_s"] = time.perf_counter() - t0
        print(p, json.dumps({k: v for k, v in res[p].items() if not isinstance(v, (list, dict))}), flush=True)
    (run / f"g09j_T2_{a.part}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
