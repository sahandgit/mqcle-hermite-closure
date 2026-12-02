#!/usr/bin/env python3
"""G09-I-F: repeated propagation, electronic rotation and changing force directions (the decisive stage).

Parts (OUTDIR/g09i_F_<part>.json):
  tree      constant F, no rotation: direct U(T) vs U(T/n)^n through the evaluation tree (TreeStep), n = 1, 2, 3,
            N_q = n_theta x n_psi in {12^2, 16^2, 24^2} (n = 3 only for N_q <= 16^2 and one target): leaf evaluations (exact counts),
            wall time, error vs the direct single step; fitted growth exponent of leaf evaluations vs n.
  strang    symbol level, exact per mode (Fourier, validated exponentials): Strang splitting
            (e^{tau Om/2} U_F(tau) e^{tau Om/2})^n vs exp(T (Om + i sum_j k_j G_j)) for a commuting case (all f_j || b,
            rank one) and a noncommuting case (LVC off the intersection); relative L2 error vs n and observed order.
  stree     CDAWP realization of the noncommuting Strang scheme through the tree, n = 1, 2, 3 (N_q = 16^2 / 20^2):
            error vs the exact rotation reference, leaf evaluations, wall time.
  recon     --steps n --stride s: Strang steps with rotation realized by CDAWP + quintic-spline reconstruction on a
            sub-lattice (spacing h = s dx_ref) of the exact reference grid; error vs exact at T; cost (lattice points x
            quadrature nodes x spline evaluations); local ledger from exact data: splitting vs reconstruction + quadrature,
            and the interpolation loss alone.
  change    three frozen-R blocks with different force matrices (no rotation): exact composition (per-mode product),
            single-ellipse test (antisymmetric u-u block of the composed symbol), tree realization n = 2, 3 blocks and
            spline reconstruction; cost and accuracy.
Usage: g09i_F.py OUTDIR PART [--steps n] [--stride s]
"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
from hgcp.g09i_wave import Field, ForceGeom, GaussTerm, cdawp_points, symbol_U  # noqa: E402
from hgcp.g09i_bench import fourier_ref, fourier_ref_rot, relL2, sample_active  # noqa: E402
from hgcp.g09i_compose import LeafCounter, SplineField, TreeStep, rot_half  # noqa: E402
from hgcp.g09g_sector import u_form  # noqa: E402
from hgcp.dg import pauli_force_matrices  # noqa: E402
from hgcp.reference import trig_grid  # noqa: E402

SEED = 20261114
UPURE = [1.0, 0.6, 0.0, 0.8]
KAP, LAM = 1.0, 0.5


def lvc(x0=0.0, y0=0.0):
    F = np.array([[0.0, LAM], [0.0, 0.0], [KAP, 0.0]])
    b = np.array([LAM * y0, 0.0, KAP * x0])
    Om, _ = u_form(b, [F[:, 0], F[:, 1]], [0.0, 0.0], [0.0, 0.0])
    return F, Om, b


def commuting():
    b = np.array([0.0, 0.0, 0.35])
    F = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.5]])            # f_1, f_2 parallel to b
    Om, _ = u_form(b, [F[:, 0], F[:, 1]], [0.0, 0.0], [0.0, 0.0])
    return F, Om, b


def gauss_field(c=(0.0, 0.0), s2=0.09):
    return Field([GaussTerm(c, np.eye(2) * s2)], [UPURE])


def part_tree():
    F, _, _ = lvc()
    geom = ForceGeom(F, (0.2, -0.1))
    field = gauss_field()
    T = 1.2
    L, N = 5.0, 256
    X, Y, ur, im, dx = fourier_ref(field, geom, T, L, N)
    rng = np.random.default_rng(SEED)
    idx, P = sample_active(ur, X, Y, 4, rng)
    R = ur.reshape(4, -1)[:, idx]
    sc = np.abs(ur).max()
    direct, _ = cdawp_points(field, geom, T, P, rule="geometric", tol=1e-13)
    rows = []
    for nq in (12, 16, 24):
        for n in (1, 2, 3):
            if n == 3 and nq > 16:
                continue
            Pn = P if n < 3 else P[:1]
            leaf = LeafCounter(field)
            node = leaf
            for _ in range(n):
                node = TreeStep(node, geom, T / n, nq, nq)
            t0 = time.perf_counter()
            v = node.derivs(Pn[:, 0], Pn[:, 1], 0)[(0, 0)]
            sec = time.perf_counter() - t0
            m = Pn.shape[0]
            rows.append({"nq": nq, "N_q": nq * nq, "n": n, "targets": int(m), "leaf_points": leaf.points,
                         "leaf_per_target": leaf.points / m, "sec": sec, "sec_per_target": sec / m,
                         "maxrel_vs_reference": float(np.abs(v - R[:, :m]).max() / sc),
                         "maxrel_vs_direct": float(np.abs(v - direct[:, :m]).max() / sc)})
    fits = {}
    for nq in (12, 16):
        pts = [(r["n"], r["leaf_per_target"]) for r in rows if r["nq"] == nq]
        n_, lp = np.array(pts).T
        fits[str(nq)] = float(np.polyfit(n_, np.log(lp), 1)[0] / np.log(nq * nq))   # exponent in units of log N_q
    return {"rows": rows, "T": T, "growth_exponent_per_step_in_logNq": fits,
            "direct_maxrel": float(np.abs(direct - R).max() / sc), "PASS": True}


def strang_symbol(F, Om, a, field, T, ns, L=6.0, N=256):
    xs, ys, kx, ky, dx = trig_grid((-L, L, -L, L), N)
    Xg, Yg = np.meshgrid(xs, ys, indexing="ij")
    U0 = np.fft.fft2(field.value(Xg, Yg), axes=(1, 2))
    U0[:, N // 2, :] = 0
    U0[:, :, N // 2] = 0
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    kv = np.stack([KX.ravel(), KY.ravel()], 1)
    u0 = U0.reshape(4, -1).T
    G = pauli_force_matrices(F, a)
    Hh = -1j * Om[None] + np.einsum("kj,jab->kab", kv, G)
    lam, V = np.linalg.eigh(Hh)
    ex = np.einsum("kab,kb,kcb,kc->ka", V, np.exp(1j * T * lam), V.conj(), u0)
    nrm = np.sqrt(np.sum(np.abs(ex) ** 2))
    out = []
    for n in ns:
        tau = T / n
        Rh = rot_half(Om, tau)
        Uf = symbol_U(kv, tau, F, a)
        S = np.einsum("ab,kbc,cd->kad", Rh, Uf, Rh)
        x = u0.copy()
        for _ in range(n):
            x = np.einsum("kab,kb->ka", S, x)
        out.append({"n": n, "tau": tau, "relL2": float(np.sqrt(np.sum(np.abs(x - ex) ** 2)) / nrm)})
    return out


def part_strang():
    field = gauss_field((0.3, -0.2))
    T = 3.0
    ns = (1, 2, 4, 8, 16, 32, 64, 128)
    res = {}
    for name, (F, Om, b) in (("noncommuting", lvc(0.3, -0.2)), ("commuting", commuting())):
        rows = strang_symbol(F, Om, np.zeros(2), field, T, ns)
        orders = [np.log(rows[i]["relL2"] / rows[i + 1]["relL2"]) / np.log(2) for i in range(len(rows) - 1)
                  if rows[i + 1]["relL2"] > 1e-13]
        comm = float(max(np.abs(Om @ pauli_force_matrices(F)[j] - pauli_force_matrices(F)[j] @ Om).max() for j in range(2)))
        res[name] = {"rows": rows, "observed_orders": orders, "commutator_max": comm, "b": b.tolist(), "F": F.tolist()}
    ok = (abs(np.mean(res["noncommuting"]["observed_orders"][3:]) - 2.0) < 0.1 and
          max(r["relL2"] for r in res["commuting"]["rows"]) < 1e-12)
    return {**res, "T": T, "PASS": bool(ok)}


def part_stree():
    F, Om, b = lvc(0.3, -0.2)
    geom = ForceGeom(F, (0.0, 0.0))
    field = gauss_field((0.3, -0.2))
    T = 1.2
    L, N = 5.0, 256
    X, Y, ur, im, dx = fourier_ref_rot(field, F, np.zeros(2), Om, T, L, N)
    rng = np.random.default_rng(SEED + 1)
    idx, P = sample_active(ur, X, Y, 4, rng)
    R = ur.reshape(4, -1)[:, idx]
    sc = np.abs(ur).max()
    split = {r["n"]: r["relL2"] for r in strang_symbol(F, Om, np.zeros(2), field, T, (1, 2, 3))}
    rows = []
    for nq in (16, 20):
        for n in (1, 2, 3):
            if n == 3 and nq > 16:
                continue
            tau = T / n
            Rh = rot_half(Om, tau)
            Pn = P if n < 3 else P[:1]
            leaf = LeafCounter(field)
            node = leaf
            for _ in range(n):
                node = TreeStep(node, geom, tau, nq, nq, R1=Rh, R2=Rh)
            t0 = time.perf_counter()
            v = node.derivs(Pn[:, 0], Pn[:, 1], 0)[(0, 0)]
            sec = time.perf_counter() - t0
            m = Pn.shape[0]
            rows.append({"nq": nq, "n": n, "targets": int(m), "leaf_per_target": leaf.points / m, "sec": sec,
                         "sec_per_target": sec / m, "maxrel_vs_exact": float(np.abs(v - R[:, :m]).max() / sc),
                         "splitting_relL2_symbol": split[n]})
    return {"rows": rows, "T": T, "b": b.tolist(), "PASS": True}


def part_recon(steps, stride):
    """Strang steps with rotation, each force step by CDAWP from a quintic-spline reconstruction of the previous grid
    values.  The reconstruction grid is a sub-lattice (every `stride`-th point) of the exact reference grid, so exact
    values are read without interpolation.  Ledger per step from exact data: local splitting error (exact per-mode
    Strang step) and local reconstruction + quadrature error (CDAWP step from the spline vs the exact Strang step)."""
    F, Om, b = lvc(0.3, -0.2)
    geom = ForceGeom(F, (0.0, 0.0))
    field = gauss_field((0.3, -0.2))
    T = 1.2
    tau = T / steps
    Rh = rot_half(Om, tau)
    Lr, Nr = 6.0, 256
    dxr = 2 * Lr / Nr
    j0 = int(round((Lr - 4.5) / dxr))
    nrec = int(round(9.0 / (stride * dxr))) + 1
    jj = j0 + stride * np.arange(nrec)
    xr = -Lr + dxr * np.arange(Nr)
    xs = xr[jj]
    Xg, Yg = np.meshgrid(xs, xs, indexing="ij")
    Pg = np.stack([Xg.ravel(), Yg.ravel()], 1)
    nq = 16

    def exact_grid(t):
        X, Y, ur, im, dx = fourier_ref_rot(field, F, np.zeros(2), Om, t, Lr, Nr)
        return ur

    def strang_exact_step(u_full):
        xs_, ys_, kx, ky, _ = trig_grid((-Lr, Lr, -Lr, Lr), Nr)
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        kv = np.stack([KX.ravel(), KY.ravel()], 1)
        U = np.fft.fft2(u_full, axes=(1, 2)).reshape(4, -1).T
        S = np.einsum("ab,kbc,cd->kad", Rh, symbol_U(kv, tau, F), Rh)
        return np.fft.ifft2(np.einsum("kab,kb->ka", S, U).T.reshape(4, Nr, Nr), axes=(1, 2)).real

    vals = field.value(Xg, Yg).reshape(4, -1)
    t0 = time.perf_counter()
    nodes = 0
    spline_evals = 0
    for s_ in range(steps):
        src = SplineField(xs, xs, vals.reshape(4, nrec, nrec))
        st = TreeStep(src, geom, tau, nq, nq, R1=Rh, R2=Rh)
        vals = st.derivs(Pg[:, 0], Pg[:, 1], 0)[(0, 0)]
        nodes += st.counter["nodes"]
        spline_evals += src.evals
    sec = time.perf_counter() - t0
    exT = exact_grid(T)
    exT_rec = exT[:, jj][:, :, jj].reshape(4, -1)
    sc = np.abs(exT_rec).max()
    # ledger from exact data at T - tau
    exP = exact_grid(T - tau)
    one_exact = strang_exact_step(exP)
    one_exact_rec = one_exact[:, jj][:, :, jj].reshape(4, -1)
    src = SplineField(xs, xs, exP[:, jj][:, :, jj])
    one_cd = TreeStep(src, geom, tau, nq, nq, R1=Rh, R2=Rh).derivs(Pg[:, 0], Pg[:, 1], 0)[(0, 0)]
    # interpolation loss of the reconstruction alone (off-lattice reference points)
    off = jj[:-1] + 1
    Xo, Yo = np.meshgrid(xr[off], xr[off], indexing="ij")
    sp_off = src.derivs(Xo.ravel(), Yo.ravel(), 0)[(0, 0)]
    ex_off = exP[:, off][:, :, off].reshape(4, -1)
    return {"steps": steps, "stride": stride, "h": float(stride * dxr), "grid": nrec, "nq": nq, "T": T, "tau": tau,
            "sec": sec, "sec_per_step": sec / steps, "quadrature_nodes": nodes, "spline_point_evals": spline_evals,
            "spline_channel_evals": spline_evals * 6 * 4,
            "relL2_T": relL2(vals, exT_rec), "maxrel_T": float(np.abs(vals - exT_rec).max() / sc),
            "splitting_relL2_symbol_n": strang_symbol(F, Om, np.zeros(2), field, T, (steps,))[0]["relL2"],
            "local_split_relL2": relL2(one_exact_rec, exT_rec),
            "local_recon_quad_relL2": relL2(one_cd, one_exact_rec),
            "interp_loss_relL2_offlattice": relL2(sp_off, ex_off), "PASS": True}


def part_change():
    rng = np.random.default_rng(SEED + 3)
    base = np.array([[0.0, LAM], [0.0, 0.0], [KAP, 0.0]])
    rot = lambda p: np.array([[np.cos(p), -np.sin(p)], [np.sin(p), np.cos(p)]])  # noqa: E731
    Fs = [base, base @ rot(0.7) + np.array([[0, 0], [0.3, 0.0], [0, 0]]), base @ rot(-0.5) + np.array([[0, 0], [0, -0.4], [0, 0]])]
    ts = [0.5, 0.4, 0.3]
    field = gauss_field((0.1, 0.1))
    # exact composition per mode
    L, N = 5.0, 256
    xs, ys, kx, ky, dx = trig_grid((-L, L, -L, L), N)
    Xg, Yg = np.meshgrid(xs, ys, indexing="ij")
    U0 = np.fft.fft2(field.value(Xg, Yg), axes=(1, 2))
    U0[:, N // 2, :] = 0
    U0[:, :, N // 2] = 0
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    kv = np.stack([KX.ravel(), KY.ravel()], 1)
    x = U0.reshape(4, -1).T
    Pk = np.broadcast_to(np.eye(4), (kv.shape[0], 4, 4)).astype(complex)
    for F, t in zip(Fs, ts):
        Uk = symbol_U(kv, t, F)
        Pk = np.einsum("kab,kbc->kac", Uk, Pk)
    xT = np.einsum("kab,kb->ka", Pk, x)
    uT = np.fft.ifft2(xT.T.reshape(4, N, N), axes=(1, 2)).real
    B = Pk[:, 1:, 1:]
    asym = float(np.abs(B - np.transpose(B, (0, 2, 1))).max())
    idx, P = sample_active(uT, Xg, Yg, 4, rng)
    R = uT.reshape(4, -1)[:, idx]
    sc = np.abs(uT).max()
    rows = []
    for nq in (12, 16, 20):
        for nb in (2, 3):
            if nb == 3 and nq > 16:
                continue
            Pn = P if nb < 3 else P[:1]
            leaf = LeafCounter(field)
            node = leaf
            for F, t in list(zip(Fs, ts))[:nb]:
                node = TreeStep(node, ForceGeom(F), t, nq, nq)
            t0 = time.perf_counter()
            v = node.derivs(Pn[:, 0], Pn[:, 1], 0)[(0, 0)]
            sec = time.perf_counter() - t0
            m = Pn.shape[0]
            # reference for nb blocks
            Pn = np.broadcast_to(np.eye(4), (kv.shape[0], 4, 4)).astype(complex)
            for F, t in list(zip(Fs, ts))[:nb]:
                Pn = np.einsum("kab,kbc->kac", symbol_U(kv, t, F), Pn)
            un = np.fft.ifft2(np.einsum("kab,kb->ka", Pn, x).T.reshape(4, N, N), axes=(1, 2)).real
            Rn = un.reshape(4, -1)[:, idx][:, :m]
            rows.append({"nq": nq, "blocks": nb, "targets": int(m), "leaf_per_target": leaf.points / m, "sec": sec,
                         "sec_per_target": sec / m, "maxrel": float(np.abs(v - Rn).max() / np.abs(un).max())})
    return {"rows": rows, "uu_antisymmetric_max": asym, "blocks": [{"F": F.tolist(), "t": t} for F, t in zip(Fs, ts)],
            "PASS": bool(asym > 1e-3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("part", choices=["tree", "strang", "stree", "recon", "change"])
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--stride", type=int, default=3, help="recon: reconstruction lattice = every stride-th reference point")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if a.part == "recon":
        res, tag = part_recon(a.steps, a.stride), f"recon_n{a.steps}_s{a.stride}"
    else:
        res, tag = {"tree": part_tree, "strang": part_strang, "stree": part_stree, "change": part_change}[a.part](), a.part
    res["part"] = tag
    res["runtime_s"] = time.perf_counter() - t0
    res["maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    (out / f"g09i_F_{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print(tag, "PASS", res["PASS"], f"{res['runtime_s']:.1f}s", f"{res['maxrss_MB']:.0f}MB")
    return 0 if res["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
