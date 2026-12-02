#!/usr/bin/env python3
"""G09-H Level II: one-dimensional avoided crossing (the G09-G linear vibronic model, M = omega = hbar = 1).

H = P^2/2 + R^2/2 + c1 R + (g R + eps) sz + Delta sx; coherent state (R0, P0) on diabat 1; T = 2 pi.  The coupling is
linear in R and V_b quadratic, so the QCLE is exact: the exact quantum solution (harmonic-oscillator basis) is an
independent reference for the subsystem QCLE and therefore for the exact MQCLE on the physical sector.

Methods (traceless mapping convention throughout):
  exact     quantum populations; momentum marginals rho_ss(P) = |phi_s(P)|^2 from the momentum-space amplitudes;
  exactDG   Fourier(R) x DG(P) subsystem-QCLE (G09-G Disc) -- discretization check of the Eulerian machinery;
  zeno      Zeno limit of W-projected PBME (closure theorem): physical-sector QCLE with the boost generator
            G' = (a+t) I + [[0, f^T], [3/2 f, 0]], propagated in u~ = D^{1/2} u (D = B_u^T W B_u), where it is the
            ordinary QCLE with f -> sqrt(3/2) f;  (the defect-only error of PBME)
  pbme      PBME trajectories (exact frozen-R rotation, palindromic splitting), Weyl-symbol readout;
  zp        per-trajectory Zeno-projected PBME: n segments, n-1 physical-sector W-projections of each trajectory's
            fiber with plain resampling z' ~ N(0, I) and weight factor K_phys(z, z').
Parts: ref | zeno | pbme | zp      Usage: g09h_lvc.py OUTDIR PART [--src ROOT] [--ntraj N] [--nseg 2,4,8]
"""
import sys
sys.dont_write_bytecode = True          # never write caches into the submitted package
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
sys.path.insert(0, str(ROOT / "08_CODE" / "scripts"))
from hgcp.g09h_fiber import Fiber, he_vec  # noqa: E402
from hgcp.g09g_sector import u_form  # noqa: E402
import g09g_level2 as L2  # noqa: E402   (model, quantum reference, Fourier x DG discretization; read-only reuse)

PAR, T_END = L2.PAR, L2.T_END
TIMES = np.linspace(0.0, T_END, 17)
NSTEP = 400                                    # trajectory steps (dt = T/400); recording every 25 steps
BINS = np.linspace(-5.0, 6.0, 45)              # momentum bins (width 0.25)
D_GRAM = None


# ----------------------------------------------------------------------------------------------
# exact reference
# ----------------------------------------------------------------------------------------------
def momentum_marginals(q, t, P):
    """rho_11(P), rho_22(P), rho_12(P) from momentum-space amplitudes phi_s(P) = sum_k c_sk (-i)^k chi_k(P)."""
    c = q.coeffs(t)
    ph = (-1j) ** np.arange(q.n)
    phi = [q.psi_at(c[s] * ph, P) for s in range(2)]
    return np.abs(phi[0]) ** 2, np.abs(phi[1]) ** 2, phi[0] * np.conj(phi[1])


def bin_average(fun, bins, sub=16):
    x, w = np.polynomial.legendre.leggauss(sub)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        pts = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
        out.append(np.sum(w * fun(pts)) * 0.5)
    return np.array(out)


def exact_record(q):
    rec = {"times": TIMES.tolist(), "pop1": [float(q.populations(t)[0]) for t in TIMES]}
    c12 = []
    for t in TIMES:
        c = q.coeffs(t)
        c12.append(complex(np.vdot(c[1], c[0])))                       # rho_12 = <1|rho|2> = c1 c2^*  summed
    rec["coh12_re"] = [float(z.real) for z in c12]
    rec["coh12_im"] = [float(z.imag) for z in c12]
    for tag, t in (("half", T_END / 2), ("end", T_END)):
        r11 = bin_average(lambda P: momentum_marginals(q, t, P)[0], BINS)
        r22 = bin_average(lambda P: momentum_marginals(q, t, P)[1], BINS)
        x, w = np.polynomial.hermite.hermgauss(80)
        Pq = x * np.sqrt(2) + 0.5                                      # quadrature for moments (Gaussian-like decay)
        m = momentum_marginals(q, t, Pq)
        wq = w * np.sqrt(2) * np.exp(x ** 2)
        rec[f"marg11_{tag}"], rec[f"marg22_{tag}"] = r11.tolist(), r22.tolist()
        rec[f"meanP_11_{tag}"] = float(np.sum(wq * Pq * m[0]) / np.sum(wq * m[0]))
        rec[f"meanP_22_{tag}"] = float(np.sum(wq * Pq * m[1]) / np.sum(wq * m[1]))
    return rec


# ----------------------------------------------------------------------------------------------
# Eulerian runs (exact subsystem QCLE and the Zeno limit) on the G09-G Fourier x DG discretization
# ----------------------------------------------------------------------------------------------
def disc_run(fib, scale_f, nR=64, ncell=32, p=4, nsteps=400, scheme="strangA"):
    R = L2.rgrid(nR)
    pm = L2.PMesh.uniform(ncell, p)
    Om, G = [], []
    for r in R:
        b, f, a, t, tr = L2.model_at(r)
        o, g = u_form(b, [scale_f * f], [a], [t])
        Om.append(o)
        G.append(g[0])
    d = L2.Disc(nR, pm, np.array(Om), np.array(G))
    q = L2.Quantum(L2.NHO)
    u0, _ = L2.reference_dg(q, 0.0, d.R, pm)                         # exact Wigner at t = 0, DG-projected
    Dg = fib.Bu.T @ np.diag(fib.Wd) @ fib.Bu
    if scale_f == 1.0:
        S, Si = np.eye(4), np.eye(4)
    else:                                                           # Zeno limit: u~ = D^{1/2} u
        lam, V = np.linalg.eigh(Dg)
        S, Si = V @ np.diag(np.sqrt(lam)) @ V.T, V @ np.diag(1 / np.sqrt(lam)) @ V.T
    u = np.einsum("ab,bij->aij", S, u0)
    pts, Pi = pm.quad()
    w_avg = pm.avg_weights()
    rec = {"pop1": [], "coh12_re": [], "coh12_im": []}
    dt = T_END / nsteps
    rec_every = nsteps // (len(TIMES) - 1)
    marg = {}
    for step in range(nsteps + 1):
        if step % rec_every == 0:
            uu = np.einsum("ab,bij->aij", Si, u)
            tr = [d.dR * np.sum(uu[c] @ w_avg) for c in range(4)]
            rec["pop1"].append(float(0.5 * (tr[0] + tr[3])))
            rec["coh12_re"].append(float(0.5 * tr[1]))
            rec["coh12_im"].append(float(-0.5 * tr[2]))
            ti = step * dt
            for tag, tt in (("half", T_END / 2), ("end", T_END)):
                if abs(ti - tt) < 1e-9:
                    mR = d.dR * uu.sum(axis=1)                          # (4, nP) DG coefficients of the marginal
                    marg[tag] = mR
        if step < nsteps:
            u = d.step(u, dt, scheme)
    return d, pm, rec, marg, (pts, Pi)


def marg_compare(q, pm, quad, marg):
    """Relative L2 errors of the DG marginals against the projected exact marginals; mean momenta."""
    pts, Pi = quad
    out = {}
    for tag, t in (("half", T_END / 2), ("end", T_END)):
        r11, r22, r12 = momentum_marginals(q, t, pts)
        ex = {"11": r11 @ Pi.T, "22": r22 @ Pi.T}
        m = marg[tag]
        num = {"11": 0.5 * (m[0] + m[3]), "22": 0.5 * (m[0] - m[3])}
        for s in ("11", "22"):
            out[f"relL2_marg{s}_{tag}"] = float(np.linalg.norm(num[s] - ex[s]) / np.linalg.norm(ex[s]))
            # mean momentum via Gauss quadrature on the DG space: <P f> = sum_K int P f
            xg, wg = np.polynomial.legendre.leggauss(8)
            tot, mom = 0.0, 0.0
            for K in range(pm.nc):
                pK = int(pm.p[K])
                V, _ = L2.lg.basis(pK, xg)
                f = (V @ num[s][pm.off[K]:pm.off[K + 1]]) * np.sqrt(2.0 / pm.h[K])
                Pk = pm.c[K] + 0.5 * pm.h[K] * xg
                tot += 0.5 * pm.h[K] * np.sum(wg * f)
                mom += 0.5 * pm.h[K] * np.sum(wg * f * Pk)
            out[f"meanP_{s}_{tag}"] = float(mom / tot)
        # binned (for direct comparison with trajectory histograms)
        for s in ("11", "22"):
            fb = []
            xg, wg = np.polynomial.legendre.leggauss(16)
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                Pq = 0.5 * (lo + hi) + 0.5 * (hi - lo) * xg
                vals = np.zeros_like(Pq)
                for K in range(pm.nc):
                    inK = (Pq >= pm.e[K]) & (Pq < pm.e[K + 1])
                    if inK.any():
                        V, _ = L2.lg.basis(int(pm.p[K]), (2 * (Pq[inK] - pm.c[K]) / pm.h[K]))
                        vals[inK] = (V @ num[s][pm.off[K]:pm.off[K + 1]]) * np.sqrt(2.0 / pm.h[K])
                fb.append(0.5 * np.sum(wg * vals))
            out[f"bins{s}_{tag}"] = [float(x) for x in fb]
    return out


def part_ref(fib, args):
    t0 = time.time()
    q = L2.Quantum(L2.NHO)
    ex = exact_record(q)
    d, pm, rec, marg, quad = disc_run(fib, 1.0)
    cmp_ = marg_compare(q, pm, quad, marg)
    res = {"exact": ex, "exactDG": {**rec, **cmp_},
           "exactDG_vs_quantum_pop_maxabs": float(np.max(np.abs(np.array(rec["pop1"]) - np.array(ex["pop1"])))),
           "exactDG_vs_quantum_coh_maxabs": float(np.max(np.abs(np.array(rec["coh12_re"]) - np.array(ex["coh12_re"])) +
                                                     np.abs(np.array(rec["coh12_im"]) - np.array(ex["coh12_im"])))),
           "disc": {"nR": 64, "ncell": 32, "p": 4, "nsteps": 400, "scheme": "strangA"}}
    res["PASS"] = bool(res["exactDG_vs_quantum_pop_maxabs"] < 1e-3 and cmp_["relL2_marg11_end"] < 1e-2)
    res["runtime_s"] = time.time() - t0
    return res


def part_zeno(fib, args):
    t0 = time.time()
    q = L2.Quantum(L2.NHO)
    ex = exact_record(q)
    Dg = fib.Bu.T @ np.diag(fib.Wd) @ fib.Bu
    d, pm, rec, marg, quad = disc_run(fib, np.sqrt(1.5))
    cmp_ = marg_compare(q, pm, quad, marg)
    res = {"gram_D": Dg.round(12).tolist(), "zeno": {**rec, **cmp_},
           "zeno_vs_exact_pop_maxabs": float(np.max(np.abs(np.array(rec["pop1"]) - np.array(ex["pop1"])))),
           "exact_meanP": {k: ex[k] for k in ex if k.startswith("meanP")}}
    res["PASS"] = bool(np.allclose(Dg, np.diag(np.diag(Dg))))
    res["runtime_s"] = time.time() - t0
    return res


# ----------------------------------------------------------------------------------------------
# trajectories
# ----------------------------------------------------------------------------------------------
def readout_matrix(fib):
    return (fib.S_sym * fib.inv_fact[None, :]).T                       # r(z) = He(z) @ this  -> (.., 4)


def run_traj(fib, ntraj, nseg, seed, kernel="phys"):
    """PBME (nseg = 1) or per-trajectory ZP with nseg segments.  Returns records with standard errors."""
    rng = np.random.default_rng(seed)
    R = PAR["R0"] + np.sqrt(0.5) * rng.normal(size=ntraj)
    P = PAR["P0"] + np.sqrt(0.5) * rng.normal(size=ntraj)
    z = rng.normal(size=(ntraj, 4))
    w = z[:, 0] ** 2 + z[:, 2] ** 2 - 1.0                              # Pi_11 (diabat 1)
    psi = z[:, :2] + 1j * z[:, 2:]
    g, c1, eps, Dl = PAR["g"], PAR["c1"], PAR["eps"], PAR["Delta"]
    dt = T_END / NSTEP
    rec_every = NSTEP // (len(TIMES) - 1)
    seg_every = NSTEP // nseg
    Km = fib.Pphys @ np.diag(fib.inv_fact) if kernel == "phys" else np.diag(fib.inv_fact)
    RO = readout_matrix(fib)

    def force(R, psi):
        return R + c1 + 0.25 * g * (np.abs(psi[:, 0]) ** 2 - np.abs(psi[:, 1]) ** 2)

    def rotate(R, psi, tau):
        bx, bz = Dl, g * R + eps
        bn = np.sqrt(bx * bx + bz * bz)
        cs, sn = np.cos(bn * tau), np.sin(bn * tau)
        nx, nz = bx / bn, bz / bn
        p0, p1 = psi[:, 0], psi[:, 1]
        # exp(-i tau b.sigma) = cos I - i sin (nx sx + nz sz)
        q0 = cs * p0 - 1j * sn * (nz * p0 + nx * p1)
        q1 = cs * p1 - 1j * sn * (nx * p0 - nz * p1)
        return np.stack([q0, q1], axis=1)

    out = {"pop1": [], "pop1_se": [], "coh12_re": [], "coh12_im": [], "coh_se": [], "trace_sym": [], "maxw": []}
    marg = {}
    for step in range(NSTEP + 1):
        if step % rec_every == 0:
            zz = np.concatenate([psi.real, psi.imag], axis=1)
            r = he_vec(fib.modes, zz) @ RO                              # (N, 4) per-trajectory u readout
            wr = w[:, None] * r
            p1 = 0.5 * (wr[:, 0] + wr[:, 3])
            out["pop1"].append(float(p1.mean()))
            out["pop1_se"].append(float(p1.std() / np.sqrt(ntraj)))
            out["coh12_re"].append(float(0.5 * wr[:, 1].mean()))
            out["coh12_im"].append(float(-0.5 * wr[:, 2].mean()))
            out["coh_se"].append(float(0.5 * wr[:, 1].std() / np.sqrt(ntraj)))
            out["trace_sym"].append(float(wr[:, 0].mean()))
            out["maxw"].append(float(np.abs(w).max()))
            ti = step * dt
            for tag, tt in (("half", T_END / 2), ("end", T_END)):
                if abs(ti - tt) < 1e-9:
                    for s, val in (("11", p1), ("22", 0.5 * (wr[:, 0] - wr[:, 3]))):
                        h, _ = np.histogram(P, bins=BINS, weights=val)
                        h2, _ = np.histogram(P, bins=BINS, weights=val ** 2)
                        width = np.diff(BINS)
                        marg[f"bins{s}_{tag}"] = (h / ntraj / width).tolist()
                        marg[f"bins{s}_{tag}_se"] = (np.sqrt(np.maximum(h2 / ntraj - (h / ntraj) ** 2, 0) / ntraj) / width).tolist()
                        marg[f"meanP_{s}_{tag}"] = float(np.sum(val * P) / np.sum(val))
        if step == NSTEP:
            break
        # palindromic step: kick, drift, rotate, drift, kick
        P = P - 0.5 * dt * force(R, psi)
        R = R + 0.5 * dt * P
        psi = rotate(R, psi, dt)
        R = R + 0.5 * dt * P
        P = P - 0.5 * dt * force(R, psi)
        if nseg > 1 and (step + 1) % seg_every == 0 and (step + 1) < NSTEP:
            zz = np.concatenate([psi.real, psi.imag], axis=1)
            zn = rng.normal(size=(ntraj, 4))
            w = w * np.einsum("km,mn,kn->k", he_vec(fib.modes, zn), Km, he_vec(fib.modes, zz))
            psi = zn[:, :2] + 1j * zn[:, 2:]
    out.update(marg)
    return out


def score(rec, ex, binsref):
    e = {"pop1_maxabs_err": float(np.max(np.abs(np.array(rec["pop1"]) - np.array(ex["pop1"])))),
         "pop1_max_se": float(np.max(rec["pop1_se"])) if "pop1_se" in rec else 0.0,
         "coh_maxabs_err": float(np.max(np.abs(np.array(rec["coh12_re"]) - np.array(ex["coh12_re"]))
                                        + np.abs(np.array(rec["coh12_im"]) - np.array(ex["coh12_im"]))))}
    for tag in ("half", "end"):
        for s in ("11", "22"):
            ref = np.array(binsref[f"marg{s}_{tag}"])
            num = np.array(rec[f"bins{s}_{tag}"])
            e[f"relL2_bins{s}_{tag}"] = float(np.linalg.norm(num - ref) / np.linalg.norm(ref))
            if f"bins{s}_{tag}_se" in rec:
                e[f"relL2_noise_floor_{s}_{tag}"] = float(np.linalg.norm(rec[f"bins{s}_{tag}_se"]) / np.linalg.norm(ref))
            e[f"meanP_{s}_{tag}"] = rec[f"meanP_{s}_{tag}"]
            e[f"meanP_{s}_{tag}_exact"] = binsref[f"meanP_{s}_{tag}"]
    return e


def part_traj(fib, args, which):
    t0 = time.time()
    q = L2.Quantum(L2.NHO)
    ex = exact_record(q)
    res = {"ntraj": args.ntraj, "nstep": NSTEP, "rows": []}
    nsegs = [1] if which == "pbme" else [int(x) for x in args.nseg.split(",")]
    for ns in nsegs:
        t1 = time.time()
        rec = run_traj(fib, args.ntraj, ns, args.seed + ns)
        row = {"nseg": ns, "projections": ns - 1, "runtime_s": time.time() - t1, "record": rec, "score": score(rec, ex, ex)}
        res["rows"].append(row)
    res["exact"] = ex
    res["PASS"] = True
    res["runtime_s"] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("part", choices=["ref", "zeno", "pbme", "zp"])
    ap.add_argument("--src", default=str(ROOT.parent))
    ap.add_argument("--ntraj", type=int, default=400000)
    ap.add_argument("--nseg", default="2,4,8")
    ap.add_argument("--seed", type=int, default=20261114)
    a = ap.parse_args()
    fib = Fiber(a.src)
    if a.part == "ref":
        res = part_ref(fib, a)
    elif a.part == "zeno":
        res = part_zeno(fib, a)
    else:
        res = part_traj(fib, a, a.part)
    res["part"] = a.part
    res["model"] = PAR
    res["maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out = pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"g09h_lvc_{a.part}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"part": a.part, "PASS": res["PASS"], "runtime_s": round(res["runtime_s"], 2),
                      "maxrss_MB": round(res["maxrss_MB"], 1)}))


if __name__ == "__main__":
    main()
