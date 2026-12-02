#!/usr/bin/env python3
"""G09-H Level I: frozen-position two-dimensional model with exact Fourier solution.

Frozen bath point of a two-mode conical-intersection Hamiltonian h = kappa x sz + lambda y sx (+ tilt) at (x0, y0):
  b = (lambda y0, 0, kappa x0),  f_1 = (0, 0, kappa),  f_2 = (lambda, 0, 0)  [noncommuting],  t_j = tilt_j,  a_j = 0.
Commuting control: f_2 = (0, 0, lambda).  Initial state: diabat 1 times an isotropic momentum Gaussian of width eps.
Exact (subsystem QCLE = MQCLE on the physical sector):  u(k,t) = exp(t (Omega + i sum_j k_j G_j)) u(k,0).
PBME (traceless) exactly, without sampling:              c(k,t) = M(k,t) c(k,0)       (closed-form Gaussian/Wick).
Zeno-projected PBME (ZP_n, W-projection onto V_2):       c(k,t) = M(k,t/n)^n c(k,0).
ZP_n with the nilpotent in-sector correction (ZPC_n):    c(k,t) = [M(k,t/n)(I - i (t/n) k.U)]^n c(k,0).
Physical-sector projection variant (ZPphys_n):           c(k,t) = M (P_phys M)^(n-1) c(k,0).
Parts:
  valid    : Wick M vs Hermite-truncated exponential; M(0,t) = exp(t R_H); 11-mode exact lift vs u-form;
             ZPC_n -> exact and ZP_n -> Zeno limit with observed rates.
  zeno     : momentum-resolved accuracy (relative L2 over the P grid) of PBME, ZP_n, ZPC_n, Zeno limit, both readouts,
             noncommuting and commuting cases, two widths; state-resolved first moments.
  obstruct : L1 norm and negative mass of the exact populations vs eps (noncommuting vs commuting) and of PBME.
  mc       : per-trajectory stochastic ZP (plain resampling): unbiasedness against the deterministic product and the
             growth of the estimator variance with the number of projections.
  dyson    : systematic correction expansion (Dyson orders in C around PBME) at single wavevectors: orders needed vs
             eta_k = |k||f|t on a truncated V_K (PBME truncation checked against the closed-form M).
Usage: g09h_frozen.py OUTDIR PART [--src SUBMITTED_ROOT]
"""
import sys
sys.dont_write_bytecode = True          # never write caches into the submitted package
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
from hgcp.g09h_fiber import (Fiber, drift_K, fft_grid, he_vec, ladders, real_form_vec, s_integrals,  # noqa: E402
                             to_P, u_propagate)
from hgcp.g09g_sector import u_form  # noqa: E402

KAP, LAM, X0, Y0 = 0.6, 0.4, 0.3, -0.2
TILT = (0.10, 0.05)
T_END = 6.0
U0 = np.array([1.0, 0.0, 0.0, 1.0])            # diabat 1: rho_W = (u0 I + u.sigma)/2


def model(kind):
    b = np.array([LAM * Y0, 0.0, KAP * X0])
    f1 = np.array([0.0, 0.0, KAP])
    f2 = np.array([LAM, 0.0, 0.0]) if kind == "noncommuting" else np.array([0.0, 0.0, LAM])
    return b, [f1, f2], [0.0, 0.0], list(TILT)


class Case:
    def __init__(self, fib, kind):
        self.fib, self.kind = fib, kind
        self.b, self.f, self.a, self.t = model(kind)
        self.Om, self.Gu = u_form(self.b, self.f, self.a, self.t)
        self.RH, self.GH, self.GA, self.U = fib.ops(self.b, self.f, self.a, self.t, "traceless")
        self.K = drift_K(self.b)
        self.D = [real_form_vec(f) for f in self.f]
        self.s = [a + t for a, t in zip(self.a, self.t)]
        self.c0 = fib.Bu @ U0

    def M(self, kv, tau):
        return self.fib.wick_M(kv, tau, self.K, self.D, self.s)

    def apply(self, kv, tau, c, n, mode="ZP", chunk=8192):
        """Chunked application of the n-step products without storing M for all k:
        mode ZP: M^n c;  ZPC: [M (I - i tau k.U)]^n c;  ZPphys: M (Pphys M)^(n-1) c."""
        out = np.empty(c.shape, complex)
        for c0 in range(0, kv.shape[0], chunk):
            kk = kv[c0:c0 + chunk]
            Mk = self.M(kk, tau)
            if mode == "ZPC":
                Mk = np.einsum("kab,kbc->kac", Mk, np.eye(11)[None] - 1j * tau * np.einsum("kj,jab->kab", kk, self.U))
            x = c[c0:c0 + chunk].copy()
            if mode == "ZPphys":
                x = np.einsum("kab,kb->ka", Mk, x)
                Mk = np.einsum("kab,bc->kac", Mk, self.fib.Pphys)
                n_rep = n - 1
            else:
                n_rep = n
            for _ in range(n_rep):
                x = np.einsum("kab,kb->ka", Mk, x)
            out[c0:c0 + chunk] = x
        return out

    def lift(self, kv, t, gens):
        """exp(t (R + i k.G)) on V_2 for a list of 11x11 force generators (dense, batched expm via eig)."""
        X = self.RH[None] + 1j * np.einsum("kj,jab->kab", kv, np.asarray(gens))
        lam, V = np.linalg.eig(X)
        return np.einsum("kab,kb,kbc->kac", V, np.exp(t * lam), np.linalg.inv(V))


def grid2(N, L):
    P, k, dP = fft_grid(N, L)
    k1, k2 = np.meshgrid(k, k, indexing="ij")
    return P, k, dP, np.stack([k1.ravel(), k2.ravel()], axis=1)


def rho_from_u(u):
    """u (..., 4) -> rho_11, rho_22, rho_12 (complex for the coherence)."""
    return 0.5 * (u[..., 0] + u[..., 3]), 0.5 * (u[..., 0] - u[..., 3]), 0.5 * (u[..., 1] - 1j * u[..., 2])


def field_P(uhat, N, k, L, dP):
    """(N*N, 4) Fourier u -> (4, N, N) real fields on the P grid."""
    out = []
    for comp in range(4):
        f = to_P(uhat[:, comp].reshape(N, N), k, k, L, dP)
        out.append(f.real)
    return np.array(out)


def relL2(a, b):
    return float(np.sqrt(np.sum(np.abs(a - b) ** 2)) / max(np.sqrt(np.sum(np.abs(b) ** 2)), 1e-300))


def mat_power_apply(Mk, c, n):
    """(M^n) c for batched M (nk, 11, 11) and c (nk, 11)."""
    out = c.copy()
    for _ in range(n):
        out = np.einsum("kab,kb->ka", Mk, out)
    return out


# ----------------------------------------------------------------------------------------------
def part_valid(fib):
    from mqcle.hermite.operator import active_modes
    res = {}
    for kind in ("noncommuting", "commuting"):
        cs = Case(fib, kind)
        rec = {}
        # (i) M(0,t) = exp(t R_H)
        M0 = cs.M(np.zeros((1, 2)), 1.7)[0]
        rec["M0_vs_expm_RH"] = float(np.abs(M0 - expm(1.7 * cs.RH)).max())
        # (ii) Wick vs Hermite truncation on V_K even, K = 10, small k tau (sparse ladder algebra, independent of Wick)
        import scipy.sparse as sp
        Kt = 10
        allm = active_modes(2, Kt + 2)
        idx = {m: i for i, m in enumerate(allm)}
        nm = len(allm)
        ups, dns = [], []
        for a_ in range(4):
            ru, cu, vu, rd, cd, vd = [], [], [], [], [], []
            for j, n in enumerate(allm):
                m = list(n); m[a_] += 1
                i = idx.get(tuple(m))
                if i is not None:
                    ru.append(i); cu.append(j); vu.append(1.0)
                if n[a_] > 0:
                    m = list(n); m[a_] -= 1
                    rd.append(idx[tuple(m)]); cd.append(j); vd.append(float(n[a_]))
            ups.append(sp.csr_matrix((vu, (ru, cu)), shape=(nm, nm)))
            dns.append(sp.csr_matrix((vd, (rd, cd)), shape=(nm, nm)))
        mult = [u_ + d_ for u_, d_ in zip(ups, dns)]
        modes = active_modes(2, Kt, "even")
        ev = np.array([idx[m] for m in modes])
        Rk = sum(-cs.K[i_, j_] * (ups[j_] @ dns[i_]) for i_ in range(4) for j_ in range(4))
        Rk = Rk.toarray()[np.ix_(ev, ev)]
        GAk = []
        for D, s_ in zip(cs.D, cs.s):
            zz = sum(D[a_, b_] * (mult[a_] @ mult[b_]) for a_ in range(4) for b_ in range(4)).toarray()[np.ix_(ev, ev)]
            GAk.append(s_ * np.eye(len(modes)) + 0.25 * (zz - np.trace(D) * np.eye(len(modes))))
        sel = [modes.index(m) for m in fib.modes]
        rec["rotation_sparse_vs_RH"] = float(np.abs(Rk[np.ix_(sel, sel)] - cs.RH).max())
        errs = []
        for kv, tau in (((0.3, -0.2), 0.5), ((0.8, 0.5), 0.4), ((-1.2, 0.7), 0.25)):
            Mw = cs.M(np.array([kv]), tau)[0]
            Mt = expm(tau * (Rk + 1j * (kv[0] * GAk[0] + kv[1] * GAk[1])))[np.ix_(sel, sel)]
            errs.append(float(np.abs(Mw - Mt).max() / np.abs(Mw).max()))
        rec["wick_vs_hermite_K10_relmax"] = errs
        # (iii) exact 11-mode lift vs u-form on the physical sector
        kv = np.array([[0.7, -0.4], [1.5, 0.9]])
        Lk = cs.lift(kv, 2.3, cs.GH)
        uu = u_propagate(kv, 2.3, cs.Om, cs.Gu, np.tile(U0, (2, 1)).astype(complex))
        rec["lift_vs_uform"] = float(np.abs(np.einsum("kab,b->ka", Lk, cs.c0) - uu @ fib.Bu.T).max())
        # (iv) Zeno convergence at sample wavevectors: ZPC_n -> exact, ZP_n -> Zeno limit
        kv = np.array([[0.5, 0.0], [0.0, 0.8], [1.0, -1.0], [2.0, 1.5]])
        ex = np.einsum("kab,b->ka", cs.lift(kv, T_END, cs.GH), cs.c0)
        zl = np.einsum("kab,b->ka", cs.lift(kv, T_END, cs.GA), cs.c0)
        conv = []
        for n in (8, 16, 32, 64, 128, 256, 512, 1024):
            tau = T_END / n
            Mk = cs.M(kv, tau)
            corr = np.eye(11)[None] - 1j * tau * np.einsum("kj,jab->kab", kv, cs.U)
            zp = mat_power_apply(Mk, np.tile(cs.c0, (len(kv), 1)).astype(complex), n)
            zpc = mat_power_apply(np.einsum("kab,kbc->kac", Mk, corr), np.tile(cs.c0, (len(kv), 1)).astype(complex), n)
            conv.append({"n": n, "ZP_vs_zeno_limit": float(np.abs(zp - zl).max()),
                         "ZPC_vs_exact": float(np.abs(zpc - ex).max()), "ZP_vs_exact": float(np.abs(zp - ex).max())})
        for key in ("ZP_vs_zeno_limit", "ZPC_vs_exact"):
            e = [c[key] for c in conv]
            rec[key + "_orders"] = [float(np.log2(e[i] / e[i + 1])) for i in range(len(e) - 1)]
        rec["zeno_convergence"] = conv
        rec["PBME_vs_exact_sample"] = float(np.abs(np.einsum("kab,b->ka", cs.M(kv, T_END), cs.c0) - ex).max())
        res[kind] = rec
    ok = all(r["M0_vs_expm_RH"] < 1e-12 and max(r["wick_vs_hermite_K10_relmax"]) < 1e-8 and r["rotation_sparse_vs_RH"] < 1e-12 and r["lift_vs_uform"] < 1e-11
             and all(a_["ZPC_vs_exact"] > b_["ZPC_vs_exact"] for a_, b_ in zip(r["zeno_convergence"][2:], r["zeno_convergence"][3:]))
             and all(a_["ZP_vs_zeno_limit"] > b_["ZP_vs_zeno_limit"] for a_, b_ in zip(r["zeno_convergence"][2:], r["zeno_convergence"][3:]))
             and 0.8 < r["ZPC_vs_exact_orders"][-1] < 1.2 and 0.8 < r["ZP_vs_zeno_limit_orders"][-1] < 1.2
             for r in res.values())
    res["PASS"] = bool(ok)
    return res


# ----------------------------------------------------------------------------------------------
def part_zeno(fib, kinds=("noncommuting", "commuting"), eps_list=(0.5, 0.25), N=160, L=7.0,
              ns=(1, 2, 4, 8, 16, 32, 64, 128, 256)):
    res = {"eps": list(eps_list), "N": N, "L": L, "T": T_END, "cases": {}}
    P, k, dP, kv = grid2(N, L)
    res["P_grid"] = P.tolist()
    Pm1, Pm2 = np.meshgrid(P, P, indexing="ij")
    for kind in kinds:
        cs = Case(fib, kind)
        per_eps = []
        for eps in eps_list:
            ghat = np.exp(-0.5 * eps ** 2 * np.sum(kv ** 2, axis=1))
            uex = u_propagate(kv, T_END, cs.Om, cs.Gu, ghat[:, None] * U0[None, :].astype(complex))
            ex = field_P(uex, N, k, L, dP)
            r_ex = rho_from_u(np.moveaxis(ex, 0, -1))
            c0 = ghat[:, None] * cs.c0[None, :].astype(complex)
            out = {"eps": eps, "eta_max": float(max(np.linalg.norm(f) for f in cs.f) * T_END / eps),
                   "mass_exact": [float(np.sum(r_ex[0]) * dP * dP), float(np.sum(r_ex[1]) * dP * dP)],
                   "methods": {}}
            snaps = {}

            def score(name, c):
                rec = {}
                for ro, fn in (("sym", fib.read_sym), ("W", fib.read_W)):
                    u = field_P(fn(c), N, k, L, dP)
                    r = rho_from_u(np.moveaxis(u, 0, -1))
                    m11, m22 = (float(np.sum(x) * dP * dP) for x in r[:2])
                    mom = lambda x, ex_: float(np.sum(Pm1 * x) / max(abs(np.sum(x)), 1e-300))
                    if ro == "sym" and name in ("PBME", "zeno_limit", "ZPC_256", "ZP_16"):
                        snaps[name] = np.stack([r[0], r[1]]).astype(np.float32)
                    rec[ro] = {"relL2_rho11": relL2(r[0], r_ex[0]), "relL2_rho22": relL2(r[1], r_ex[1]),
                               "relL2_rho12": relL2(r[2], r_ex[2]), "pop11": m11, "pop22": m22,
                               "meanP1_rho11": mom(r[0], None),
                               "meanP1_rho11_exact": float(np.sum(Pm1 * r_ex[0]) / np.sum(r_ex[0]))}
                # Hermite-sector diagnostics: W-norm share outside the physical sector
                cP = fib.Pphys @ c.T
                res_w = np.sqrt(np.sum(fib.Wd[:, None] * np.abs(c.T - cP) ** 2)) / np.sqrt(np.sum(fib.Wd[:, None] * np.abs(c.T) ** 2))
                rec["eps_phys_W"] = float(res_w)
                out["methods"][name] = rec
            score("exact_lift", np.einsum("kab,kb->ka", cs.lift(kv, T_END, cs.GH), c0))
            score("zeno_limit", np.einsum("kab,kb->ka", cs.lift(kv, T_END, cs.GA), c0))
            for n in ns:
                tau = T_END / n
                score(f"ZP_{n}" if n > 1 else "PBME", cs.apply(kv, tau, c0, n, "ZP"))
                if n > 1:
                    score(f"ZPC_{n}", cs.apply(kv, tau, c0, n, "ZPC"))
                    score(f"ZPphys_{n}", cs.apply(kv, tau, c0, n, "ZPphys"))
            snaps["exact"] = np.stack([r_ex[0], r_ex[1]]).astype(np.float32)
            res.setdefault("_snaps", {})[f"{kind}_eps{eps:g}"] = snaps
            per_eps.append(out)
        res["cases"][kind] = per_eps
    res["PASS"] = bool(all(e["methods"]["exact_lift"]["sym"]["relL2_rho11"] < 1e-10
                           and e["methods"]["ZPC_256"]["sym"]["relL2_rho11"] < e["methods"]["ZPC_16"]["sym"]["relL2_rho11"]
                           for c in res["cases"].values() for e in c))
    return res


# ----------------------------------------------------------------------------------------------
def part_obstruct(fib, kinds=("noncommuting", "commuting"), eps_list=(1.0, 0.5, 0.25, 0.125, 0.0625), t=T_END):
    res = {"t": t, "rows": []}
    for kind in kinds:
        cs = Case(fib, kind)
        for eps in eps_list:
            reach = max(KAP, LAM) * t + 0.3 * t + 6 * eps + 0.5
            L = float(np.ceil(reach))
            N = int(2 ** np.ceil(np.log2(2 * L / (eps / 4))))
            N = max(N, 128)
            P, k, dP, kv = grid2(N, L)
            ghat = np.exp(-0.5 * eps ** 2 * np.sum(kv ** 2, axis=1))
            uex = u_propagate(kv, t, cs.Om, cs.Gu, ghat[:, None] * U0[None, :].astype(complex))
            r = rho_from_u(np.moveaxis(field_P(uex, N, k, L, dP), 0, -1))
            row = {"kind": kind, "eps": eps, "N": N, "L": L,
                   "L1_rho11": float(np.sum(np.abs(r[0])) * dP * dP), "L1_rho22": float(np.sum(np.abs(r[1])) * dP * dP),
                   "neg_rho11": float(np.sum(np.maximum(-r[0], 0)) * dP * dP),
                   "neg_rho22": float(np.sum(np.maximum(-r[1], 0)) * dP * dP),
                   "pop11": float(np.sum(r[0]) * dP * dP), "pop22": float(np.sum(r[1]) * dP * dP),
                   "edge_mass": float((np.abs(r[0][[0, -1], :]).sum() + np.abs(r[0][:, [0, -1]]).sum()) * dP * dP)}
            if N <= 1024:                                         # PBME (exact, closed form), chunked
                c = cs.apply(kv, t, ghat[:, None] * cs.c0[None, :].astype(complex), 1, "ZP")
                rp = rho_from_u(np.moveaxis(field_P(fib.read_sym(c), N, k, L, dP), 0, -1))
                row.update({"PBME_L1_rho11": float(np.sum(np.abs(rp[0])) * dP * dP),
                            "PBME_L1_rho22": float(np.sum(np.abs(rp[1])) * dP * dP),
                            "PBME_neg_rho22": float(np.sum(np.maximum(-rp[1], 0)) * dP * dP),
                            "PBME_relL2_rho22": relL2(rp[1], r[1]), "PBME_relL2_rho11": relL2(rp[0], r[0])})
            res["rows"].append(row)
    # fitted exponent of L1(rho22) vs 1/eps on the three smallest widths
    for kind in kinds:
        rows = [r for r in res["rows"] if r["kind"] == kind]
        x = np.log([1 / r["eps"] for r in rows[-3:]])
        y = np.log([r["L1_rho22"] + r["L1_rho11"] for r in rows[-3:]])
        res[f"slope_L1_{kind}"] = float(np.polyfit(x, y, 1)[0])
    ok = True
    if "noncommuting" in kinds:
        ok = ok and res["slope_L1_noncommuting"] > 0.3
    if "commuting" in kinds:
        ok = ok and abs(res["slope_L1_commuting"]) < 0.1
    res["PASS"] = bool(ok)
    return res


# ----------------------------------------------------------------------------------------------
def part_mc(fib, ntraj=200000, t=2.0, eps=0.5, ns=(1, 2, 4, 8, 12), seed=20261114, kstar=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))):
    """Plain-resampling per-trajectory ZP (V_2 even and physical kernels): unbiasedness and variance growth."""
    rng = np.random.default_rng(seed)
    cs = Case(fib, "noncommuting")
    kstar = np.array(kstar)
    O1 = np.zeros(fib.M)
    O1[fib.modes.index((2, 0, 0, 0))], O1[fib.modes.index((0, 0, 2, 0))] = 0.25, 0.25     # symbol of |1><1|
    pair_O1 = O1 * fib.Wd                                                                    # <O1, q> = sum O1_n n! c_n
    res = {"ntraj": ntraj, "t": t, "eps": eps, "kstar": kstar.tolist(), "rows": []}
    kern = {"V2": np.diag(fib.inv_fact), "phys": fib.Pphys @ np.diag(fib.inv_fact)}
    for kname, Km in kern.items():
        for n in ns:
            tau = t / n
            S = [s_integrals(cs.K, D, tau)[0] for D in cs.D]
            Utau = expm(cs.K * tau)
            z = rng.normal(size=(ntraj, 4))
            Pn = eps * rng.normal(size=(ntraj, 2))
            w = z[:, 0] ** 2 + z[:, 2] ** 2 - 1.0
            t0 = time.time()
            for step in range(n):
                Q = np.stack([tau * s + 0.25 * np.einsum("ka,ab,kb->k", z, Sj, z) for s, Sj in zip(cs.s, S)], axis=1)
                Pn = Pn - Q
                z = z @ Utau.T
                if step < n - 1:
                    zn = rng.normal(size=(ntraj, 4))
                    w = w * np.einsum("km,mn,kn->k", he_vec(fib.modes, zn), Km, he_vec(fib.modes, z))
                    z = zn
            Ofin = he_vec(fib.modes, z) @ O1                         # symbol of population 1 at the end
            est = []
            for ks in kstar:
                contrib = w * Ofin * np.exp(-1j * (Pn @ ks))
                mean = contrib.mean()
                se = contrib.std() / np.sqrt(ntraj)
                # deterministic Zeno product at this k
                Mk = cs.M(ks[None], tau)[0]
                ghat = np.exp(-0.5 * eps ** 2 * ks @ ks)
                c = Mk @ (ghat * cs.c0)
                for _ in range(n - 1):
                    c = Mk @ (c if kname == "V2" else fib.Pphys @ c)
                det = pair_O1 @ c
                est.append({"k": ks.tolist(), "mc": [float(mean.real), float(mean.imag)], "se": float(se),
                            "det": [float(det.real), float(det.imag)], "z_score": float(abs(mean - det) / max(se, 1e-300)),
                            "second_moment": float(np.mean(np.abs(contrib) ** 2))})
            res["rows"].append({"kernel": kname, "n": n, "projections": n - 1, "est": est,
                                "max_abs_weight": float(np.abs(w).max()), "runtime_s": time.time() - t0})
    for kname in kern:
        rows = [r for r in res["rows"] if r["kernel"] == kname]
        x = np.array([r["projections"] for r in rows], float)
        y = np.log([r["est"][0]["second_moment"] for r in rows])
        res[f"growth_per_projection_{kname}"] = float(np.exp(np.polyfit(x, y, 1)[0]))
    res["max_z_score"] = float(max(e["z_score"] for r in res["rows"] for e in r["est"]))
    res["PASS"] = bool(res["max_z_score"] < 4.5)
    return res


# ----------------------------------------------------------------------------------------------
def part_dyson(fib, Kt=14, mmax=40, etas=(0.5, 1.0, 2.0, 3.0, 4.0), t=T_END):
    """Systematic correction expansion: Dyson partial sums of e^{tL} around e^{tA} in powers of C = -U d_P at
    single wavevectors (frozen R, noncommuting case), on V_K even (sparse ladder algebra).  The exact L is closed
    on V_K; PBME truncation is checked against the closed-form Wick M(k,t).  Returns the order m needed for a given
    accuracy of the physical (symbol) readout as a function of eta_k = |k| |f| t."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import expm_multiply
    from mqcle.hermite.operator import active_modes
    cs = Case(fib, "noncommuting")
    allm = active_modes(2, Kt + 2)
    idx = {m: i for i, m in enumerate(allm)}
    nm = len(allm)
    ups, dns = [], []
    for a_ in range(4):
        ru, cu, vu, rd, cd, vd = [], [], [], [], [], []
        for j, n in enumerate(allm):
            m = list(n); m[a_] += 1
            i = idx.get(tuple(m))
            if i is not None:
                ru.append(i); cu.append(j); vu.append(1.0)
            if n[a_] > 0:
                m = list(n); m[a_] -= 1
                rd.append(idx[tuple(m)]); cd.append(j); vd.append(float(n[a_]))
        ups.append(sp.csr_matrix((vu, (ru, cu)), shape=(nm, nm)))
        dns.append(sp.csr_matrix((vd, (rd, cd)), shape=(nm, nm)))
    modes = active_modes(2, Kt, "even")
    ev = np.array([idx[m] for m in modes])
    restrict = lambda X: sp.csr_matrix(X[ev][:, ev])
    Rk = restrict(sum(-cs.K[i_, j_] * (ups[j_] @ dns[i_]) for i_ in range(4) for j_ in range(4)))
    GA, UU = [], []
    for D, s_ in zip(cs.D, cs.s):
        zz = sum(D[a_, b_] * ((ups[a_] + dns[a_]) @ (ups[b_] + dns[b_])) for a_ in range(4) for b_ in range(4))
        GA.append(restrict(s_ * sp.identity(nm) + 0.25 * (zz - np.trace(D) * sp.identity(nm))))
        UU.append(restrict(0.25 * sum(D[a_, b_] * (ups[a_] @ ups[b_]) for a_ in range(4) for b_ in range(4))))
    sel = np.array([modes.index(m) for m in fib.modes])
    M = len(modes)
    c0 = np.zeros(M, complex)
    c0[sel] = cs.c0
    fnorm = float(np.sqrt(KAP ** 2 + LAM ** 2))
    direction = np.array([KAP, LAM]) / fnorm
    rows = []
    for eta in etas:
        kv = direction * eta / (fnorm * t)
        A_ = (Rk + 1j * (kv[0] * GA[0] + kv[1] * GA[1])).tocsr()
        C_ = (-1j * (kv[0] * UU[0] + kv[1] * UU[1])).tocsr()
        L_ = (A_ + C_).tocsr()
        ex = expm_multiply(L_ * t, c0)
        pb = expm_multiply(A_ * t, c0)
        Mw = cs.M(kv[None], t)[0]
        trunc = float(np.abs(pb[sel] - Mw @ cs.c0).max())
        # augmented block-bidiagonal system for Dyson orders 0..mmax
        blocks = [[None] * (mmax + 1) for _ in range(mmax + 1)]
        for j in range(mmax + 1):
            blocks[j][j] = A_
            if j > 0:
                blocks[j][j - 1] = C_
        Big = sp.bmat(blocks, format="csr")
        y0 = np.zeros((mmax + 1) * M, complex)
        y0[:M] = c0
        Y = expm_multiply(Big * t, y0).reshape(mmax + 1, M)
        ex_u = fib.read_sym(ex[sel])
        nrm = float(np.linalg.norm(ex_u))
        partial, terms = [], []
        acc = np.zeros(M, complex)
        for j in range(mmax + 1):
            acc = acc + Y[j]
            partial.append(float(np.linalg.norm(fib.read_sym(acc[sel]) - ex_u) / nrm))
            terms.append(float(np.linalg.norm(fib.read_sym(Y[j][sel])) / nrm))
        need = {str(tol): next((j for j, e in enumerate(partial) if e < tol), None) for tol in (1e-1, 1e-2, 1e-3)}
        rows.append({"eta_k": eta, "k": kv.tolist(), "PBME_trunc_check": trunc,
                     "closure_leak_exact": float(np.abs(ex[np.array([sum(n) for n in modes]) > 2]).max()),
                     "PBME_relerr": partial[0], "partial_relerr": partial, "term_norm": terms, "orders_needed": need,
                     "max_term": float(max(terms)), "argmax_term": int(np.argmax(terms))})
    res = {"K": Kt, "modes": M, "mmax": mmax, "t": t, "rows": rows}
    # the exact L is closed on V_K, so the Dyson partial sums converge to the exact fiber solution for every eta; only the
    # order-0 (PBME) term carries a V_K truncation error, which is required to be negligible for eta <= 2 and is reported
    res["PASS"] = bool(all(r["closure_leak_exact"] < 1e-10 and r["partial_relerr"][-1] < 1e-6 for r in rows)
                       and all(r["PBME_trunc_check"] < 1e-4 for r in rows if r["eta_k"] <= 2.0)
                       and all(r["PBME_trunc_check"] < 5e-2 for r in rows))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("part", choices=["valid", "zeno", "obstruct", "mc", "dyson"])
    ap.add_argument("--src", default=str(ROOT.parent))
    ap.add_argument("--kind", choices=["noncommuting", "commuting", "both"], default="both")
    ap.add_argument("--eps", type=float, default=None, help="zeno part: a single momentum width")
    a = ap.parse_args()
    t0 = time.time()
    fib = Fiber(a.src)
    kinds = ("noncommuting", "commuting") if a.kind == "both" else (a.kind,)
    if a.part == "zeno":
        res = part_zeno(fib, kinds=kinds, eps_list=(0.5, 0.25) if a.eps is None else (a.eps,))
    elif a.part == "obstruct":
        res = part_obstruct(fib, kinds=kinds)
    else:
        res = {"valid": part_valid, "mc": part_mc, "dyson": part_dyson}[a.part](fib)
    res["part"] = a.part
    res["kind_arg"] = a.kind
    res["model"] = {"kappa": KAP, "lambda": LAM, "x0": X0, "y0": Y0, "tilt": TILT, "T": T_END, "u0": U0.tolist()}
    res["runtime_s"] = time.time() - t0
    res["maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out = pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.part if a.kind == "both" else f"{a.part}_{a.kind}"
    if a.eps is not None:
        tag += f"_eps{a.eps:g}"
    snaps = res.pop("_snaps", None)
    if snaps:
        flat = {f"{case}__{meth}": arr for case, d_ in snaps.items() for meth, arr in d_.items()}
        np.savez_compressed(pathlib.Path(a.outdir) / f"g09h_frozen_{tag}_maps.npz", P=np.asarray(res.get("P_grid", [])), **flat)
    (out / f"g09h_frozen_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"part": a.part, "PASS": res["PASS"], "runtime_s": round(res["runtime_s"], 2),
                      "maxrss_MB": round(res["maxrss_MB"], 1)}))


if __name__ == "__main__":
    main()
