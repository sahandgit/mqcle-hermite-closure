#!/usr/bin/env python3
"""G09-G Level I: frozen bath position, two momentum dimensions, rotation + combined force.

Discretization: the G09-F standalone rectangle DG (central flux, periodic torus [-6, 6)^2, orthonormal Legendre,
mortars for hanging faces) with the G06 Chebyshev-Bessel propagator.  The same scalar matrices S_x, S_y act on
every component, so the 11-mode Hermite operator is L_H = sum_j G_H,j (x) S_j + R_H (x) I and the physical operator
L_u = sum_j G_j (x) S_j + Omega (x) I.  Exact reference: the trigonometric interpolant of the initial data evolved
mode by mode with exp(tau (Omega + i sum_j k_j G_j)) (4x4, eigh) and projected in closed form onto the DG space.

Cases at a frozen bath point (h = tr I + b.sigma, d_j h = t_j I + f_j.sigma, d_j V_b = a_j):
  commuting     b || f_x || f_y            ([G_x, G_y] = 0, [Omega, G_j] = 0)
  noncommuting  2-D conical intersection h = kappa x sz + lambda y sx at (0.3, -0.2), harmonic V_b, plus a tilt
                in the trace part ([G_x, G_y] != 0, [Omega, G_j] != 0)
Parts:
  equiv     11 vs 4 vs exact on a uniform and on a locally refined anisotropic mesh, both trace conventions;
            norms (Euclidean u, G and W of c), trace, physical residuals, cost; Arnoldi with two inner products.
  conv      h- and p-convergence of the physical solver against the exact reference (11-mode spot checks).
  nonphys   V_2 data with vacuum and two-coherence components: block-wise G-norm conservation, W-norm transient,
            readouts D_G and D_W, dependence on the trace convention.
  transfer  common isometric injection / L2 coarsening, projection-loss ledger; counterexamples: componentwise
            coarsening, componentwise limiter, force split into order-preserving and lowering parts; direction
            splitting (in-sector, splitting error); refinement-indicator metrics.
Usage: g09g_level1.py OUTDIR PART [--src SUBMITTED_ROOT]
"""
import sys
sys.dont_write_bytecode = True          # never write caches into the submitted package
import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
from hgcp.chebyshev import cheb_expm_skew, choose_degree  # noqa: E402
from hgcp.g09f_aniso import AMesh, assemble, injection, lam_cert, project_trig, sigma_cert  # noqa: E402
from hgcp.g09f_finite import cheb_dense  # noqa: E402
from hgcp.g09g_sector import Sector, skew_exp_batched, u_form  # noqa: E402

L_BOX, X0, NF, TAU, CHEB_TOL = 12.0, -6.0, 64, 0.6, 1e-13

CASES = {
    "commuting": dict(b=(0.0, 0.0, 0.4), F=[(0.0, 0.0, 1.0), (0.0, 0.0, 0.6)], a=(0.3, 0.2), t=(0.1, -0.05), tr=0.25),
    "noncommuting": dict(b=(0.8 * -0.2, 0.0, 1.0 * 0.3), F=[(0.0, 0.0, 1.0), (0.8, 0.0, 0.0)], a=(0.3, -0.2),
                         t=(0.15, -0.1), tr=0.2),
}


def gauss2(P1, P2, c, s):
    return np.exp(-((P1 - c[0]) ** 2 + (P2 - c[1]) ** 2) / (2 * s * s))


def initial_u():
    xs = X0 + (L_BOX / NF) * np.arange(NF)
    P1, P2 = np.meshgrid(xs, xs, indexing="ij")
    g1, g2 = gauss2(P1, P2, (-0.6, 0.4), 0.9), gauss2(P1, P2, (0.8, -0.5), 0.7)
    u = np.stack([g1 + 0.5 * g2, 0.3 * gauss2(P1, P2, (0.2, 0.1), 0.8), -0.25 * gauss2(P1, P2, (-0.3, -0.4), 0.75),
                  0.6 * g1 - 0.2 * g2])
    return u, P1, P2


def extra_fields(P1, P2):
    v = gauss2(P1, P2, (0.5, 0.5), 0.8)
    w = [gauss2(P1, P2, (-0.5 + 0.2 * k, 0.3 - 0.1 * k), 0.75 + 0.02 * k) for k in range(6)]
    return v, w


def fft2c(U):
    return np.fft.fft2(U, axes=(-2, -1))


def exact_hat(Uhat, Om, Gs, tau):
    k = 2 * np.pi * np.fft.fftfreq(NF, d=L_BOX / NF)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    Hh = -1j * Om[None, None] + KX[..., None, None] * Gs[0][None, None] + KY[..., None, None] * Gs[1][None, None]
    E = skew_exp_batched(Hh, tau)                      # exp(tau (Omega + i k.G))
    return np.einsum("xyij,jxy->ixy", E, Uhat, optimize=True)


def case_mats(sec, name, convention="full"):
    c = CASES[name]
    Om, Gu = u_form(c["b"], c["F"], c["a"], c["t"])
    RH, GH = sec.hermite(c["b"], c["F"], c["a"], c["t"], tr=c["tr"], convention=convention)
    return Om, Gu, RH, GH


class Op:
    """X v = (sum_j G_j (x) S_j + Om (x) I) v / lam for component-major v."""

    def __init__(self, S, Gs, Om, lam):
        self.S, self.G, self.Om, self.lam = [s.tocsr() for s in S], np.asarray(Gs), np.asarray(Om), float(lam)
        self.nc, self.n = self.Om.shape[0], self.S[0].shape[0]
        self.calls = 0

    def __call__(self, v):
        self.calls += 1
        V = np.asarray(v).reshape(self.nc, self.n)
        out = self.Om @ V
        for Gj, Sj in zip(self.G, self.S):
            out += Gj @ (Sj @ V.T).T
        return (out / self.lam).reshape(-1)


def lam_bounds(sec, mesh, Om, Gu, RH, GH, case):
    sig = sigma_cert(mesh)
    F = np.array(case["F"]).T
    lam4 = lam_cert(sig, F, np.array(case["a"]) + np.array(case["t"]))[0] + np.linalg.norm(Om, 2)
    lam11 = sum(np.linalg.norm(sec.to_G(G), 2) * s for G, s in zip(GH, sig)) + np.linalg.norm(sec.to_G(RH), 2)
    return float(lam4), float(lam11)


def propagate(S, Gs, Om, v, tau, lam, z_list=None):
    op = Op(S, Gs, Om, lam)
    z = tau * lam
    m = choose_degree(z, CHEB_TOL)[0]
    if z_list is None:
        out = cheb_expm_skew(op, v.reshape(-1), z, m)
    else:
        out = cheb_dense(op, v.reshape(-1), [s * lam for s in z_list], m)
    return out, m, op.calls


def arnoldi_expmv(apply_L, v, tau, m, nsub, inner):
    """Arnoldi exp(tau L) v with nsub substeps, Krylov dimension m, inner product inner(x, y)."""
    from scipy.linalg import expm
    w = v.copy()
    dt = tau / nsub
    for _ in range(nsub):
        beta = np.sqrt(inner(w, w))
        V = [w / beta]
        H = np.zeros((m + 1, m))
        for j in range(m):
            x = apply_L(V[j])
            for _rep in range(2):
                for i in range(j + 1):
                    hij = inner(V[i], x)
                    H[i, j] += hij
                    x = x - hij * V[i]
            H[j + 1, j] = np.sqrt(inner(x, x))
            if H[j + 1, j] < 1e-14:
                m_eff = j + 1
                break
            V.append(x / H[j + 1, j])
        else:
            m_eff = m
        E = expm(dt * H[:m_eff, :m_eff])
        w = beta * sum(E[i, 0] * V[i] for i in range(m_eff))
    return w


def meshes():
    uni = AMesh.uniform(L_BOX, 12, 12, 4, 4)
    base = AMesh.uniform(L_BOX, 6, 6, 3, 3, ux=4, uy=4)       # lattice 24 x 24 units
    acts = {}
    for k in range(base.ncell):
        cx, cy = base.xc[k], base.yc[k]
        if abs(cx) < 2.5 and abs(cy) < 2.5:
            acts[k] = (2, 2, 1, 1)
        elif abs(cx) < 2.5:
            acts[k] = (1, 2, 0, 1)
        elif abs(cy) < 2.5:
            acts[k] = (4, 1, 1, 0)
    return {"uniform_12x12_p4": uni, "refined_aniso": base.refine(acts)}


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def trace_int(mesh, u0):
    return float(mesh.trace_weights() @ u0)


# ----------------------------------------------------------------------------------------------
def part_equiv(sec):
    U0, P1, P2 = initial_u()
    Uh0 = fft2c(U0)
    out = []
    for mname, mesh in meshes().items():
        S = assemble(mesh)
        u0h = project_trig(mesh, Uh0, NF, X0)[0]
        for cname, case in CASES.items():
            Om, Gu, RHf, GHf = case_mats(sec, cname, "full")
            _, _, RHt, GHt = case_mats(sec, cname, "traceless")
            lam4, lam11 = lam_bounds(sec, mesh, Om, Gu, RHf, GHf, case)
            lamt = lam_bounds(sec, mesh, Om, Gu, RHt, GHt, case)[1]
            lam = max(lam4, lam11, lamt)
            t0 = time.perf_counter()
            u_t, m, n4 = propagate(S, Gu, Om, u0h, TAU, lam)
            t4 = time.perf_counter() - t0
            c0 = sec.Bu @ u0h
            t0 = time.perf_counter()
            c_t, _, n11 = propagate(S, GHf, RHf, c0, TAU, lam)
            t11 = time.perf_counter() - t0
            ct_t, _, _ = propagate(S, GHt, RHt, c0, TAU, lam)
            u_t, c_t, ct_t = u_t.reshape(4, -1), c_t.reshape(sec.M, -1), ct_t.reshape(sec.M, -1)
            uex = project_trig(mesh, exact_hat(Uh0, Om, Gu, TAU), NF, X0)[0]
            rec = {"mesh": mname, "case": cname, "ndof_scalar": mesh.ndof, "lambda": lam, "cheb_degree": m,
                   "lambda_4": lam4, "lambda_11": lam11,
                   "c_minus_Bu_u_rel": rel(c_t, sec.Bu @ u_t), "traceless_minus_full_rel": rel(ct_t, c_t),
                   "eps_phys_G": sec.eps_phys(c_t, "G"), "eps_phys_W": sec.eps_phys(c_t, "W"),
                   "DuG_c_minus_u_rel": rel(sec.DuG @ c_t, u_t), "DuW_c_minus_u_rel": rel(sec.DuW @ c_t, u_t),
                   "err_vs_exact_rel": rel(u_t, uex),
                   "norm_u_rel_change": float(np.linalg.norm(u_t) / np.linalg.norm(u0h) - 1),
                   "normG_rel_change": sec.normG(c_t) / sec.normG(c0) - 1,
                   "normW_rel_change": sec.normW(c_t) / sec.normW(c0) - 1,
                   "trace_change": trace_int(mesh, u_t[0]) - trace_int(mesh, u0h[0]),
                   "trace0": trace_int(mesh, u0h[0]),
                   "wall_4": t4, "wall_11": t11, "wall_ratio_11_over_4": t11 / t4, "matvecs": [n4, n11]}
            if mname == "uniform_12x12_p4":
                op4, op11 = Op(S, Gu, Om, 1.0), Op(S, GHf, RHf, 1.0)
                eu = lambda x, y: float(x @ y)                                     # noqa: E731
                Gk = sec.G

                def gi(x, y):
                    X, Y = x.reshape(sec.M, -1), y.reshape(sec.M, -1)
                    return float(np.einsum("in,ij,jn->", X, Gk, Y))
                rec["arnoldi"] = {}
                for lab, (mk, ns) in (("accurate_m20_s6", (20, 6)), ("loose_m8_s3", (8, 3))):
                    a4 = arnoldi_expmv(op4, u0h.reshape(-1), TAU, mk, ns, eu).reshape(4, -1)
                    a11e = arnoldi_expmv(op11, c0.reshape(-1), TAU, mk, ns, eu).reshape(sec.M, -1)
                    a11g = arnoldi_expmv(op11, c0.reshape(-1), TAU, mk, ns, gi).reshape(sec.M, -1)
                    rec["arnoldi"][lab] = {"err4_vs_cheb": rel(a4, u_t),
                                           "euclid11_eps_phys_G": sec.eps_phys(a11e, "G"),
                                           "euclid11_minus_Bu_a4_rel": rel(a11e, sec.Bu @ a4),
                                           "euclid11_err_vs_cheb": rel(sec.DuG @ a11e, u_t),
                                           "G11_eps_phys_G": sec.eps_phys(a11g, "G"),
                                           "G11_minus_Bu_a4_rel": rel(a11g, sec.Bu @ a4)}
            out.append(rec)
    ok = all(r["c_minus_Bu_u_rel"] < 1e-12 and r["traceless_minus_full_rel"] < 1e-12 and r["eps_phys_G"] < 1e-12
             and abs(r["normG_rel_change"]) < 1e-11 and abs(r["norm_u_rel_change"]) < 1e-11
             and abs(r["trace_change"]) < 1e-12 * max(1, abs(r["trace0"])) for r in out)
    ok &= all(v["euclid11_eps_phys_G"] < 1e-11 and v["G11_minus_Bu_a4_rel"] < 1e-10
              for r in out if "arnoldi" in r for v in r["arnoldi"].values())
    return {"records": out, "PASS": bool(ok)}


def part_conv(sec):
    U0, _, _ = initial_u()
    Uh0 = fft2c(U0)
    out = []
    plan = [("h", N, 3) for N in (6, 12, 24, 48)] + [("h", N, 2) for N in (6, 12, 24, 48)] + \
        [("p", 8, p) for p in range(1, 8)]
    for cname, case in CASES.items():
        Om, Gu, RH, GH = case_mats(sec, cname, "full")
        Uex = exact_hat(Uh0, Om, Gu, TAU)
        for kind, N, p in plan:
            mesh = AMesh.uniform(L_BOX, N, N, p, p)
            S = assemble(mesh)
            u0h = project_trig(mesh, Uh0, NF, X0)[0]
            lam4, lam11 = lam_bounds(sec, mesh, Om, Gu, RH, GH, case)
            t0 = time.perf_counter()
            u_t, m, _ = propagate(S, Gu, Om, u0h, TAU, lam4)
            wall = time.perf_counter() - t0
            uex = project_trig(mesh, Uex, NF, X0)[0]
            rec = {"case": cname, "kind": kind, "N": N, "p": p, "h": L_BOX / N, "ndof_scalar": mesh.ndof,
                   "err_rel": rel(u_t.reshape(4, -1), uex), "cheb_degree": m, "wall": wall}
            if (kind, N, p) in (("h", 24, 3), ("p", 8, 6)):
                c_t, _, _ = propagate(S, GH, RH, sec.Bu @ u0h, TAU, max(lam4, lam11))
                u_s, _, _ = propagate(S, Gu, Om, u0h, TAU, max(lam4, lam11))
                rec["c_minus_Bu_u_rel"] = rel(c_t.reshape(sec.M, -1), sec.Bu @ u_s.reshape(4, -1))
            out.append(rec)
    # observed orders
    orders = []
    for cname in CASES:
        for p in (2, 3):
            rs = [r for r in out if r["case"] == cname and r["kind"] == "h" and r["p"] == p]
            for r1, r2 in zip(rs[:-1], rs[1:]):
                orders.append({"case": cname, "p": p, "h": [r1["h"], r2["h"]],
                               "order": float(np.log(r1["err_rel"] / r2["err_rel"]) / np.log(r1["h"] / r2["h"]))})
    ok = all(r.get("c_minus_Bu_u_rel", 0) < 1e-12 for r in out)
    return {"records": out, "orders": orders, "PASS": bool(ok)}


def part_nonphys(sec):
    U0, P1, P2 = initial_u()
    v, w = extra_fields(P1, P2)
    mesh = AMesh.uniform(L_BOX, 12, 12, 4, 4)
    S = assemble(mesh)
    proj = lambda F: project_trig(mesh, fft2c(F[None]), NF, X0)[0][0]       # noqa: E731
    u0h = project_trig(mesh, fft2c(U0), NF, X0)[0]
    vac = 0.3 * proj(v)
    coh = [0.25 * proj(wk) for wk in w]
    c0 = sec.Bu @ u0h + np.outer(sec.e0, vac) + sum(np.outer(sec.Ccoh[:, k], coh[k]) for k in range(6))
    times = [TAU * l / 6 for l in range(7)]
    out = {"times": times}
    res = {}
    for cname, case in CASES.items():
        Om, Gu, _, _ = case_mats(sec, cname, "full")
        for conv in ("full", "traceless"):
            _, _, RH, GH = case_mats(sec, cname, conv)
            lam4, lam11 = lam_bounds(sec, mesh, Om, Gu, RH, GH, case)
            lam = max(lam4, lam11)
            cs, m, _ = propagate(S, GH, RH, c0, TAU, lam, z_list=times)
            us, _, _ = propagate(S, Gu, Om, u0h, TAU, lam, z_list=times)
            # the vacuum block alone: scalar DG with the vacuum force (a_j in 'full', a_j + t_j in 'traceless')
            av = np.array(case["a"]) + (0 if conv == "full" else np.array(case["t"]))
            vs, _, _ = propagate(S, av[:, None, None], np.zeros((1, 1)), vac[None], TAU, lam, z_list=times)
            rows = []
            for t, c, u, vt in zip(times, cs, us, vs):
                c, u = c.reshape(sec.M, -1), u.reshape(4, -1)
                rows.append({"t": t, "normG": sec.normG(c), "normW": sec.normW(c),
                             "normG_vac": sec.normG(sec.PG_vac @ c), "normG_phys": sec.normG(sec.PG_phys @ c),
                             "normG_coh": sec.normG(sec.PG_coh @ c),
                             "DuG_minus_u_rel": rel(sec.DuG @ c, u), "DuW_minus_u_rel": rel(sec.DuW @ c, u),
                             "vacuum_amp_minus_scalar_rel": rel((sec.PG_vac @ c)[0], vt.reshape(-1)),
                             "eps_phys_G": sec.eps_phys(c, "G"), "eps_phys_W": sec.eps_phys(c, "W"),
                             "trace_DuG": trace_int(mesh, (sec.DuG @ c)[0]),
                             "trace_DuW": trace_int(mesh, (sec.DuW @ c)[0])})
            res[f"{cname}/{conv}"] = {"rows": rows, "cheb_degree": m,
                                      "DuW_final": (sec.DuW @ cs[-1].reshape(sec.M, -1)),
                                      "DuG_final": (sec.DuG @ cs[-1].reshape(sec.M, -1))}
    summary = []
    for cname in CASES:
        f, t = res[f"{cname}/full"], res[f"{cname}/traceless"]
        rows = f["rows"] + t["rows"]
        g0 = f["rows"][0]
        summary.append({
            "case": cname,
            "max_rel_change_normG": max(abs(r["normG"] / g0["normG"] - 1) for r in rows),
            "max_rel_change_block_norms": max(max(abs(r[k] / g0[k] - 1) for k in ("normG_vac", "normG_phys", "normG_coh"))
                                              for r in rows),
            "W_norm_range_rel": [min(r["normW"] for r in rows) / g0["normW"], max(r["normW"] for r in rows) / g0["normW"]],
            "max_DuG_minus_u_rel": max(r["DuG_minus_u_rel"] for r in rows),
            "max_DuW_minus_u_rel": max(r["DuW_minus_u_rel"] for r in rows),
            "max_vacuum_vs_scalar_rel": max(r["vacuum_amp_minus_scalar_rel"] for r in rows),
            "DuG_full_vs_traceless_rel": rel(f["DuG_final"], t["DuG_final"]),
            "DuW_full_vs_traceless_rel": rel(f["DuW_final"], t["DuW_final"]),
            "eps_phys_G_initial": g0["eps_phys_G"], "eps_phys_W_initial": g0["eps_phys_W"],
            "trace_DuG_drift": max(abs(r["trace_DuG"] - g0["trace_DuG"]) for r in rows),
            "trace_DuW_drift": max(abs(r["trace_DuW"] - g0["trace_DuW"]) for r in rows)})
    out["summary"] = summary
    out["details"] = {k: v["rows"] for k, v in res.items()}
    ok = all(s["max_rel_change_normG"] < 1e-11 and s["max_rel_change_block_norms"] < 1e-11
             and s["max_DuG_minus_u_rel"] < 1e-11 and s["max_vacuum_vs_scalar_rel"] < 1e-11
             and s["DuG_full_vs_traceless_rel"] < 1e-11 and s["max_DuW_minus_u_rel"] > 1e-3 for s in summary)
    out["PASS"] = bool(ok)
    return out


def shell_tails(mesh, X, metric):
    """Per-cell energy of the top Legendre shell (a = p_x or b = p_y) in the given component metric."""
    nc = X.shape[0]
    t = np.zeros(mesh.ncell)
    for k in range(mesh.ncell):
        px, py = int(mesh.px[k]), int(mesh.py[k])
        blk = X[:, mesh.offsets[k]:mesh.offsets[k + 1]].reshape(nc, px + 1, py + 1)
        mask = np.zeros((px + 1, py + 1), bool)
        mask[px, :] = True
        mask[:, py] = True
        V = blk[:, mask]                                   # (nc, nshell)
        t[k] = float(np.einsum("in,ij,jn->", V, metric, V))
    return t


def dorfler(t, theta=0.5):
    idx = np.argsort(t)[::-1]
    cs = np.cumsum(t[idx])
    n = int(np.searchsorted(cs, theta * cs[-1]) + 1)
    return set(idx[:n].tolist())


def part_transfer(sec):
    U0, _, _ = initial_u()
    Uh0 = fft2c(U0)
    coarse = AMesh.uniform(L_BOX, 6, 6, 3, 3, ux=4, uy=4)
    fine = meshes()["refined_aniso"]
    J = injection(coarse, fine)
    out = {}
    uc = project_trig(coarse, Uh0, NF, X0)[0]
    cc = sec.Bu @ uc
    cf = (J @ cc.T).T
    uf = (J @ uc.T).T
    out["common_injection"] = {"c_minus_Bu_u_rel": rel(cf, sec.Bu @ uf), "eps_phys_G": sec.eps_phys(cf),
                               "JTJ_minus_I": float(np.abs((J.T @ J).toarray() - np.eye(coarse.ndof)).max()),
                               "norm_ratio_minus_1": float(np.linalg.norm(uf) / np.linalg.norm(uc) - 1)}
    ufine = project_trig(fine, Uh0, NF, X0)[0]
    cfine = sec.Bu @ ufine
    ucs = (J.T @ ufine.T).T
    ccs = (J.T @ cfine.T).T
    loss = float(np.linalg.norm(ufine) ** 2 - np.linalg.norm(ucs) ** 2)
    ledger = float(np.linalg.norm(ufine - (J @ ucs.T).T) ** 2)
    out["common_coarsening"] = {"c_minus_Bu_u_rel": rel(ccs, sec.Bu @ ucs), "eps_phys_G": sec.eps_phys(ccs),
                                "norm_loss_sq": loss, "ledger_sq": ledger, "pythagoras_defect": abs(loss - ledger) / ledger,
                                "nonincreasing": bool(loss >= -1e-14)}
    # counterexample A: Hermite orders adapted separately (order-0 row, or the order-2 rows, coarsened alone)
    order = np.array([sum(n) for n in sec.modes])
    out["counterexample_componentwise_coarsening"] = {}
    for lab, sel in (("order0_only", order == 0), ("order2_only", order == 2)):
        cA = cfine.copy()
        cA[sel] = (J @ (J.T @ cfine[sel].T)).T
        out["counterexample_componentwise_coarsening"][lab] = {"eps_phys_G": sec.eps_phys(cA),
                                                               "eps_phys_W": sec.eps_phys(cA, "W")}
    # counterexample B: componentwise limiter: each component zeroes its top shell in the half of the cells
    # where its own relative tail is smallest
    cB = cfine.copy()
    for i in range(sec.M):
        ratios = []
        for k in range(fine.ncell):
            px, py = int(fine.px[k]), int(fine.py[k])
            blk = cB[i, fine.offsets[k]:fine.offsets[k + 1]].reshape(px + 1, py + 1)
            tail = (blk[px, :] ** 2).sum() + (blk[:, py] ** 2).sum() - blk[px, py] ** 2
            ratios.append(tail / max((blk ** 2).sum(), 1e-300))
        ratios = np.array(ratios)
        if not np.any(ratios > 0):
            continue
        thr = np.median(ratios[ratios > 0])
        for k in np.nonzero((ratios > 0) & (ratios < thr))[0]:
            px, py = int(fine.px[k]), int(fine.py[k])
            sl = slice(fine.offsets[k], fine.offsets[k + 1])
            blk = cB[i, sl].reshape(px + 1, py + 1).copy()
            blk[px, :] = 0
            blk[:, py] = 0
            cB[i, sl] = blk.reshape(-1)
    out["counterexample_componentwise_limiter"] = {"eps_phys_G": sec.eps_phys(cB)}
    # counterexample C and direction splitting on the uniform mesh
    mesh = AMesh.uniform(L_BOX, 12, 12, 4, 4)
    S = assemble(mesh)
    u0h = project_trig(mesh, Uh0, NF, X0)[0]
    c0 = sec.Bu @ u0h
    order = np.array([sum(n) for n in sec.modes])
    recs = []
    for cname, case in CASES.items():
        Om, Gu, RH, GH = case_mats(sec, cname, "full")
        lam4, lam11 = lam_bounds(sec, mesh, Om, Gu, RH, GH, case)
        lam = max(lam4, lam11)
        cex, _, _ = propagate(S, GH, np.zeros_like(RH), c0, TAU, lam)
        cex = cex.reshape(sec.M, -1)
        G0 = [np.where(order[:, None] == order[None, :], G, 0.0) for G in GH]
        Gm = [np.where(order[:, None] == order[None, :] - 2, G, 0.0) for G in GH]
        # G0 is W-symmetric: propagate in W-scaled coordinates
        wh = np.sqrt(sec.Wd)
        G0w = [wh[:, None] * G / wh[None, :] for G in G0]
        sig = sigma_cert(mesh)
        lamw = sum(np.linalg.norm(G, 2) * s for G, s in zip(G0w, sig))
        y, _, _ = propagate(S, G0w, np.zeros((sec.M, sec.M)), wh[:, None] * c0, TAU, lamw)
        c1 = y.reshape(sec.M, -1) / wh[:, None]
        nil = sum(Gj @ (Sj @ c1.T).T for Gj, Sj in zip(Gm, S))
        cC = c1 + TAU * nil                               # exp(tau G_- (x) S) = I + tau G_- (x) S (nilpotent)
        rec = {"case": cname, "orderwise_split_eps_phys_G": sec.eps_phys(cC), "orderwise_split_err_rel": rel(cC, cex),
               "G_minus_squared_zero": float(max(np.abs(Gm[i] @ Gm[j]).max() for i in range(2) for j in range(2)))}
        dirs = []
        for tau in (TAU, TAU / 2, TAU / 4):
            ex, _, _ = propagate(S, GH, np.zeros_like(RH), c0, tau, lam)
            x1, _, _ = propagate([S[0]], [GH[0]], np.zeros_like(RH), c0, tau / 2, lam)
            x2, _, _ = propagate([S[1]], [GH[1]], np.zeros_like(RH), x1, tau, lam)
            x3, _, _ = propagate([S[0]], [GH[0]], np.zeros_like(RH), x2, tau / 2, lam)
            x3 = x3.reshape(sec.M, -1)
            dirs.append({"tau": tau, "err_rel": rel(x3, ex.reshape(sec.M, -1)), "eps_phys_G": sec.eps_phys(x3)})
        rec["direction_strang"] = dirs
        rec["direction_strang_orders"] = [float(np.log(d1["err_rel"] / d2["err_rel"]) / np.log(2))
                                          if d2["err_rel"] > 1e-15 else None for d1, d2 in zip(dirs[:-1], dirs[1:])]
        # refinement-indicator metrics at the final time
        u_t, _, _ = propagate(S, Gu, Om, u0h, TAU, lam)
        u_t = u_t.reshape(4, -1)
        c_t = sec.Bu @ u_t
        tu = shell_tails(mesh, u_t, np.eye(4))
        tg = shell_tails(mesh, c_t, sec.G)
        te = shell_tails(mesh, c_t, np.eye(sec.M))
        Mu, Mg, Me = dorfler(tu), dorfler(tg), dorfler(te)
        rec["indicator"] = {"G_over_u_ratio_spread": float(np.ptp(tg[tu > 0] / tu[tu > 0])),
                            "marked_u": len(Mu), "marked_G": len(Mg), "marked_euclid_c": len(Me),
                            "G_equals_u": Mg == Mu, "euclid_c_equals_u": Me == Mu,
                            "jaccard_euclid_c_u": len(Me & Mu) / len(Me | Mu)}
        recs.append(rec)
    out["splitting"] = recs
    ok = (out["common_injection"]["eps_phys_G"] < 1e-13 and out["common_injection"]["JTJ_minus_I"] < 1e-13
          and out["common_coarsening"]["eps_phys_G"] < 1e-13 and out["common_coarsening"]["nonincreasing"]
          and all(v["eps_phys_G"] > 1e-6 for v in out["counterexample_componentwise_coarsening"].values())
          and out["counterexample_componentwise_limiter"]["eps_phys_G"] > 1e-6
          and all(r["orderwise_split_eps_phys_G"] > 1e-6 for r in recs)
          and all(d["eps_phys_G"] < 1e-11 for r in recs for d in r["direction_strang"])
          and all(r["indicator"]["G_equals_u"] for r in recs))
    out["PASS"] = bool(ok)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("part", choices=["equiv", "conv", "nonphys", "transfer"])
    ap.add_argument("--src", default=str(ROOT.parent), help="root of the submitted package (contains src/mqcle)")
    a = ap.parse_args()
    t0 = time.time()
    sec = Sector(a.src)
    res = {"part": a.part, "box": [X0, X0 + L_BOX], "NF": NF, "tau": TAU, "cheb_tol": CHEB_TOL, "cases": CASES}
    res.update({"equiv": part_equiv, "conv": part_conv, "nonphys": part_nonphys, "transfer": part_transfer}[a.part](sec))
    res["seconds"] = round(time.time() - t0, 2)
    out = pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"g09g_level1_{a.part}.json").write_text(json.dumps(res, indent=1, default=lambda o: np.asarray(o).tolist()))
    print(a.part, "PASS", res["PASS"], f"({res['seconds']} s)")


if __name__ == "__main__":
    main()
