#!/usr/bin/env python3
r"""G09-F-C7: finite-step Hermite-defect adaptivity (Tasks 1-6).  Standalone; G06-G09 code is imported read-only.

One common Hilbert space L2(T^2)^4 (real physical sector, real inner product).  v = P0 u0, w0 = e^{tau L0} v,
w_a = e^{tau L_a} J v, delta_a = w_a - J w0 (same coarse initial state in every space: no re-projection), and
    e_dyn = E(tau) v - w0,   e_inh = E(tau)(I - P0) u0,   e_0 = e_dyn + e_inh,   e_a = e_0 - delta_a,
    B_a = ||e_0||^2 - ||e_a||^2 = 2<e_dyn, delta_a> - ||delta_a||^2 + 2<e_inh, delta_a>,
    |B_a - B_dyn,a| = 2|<e_inh, delta_a>| <= 2 ||(I - P0) u0|| ||delta_a||       (E(tau) unitary).
E(tau) v (v discontinuous) is computed by its Fourier series with the exact multiplier, projected on V* (truncation
|n| <= K, reported for several K); E(tau) u0 is a trigonometric polynomial and is exact.  The reference (Fourier)
solution is never an input of an operational decision.

Estimators of ||delta_a|| (D_a = L_a J - J L_0):
  first   tau ||D_a v||                                                    (start-of-step capture)
  end     tau ||D_a w0||                                                   (w0 from the coarse step)
  sS      tau/6 (||D_a v|| + 4 ||D_a w(tau/2)|| + ||D_a w0||)              (scalar Simpson; w(tau/2) by dense output)
  vS      || tau/6 [e^{tau L_a} D_a v + 4 e^{tau L_a/2} D_a w(tau/2) + D_a w0] ||   (vector Simpson; 2 candidate exps)
  exact   ||delta_a||                                                      (one candidate propagation)
Conventional (no operator application): directional Legendre tails of v on the flagged cells.
Subcommands: selftest | audit RUN_JSON [--cy] | cases --set NAME | useful --set NAME
"""
import argparse
import json
import pathlib
import resource
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import g09f_C6r as C6  # noqa: E402
from hgcp.chebyshev import bessel_tail, choose_degree  # noqa: E402
from hgcp.g07_experiment import Reference, bump, gaussian  # noqa: E402
from hgcp.g09f_aniso import AMesh, Op4, Prop, assemble, force_op, injection, lam_cert, project_trig, sigma_cert  # noqa: E402
from hgcp.g09f_finite import Counter, cheb_dense, continuum_project, legendre_tails  # noqa: E402
from hgcp.g09f_tensor import force_G  # noqa: E402

LB, NREF, X0 = 8.0, 128, -4.0
ACT = {"hx": (2, 1, 0, 0), "hy": (1, 2, 0, 0), "px": (1, 1, 2, 0), "py": (1, 1, 0, 2)}
DIRN = {"hx": 0, "px": 0, "hy": 1, "py": 1}
_MESH = {}
_FOURIER = {}


def a4(J, x):
    return C6.apply4(J, np.asarray(x).reshape(4, -1)).ravel()


def meshes(N0, p0):
    key = (N0, p0)
    if key not in _MESH:
        m0 = AMesh.uniform(LB, N0, N0, p0, p0, 2, 2)
        ms = AMesh.uniform(LB, 2 * N0, 2 * N0, p0 + 2, p0 + 2, 1, 1)
        _MESH[key] = {"m0": m0, "ms": ms, "S0": assemble(m0), "Ss": assemble(ms), "J0s": injection(m0, ms)}
    return _MESH[key]


def profile(kind, width):
    if kind == "gauss":
        return lambda X, Y: gaussian(X, Y, width)
    if kind == "bump":                                   # compact C-infinity bump of radius `width`
        return lambda X, Y: bump(X, Y, sigma=1e6, Rc=width)
    raise ValueError(kind)


def sym_speed(F, a):
    """Largest characteristic speed per direction from the force symbol: |a_j| + |F e_j|."""
    F = np.asarray(F, float)
    return np.abs(np.asarray(a, float)) + np.linalg.norm(F, axis=0)


def regret_curve(B, dC, Bhat, ngrid=31):
    """Decisions among {keep} U candidates for lambda on a log grid around the true break-even rates.

    True utility U_a = B_a - lambda dC_a (keep: 0).  Returns mean normalized regret, fraction optimal, and the
    decision at the grid centre.  Normalization by max_a |B_a|.
    """
    acts = list(B)
    pos = [B[a] / dC[a] for a in acts if B[a] > 0]
    lam_ref = float(np.median(pos)) if pos else max(abs(B[a]) for a in acts) / float(np.median([dC[a] for a in acts]))
    lams = lam_ref * 10.0 ** np.linspace(-1.5, 1.5, ngrid)
    scale = max(abs(B[a]) for a in acts) or 1.0
    reg, opt, centre = [], 0, None
    for i, lam in enumerate(lams):
        U = {"keep": 0.0, **{a: B[a] - lam * dC[a] for a in acts}}
        V = {"keep": 0.0, **{a: Bhat[a] - lam * dC[a] for a in acts}}
        ch = max(V, key=V.get)
        r = max(U.values()) - U[ch]
        reg.append(r / scale)
        opt += int(r <= 1e-15 * scale)
        if i == ngrid // 2:
            centre = ch
    return {"mean_regret": float(np.mean(reg)), "frac_optimal": opt / ngrid, "choice_at_lam_ref": centre,
            "lam_ref": lam_ref}


def evaluate(case, fourier_K=(), flagged=None, timing=False):
    """Full operational pipeline for one case plus the independent reference; returns a JSON-able record."""
    t_all = time.perf_counter()
    tau, N0, p0 = case["tau"], case.get("N0", 20), case.get("p0", 4)
    M = meshes(N0, p0)
    m0, ms, J0s = M["m0"], M["ms"], M["J0s"]
    F, a = np.asarray(case["F"], float), np.asarray(case["a"], float)
    G = force_G(F, a)
    L0 = force_op(M["S0"], G)
    Ls = Op4(M["Ss"], G)
    lam0 = lam_cert(sigma_cert(m0), F, a)[0]
    z0 = tau * lam0
    m0deg, _ = choose_degree(z0, 1e-12)
    ref = Reference((-4, 4, -4, 4), NREF, profile(case["kind"], case["width"]), case["centre"], case["W"], F, a)
    Ut = ref.at(tau)
    n2 = ref.norm2(Ut)                                         # = ||u0||^2 (unitary)
    v = project_trig(m0, ref.U0, NREF, X0)[0].ravel()
    eta_exact = float(np.sqrt(max(n2 - v @ v, 0.0)))           # ||(I - P0) u0||  (reference-only)
    # coarse step with dense output (operational)
    X0c = Counter((L0 * (1.0 / lam0)).tocsr())
    wmid, w0 = cheb_dense(lambda x: X0c @ x, v, [0.5 * z0, z0], m0deg)
    n_coarse = X0c.n
    L0v, L0wm, L0w0 = L0 @ v, L0 @ wmid, L0 @ w0
    # flagging from the hierarchical residual in V* (operational)
    vs = a4(J0s, v)
    R = (Ls @ vs).reshape(4, -1)
    R = R - C6.apply4(J0s, C6.apply4(J0s.T, R))
    par = m0.owner()[ms.ix0, ms.iy0]
    eta2 = np.bincount(par, weights=np.add.reduceat((R ** 2).sum(0), ms.offsets[:-1]), minlength=m0.ncell)
    if flagged is None:
        order = np.argsort(-eta2, kind="stable")
        cum = np.cumsum(eta2[order])
        flagged = [int(k) for k in order[:int(np.searchsorted(cum, case.get("theta", 0.9) * cum[-1]) + 1)]]
    # reference keep error
    c0 = project_trig(m0, Ut, NREF, X0)[0].ravel()
    e0sq = (n2 - c0 @ c0) + float(np.sum((c0 - w0) ** 2))
    # Legendre tails of the state (operational)
    tx, ty, rx, ry = legendre_tails(m0, v.reshape(4, -1))
    eta_hat = float(np.sqrt(tx.sum() + ty.sum()))
    fl = np.asarray(flagged)
    Tdir = [float(tx[fl].sum()), float(ty[fl].sum())]
    rdir = [float(np.nanmean(rx[fl])), float(np.nanmean(ry[fl]))]
    spd = sym_speed(F, a)
    hdir = [LB / N0, LB / N0]
    C0 = (m0deg + 1) * L0.nnz
    rec = {"case": case, "lam0": lam0, "tauLam": z0, "m0": m0deg, "nnz0": int(L0.nnz), "C0": C0, "flagged": len(flagged),
           "flagged_cells": flagged, "n2": n2, "keep_err_abs_sq": e0sq, "keep_rel_err": float(np.sqrt(e0sq / n2)),
           "eta_inh_exact": eta_exact, "eta_inh_legendre": eta_hat, "eta_hat_over_exact": eta_hat / eta_exact if eta_exact > 0 else None,
           "tails_flagged": Tdir, "rates_flagged": rdir, "sym_speed": spd.tolist(), "coarse_matvecs": n_coarse,
           "dense_tails": [bessel_tail(0.5 * z0, m0deg), bessel_tail(z0, m0deg)], "cands": {}}
    # Fourier (reference-only) continuum pieces on V*
    cstar_u = project_trig(ms, Ut, NREF, X0)[0].ravel()        # P* E(tau) u0, exact
    Jw0 = a4(J0s, w0)
    four = {}
    for K in fourier_K:
        t1 = time.perf_counter()
        ckey = (json.dumps(case, sort_keys=True), K)
        if ckey not in _FOURIER:                                 # depends on v only, not on the flagged set
            _FOURIER[ckey] = continuum_project(m0, v.reshape(4, -1), ms, F, a, tau, K)
        cv, dg = _FOURIER[ckey]
        cv = cv.ravel()
        four[K] = {"cv": cv, "time_s": time.perf_counter() - t1, "max_imag": dg["max_imag"],
                   "Pinh": cstar_u - cv, "Pdyn": cv - Jw0,
                   "edyn_sq": float(v @ v + w0 @ w0 - 2.0 * cv @ Jw0),
                   "Pinh_norm": float(np.linalg.norm(cstar_u - cv))}
    wstar = None
    if fourier_K:
        wstar = Prop(Ls, lam_cert(sigma_cert(ms), F, a)[0], tau)(vs)        # old V*-proxy split
    rec["fourier"] = {str(K): {k: f[k] for k in ("time_s", "max_imag", "edyn_sq", "Pinh_norm")} for K, f in four.items()}
    for act, tup in ACT.items():
        ma = m0.refine({k: tup for k in flagged})
        t1 = time.perf_counter()
        Sa = assemble(ma)
        La = force_op(Sa, G)
        t_asm = time.perf_counter() - t1
        lam_a = lam_cert(sigma_cert(ma), F, a)[0]
        J = injection(m0, ma)
        Jas = injection(ma, ms)
        Lc = Counter(La)
        Dv = Lc @ a4(J, v) - a4(J, L0v)
        Dm = Lc @ a4(J, wmid) - a4(J, L0wm)
        De = Lc @ a4(J, w0) - a4(J, L0w0)
        n_D = Lc.n
        f0, fm, fe = (float(np.linalg.norm(x)) for x in (Dv, Dm, De))
        Pfull, Phalf = Prop(La, lam_a, tau), Prop(La, lam_a, 0.5 * tau)
        dS_vec = (tau / 6.0) * (Pfull(Dv) + 4.0 * Phalf(Dm) + De)
        n_vS_exp = Pfull.m + Phalf.m
        wa = Pfull(a4(J, v))
        delta = wa - a4(J, w0)
        nd = float(np.linalg.norm(delta))
        ca = project_trig(ma, Ut, NREF, X0)[0].ravel()
        easq = (n2 - ca @ ca) + float(np.sum((ca - wa) ** 2))
        B = e0sq - easq
        dC = (Pfull.m + 1) * La.nnz - C0
        est = {"first": tau * f0, "end": tau * fe, "sS": tau / 6.0 * (f0 + 4.0 * fm + fe), "vS": float(np.linalg.norm(dS_vec)),
               "exact": nd}
        d = DIRN[act]
        capt = Tdir[d] * (1.0 if act[0] == "h" else (1.0 - (min(rdir[d], 0.9) if np.isfinite(rdir[d]) else 0.9) ** 2))
        conv_speed = (tau * spd[d] * 2.0 * (p0 + 1) / hdir[d]) ** 2 * capt
        r = {"ncell": ma.ncell, "ndof": 4 * ma.ndof, "nnz": int(La.nnz), "m": Pfull.m, "m_half": Phalf.m, "lam": lam_a,
             "dC": int(dC), "t_assemble": t_asm, "B": B, "rel_err": float(np.sqrt(easq / n2)), "delta_norm": nd,
             "est": est, "est_rel_err": {k: (x - nd) / nd for k, x in est.items()},
             "vS_vector_rel_err": float(np.linalg.norm(dS_vec - delta) / nd),
             "conv_capt": capt, "conv_speed_B": conv_speed,
             "ops": {"D_apps_La": n_D, "first": 1, "end": 1, "sS": 3, "vS": 3 + n_vS_exp, "exact": Pfull.m,
                     "vS_exp_La_apps": n_vS_exp, "exact_exp_La_apps": Pfull.m}}
        if four:
            ds = a4(Jas, delta)
            rr = {}
            for K, f in four.items():
                Binh = 2.0 * float(f["Pinh"] @ ds)
                Bdyn = 2.0 * float(f["Pdyn"] @ ds) - nd * nd
                rr[str(K)] = {"B_inh": Binh, "B_dyn": Bdyn, "identity_abs": abs(B - Bdyn - Binh),
                              "identity_rel": abs(B - Bdyn - Binh) / max(abs(B), 1e-300),
                              "CS_bound": 2.0 * eta_exact * nd, "CS_holds": abs(B - Bdyn) <= 2.0 * eta_exact * nd * (1 + 1e-9),
                              "kappa_inh": Binh / nd ** 2, "kappa_dyn": Bdyn / nd ** 2}
            Kmax = max(four)
            if wstar is not None:
                old_inh = 2.0 * float((cstar_u - wstar) @ ds)
                rr["proxy_old"] = {"B_inh_proxy": old_inh, "contamination_2eta_star_delta": old_inh - rr[str(Kmax)]["B_inh"],
                                   "kappa_inh_proxy": old_inh / nd ** 2}
            r["continuum"] = rr
        rec["cands"][act] = r
    # decisions
    B = {k: x["B"] for k, x in rec["cands"].items()}
    dC = {k: max(x["dC"], 1) for k, x in rec["cands"].items()}
    preds = {k: {c: rec["cands"][c]["est"][k] ** 2 for c in ACT} for k in ("first", "end", "sS", "vS", "exact")}
    preds["conv_speed"] = {c: rec["cands"][c]["conv_speed_B"] for c in ACT}
    preds["robust_sS_exact_eta"] = {c: max(rec["cands"][c]["est"]["sS"] ** 2 - 2 * eta_exact * rec["cands"][c]["est"]["sS"], 0.0) for c in ACT}
    preds["robust_sS_legendre_eta"] = {c: max(rec["cands"][c]["est"]["sS"] ** 2 - 2 * eta_hat * rec["cands"][c]["est"]["sS"], 0.0) for c in ACT}
    preds["truth"] = dict(B)
    rec["lambda_decisions"] = {k: regret_curve(B, dC, p) for k, p in preds.items()}
    best_true = max(ACT, key=lambda c: B[c] / dC[c])
    sel = {k: max(ACT, key=lambda c: p[c] / dC[c]) for k, p in preds.items() if not k.startswith("robust")}
    td = int(np.argmax(Tdir))
    sel["conv_tail"] = ("p" if (np.isfinite(rdir[td]) and rdir[td] < 0.5) else "h") + "xy"[td]
    sel["geometry_first"] = max([f"h{'xy'[int(np.argmax(spd))]}", f"p{'xy'[int(np.argmax(spd))]}"], key=lambda c: preds["first"][c] / dC[c])
    bt = B[best_true] / dC[best_true]
    rec["selection"] = {"best_true": best_true, "best_true_positive": bool(B[best_true] > 0),
                        "choices": sel, "efficiency": {k: (B[c] / dC[c]) / bt if bt > 0 else None for k, c in sel.items()}}
    # inherited-uncertainty intervals and robust decisions
    iv = {}
    for nm, eta in (("exact_eta", eta_exact), ("legendre_eta", eta_hat)):
        lo = {c: rec["cands"][c]["est"]["sS"] ** 2 - 2 * eta * rec["cands"][c]["est"]["sS"] for c in ACT}
        hi = {c: rec["cands"][c]["est"]["sS"] ** 2 + 2 * eta * rec["cands"][c]["est"]["sS"] for c in ACT}
        lo_ex = {c: rec["cands"][c]["delta_norm"] ** 2 - 2 * eta * rec["cands"][c]["delta_norm"] for c in ACT}
        hi_ex = {c: rec["cands"][c]["delta_norm"] ** 2 + 2 * eta * rec["cands"][c]["delta_norm"] for c in ACT}
        bestc = max(ACT, key=lambda c: lo[c] / dC[c])
        iv[nm] = {"eta": eta, "lo_sS": lo, "hi_sS": hi, "contains_B_sS": {c: bool(lo[c] <= B[c] <= hi[c]) for c in ACT},
                  "contains_B_exact_delta": {c: bool(lo_ex[c] <= B[c] <= hi_ex[c]) for c in ACT},
                  "robust_positive": {c: bool(lo[c] > 0) for c in ACT},
                  "robust_best": bestc if lo[bestc] > 0 and all(lo[bestc] / dC[bestc] > hi[c] / dC[c] for c in ACT if c != bestc) else "undecided_or_keep"}
    rec["intervals"] = iv
    rec["negative_benefit"] = {c: bool(B[c] < 0) for c in ACT}
    rec["wall_s"] = time.perf_counter() - t_all
    rec["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return rec


# ----------------------------------------------------------------------------------------------- selftest
def cmd_selftest(a):
    from scipy.linalg import expm
    out = {}
    rng = np.random.default_rng(7)
    # (1) dense Chebyshev output vs separate propagations (tiny anisotropic mesh)
    m = AMesh.uniform(4.0, 2, 2, 2, 2, 4, 4).refine({0: (2, 1, 1, 0), 3: (1, 2, 0, 1)})
    S = assemble(m)
    F, aa = np.array(C6.FORCES["near_degenerate_rot"], float), np.array([0.3, 0.2])
    L = force_op(S, force_G(F, aa))
    lam = lam_cert(sigma_cert(m), F, aa)[0]
    v = rng.normal(size=L.shape[0])
    tau = 0.2
    mdeg, _ = choose_degree(tau * lam, 1e-13)
    X = (L * (1 / lam)).tocsr()
    wm, we = cheb_dense(lambda x: X @ x, v, [0.5 * tau * lam, tau * lam], mdeg)
    Ld = L.toarray()
    out["dense_vs_expm_mid"] = float(np.linalg.norm(wm - expm(0.5 * tau * Ld) @ v) / np.linalg.norm(v))
    out["dense_vs_expm_end"] = float(np.linalg.norm(we - expm(tau * Ld) @ v) / np.linalg.norm(v))
    # (2) Duhamel identity and vector Simpson on a tiny pair V0 c Va (dense)
    m0 = AMesh.uniform(4.0, 2, 2, 2, 2, 4, 4)
    ma = m0.refine({0: (2, 1, 0, 0), 1: (1, 1, 2, 0)})
    G = force_G(F, aa)
    L0d, Lad = force_op(assemble(m0), G).toarray(), force_op(assemble(ma), G).toarray()
    J = np.kron(np.eye(4), injection(m0, ma).toarray())
    v0 = rng.normal(size=L0d.shape[0])
    D = Lad @ J - J @ L0d
    delta = expm(tau * Lad) @ (J @ v0) - J @ (expm(tau * L0d) @ v0)
    sg, wg = np.polynomial.legendre.leggauss(40)
    s = 0.5 * tau * (sg + 1)
    duh = sum(0.5 * tau * w_ * (expm((tau - s_) * Lad) @ (D @ (expm(s_ * L0d) @ v0))) for s_, w_ in zip(s, wg))
    simp = tau / 6 * (expm(tau * Lad) @ (D @ v0) + 4 * expm(0.5 * tau * Lad) @ (D @ expm(0.5 * tau * L0d) @ v0) + D @ expm(tau * L0d) @ v0)
    out["duhamel_identity_rel"] = float(np.linalg.norm(duh - delta) / np.linalg.norm(delta))
    out["vector_simpson_rel_err_tiny"] = float(np.linalg.norm(simp - delta) / np.linalg.norm(delta))
    out["tiny_tauLam"] = float(tau * lam_cert(sigma_cert(ma), F, aa)[0])
    # (3) continuum projection: tau = 0 must reproduce J v (V0 c V*); adjointness <P* E v, w> = <v, P0 E(-tau) w>
    M = meshes(20, 4)
    ref = Reference((-4, 4, -4, 4), NREF, profile("gauss", 0.3), (0.3, -0.2), C6.W, F, aa)
    vv = project_trig(M["m0"], ref.U0, NREF, X0)[0]
    Jv = a4(M["J0s"], vv.ravel())
    w = rng.normal(size=Jv.size) * 1e-3 + Jv
    rows = []
    for K in (128, 256, 512, 1024):
        c0, _ = continuum_project(M["m0"], vv, M["ms"], F, aa, 0.0, K)
        cf, _ = continuum_project(M["m0"], vv, M["ms"], F, aa, 0.05, K)
        cb, _ = continuum_project(M["ms"], w.reshape(4, -1), M["m0"], F, aa, -0.05, K)
        rows.append({"K": K, "tau0_vs_Jv_rel": float(np.linalg.norm(c0.ravel() - Jv) / np.linalg.norm(Jv)),
                     "adjoint_gap_rel": float(abs(cf.ravel() @ w - vv.ravel() @ cb.ravel()) / abs(cf.ravel() @ w)),
                     "norm_ratio_PEv_over_v": float(np.linalg.norm(cf) / np.linalg.norm(vv))})
        print("K", K, rows[-1], flush=True)
    out["continuum_checks"] = rows
    # (4) Legendre-tail estimate vs exact missing energy for several data
    tl = []
    for kind, width in (("gauss", 0.25), ("gauss", 0.3), ("gauss", 0.45), ("bump", 1.0), ("bump", 1.6)):
        rf = Reference((-4, 4, -4, 4), NREF, profile(kind, width), (0.17, -0.31), C6.W, F, aa)
        vv = project_trig(M["m0"], rf.U0, NREF, X0)[0]
        ex = float(np.sqrt(max(rf.norm2(rf.U0) - float(np.sum(vv ** 2)), 0.0)))
        tx, ty, _, _ = legendre_tails(M["m0"], vv)
        tl.append({"kind": kind, "width": width, "eta_exact": ex, "eta_legendre": float(np.sqrt(tx.sum() + ty.sum())),
                   "ratio": float(np.sqrt(tx.sum() + ty.sum()) / ex)})
    out["legendre_tail_checks"] = tl
    out["pass"] = bool(out["dense_vs_expm_end"] < 1e-11 and out["dense_vs_expm_mid"] < 1e-11 and out["duhamel_identity_rel"] < 1e-10
                       and rows[-1]["tau0_vs_Jv_rel"] < rows[0]["tau0_vs_Jv_rel"])
    pathlib.Path(a.outdir, "g09f_C7_selftest.json").write_text(json.dumps(out, indent=1, default=float))
    print({k: v for k, v in out.items() if k not in ("continuum_checks", "legendre_tail_checks")})
    print("legendre", [(t["kind"], t["width"], round(t["ratio"], 3)) for t in tl])


# ----------------------------------------------------------------------------------------------- audit (Task 1)
def cmd_audit(a):
    R = json.loads(pathlib.Path(a.run_json).read_text())
    out = {"force": R["force"], "theta": {}}
    only = set(filter(None, a.theta.split(",")))                  # optional subset of theta values (time limit splits)
    for th, tr in R["theta"].items():
        if only and th not in only:
            continue
        case = {"name": R["force"], "F": R["F"], "a": R["a"], "centre": [0.3, a.cy], "kind": "gauss", "width": 0.3,
                "W": list(C6.W), "tau": R["tau"], "N0": R["base"]["N0"], "p0": R["base"]["p0"]}
        case = json.loads(json.dumps(case))                       # identical key for both theta values
        rec = evaluate(case, fourier_K=tuple(int(k) for k in a.K.split(",")), flagged=tr["flagged_cells"])
        for act, rc in tr["cands"].items():
            rec["cands"][act]["B_vs_C6_record_rel"] = abs(rec["cands"][act]["rel_err"] - rc["err_inj"]["e_tot"]) / rc["err_inj"]["e_tot"]
        out["theta"][th] = rec
        Ks = sorted(int(k) for k in rec["fourier"])
        for act, r in rec["cands"].items():
            c = r["continuum"]
            print(R["force"], th, act, "B %.3e" % r["B"], " ".join("K%d: inh %.3e dyn %.3e id %.1e" % (K, c[str(K)]["B_inh"], c[str(K)]["B_dyn"], c[str(K)]["identity_rel"]) for K in Ks),
                  "| proxy inh %.3e contam %.3e | kinh %.2f (proxy %.2f) CS %s" % (c["proxy_old"]["B_inh_proxy"], c["proxy_old"]["contamination_2eta_star_delta"],
                                                                                c[str(Ks[-1])]["kappa_inh"], c["proxy_old"]["kappa_inh_proxy"], c[str(Ks[-1])]["CS_holds"]), flush=True)
    pathlib.Path(a.outdir, f"g09f_C7_audit_{R['force']}.json").write_text(json.dumps(out, indent=1, default=float))


# ----------------------------------------------------------------------------------------------- cases (Tasks 2-5)
def oos_cases(name):
    """Out-of-sample sets: new centres, widths, coherences, forces, tau*Lambda; compact bumps.  Seeded."""
    rng = np.random.default_rng({"A": 101, "B": 202, "C": 303, "D": 404}[name])
    forces = {"anisotropic": [[1, 0], [0, 0], [0, .15]], "swapped": [[0, 1], [0, 0], [.15, 0]],
              "near_degenerate": [[1, 0], [0, 0], [0, .998]], "rotated": [[.8, .5], [.3, -.6], [.2, .55]],
              "rotated_near_degenerate": [[1, 2e-3], [0, 0], [0, 1]], "near_rank1_generic": [[.7, .69], [.4, .41], [.2, .2005]]}
    taus = {"A": (0.004, 0.05), "B": (0.012, 0.1), "C": (0.05, 0.1), "D": (0.002, 0.03)}[name]
    out = []
    for i, (fn, F) in enumerate(forces.items()):
        for j, tau in enumerate(taus):
            kind = "bump" if (i + j + {"A": 0, "B": 1, "C": 0, "D": 1}[name]) % 3 == 0 else "gauss"
            width = float(rng.uniform(0.9, 1.6)) if kind == "bump" else float(rng.uniform(0.22, 0.45))
            W = [1.0] + [float(x) for x in rng.uniform(-0.6, 0.6, 3)]
            out.append({"name": f"{name}{len(out):02d}_{fn}", "F": F, "a": [float(x) for x in rng.uniform(-0.4, 0.4, 2)],
                        "centre": [float(x) for x in rng.uniform(-0.6, 0.6, 2)], "kind": kind, "width": width, "W": W,
                        "tau": tau, "N0": 20, "p0": 4, "theta": 0.9})
    return out


def cmd_cases(a):
    res = []
    cases = oos_cases(a.set)
    if a.part:                                                    # contiguous block i of n (time limit splits)
        i, n = (int(x) for x in a.part.split("/"))
        cases = cases[(i - 1) * len(cases) // n: i * len(cases) // n]
    for case in cases:
        rec = evaluate(case, fourier_K=(1024,) if a.fourier else ())
        res.append(rec)
        s = rec["selection"]
        print("%-30s tauLam %5.2f keep %.2e eta %.2e/%.2e | best %s(%s) | eff first %.2f sS %.2f vS %.2f exact %.2f conv %.2f geo %.2f | lam-regret first %.3f sS %.3f exact %.3f | neg %s | %.1fs" % (
            case["name"], rec["tauLam"], rec["keep_rel_err"], rec["eta_inh_exact"], rec["eta_inh_legendre"], s["best_true"], "+" if s["best_true_positive"] else "-",
            *(s["efficiency"][k] if s["efficiency"][k] is not None else float("nan") for k in ("first", "sS", "vS", "exact", "conv_tail", "geometry_first")),
            rec["lambda_decisions"]["first"]["mean_regret"], rec["lambda_decisions"]["sS"]["mean_regret"], rec["lambda_decisions"]["exact"]["mean_regret"],
            [c for c, v in rec["negative_benefit"].items() if v], rec["wall_s"]), flush=True)
    pathlib.Path(a.outdir, f"g09f_C7_cases_{a.set}.json").write_text(json.dumps(res, indent=1, default=float))


# ----------------------------------------------------------------------------------------------- useful (Task 6)
def find_case(name):
    for st in "ABCD":
        for c in oos_cases(st):
            if c["name"] == name:
                return c
    raise KeyError(name)


def cmd_useful(a):
    """Full cost accounting for a few decisions: indicator time, propagation time, total, dofs, degrees, memory.

    Wall times include candidate-operator assembly (Python, implementation-dependent); 'ops_equiv_s' counts only
    operator applications at the measured per-application time (implementation-independent part).  The 'exact'
    policy has already computed every candidate step, so its chosen propagation costs nothing extra.
    """
    from hgcp.g09f_aniso import timeit
    res = []
    for name in a.cases.split(","):
        case = find_case(name)
        rec = evaluate(case)
        tau, M = case["tau"], meshes(20, 4)
        m0 = M["m0"]
        F, aa = np.asarray(case["F"], float), np.asarray(case["a"], float)
        G = force_G(F, aa)
        L0 = force_op(M["S0"], G)
        lam0 = lam_cert(sigma_cert(m0), F, aa)[0]
        ref = Reference((-4, 4, -4, 4), NREF, profile(case["kind"], case["width"]), case["centre"], case["W"], F, aa)
        Ut = ref.at(tau)
        n2 = ref.norm2(Ut)
        v = project_trig(m0, ref.U0, NREF, X0)[0].ravel()
        X0m = (L0 * (1 / lam0)).tocsr()
        mdeg = choose_degree(tau * lam0, 1e-12)[0]
        P0 = Prop(L0, lam0, tau)
        T = {"coarse_step": timeit(lambda: P0(v), 0.3, 7),
             "coarse_step_dense_output": timeit(lambda: cheb_dense(lambda x: X0m @ x, v, [0.5 * tau * lam0, tau * lam0], mdeg), 0.3, 7),
             "legendre_tails": timeit(lambda: legendre_tails(m0, v.reshape(4, -1)), 0.2, 3),
             "matvec_L0": timeit(lambda: L0 @ v, 0.2, 15)}
        Ls, J0s = Op4(M["Ss"], G), M["J0s"]

        def flag():
            R = (Ls @ a4(J0s, v)).reshape(4, -1)
            return R - C6.apply4(J0s, C6.apply4(J0s.T, R))
        T["flag_residual"] = timeit(flag, 0.2, 5)
        wm, w0 = cheb_dense(lambda x: X0m @ x, v, [0.5 * tau * lam0, tau * lam0], mdeg)
        L0v, L0m, L0e = L0 @ v, L0 @ wm, L0 @ w0
        per = {}
        for act, tup in ACT.items():
            ma = m0.refine({k: tup for k in rec["flagged_cells"]})
            tA = timeit(lambda: assemble(ma), 0.2, 3)
            La = force_op(assemble(ma), G)
            J = injection(m0, ma)
            lam_a = lam_cert(sigma_cert(ma), F, aa)[0]
            Pf, Ph = Prop(La, lam_a, tau), Prop(La, lam_a, 0.5 * tau)
            Dv = La @ a4(J, v) - a4(J, L0v)
            Dm = La @ a4(J, wm) - a4(J, L0m)
            De = La @ a4(J, w0) - a4(J, L0e)
            xa = a4(J, v)
            per[act] = {"assemble": tA, "matvec": timeit(lambda: La @ xa, 0.2, 15),
                        "first": timeit(lambda: np.linalg.norm(La @ a4(J, v) - a4(J, L0v)), 0.2, 15),
                        "sS": timeit(lambda: [np.linalg.norm(La @ a4(J, x) - a4(J, y)) for x, y in ((v, L0v), (wm, L0m), (w0, L0e))], 0.2, 15),
                        "vS": timeit(lambda: Pf(Dv) + 4 * Ph(Dm) + De, 0.3, 7),
                        "propagate": timeit(lambda: Pf(a4(J, v)), 0.3, 7),
                        "ndof": 4 * ma.ndof, "nnz": int(La.nnz), "m": Pf.m, "m_half": Ph.m}
        # uniform p+2 refinement (non-adaptive conventional reference)
        mu = AMesh.uniform(LB, 20, 20, 6, 6, 2, 2)
        Lu = force_op(assemble(mu), G)
        Pu = Prop(Lu, lam_cert(sigma_cert(mu), F, aa)[0], tau)
        Ju = injection(m0, mu)
        wu = Pu(a4(Ju, v))
        cu = project_trig(mu, Ut, NREF, X0)[0].ravel()
        eu = float(np.sqrt(((n2 - cu @ cu) + float(np.sum((cu - wu) ** 2))) / n2))
        xu = a4(Ju, v)
        T["uniform_p_propagate"] = timeit(lambda: Pu(xu), 0.3, 3)
        base_t = T["coarse_step"]["median"]
        med = lambda d: d["median"]  # noqa: E731
        ind_wall = {"first": sum(med(per[c]["assemble"]) + med(per[c]["first"]) for c in ACT),
                    "sS": sum(med(per[c]["assemble"]) + med(per[c]["sS"]) for c in ACT) + med(T["coarse_step_dense_output"]) - base_t,
                    "vS": sum(med(per[c]["assemble"]) + med(per[c]["sS"]) + med(per[c]["vS"]) for c in ACT),
                    "exact": sum(med(per[c]["assemble"]) + med(per[c]["propagate"]) for c in ACT)}
        ind_ops = {"first": sum(med(per[c]["matvec"]) * 1 for c in ACT) + 3 * med(T["matvec_L0"]) / 3,
                   "sS": sum(med(per[c]["matvec"]) * 3 for c in ACT) + 3 * med(T["matvec_L0"]),
                   "vS": sum(med(per[c]["matvec"]) * (3 + per[c]["m"] + per[c]["m_half"]) for c in ACT) + 3 * med(T["matvec_L0"]),
                   "exact": sum(med(per[c]["matvec"]) * per[c]["m"] for c in ACT)}
        pol = {}
        for nm in ("first", "sS", "vS", "exact", "conv_tail", "oracle"):
            ch = rec["selection"]["best_true"] if nm == "oracle" else rec["selection"]["choices"][nm]
            prop_t = 0.0 if nm == "exact" else med(per[ch]["propagate"])
            prop_ops = 0.0 if nm == "exact" else med(per[ch]["matvec"]) * per[ch]["m"]
            if nm == "conv_tail":
                iw, io = med(T["legendre_tails"]) + med(per[ch]["assemble"]), 0.0
            elif nm == "oracle":
                iw, io = float("nan"), float("nan")
            else:
                iw, io = ind_wall[nm] + med(T["flag_residual"]), ind_ops[nm] + med(T["flag_residual"])
            pol[nm] = {"choice": ch, "indicator_wall_s": iw, "propagate_s": prop_t, "total_wall_s": iw + prop_t,
                       "indicator_ops_equiv_s": io, "total_ops_equiv_s": io + prop_ops, "rel_err_after": rec["cands"][ch]["rel_err"],
                       "benefit_B": rec["cands"][ch]["B"], "extra_dof": per[ch]["ndof"] - 4 * m0.ndof, "m": per[ch]["m"]}
        pol["keep"] = {"choice": "keep", "indicator_wall_s": 0.0, "propagate_s": base_t, "total_wall_s": base_t,
                       "indicator_ops_equiv_s": 0.0, "total_ops_equiv_s": base_t, "rel_err_after": rec["keep_rel_err"], "benefit_B": 0.0,
                       "extra_dof": 0, "m": rec["m0"]}
        pol["uniform_p"] = {"choice": "uniform p+2", "indicator_wall_s": 0.0, "propagate_s": med(T["uniform_p_propagate"]),
                            "total_wall_s": med(T["uniform_p_propagate"]), "indicator_ops_equiv_s": 0.0,
                            "total_ops_equiv_s": med(T["uniform_p_propagate"]), "rel_err_after": eu,
                            "benefit_B": (rec["keep_rel_err"] ** 2 - eu ** 2) * n2, "extra_dof": 4 * (mu.ndof - m0.ndof), "m": Pu.m}
        res.append({"case": case, "tauLam": rec["tauLam"], "timings": T, "per_candidate": per, "policies": pol,
                    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0})
        print(name, "tauLam %.2f" % rec["tauLam"], {k: "%s err %.3e wall %.3f ops %.4f" % (p["choice"], p["rel_err_after"], p["total_wall_s"], p["total_ops_equiv_s"]) for k, p in pol.items()}, flush=True)
    pathlib.Path(a.outdir, "g09f_C7_useful.json").write_text(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    p = sub.add_parser("audit")
    p.add_argument("run_json")
    p.add_argument("--cy", type=float, default=-0.2)
    p.add_argument("--K", default="256,512,1024")
    p.add_argument("--theta", default="", help="comma list of theta keys to audit (default: all)")
    p = sub.add_parser("cases")
    p.add_argument("--set", default="A")
    p.add_argument("--fourier", action="store_true")
    p.add_argument("--part", default="", help="i/n: contiguous block i of n of the set (default: all)")
    p = sub.add_parser("useful")
    p.add_argument("--cases", default="D02_swapped,C02_swapped,A11_near_rank1_generic,B07_rotated,C11_near_rank1_generic")
    a = ap.parse_args()
    {"selftest": cmd_selftest, "audit": cmd_audit, "cases": cmd_cases, "useful": cmd_useful}[a.cmd](a)


if __name__ == "__main__":
    main()
