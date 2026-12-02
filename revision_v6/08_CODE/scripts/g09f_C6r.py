#!/usr/bin/env python3
"""G09-F C6 repeated on a resolved mesh with local anisotropic refinement (hanging-face mortars).

stage scan: one-step error of uniform even-degree bases (all force cases) vs the exact Fourier solution.
stage run : one force case on the chosen base V0.  r* = (I - P0) L* J0 v in V* = (2N0, 2N0, p0+2, p0+2);
            Doerfler-flagged V0 cells (theta) from the cellwise energy of r*; candidates keep / hx / hy /
            px(+2) / py(+2) applied to the flagged cells only (2:1 hanging faces, p-mortars); captures
            g_a, scores, formulation identities, three error measures, repeated timings.

Error measures (relative L2):
  own : candidate re-projects u0, one step in V_a, error vs the exact continuum solution E u0;
  inj : candidate starts from J_0a v (v = P0 u0, the state actually available), error vs E u0;
  semi: ||e^{tau L*} J0 v - J_a* e^{tau L_a} J_0a v||, compared with its first-order value tau r_a.
Usage: g09f_C6r.py OUTDIR scan
       g09f_C6r.py OUTDIR run --force NAME --N0 N --p0 P [--thetas 0.5,0.9]
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
from hgcp.chebyshev import choose_degree  # noqa: E402
from hgcp.g07_experiment import Reference, gaussian  # noqa: E402
from hgcp.g09f_aniso import (AMesh, Op4, Prop, assemble, force_op, injection, lam_cert,  # noqa: E402
                             project_trig, sigma_cert, timeit)
from hgcp.g09f_tensor import force_G  # noqa: E402

A = np.array([0.3, 0.2])
W = (1.0, 0.4, -0.3, 0.2)
TAU, LB, NREF, X0, CENTER = 0.05, 8.0, 128, -4.0, (0.3, -0.2)
TARGET = 1e-3
FORCES = {"anisotropic": [[1, 0], [0, 0], [0, .1]], "near_isotropic": [[1, 0], [0, 0], [0, .8]],
          "near_degenerate_axis": [[1, 0], [0, 0], [0, .999]], "near_degenerate_rot": [[1, 1e-3], [0, 0], [0, 1]],
          "near_rank1": [[1, 1], [0, 0], [0, 1e-3]]}
ACT = {"hx": (2, 1, 0, 0), "hy": (1, 2, 0, 0), "px": (1, 1, 2, 0), "py": (1, 1, 0, 2)}
DIR = {"hx": "x", "px": "x", "hy": "y", "py": "y"}


def reference(F):
    return Reference((-4, 4, -4, 4), NREF, gaussian, CENTER, W, F, A)


def errors(mesh, w, Ut, n2):
    c, imag = project_trig(mesh, Ut, NREF, X0)
    d2 = float(np.sum((w - c.ravel()) ** 2))
    p2 = max(n2 - float(np.sum(c * c)), 0.0)
    return {"e_tot": float(np.sqrt((d2 + p2) / n2)), "e_dyn": float(np.sqrt(d2 / n2)),
            "e_proj": float(np.sqrt(p2 / n2)), "imag": imag}


def apply4(J, V):
    """Scalar sparse J applied to each of the 4 components of V (4, n) -> (4, m)."""
    return (J @ V.T).T


def spec_norm(L, seed=0):
    op = LinearOperator(L.shape, matvec=lambda x: L.T @ (L @ x), dtype=float)
    v0 = np.random.default_rng(seed).normal(size=L.shape[0])
    try:
        ev = eigsh(op, k=1, which="LA", ncv=40, tol=1e-4, maxiter=2000, v0=v0, return_eigenvectors=False)
        return float(np.sqrt(ev[0])), True
    except ArpackNoConvergence as e:
        return (float(np.sqrt(np.max(e.eigenvalues))) if len(e.eigenvalues) else None), False


def scan(outdir):
    bases = [(16, 4), (20, 4), (24, 4), (12, 6), (16, 6)]
    res = {"target": TARGET, "tau": TAU, "bases": {}}
    for fname, F in FORCES.items():
        F = np.asarray(F, float)
        G = force_G(F, A)
        ref = reference(F)
        Ut = ref.at(TAU)
        n2 = ref.norm2(Ut)
        for N0, p0 in bases:
            m0 = AMesh.uniform(LB, N0, N0, p0, p0, 2, 2)
            L = force_op(assemble(m0), G)
            P = Prop(L, lam_cert(sigma_cert(m0), F, A)[0], TAU)
            v = project_trig(m0, ref.U0, NREF, X0)[0].ravel()
            e = errors(m0, P(v), Ut, n2)
            res["bases"].setdefault(f"{N0}_{p0}", {})[fname] = {**e, "m": P.m, "nnz": P.nnz, "C_pred": (P.m + 1) * P.nnz,
                                                                 "ndof": 4 * m0.ndof}
            print(fname, N0, p0, "e_tot %.3e e_dyn %.3e e_proj %.3e m %d nnz %d" % (e["e_tot"], e["e_dyn"], e["e_proj"], P.m, P.nnz), flush=True)
    ok = []
    for key, d in res["bases"].items():
        emax = max(x["e_tot"] for x in d.values())
        cmax = max(x["C_pred"] for x in d.values())
        d["_max_e_tot"], d["_max_C_pred"] = emax, cmax
        if emax <= TARGET:
            ok.append((cmax, key))
    res["chosen"] = min(ok)[1] if ok else None
    pathlib.Path(outdir, "g09f_C6r_scan.json").write_text(json.dumps(res, indent=1, default=float))
    print("chosen base", res["chosen"], flush=True)


def run(outdir, fname, N0, p0, thetas):
    t_start = time.perf_counter()
    F = np.asarray(FORCES[fname], float)
    G = force_G(F, A)
    ref = reference(F)
    Ut = ref.at(TAU)
    n2 = ref.norm2(Ut)
    s = np.linalg.svd(F, compute_uv=False)
    Gam = F.T @ F
    vH = {"x": float(abs(A[0]) + np.sqrt(Gam[0, 0])), "y": float(abs(A[1]) + np.sqrt(Gam[1, 1]))}
    top = max(vH, key=vH.get)
    res = {"force": fname, "F": F.tolist(), "a": A.tolist(), "tau": TAU, "base": {"N0": N0, "p0": p0},
           "geometry": {"s": s.tolist(), "s2_over_s1": float(s[1] / s[0]), "Gamma": Gam.tolist(),
                        "g08_degenerate_flag": bool(s[0] > 0 and (s[0] - s[1]) <= 1e-6 * s[0]),
                        "vH": vH, "screen_direction": top, "vH_gap_rel": abs(vH["x"] - vH["y"]) / max(vH.values())},
           "timer": {"perf_counter_resolution_s": time.get_clock_info("perf_counter").resolution,
                     "rule": "1 warm-up, then repeat until >= 7 calls and >= 0.2 s (3 calls for assembly)"}}
    m0 = AMesh.uniform(LB, N0, N0, p0, p0, 2, 2)
    ms = AMesh.uniform(LB, 2 * N0, 2 * N0, p0 + 2, p0 + 2, 1, 1)
    msd = {"x": m0.refine({k: (2, 1, 2, 0) for k in range(m0.ncell)}),
           "y": m0.refine({k: (1, 2, 0, 2) for k in range(m0.ncell)})}
    # ---------------------------------------------------------------- base V0 and enriched V*
    S0 = assemble(m0)
    L0 = force_op(S0, G)
    lam0 = lam_cert(sigma_cert(m0), F, A)
    P0 = Prop(L0, lam0[0], TAU)
    v = project_trig(m0, ref.U0, NREF, X0)[0]                    # (4, n0)
    vf = v.ravel()
    w0 = P0(vf)
    L0v = (L0 @ vf).reshape(4, -1)
    t_asm_s = timeit(lambda: assemble(ms), 0.2, 2)
    Ss = assemble(ms)
    Ls = Op4(Ss, G)                                   # matrix-free: V* is never propagated in practice
    J0s = injection(m0, ms)
    lam_s = lam_cert(sigma_cert(ms), F, A)

    def residual(Lst, J):
        R = (Lst @ apply4(J, v).ravel()).reshape(4, -1)
        return R - apply4(J, apply4(J.T, R))

    R_s = residual(Ls, J0s)
    rn = float(np.linalg.norm(R_s))
    amp = float(np.linalg.norm(Ls @ apply4(J0s, v).ravel())) / rn      # cancellation amplification of r*
    t_res_s = timeit(lambda: residual(Ls, J0s))
    Ps = Prop(Ls, lam_s[0], TAU)
    t0 = time.perf_counter()
    w_star = Ps(apply4(J0s, v).ravel())
    t_prop_s = time.perf_counter() - t0
    res["star"] = {"ndof": int(Ls.shape[0]), "nnz_scalar_S": Ls.nnz_scalar, "m": Ps.m, "amplification_LJv_over_r": amp, "lam_basis_free": lam_s[0], "lam_g06": lam_s[1],
                   "t_assemble": t_asm_s, "t_residual": t_res_s, "t_prop_single_s": t_prop_s, "r_norm": rn,
                   "P0r_rel": float(np.linalg.norm(apply4(J0s.T, R_s)) / rn)}
    # directional enriched spaces (what a geometry-screened evaluation needs)
    Rd, Jd, star_dir = {}, {}, {}
    for d, md in msd.items():
        Sd = assemble(md)
        Ld = Op4(Sd, G)
        Jd[d] = injection(m0, md)
        Rd[d] = residual(Ld, Jd[d])
        star_dir[d] = {"ndof": int(Ld.shape[0]), "nnz_scalar_S": Ld.nnz_scalar, "t_residual": timeit(lambda: residual(Ld, Jd[d])),
                       "t_assemble": timeit(lambda: assemble(md), 0.2, 3), "r_norm": float(np.linalg.norm(Rd[d]))}
        del Ld, Sd
    res["star_dir"] = star_dir
    # cellwise defect energy on V0 cells
    par_s = m0.owner()[ms.ix0, ms.iy0]
    e_s = np.add.reduceat((R_s ** 2).sum(0), ms.offsets[:-1])
    eta2 = np.bincount(par_s, weights=e_s, minlength=m0.ncell)
    eta2_d = {}
    for d, md in msd.items():
        pd_ = m0.owner()[md.ix0, md.iy0]
        eta2_d[d] = np.bincount(pd_, weights=np.add.reduceat((Rd[d] ** 2).sum(0), md.offsets[:-1]), minlength=m0.ncell)

    def doerfler(e2, theta):
        order = np.argsort(-e2, kind="stable")
        cum = np.cumsum(e2[order])
        n = int(np.searchsorted(cum, theta * cum[-1]) + 1)
        return [int(k) for k in order[:n]], float(cum[n - 1] / cum[-1])

    # ---------------------------------------------------------------- candidate evaluation
    TAUS = (TAU, TAU / 4, TAU / 16, TAU / 64, TAU / 256)
    c_star = project_trig(ms, ref.U0, NREF, X0)[0]                  # P* u0, for projection consistency
    w0_tau = [Prop(L0, lam0[0], tk)(vf) for tk in TAUS]
    ws_tau = [w_star] + [Prop(Ls, lam_s[0], tk)(apply4(J0s, v).ravel()) for tk in TAUS[1:]]
    del Ls, Ss
    L0L0v = (L0 @ L0v.ravel()).reshape(4, -1)

    def build(ma, label, need_dir=None):
        """Everything except propagation timing; returns (record, timing context)."""
        rec = {"label": label, "ncell": ma.ncell}
        stt = {}
        rec["t_assemble"] = timeit(lambda: assemble(ma), 0.2, 3)
        Sa = assemble(ma, stats=stt)
        rec["segments"], rec["nonconforming_segments"] = stt["segments"], stt["nonconforming_segments"]
        La = force_op(Sa, G)
        tw = ma.trace_weights()
        rec["skew_rel"] = float(abs(La + La.T).max() / abs(La).max())
        rec["trace_rows_rel"] = float(max(np.abs(tw @ Sa[j]).max() for j in (0, 1)) / (max(abs(Sa[j]).max() for j in (0, 1)) * tw.max()))
        sig = sigma_cert(ma)
        bf, g06 = lam_cert(sig, F, A)
        P = Prop(La, bf, TAU)
        lam_act, conv = spec_norm(La)
        rec.update({"ndof": int(La.shape[0]), "nnz": int(La.nnz), "sigma": sig.tolist(), "lam_basis_free": bf, "lam_g06": g06,
                    "lam_actual": lam_act, "lam_actual_converged": conv, "lam_bf_over_actual": bf / lam_act if lam_act else None,
                    "m": P.m, "m_if_g06": choose_degree(TAU * g06, 1e-12)[0], "cheb_tail": P.tail, "C_pred": (P.m + 1) * P.nnz})
        J0a = injection(m0, ma)
        Jas = injection(ma, ms)
        rec["JtJ_minus_I"] = float(max(abs(J.T @ J - sp.eye(J.shape[1])).max() for J in (J0a, Jas)))
        # captures: via V* and the intrinsic (Galerkin) two-level defect D v = (L_a J_0a - J_0a L_0) v
        Ga = apply4(Jas.T, R_s)
        g = float(np.linalg.norm(Ga))
        ra = float(np.linalg.norm(R_s - apply4(Jas, Ga)))
        vin = apply4(J0a, v)
        Dv = (La @ vin.ravel()).reshape(4, -1) - apply4(J0a, L0v)
        rec.update({"g": g, "Delta": TAU * g, "r_a": ra, "pyth_gap_rel": abs(rn * rn - g * g - ra * ra) / (rn * rn),
                    "g_intrinsic": float(np.linalg.norm(Dv)), "capture_identity_rel": float(np.linalg.norm(Ga - Dv) / rn),
                    "capture_identity_rel_LJv": float(np.linalg.norm(Ga - Dv) / (rn * amp))})
        # second-order two-level term: (L_a D + D L_0) v, with D L_0 v = L_a J (L_0 v) - J L_0 (L_0 v)
        LaDv = (La @ Dv.ravel()).reshape(4, -1)
        DL0v = (La @ apply4(J0a, L0v).ravel()).reshape(4, -1) - apply4(J0a, L0L0v)
        rec["Delta_2nd_order"] = float(np.linalg.norm(TAU * Dv + 0.5 * TAU * TAU * (LaDv + DL0v)))
        ctx = {"P": P, "Jas": Jas}
        if need_dir is not None:
            Jad = injection(ma, msd[need_dir])
            Gd = apply4(Jad.T, Rd[need_dir])
            rec["g_dir_star"] = float(np.linalg.norm(Gd))
            rec["dir_star_identity_rel"] = float(np.linalg.norm(Gd - Dv) / rn)
            rec["dir_star_identity_rel_LJv"] = float(np.linalg.norm(Gd - Dv) / (rn * amp))
            ctx["Jad"] = Jad
        # propagations and errors
        va = project_trig(ma, ref.U0, NREF, X0)[0].ravel()
        ctx["va"] = va
        rec["projection_consistency_rel"] = float(np.linalg.norm(apply4(Jas.T, c_star) - va.reshape(4, -1)) / np.linalg.norm(va))
        w_own = P(va)
        tv = (va.reshape(4, -1) @ tw)
        rec["trace_drift_rel"] = float(np.abs((w_own.reshape(4, -1) @ tw) - tv).max() / np.abs(tv).max())
        rec["trace_drift_within_tail"] = bool(rec["trace_drift_rel"] * np.abs(tv).max() <= P.tail * np.linalg.norm(va) * np.sqrt(ma.L * ma.L) + 1e-14)
        rec["err_own"] = errors(ma, w_own, Ut, n2)
        rows = []
        for k, tk in enumerate(TAUS):
            Pk = P if k == 0 else Prop(La, bf, tk)
            wk = Pk(vin.ravel())
            if k == 0:
                rec["err_inj"] = errors(ma, wk, Ut, n2)
            E_2 = float(np.linalg.norm(wk - apply4(J0a, w0_tau[k].reshape(4, -1)).ravel()))
            E_s = float(np.linalg.norm(ws_tau[k] - apply4(Jas, wk.reshape(4, -1)).ravel()))
            rows.append({"tau": tk, "two_level_E": E_2, "semi_E": E_s,
                         "two_level_over_first_order": E_2 / (tk * g) if g > 1e-10 * rn else None,
                         "semi_over_first_order": E_s / (tk * ra) if ra > 1e-10 * rn else None})
        rec["tau_sequence"] = rows
        rec.update({"semi_E": rows[0]["semi_E"], "semi_err": rows[0]["semi_E"] / float(np.linalg.norm(w_star)),
                    "semi_over_first_order": rows[0]["semi_over_first_order"], "two_level_E": rows[0]["two_level_E"],
                    "two_level_over_first_order": rows[0]["two_level_over_first_order"],
                    "two_level_over_2nd_order": rows[0]["two_level_E"] / rec["Delta_2nd_order"] if rec["Delta_2nd_order"] > 0 else None})
        return rec, ctx

    def interleaved(fns, min_total=0.3, min_rep=15, max_rep=2000):
        """Round-robin timing (one warm-up each): slow drifts affect every entry alike."""
        for f in fns.values():
            f()
        ts = {k: [] for k in fns}
        while True:
            for k, f in fns.items():
                t1 = time.perf_counter_ns()
                f()
                ts[k].append((time.perf_counter_ns() - t1) * 1e-9)
            n = len(next(iter(ts.values())))
            if n >= max_rep or all(len(x) >= min_rep and sum(x) >= min_total for x in ts.values()):
                break
        out = {}
        for k, x in ts.items():
            x = np.asarray(x)
            q1, med, q3 = np.percentile(x, [25, 50, 75])
            out[k] = {"median": float(med), "q1": float(q1), "q3": float(q3), "min": float(x.min()), "max": float(x.max()),
                      "n": int(x.size), "total": float(x.sum()), "rel_iqr": float((q3 - q1) / med)}
        return out

    def timings(recs, ctxs):
        tp = interleaved({k: (lambda c=c: c["P"](c["va"])) for k, c in ctxs.items()})
        tm = interleaved({k: (lambda c=c: c["P"].X @ c["va"]) for k, c in ctxs.items()}, 0.2, 15)
        for k, r in recs.items():
            r["t_prop"], r["t_matvec"] = tp[k], tm[k]
            r["t_prop_over_m1_matvec"] = tp[k]["median"] / ((r["m"] + 1) * tm[k]["median"])
        tc = interleaved({k: (lambda c=c: np.linalg.norm(apply4(c["Jas"].T, R_s))) for k, c in ctxs.items() if k != "keep"}, 0.2, 15)
        td = interleaved({k: (lambda c=c, d=DIR[k]: np.linalg.norm(apply4(c["Jad"].T, Rd[d]))) for k, c in ctxs.items() if k != "keep"}, 0.2, 15)
        for k in tc:
            recs[k]["t_capture"], recs[k]["t_capture_dir"] = tc[k], td[k]

    keep, keep_ctx = build(m0, "keep")
    res["keep"] = keep
    res["theta"] = {}
    for theta in thetas:
        flagged, frac = doerfler(eta2, theta)
        tr = {"flagged": len(flagged), "flagged_cells": flagged, "flagged_fraction_cells": len(flagged) / m0.ncell,
              "flagged_fraction_r2": frac, "flag_overlap_dir": {}}
        for d in ("x", "y"):
            fd, _ = doerfler(eta2_d[d], theta)
            tr["flag_overlap_dir"][d] = len(set(fd) & set(flagged)) / len(set(fd) | set(flagged))
        cands, ctxs = {}, {}
        for a, act in ACT.items():
            cands[a], ctxs[a] = build(m0.refine({k: act for k in flagged}), a, need_dir=DIR[a])
        keep_t = {"label": "keep", "m": keep["m"]}
        timings({"keep": keep_t, **cands}, {"keep": keep_ctx, **ctxs})
        tr["keep_timing"] = {k: keep_t[k] for k in ("t_prop", "t_matvec", "t_prop_over_m1_matvec")}
        for a in ACT:
            c = cands[a]
            print(fname, theta, a, "g %.3e e_own %.3e e_inj %.3e m %d nnz %d t %.4f (keep %.4f)" % (
                c["g"], c["err_own"]["e_tot"], c["err_inj"]["e_tot"], c["m"], c["nnz"], c["t_prop"]["median"],
                keep_t["t_prop"]["median"]), flush=True)
        tr["cands"] = cands
        keep_view = dict(keep, t_prop=keep_t["t_prop"])
        tr["summary"] = summarize(keep_view, cands, top)
        scr = [f"h{top}", f"p{top}"]
        tr["summary"]["decision_cost"] = {
            "exhaustive_s": t_res_s["median"] + sum(cands[a]["t_capture"]["median"] for a in ACT),
            "screened_s": star_dir[top]["t_residual"]["median"] + sum(cands[a]["t_capture_dir"]["median"] for a in scr),
            "keep_prop_s": keep_t["t_prop"]["median"],
            "note": "residual apply + captures with operators and injections prebuilt; assembly times reported separately"}
        res["theta"][str(theta)] = tr
        del ctxs
    res["keep_drift_check"] = [res["theta"][th]["keep_timing"]["t_prop"]["median"] for th in res["theta"]]
    # global checks
    allc = [keep] + [c for t_ in res["theta"].values() for c in t_["cands"].values()]
    res["formulation_max"] = {k: max(float(c[k]) for c in allc if c.get(k) is not None)
                              for k in ("pyth_gap_rel", "capture_identity_rel", "skew_rel", "trace_rows_rel", "JtJ_minus_I")}
    for k in ("dir_star_identity_rel", "dir_star_identity_rel_LJv", "capture_identity_rel_LJv", "projection_consistency_rel",
              "trace_drift_rel"):
        res["formulation_max"][k] = max(float(c[k]) for c in allc if k in c)
    res["formulation_max"]["P0r_rel"] = res["star"]["P0r_rel"]
    res["formulation_max"]["trace_drift_all_within_tail"] = bool(all(c["trace_drift_within_tail"] for c in allc))
    res["errors_max"] = {"own": max(c["err_own"]["e_tot"] for c in allc), "inj": max(c["err_inj"]["e_tot"] for c in allc)}
    res["target_met"] = bool(max(res["errors_max"].values()) <= TARGET)
    res["lam_bf_over_actual_range"] = [min(c["lam_bf_over_actual"] for c in allc if c["lam_bf_over_actual"]),
                                       max(c["lam_bf_over_actual"] for c in allc if c["lam_bf_over_actual"])]
    res["wall_s"] = time.perf_counter() - t_start
    pathlib.Path(outdir, f"g09f_C6r_{fname}.json").write_text(json.dumps(res, indent=1, default=float))
    print("formulation", {k: "%.1e" % v for k, v in res["formulation_max"].items()}, "errors_max", res["errors_max"],
          "target_met", res["target_met"], "wall %.1f" % res["wall_s"], flush=True)


def summarize(keep, cands, top):
    """Rankings by capture, predicted/measured score and empirical error reduction per second."""
    C0, t0 = keep["C_pred"], keep["t_prop"]
    e0o, e0i = keep["err_own"]["e_tot"], keep["err_inj"]["e_tot"]
    rows = {}
    for a, c in cands.items():
        dC = c["C_pred"] - C0
        dt = c["t_prop"]["median"] - t0["median"]
        unc = np.hypot(c["t_prop"]["q3"] - c["t_prop"]["q1"], t0["q3"] - t0["q1"]) / 1.349
        D2 = c["Delta"] ** 2
        rows[a] = {"dC_pred": dC, "dt_meas": dt, "dt_resolved": bool(dt > 3 * unc), "dt_over_dC": dt / dC if dC else None,
                   "score_pred": D2 / dC if dC > 0 else ("dominates" if D2 > 0 else "no_gain_no_cost"),
                   "score_meas": D2 / dt if dt > 0 else None,
                   "red_own": e0o - c["err_own"]["e_tot"], "red_inj": e0i - c["err_inj"]["e_tot"],
                   "benefit_own_per_s": (e0o - c["err_own"]["e_tot"]) / dt if dt > 0 else None,
                   "benefit_inj_per_s": (e0i - c["err_inj"]["e_tot"]) / dt if dt > 0 else None,
                   "benefit_own_per_pred": (e0o - c["err_own"]["e_tot"]) / dC if dC > 0 else None,
                   "semi_sq_reduction_over_Delta2": (keep["semi_E"] ** 2 - c["semi_E"] ** 2) / D2 if D2 > 0 else None,
                   "c_time_per_unit_cost": c["t_prop"]["median"] / c["C_pred"]}

    def best(key, fn=max):
        vals = {a: r[key] for a, r in rows.items() if isinstance(r[key], float)}
        dom = [a for a, r in rows.items() if r[key] == "dominates"]
        if dom:
            return max(dom, key=lambda a: cands[a]["g"])
        return fn(vals, key=vals.get) if vals else None

    out = {"rows": rows, "best_capture": max(cands, key=lambda a: cands[a]["g"]),
           "best_score_pred": best("score_pred"), "best_score_meas": best("score_meas"),
           "best_error_own": min(cands, key=lambda a: cands[a]["err_own"]["e_tot"]),
           "best_error_inj": min(cands, key=lambda a: cands[a]["err_inj"]["e_tot"]),
           "best_benefit_own_per_s": best("benefit_own_per_s"), "best_benefit_inj_per_s": best("benefit_inj_per_s"),
           "screen": [f"h{top}", f"p{top}"]}
    out["screen_contains_best_score_pred"] = out["best_score_pred"] in out["screen"]
    out["screen_contains_best_benefit_own"] = out["best_benefit_own_per_s"] in out["screen"]
    out["screen_contains_best_benefit_inj"] = out["best_benefit_inj_per_s"] in out["screen"]
    names = list(cands)
    sp_ = [rows[a]["score_pred"] if isinstance(rows[a]["score_pred"], float) else np.inf for a in names]
    for k in ("benefit_own_per_s", "benefit_inj_per_s"):
        b = [rows[a][k] if rows[a][k] is not None else -np.inf for a in names]
        out[f"spearman_score_pred_vs_{k}"] = float(spearmanr(sp_, b).correlation)
    out["spearman_capture_vs_red_inj"] = float(spearmanr([cands[a]["g"] for a in names], [rows[a]["red_inj"] for a in names]).correlation)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("stage", choices=("scan", "run"))
    ap.add_argument("--force", choices=list(FORCES))
    ap.add_argument("--N0", type=int)
    ap.add_argument("--p0", type=int)
    ap.add_argument("--thetas", default="0.5,0.9")
    a = ap.parse_args()
    if a.stage == "scan":
        scan(a.outdir)
    else:
        run(a.outdir, a.force, a.N0, a.p0, [float(x) for x in a.thetas.split(",")])


if __name__ == "__main__":
    main()
