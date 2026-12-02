"""G13-DW analysis (registration F with Amendment L): references and their numerical uncertainty, gates C1-C3, decisions D1-D3, method
table at the registered times t_k = kT/10.  Deterministic: no random numbers are drawn."""
import numpy as np
from .g13dw import registry, MODELS, OBS, EPS, Z95, times_k
from .g13dw_model import params_from
from .util import load_unit
QOBS = {"p2": 0, "re": 1, "im": 2}
NEFF_MIN = 20.0                                        # G12-G certification: Kish n_eff of the squared per-draw corrections                         # q_observables order: p2, re_c12, im_c12, ad_x, ad_z (up = 1/2 + ad_x + ad_z)


def _cat(e, se, u):
    if e is None: return None
    if abs(e) + Z95 * se + u <= EPS: return "A"
    return "B" if abs(e) - Z95 * se - u > EPS else "U"


def _idx(t, tk): return [int(np.argmin(np.abs(np.asarray(t) - x))) for x in tk]


def _pb(units, tk):
    from mqcle.propagation import block_statistics
    Bs = [a["block_rho_re"] + 1j * a["block_rho_im"] for a in units]; As = [a["block_adiabatic"] for a in units]; n = len(units)
    B = np.concatenate(Bs, axis=1) / n; A = np.concatenate(As, axis=1) / n; Bt = B.shape[1]; rho0 = np.diag([1.0, 0.0])
    cvB = B - B[0][None] + rho0[None, None] / Bt; cvA = A - A[0][None] + np.array([1.0, 0.0])[None, None] / Bt     # scripts/11 l. 197-198
    ii = _idx(units[0]["t"], tk); out = {}
    for o, X in (("p2", np.real(cvB[..., 1, 1])), ("re", np.real(B[..., 0, 1])), ("im", np.imag(B[..., 0, 1])), ("up", cvA[..., 1])):
        st = block_statistics(X); out[o] = (np.asarray(st["mean"])[ii], np.asarray(st["sem"])[ii])
    out["_curve"] = {"t": units[0]["t"], "p2": block_statistics(np.real(cvB[..., 1, 1]))["mean"]}
    return out


def analyze(cfg, d, root=None):
    U = registry(cfg); L = {u["uid"]: load_unit(d, u["uid"]) for u in U}; done = {k: v for k, v in L.items() if v is not None}
    fps = sorted({m["code_fingerprint"] for m, _ in done.values()}); srcs = sorted({m["src_sha"] for m, _ in done.values()})
    inf = {"units_registered": len(U), "units_complete": len(done), "missing": [u["uid"] for u in U if u["uid"] not in done],
           "finite": all(m["finite"] for m, _ in done.values()), "code_fingerprints": fps, "src_hashes": srcs,
           "platforms": sorted({m["platform"] for m, _ in done.values()}), "cpu_hours": round(sum(m["seconds"] for m, _ in done.values()) / 3600, 2)}
    inf["pass"] = inf["units_complete"] == inf["units_registered"] and inf["finite"] and len(fps) == 1 and len(srcs) == 1
    T = float(cfg["T"]); tk = times_k(T); res = {"infrastructure": inf, "T": T, "times": tk, "models": {}, "gates": {}, "decisions": {}}
    G = cfg["gates"]
    for m in MODELS:
        R = res["models"][m] = {"params": params_from(cfg["model"], m).as_dict()}
        get = lambda uid: done.get(uid, (None, None))[1]
        qm = {v: get(f"QM_{m}_{v}") for v in cfg["qm"]["variants"]}; qs = {v: get(f"QS_{m}_{v}") for v in cfg.get(f"qs_{m}", cfg["qs"])["variants"]}
        if qm["base"] is None or qs["base"] is None: continue
        ik = _idx(qm["base"]["t"], tk); R["curves"] = {"t": qm["base"]["t"], "qm": {o: qm["base"][o] for o in OBS + ("right",)}, "qcle": {o: qs["base"][o] for o in OBS + ("right",)}}
        uQM = {o: np.max([np.abs(qm[v][o] - qm["base"][o]) for v in qm if v != "base" and qm[v] is not None], axis=0) for o in OBS + ("right",)}
        ref_v = [v for v in qs if v not in ("base", "gh", "gh_dt2") and qs[v] is not None]                     # grid and step refinements of the base run
        uQ = {o: np.max([np.abs(qs[v][o] - qs["base"][o]) for v in ref_v], axis=0) for o in OBS + ("right",)}; R["u_Q_variants"] = ref_v
        R["u_QM_max"] = {o: float(np.max(uQM[o][ik])) for o in uQM}; R["u_Q_max"] = {o: float(np.max(uQ[o][ik])) for o in uQ}
        R["qcle_diagnostics"] = {"trace_drift": float(np.ptp(qs["base"]["trace"])), "herm_max": float(np.max(qs["base"]["herm"])), "bmass_R_max": float(np.max(qs["base"]["bmass_R"])),
                                 "bmass_P_max": float(np.max(qs["base"]["bmass_P"])), "qm_norm_drift": float(np.ptp(qm["base"]["norm"])), "qm_bmass_max": float(np.max(qm["base"]["bmass"]))}
        if m == "HO":
            c1 = {o: float(np.max(np.abs(qs["base"][o] - qm["base"][o]))) for o in ("p2", "re", "im")}
            res["gates"]["C1"] = {"max_abs_strang_minus_qm": c1, "tol": G["C1"], "pass": all(v <= G["C1"] for v in c1.values())}
        gh, a, b = get(f"GH_{m}"), qs.get("gh"), qs.get("gh_dt2")
        if gh is not None and a is not None and b is not None:
            jg = _idx(a["t"], gh["t"]); rich = {o: (4 * b[o][jg] - a[o][jg]) / 3 for o in OBS + ("right",)}
            dev = {o: float(np.max(np.abs(gh[o] - rich[o]))) for o in rich}; rs = float(np.max(gh["resid"]))
            res["gates"].setdefault("C2", {})[m] = {"max_abs_gh_minus_richardson_strang": dev, "max_frame_residual": rs, "max_hermite_order": float(np.max(gh["max_order"])),
                                                     "pass": dev["p2"] <= G["C2"] and rs <= G["C2_resid"]}
            R["curves"]["gh"] = {"t": gh["t"], **{o: gh[o] for o in OBS + ("right",)}}
        rows = []; qv = {o: qm["base"][o][ik] for o in OBS}; sv = {o: qs["base"][o][ik] for o in OBS}
        def put(method, o, vals, ses, neff=None):
            for j, t in enumerate(tk):
                v, s = float(vals[j]), float(ses[j]); eq, em = v - float(sv[o][j]), v - float(qv[o][j]); uq, um = float(uQ[o][ik[j]]), float(uQM[o][ik[j]])
                ne = None if neff is None else float(neff[j]); unc = ne is not None and ne < NEFF_MIN
                rows.append({"model": m, "t": t, "obs": o, "method": method, "value": v, "se": s, "e_qcle": eq, "e_qm": em, "cat_qcle": "X" if unc else _cat(eq, s, uq),
                             "cat_qm": "X" if unc else _cat(em, s, um), "u_qcle": uq, "u_qm": um, "neff": ne})
        for o in OBS: put("QCLE (Strang)", o, sv[o], np.zeros(10)); put("quantum", o, qv[o], np.zeros(10))
        if gh is not None:
            jg = _idx(gh["t"], tk)
            for o in OBS: put("GH coefficients", o, gh[o][jg], np.zeros(10))
        pbu = [get(u["uid"]) for u in U if u["kind"] == "PB" and u["model"] == m]
        if pbu and all(x is not None for x in pbu):
            P = _pb(pbu, tk); R["curves"]["pb"] = P["_curve"]
            for o in OBS: put("PBME (projected)", o, *P[o])
        fu = [get(u["uid"]) for u in U if u["kind"] == "PF" and u["model"] == m]; qu = [get(u["uid"]) for u in U if u["kind"] == "PQ" and u["model"] == m]
        if fu and all(x is not None for x in fu):
            F = np.concatenate([x["obs"] for x in fu], axis=-1); fm, fs = F.mean(-1), F.std(-1, ddof=1) / np.sqrt(F.shape[-1])
            for i, o in enumerate(OBS): put("PF-PBME", o, fm[:, i], fs[:, i])
            if qu and all(x is not None for x in qu):
                dl, ol = [], []
                for x in qu:
                    B = x["dO"].shape[-1] // 4; dO = x["dO"].reshape(x["dO"].shape[:2] + (4, B)).mean(2); O = x["O"].reshape(x["O"].shape[:2] + (4, B)).mean(2)
                    dl.append(np.concatenate([dO[:, :3], (dO[:, 3] + dO[:, 4])[:, None]], 1)); ol.append(np.concatenate([O[:, :3], (0.5 + O[:, 3] + O[:, 4])[:, None]], 1))
                Dd, Oo = np.concatenate(dl, -1), np.concatenate(ol, -1); dm, ds = Dd.mean(-1), Dd.std(-1, ddof=1) / np.sqrt(Dd.shape[-1])
                om, osd = Oo.mean(-1), Oo.std(-1, ddof=1) / np.sqrt(Oo.shape[-1])
                w2 = Dd ** 2; ne = np.where(w2.sum(-1) > 0, w2.sum(-1) ** 2 / np.maximum((w2 ** 2).sum(-1), 1e-300), np.inf)
                for i, o in enumerate(OBS): put("PF-CCT", o, fm[:, i] + dm[:, i], np.sqrt(fs[:, i] ** 2 + ds[:, i] ** 2), ne[:, i])
                R["pf_correction_neff"] = {o: ne[:, i].tolist() for i, o in enumerate(OBS)}
                R["pf_consistency_max_abs_z"] = float(np.max(np.abs(om - fm) / np.sqrt(osd ** 2 + fs ** 2)))
                R["pf_correction_mean"] = {o: dm[:, i].tolist() for i, o in enumerate(OBS)}; R["pf_correction_se"] = {o: ds[:, i].tolist() for i, o in enumerate(OBS)}
                ref = get(f"PQ_{m}_refine")
                if ref is not None:
                    Bq = ref["dO_h"].shape[-1] // 4; f = lambda z: z.reshape(z.shape[:2] + (4, Bq)).mean(2).mean(-1)
                    R["pf_refine_max_abs_dDelta"] = float(np.max(np.abs(f(ref["dO_h"]) - f(ref["dO_h2"])))); R["pf_refine_trace_corr_max"] = float(np.max(np.abs(ref["dO_h"][:, 5])))
        R["rows"] = rows; R["right_tk"] = {"qm": qm["base"]["right"][ik].tolist(), "qcle": qs["base"]["right"][ik].tolist()}
        if m == "DW":
            gap = [abs(float(sv["p2"][j] - qv["p2"][j])) - float(uQ["p2"][ik[j]]) - float(uQM["p2"][ik[j]]) for j in range(10)]
            c3 = {"u_QM_p2_max": R["u_QM_max"]["p2"], "u_Q_p2_max": R["u_Q_max"]["p2"], "tol_QM": G["C3_QM"], "tol_Q": G["C3_Q"],
                  "u_Q_p2_tk": [float(uQ["p2"][i]) for i in ik]}
            c3["pass"] = c3["u_QM_p2_max"] <= G["C3_QM"]                                                # Amendment L: C3a gate (quantum)
            c3["qcle_within_tol_tk"] = [tk[j] for j in range(10) if c3["u_Q_p2_tk"][j] <= G["C3_Q"]]; res["gates"]["C3"] = c3   # C3b: reported
            cells = [tk[j] for j in range(10) if gap[j] >= G["D1"]]
            res["decisions"]["D1"] = {"resolved_gap_p2": gap, "max": max(gap), "threshold": G["D1"], "established": max(gap) >= G["D1"] and c3["pass"], "cells": cells}
            d3 = {}
            for meth in ("GH coefficients", "PF-CCT"):
                rr = [r for r in rows if r["method"] == meth and r["obs"] == "p2" and r["t"] in cells]
                d3[meth] = bool(rr) and all(r["cat_qcle"] != "X" and abs(r["e_qcle"]) + Z95 * r["se"] < abs(r["e_qm"]) - Z95 * r["se"] for r in rr)
            res["decisions"]["D3"] = {"by_method": d3, "wording_allowed": res["decisions"]["D1"]["established"] and all(d3.values())}
    return res
