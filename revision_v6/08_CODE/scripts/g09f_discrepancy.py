#!/usr/bin/env python3
r"""Why the hierarchical residual can rank refinement directions differently from the continuum error.

Exact one-step identity (V0 c Va c V*, v = P0 u0, w0 = e^{tau L0} v, wa = e^{tau La} J v, dw = wa - J w0,
e = E(tau) u0 - w the continuum error, so e_a = e_0 - dw):
    B_a := ||e_0||^2 - ||e_a||^2 = 2 <e_0, dw> - ||dw||^2.
Because dw lies in Va c V*, <e_0, dw> = <P* e_0, dw> and P* e_0 = eps + delta0 with
    eps    = P* E(tau) u0 - e^{tau L*} J v   (inherited error (I - P0) u0, carried by the fine dynamics),
    delta0 = e^{tau L*} J v - J w0            (keep's dynamic error against the fine evolution of v),
so B_a = B_dyn + B_inh, B_dyn = 2 <delta0, dw> - ||dw||^2 = E*_0^2 - E*_a^2, B_inh = 2 <eps, dw>.
Against the first-order capture Delta_a = tau ||D v|| (D = La J - J L0):
    B_a = Delta_a^2 rho_a^2 (kappa_dyn + kappa_inh),  rho_a = ||dw|| / Delta_a,  kappa_* = B_* / ||dw||^2.
The hierarchical score Delta_a^2 / dC assumes rho = kappa_dyn = 1, kappa_inh = 0; as tau -> 0 the dynamic part is
the residual-decomposition (Pythagoras) identity, so rho, kappa_dyn -> 1, but B_inh never enters the residual.

Subcommands
  factor RUN_JSON [--cx --cy]   factors for every recorded candidate (flagged cells read from the run record)
  phase1d                        pure transport in P_x: defect vs sub-cell phase, Duhamel integrand along the step
  phase2d --force NAME           y-centre scanned across one cell: direction decision of each indicator vs the truth
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_CODE"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import g09f_C6r as C  # noqa: E402
from hgcp.g07_experiment import Reference, gaussian  # noqa: E402
from hgcp.g09f_aniso import AMesh, Op4, Prop, assemble, force_op, injection, lam_cert, project_trig, sigma_cert  # noqa: E402
from hgcp.g09f_tensor import force_G  # noqa: E402

TAU = C.TAU


def a4(J, x):
    return C.apply4(J, np.asarray(x).reshape(4, -1)).ravel()


class Base:
    """Data-independent operators: V0, matrix-free V*, injection, certified Lambdas, cached propagators."""

    def __init__(self, F, a, m0, ms):
        self.F, self.a = np.asarray(F, float), np.asarray(a, float)
        self.G = force_G(self.F, self.a)
        self.m0, self.ms = m0, ms
        self.L0 = force_op(assemble(m0), self.G)
        self.lam0 = lam_cert(sigma_cert(m0), self.F, self.a)[0]
        self.Ls = Op4(assemble(ms), self.G)
        self.lams = lam_cert(sigma_cert(ms), self.F, self.a)[0]
        self.J0s = injection(m0, ms)
        self._p0 = {}
        self.C0 = (self.prop0(TAU).m + 1) * self.L0.nnz

    def prop0(self, s):
        key = round(float(s), 15)
        if key not in self._p0:
            self._p0[key] = Prop(self.L0, self.lam0, s)
        return self._p0[key]


class State:
    """Data-dependent quantities for one initial condition."""

    def __init__(self, b, centre, profile=gaussian, W=C.W):
        self.ref = Reference((-4, 4, -4, 4), C.NREF, profile, centre, W, b.F, b.a)
        self.Ut = self.ref.at(TAU)
        self.n2 = self.ref.norm2(self.Ut)
        self.v = project_trig(b.m0, self.ref.U0, C.NREF, C.X0)[0].ravel()
        self.w0 = b.prop0(TAU)(self.v)
        self.wmid = b.prop0(TAU / 2)(self.v)
        vs = a4(b.J0s, self.v)
        self.wstar = Prop(b.Ls, b.lams, TAU)(vs)
        self.cstar = project_trig(b.ms, self.Ut, C.NREF, C.X0)[0].ravel()
        Jw0 = a4(b.J0s, self.w0)
        self.Pe0, self.eps, self.delta0 = self.cstar - Jw0, self.cstar - self.wstar, self.wstar - Jw0
        self.e0sq = (self.n2 - self.cstar @ self.cstar) + self.Pe0 @ self.Pe0
        c0 = project_trig(b.m0, self.Ut, C.NREF, C.X0)[0].ravel()
        self.e0sq_V0 = (self.n2 - c0 @ c0) + float(np.sum((c0 - self.w0) ** 2))
        R = (b.Ls @ vs).reshape(4, -1)
        self.rs = R - C.apply4(b.J0s, C.apply4(b.J0s.T, R))


def doerfler(b, st, theta):
    par = b.m0.owner()[b.ms.ix0, b.ms.iy0]
    eta2 = np.bincount(par, weights=np.add.reduceat((st.rs ** 2).sum(0), b.ms.offsets[:-1]), minlength=b.m0.ncell)
    order = np.argsort(-eta2, kind="stable")
    cum = np.cumsum(eta2[order])
    return [int(k) for k in order[:int(np.searchsorted(cum, theta * cum[-1]) + 1)]]


def candidate(b, st, ma, s_grid=None, exact_states=None):
    La = force_op(assemble(ma), b.G)
    Pa = Prop(La, lam_cert(sigma_cert(ma), b.F, b.a)[0], TAU)
    J0a, Jas = injection(b.m0, ma), injection(ma, b.ms)

    def Dnorm(w):
        return float(np.linalg.norm(La @ a4(J0a, w) - a4(J0a, b.L0 @ w)))

    f0, fm, fe = Dnorm(st.v), Dnorm(st.wmid), Dnorm(st.w0)
    wa = Pa(a4(J0a, st.v))
    dw = wa - a4(J0a, st.w0)
    dws = a4(Jas, dw)
    E2 = float(np.linalg.norm(dw))
    B = 2.0 * float(st.Pe0 @ dws) - E2 ** 2
    Bdyn = 2.0 * float(st.delta0 @ dws) - E2 ** 2
    Binh = 2.0 * float(st.eps @ dws)
    ca = project_trig(ma, st.Ut, C.NREF, C.X0)[0].ravel()
    ea2 = (st.n2 - ca @ ca) + float(np.sum((ca - wa) ** 2))          # independent route (Va projection)
    d1, dS = TAU * f0, TAU / 6.0 * (f0 + 4.0 * fm + fe)
    rec = {"m": Pa.m, "nnz": int(La.nnz), "C_pred": (Pa.m + 1) * int(La.nnz), "g": f0, "Delta_first": d1,
           "Delta_simpson": dS, "Delta_trapezoid": 0.5 * TAU * (f0 + fe), "Delta_end": TAU * fe, "f_mid": fm, "f_end": fe, "E2": E2, "rho": E2 / d1, "E2_over_simpson": E2 / dS,
           "B": B, "B_dyn": Bdyn, "B_inh": Binh, "B_identity_split_rel": abs(B - Bdyn - Binh) / max(abs(B), 1e-300),
           "B_check_rel": abs(B - (st.e0sq_V0 - ea2)) / max(abs(B), 1e-300),
           "kappa": B / E2 ** 2, "kappa_dyn": Bdyn / E2 ** 2, "kappa_inh": Binh / E2 ** 2,
           "rel_err_keep": float(np.sqrt(st.e0sq / st.n2)), "rel_err_a": float(np.sqrt(ea2 / st.n2))}
    if s_grid is not None:
        rec["f_s"] = [Dnorm(b.prop0(s)(st.v)) if s > 0 else f0 for s in s_grid]
        rec["f_exact_s"] = [Dnorm(x) for x in exact_states]
        fs = np.asarray(rec["f_s"])
        rec["int_f"] = float(np.sum(0.5 * (fs[1:] + fs[:-1]) * np.diff(s_grid)))      # trapezoid (numpy-version independent)
        rec["E2_over_int_f"] = E2 / rec["int_f"]
    return rec


def decide(rows, keepC):
    """Best action per indicator; attribution of a first-order miss to rho, kappa_dyn or kappa_inh."""
    dC = {a: max(r["C_pred"] - keepC, 1) for a, r in rows.items()}       # refinement never lowers the cost here
    ind = {"truth": {a: r["B"] / dC[a] for a, r in rows.items()},
           "first_order": {a: r["Delta_first"] ** 2 / dC[a] for a, r in rows.items()},
           "duhamel_simpson": {a: r["Delta_simpson"] ** 2 / dC[a] for a, r in rows.items()},
           "duhamel_trapezoid": {a: r["Delta_trapezoid"] ** 2 / dC[a] for a, r in rows.items()},
           "end_of_step": {a: r["Delta_end"] ** 2 / dC[a] for a, r in rows.items()},
           "oracle_magnitude": {a: r["E2"] ** 2 / dC[a] for a, r in rows.items()},
           "oracle_dynamic": {a: r["B_dyn"] / dC[a] for a, r in rows.items()}}
    best = {k: max(v, key=v.get) for k, v in ind.items()}
    t = ind["truth"]
    eff = {k: t[best[k]] / t[best["truth"]] for k in ind}
    if best["first_order"] == best["truth"]:
        cause = "none (first-order correct)"
    elif best["oracle_magnitude"] == best["truth"]:
        cause = "rho (step-integrated magnitude)"
    elif best["oracle_dynamic"] == best["truth"]:
        cause = "kappa_dyn (loss of Pythagorean orthogonality within the step)"
    else:
        cause = "kappa_inh (alignment with the inherited representation error)"
    return {"dC": dC, "best": best, "efficiency": eff, "cause_of_first_order_miss": cause}


def cmd_factor(a):
    R = json.loads(pathlib.Path(a.run_json).read_text())
    m0 = AMesh.uniform(C.LB, R["base"]["N0"], R["base"]["N0"], R["base"]["p0"], R["base"]["p0"], 2, 2)
    ms = AMesh.uniform(C.LB, 2 * R["base"]["N0"], 2 * R["base"]["N0"], R["base"]["p0"] + 2, R["base"]["p0"] + 2, 1, 1)
    b = Base(R["F"], R["a"], m0, ms)
    st = State(b, (a.cx, a.cy))
    out = {"force": R["force"], "centre": [a.cx, a.cy], "keep_rel_err": float(np.sqrt(st.e0sq / st.n2)),
           "keep_rel_err_check_vs_record": abs(np.sqrt(st.e0sq / st.n2) - R["keep"]["err_inj"]["e_tot"]) / R["keep"]["err_inj"]["e_tot"],
           "keepC_vs_record": b.C0 - R["keep"]["C_pred"], "theta": {}}
    for th, tr in R["theta"].items():
        rows = {}
        for act, rc in tr["cands"].items():
            r = candidate(b, st, m0.refine({k: C.ACT[act] for k in tr["flagged_cells"]}))
            r["g_vs_record_rel"] = abs(r["g"] - rc["g"]) / rc["g"]
            r["err_vs_record_rel"] = abs(r["rel_err_a"] - rc["err_inj"]["e_tot"]) / rc["err_inj"]["e_tot"]
            rows[act] = r
        out["theta"][th] = {"rows": rows, **decide(rows, b.C0)}
        d = out["theta"][th]
        print(R["force"], th, "best", d["best"], "| first-order eff %.2f, simpson %.2f | cause: %s" % (
            d["efficiency"]["first_order"], d["efficiency"]["duhamel_simpson"], d["cause_of_first_order_miss"]), flush=True)
        for act, r in rows.items():
            print("   %s rho %.2f kappa %.2f = dyn %.2f + inh %+.2f | B/Delta1^2 %.2f | E2/S %.2f | split %.0e check %.0e g-rec %.0e" % (
                act, r["rho"], r["kappa"], r["kappa_dyn"], r["kappa_inh"], r["B"] / r["Delta_first"] ** 2, r["E2_over_simpson"],
                r["B_identity_split_rel"], r["B_check_rel"], r["g_vs_record_rel"]), flush=True)
    pathlib.Path(a.outdir, f"g09f_discrepancy_factor_{R['force']}.json").write_text(json.dumps(out, indent=1, default=float))


def cmd_phase1d(a):
    """Pure transport u_t = c u_x (F = 0, a = (c, 0)): sub-cell phase phi in [0,1) of the centre in cell [0, h)."""
    h, N0, p0 = 0.4, 20, 4
    m0 = AMesh.uniform(C.LB, N0, 1, p0, 0, 2, 1)
    ms = AMesh.uniform(C.LB, 2 * N0, 1, p0 + 2, 0, 1, 1)
    b = Base(np.zeros((3, 2)), (a.c, 0.0), m0, ms)
    cands = {"h": AMesh.uniform(C.LB, 2 * N0, 1, p0, 0, 1, 1), "p": AMesh.uniform(C.LB, N0, 1, p0 + 2, 0, 2, 1)}
    prof = lambda X, Y: np.exp(-X * X / (2 * 0.3 ** 2)) + 0.0 * Y  # noqa: E731
    Wd = (1.0, 0.0, 0.0, 0.0)
    s_grid = TAU * np.arange(11) / 10.0
    out = {"c": a.c, "h": h, "phase_advance_per_step": a.c * TAU / h, "direction": "profile moves toward -x", "phases": []}
    for k in range(a.nphase):
        phi = k / a.nphase
        st = State(b, (phi * h, 0.0), prof, Wd)
        ex = [project_trig(m0, st.ref.at(s), C.NREF, C.X0)[0].ravel() for s in s_grid]
        rec = {"phi": phi, "keep_rel_err": float(np.sqrt(st.e0sq / st.n2))}
        for nm, ma in cands.items():
            rec[nm] = candidate(b, st, ma, s_grid, ex)
        out["phases"].append(rec)
        print("phi %.4f keep %.3e | h: g %.3e rho %.2f kap %.2f (dyn %.2f inh %+.2f) E2/int_f %.2f f_s/f0 %s | p: g %.3e rho %.2f" % (
            phi, rec["keep_rel_err"], rec["h"]["g"], rec["h"]["rho"], rec["h"]["kappa"], rec["h"]["kappa_dyn"], rec["h"]["kappa_inh"],
            rec["h"]["E2_over_int_f"], "/".join("%.2f" % (x / rec["h"]["g"]) for x in rec["h"]["f_s"][::2]),
            rec["p"]["g"], rec["p"]["rho"]), flush=True)
    for nm in cands:
        g = np.array([r[nm]["g"] for r in out["phases"]])
        B = np.array([r[nm]["B"] for r in out["phases"]])
        d1 = np.array([r[nm]["Delta_first"] for r in out["phases"]])
        intf = np.array([r[nm]["int_f"] for r in out["phases"]])
        E2 = np.array([r[nm]["E2"] for r in out["phases"]])
        fdev = max(abs(x - y) / y for r in out["phases"] for x, y in zip(r[nm]["f_s"], r[nm]["f_exact_s"]))
        out[f"summary_{nm}"] = {"g_max_over_min": float(g.max() / g.min()), "B_max_over_min": float(B.max() / B.min()),
                                "spread_B_over_Delta1sq": float((B / d1 ** 2).max() / (B / d1 ** 2).min()),
                                "spread_B_over_intf_sq": float((B / intf ** 2).max() / (B / intf ** 2).min()),
                                "spread_B_over_E2sq": float((B / E2 ** 2).max() / (B / E2 ** 2).min()),
                                "max_rel_dev_f_vs_f_exact": float(fdev)}
        print(nm, out[f"summary_{nm}"], flush=True)
    pathlib.Path(a.outdir, "g09f_discrepancy_phase1d.json").write_text(json.dumps(out, indent=1, default=float))


def cmd_phase2d(a):
    """y-centre scanned across one P_y cell (x-centre fixed); theta = 0.9 flagged set recomputed per phase."""
    F = np.asarray(C.FORCES[a.force], float)
    h, N0, p0 = 0.4, 20, 4
    m0 = AMesh.uniform(C.LB, N0, N0, p0, p0, 2, 2)
    ms = AMesh.uniform(C.LB, 2 * N0, 2 * N0, p0 + 2, p0 + 2, 1, 1)
    b = Base(F, C.A, m0, ms)
    out = {"force": a.force, "cx": a.cx, "x_phase": (a.cx % h) / h, "theta": a.theta, "phases": []}
    for k in range(a.nphase):
        phi = k / a.nphase
        cy = -h + phi * h                                  # cell [-h, 0): phi = 0.5 is the default centre -0.2
        st = State(b, (a.cx, cy))
        fl = doerfler(b, st, a.theta)
        rows = {act: candidate(b, st, m0.refine({kk: C.ACT[act] for kk in fl})) for act in C.ACT}
        d = decide(rows, b.C0)
        out["phases"].append({"phi_y": phi, "cy": cy, "flagged": len(fl), "flagged_cells": fl,
                              "keep_rel_err": float(np.sqrt(st.e0sq / st.n2)), "rows": rows, **d})
        print("phi_y %.3f cy %+.3f flagged %d keep %.3e | truth %s first %s simpson %s | eff first %.2f simpson %.2f | %s | g hx %.2e hy %.2e rho hx %.2f hy %.2f kap_inh hx %+.2f hy %+.2f" % (
            phi, cy, len(fl), np.sqrt(st.e0sq / st.n2), d["best"]["truth"], d["best"]["first_order"], d["best"]["duhamel_simpson"],
            d["efficiency"]["first_order"], d["efficiency"]["duhamel_simpson"], d["cause_of_first_order_miss"],
            rows["hx"]["g"], rows["hy"]["g"], rows["hx"]["rho"], rows["hy"]["rho"], rows["hx"]["kappa_inh"], rows["hy"]["kappa_inh"]), flush=True)
    pathlib.Path(a.outdir, f"g09f_discrepancy_phase2d_{a.force}.json").write_text(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("factor")
    f.add_argument("run_json")
    f.add_argument("--cx", type=float, default=0.3)
    f.add_argument("--cy", type=float, default=-0.2)
    p1 = sub.add_parser("phase1d")
    p1.add_argument("--c", type=float, default=1.3)
    p1.add_argument("--nphase", type=int, default=32)
    p2 = sub.add_parser("phase2d")
    p2.add_argument("--force", default="near_degenerate_axis")
    p2.add_argument("--cx", type=float, default=0.3)
    p2.add_argument("--nphase", type=int, default=8)
    p2.add_argument("--theta", type=float, default=0.9)
    a = ap.parse_args()
    {"factor": cmd_factor, "phase1d": cmd_phase1d, "phase2d": cmd_phase2d}[a.cmd](a)


if __name__ == "__main__":
    main()
