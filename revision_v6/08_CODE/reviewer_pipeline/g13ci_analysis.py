"""G13-2D-CI analysis (registration G with Amendment L): references and their numerical uncertainty, gates C0, C2, C3, V2D, decisions
D1-D3, method table at t_k = kT/10.  Deterministic (no random numbers).  Categories (as G13-DW): A = |e| + 1.96 se + u <= EPS (equivalent
within EPS), B = |e| - 1.96 se - u > EPS (deviates beyond EPS), U = undetermined; X = PF-CCT cell not certified (Kish n_eff < 20)."""
import csv, json
import numpy as np
from .g13ci import registry, times_k, pf_times
from .g13ci_model import params_from
from .util import load_unit, atomic_json
EOBS = ("p2", "re", "im", "up"); NOBS = ("right", "y", "Ey"); EPS, Z95, NEFF_MIN = 0.005, 1.959963984540054, 20.0
QIDX = {"p2": 0, "re": 1, "im": 2}


def _cat(e, se, u):
    if e is None: return None
    if abs(e) + Z95 * se + u <= EPS: return "A"
    return "B" if abs(e) - Z95 * se - u > EPS else "U"


def _idx(t, tk): return [int(np.argmin(np.abs(np.asarray(t) - x))) for x in tk]


def _at(a, tk, keys): ii = _idx(a["t"], tk); return {k: np.asarray(a[k])[ii] for k in keys if k in a}


def p_up0(p, n=80):
    """Exact initial upper adiabatic population int 1/2 (1 + b^_z) W (diabat 1), Gauss-Hermite in x and y (the CI is 6 sigma_x away)."""
    z, w = np.polynomial.hermite_e.hermegauss(n); w = w / w.sum(); X = p.x0 + p.sig_x * z[:, None]; Y = p.y0 + p.sig_y * z[None, :]
    return float(np.sum(w[:, None] * w[None, :] * 0.5 * (1 + p.bhat(X, Y)[1])))


def _pb(units, tk, up0):
    """Projected PBME pooled exactly as G13-DW / scripts/11_pbme_projected.py (t = 0 control variates with the exact p2(0) = 0 and p_up(0))."""
    from mqcle.propagation import block_statistics
    Bs = [a["block_rho_re"] + 1j * a["block_rho_im"] for a in units]; As = [a["block_adiabatic"] for a in units]; n = len(units)
    B = np.concatenate(Bs, axis=1) / n; A = np.concatenate(As, axis=1) / n; Bt = B.shape[1]; rho0 = np.diag([1.0, 0.0])
    cvB = B - B[0][None] + rho0[None, None] / Bt
    cvA = A - A[0][None] + np.array([1.0 - up0, up0])[None, None] / Bt        # exact p_up(0) (not 0: y0 != 0)
    ii = _idx(units[0]["t"], tk); out = {}
    for o, X in (("p2", np.real(cvB[..., 1, 1])), ("re", np.real(B[..., 0, 1])), ("im", np.imag(B[..., 0, 1])), ("up", cvA[..., 1])):
        st = block_statistics(X); out[o] = (np.asarray(st["mean"])[ii], np.asarray(st["sem"])[ii])
    return out


def analyze(cfg, ud):
    """Amendment A3: QM is the reference at all analysis times; the QCLE (Richardson value R on the base grid) only on [0, t_c]."""
    T = float(cfg["T"]); tk = pf_times(cfg); p = params_from(cfg["model"]); U = {}; missing = []
    for u in registry(cfg):
        got = load_unit(ud, u["uid"])
        if got is None: missing.append(u["uid"])
        else: U[u["uid"]] = got
    res = {"t_analysis": tk, "missing_units": missing, "gates": {}, "decisions": {}, "rows": []}
    A = lambda uid, keys=EOBS + NOBS: _at(U[uid][1], tk, keys) if uid in U else None
    S = lambda uid: U[uid][1] if uid in U else None
    # ---- QM reference and u_QM (C3a)
    qm = A("QM_base"); var = [A(k) for k in U if k.startswith("QM_") and k != "QM_base"]
    uqm = {o: (np.max([np.abs(v[o] - qm[o]) for v in var], axis=0) if var else np.full(len(tk), np.nan)) for o in EOBS + NOBS} if qm else None
    if qm:
        b = S("QM_base"); res["gates"]["C0_QM"] = {"norm_drift": float(np.max(np.abs(b["norm"] - b["norm"][0]))), "bmass": float(np.max(b["bmass"])),
                                                 "pass": bool(np.max(np.abs(b["norm"] - b["norm"][0])) <= 1e-8 and np.max(b["bmass"]) <= 1e-6)}
        c3a = float(max(np.nanmax(uqm[o]) for o in EOBS)); res["gates"]["C3a"] = {"u_QM_max": c3a, "pass": bool(c3a <= 1e-4), "variants": len(var)}
    # ---- QCLE: Richardson R on the base grid; u_Q on the saved grid; converged window t_c (A3 item 3)
    b0, b2 = S("QS_base"), S("QS_dt2"); R = uq = None; tc = None
    if b0 is not None and b2 is not None:
        Rs = {o: (4 * b2[o] - b0[o]) / 3 for o in EOBS + NOBS}; vs = [S(k) for k in U if k.startswith("QS_") and k not in ("QS_base", "QS_dt2")]
        ugs = {o: (np.max([np.abs(v[o] - b0[o]) for v in vs], axis=0) if vs else np.full(len(b0["t"]), np.inf)) for o in EOBS + NOBS}
        uqs = {o: ugs[o] + np.abs(Rs[o] - b2[o]) for o in EOBS + NOBS}; sent = np.max([b0[k] for k in ("bx", "by", "bPx", "bPy")], axis=0)
        ok = (np.max([uqs[o] for o in EOBS], axis=0) <= EPS) & (sent <= 1e-4); bad = np.where(~ok)[0]
        tc = float(b0["t"][bad[0] - 1]) if len(bad) and bad[0] > 0 else (float(b0["t"][-1]) if not len(bad) else 0.0)
        ii = _idx(b0["t"], tk); R = {o: Rs[o][ii] for o in EOBS + NOBS}; uq = {o: uqs[o][ii] for o in EOBS + NOBS}
        res["gates"]["C3b"] = {"t_c": tc, "grid_variants": len(vs), "u_Q_max_in_window": {o: float(np.max(uqs[o][b0["t"] <= tc + 1e-9])) for o in EOBS},
                               "u_Q_at_t_k": {o: [float(x) for x in uqs[o][_idx(b0["t"], times_k(T))]] for o in EOBS}}
        for k in ("QS_base", "QS_dt2", "GH_base"):
            if k in U:
                b = S(k); sm = max(float(np.max(b[x])) for x in ("bx", "by", "bPx", "bPy"))
                res["gates"][f"C0_{k}"] = {"trace_drift": float(np.max(np.abs(b["trace"] - b["trace"][0]))), "sentinel_max": sm}
        gh = S("GH_base")
        if gh is not None:
            jj = _idx(b0["t"], gh["t"]); d = {o: float(np.max(np.abs(gh[o] - Rs[o][jj]))) for o in EOBS + NOBS}
            res["gates"]["C2"] = {"t_max": float(gh["t"][-1]), "max_abs": d, "pass": bool(max(d.values()) <= 1e-3)}
            gc = S("GH_gc")
            if gc is not None:
                w = gh["t"] <= tc + 1e-9; res["gates"]["GH_grid_change_in_window"] = {o: float(np.max(np.abs(gh[o][w] - gc[o][w]))) if w.any() else None for o in EOBS}
    win = np.array(tk) <= (tc if tc is not None else -1.0) + 1e-9
    # ---- V2D (P2 on QM, QCLE, GH)
    for k in ("QM_base", "QS_base", "GH_base"):
        if k in U:
            b = S(k); ok = np.minimum(b["p1"], b["p2"]) >= 0.05
            dy = np.where(ok, b["y2"] / np.maximum(b["p2"], 1e-300) - b["y1"] / np.maximum(b["p1"], 1e-300), 0.0)
            res["gates"][f"V2D_{k}"] = {"max_dy12_over_sigma_y": float(np.max(np.abs(dy)) / p.sig_y), "max_dEy_over_wy": float(np.max(np.abs(b["Ey"] - b["Ey"][0])) / p.wy),
                                        "pass": bool(np.max(np.abs(dy)) / p.sig_y >= 0.5)}
    # ---- D1 QCLE vs exact on the window
    if R and qm and win.any():
        g = {o: (np.abs(R[o] - qm[o]) - uq[o] - uqm[o])[win] for o in EOBS + ("right",)}; m = max(float(np.nanmax(v)) for v in g.values())
        res["decisions"]["D1"] = {"window": [0.0, tc], "max_gap_minus_u": m, "per_obs": {o: float(np.nanmax(v)) for o, v in g.items()},
                                  "max_abs_gap": {o: float(np.max(np.abs(R[o] - qm[o])[win])) for o in EOBS + ("right",)},
                                  "qcle_fails": bool(m >= 0.05 and res["gates"].get("C3a", {}).get("pass", False))}
    # ---- method rows: vs QM everywhere, vs QCLE on the window
    rows = []
    def row(method, o, k, val, se, neff=None, xcat=None):
        eq = float(val - qm[o][k]) if qm else None; uq_ = float(uqm[o][k]) if qm else 0.0
        inw = bool(win[k]); ec = float(val - R[o][k]) if (R and inw) else None; uc = float(uq[o][k]) if (R and inw) else None
        rows.append({"method": method, "obs": o, "t": tk[k], "value": float(val), "se": float(se), "e_qm": eq, "u_qm": uq_, "cat_qm": xcat or _cat(eq, se, uq_),
                     "in_window": inw, "e_qcle": ec, "u_qcle": uc, "cat_qcle": (xcat or _cat(ec, se, uc)) if ec is not None else None, "neff": neff})
    for name, src in (("QM", qm), ("QCLE", R)):
        if src:
            for o in EOBS:
                for k in range(len(tk)):
                    if name == "QM" or win[k]: row(name, o, k, src[o][k], 0.0)
    if "GH_base" in U:
        gh = S("GH_base")
        for o in EOBS:
            for k, t in enumerate(tk):
                if t <= gh["t"][-1] + 1e-9: row("GH", o, k, float(np.interp(t, gh["t"], gh[o])), 0.0)
    pbu = [S(k) for k in U if k.startswith("PB_")]
    if pbu:
        pb = _pb(pbu, tk, p_up0(p)); res["p_up0_exact"] = p_up0(p)
        for o in EOBS:
            for k in range(len(tk)): row("PBME", o, k, pb[o][0][k], pb[o][1][k])
    pfu = [S(k) for k in U if k.startswith("PF_")]; X = np.concatenate([a["obs"] for a in pfu], axis=2) if pfu else None
    if X is not None:
        for j, o in enumerate(EOBS):
            for k in range(len(tk)): row("PF-PBME", o, k, X[k, j].mean(), X[k, j].std(ddof=1) / np.sqrt(X.shape[2]))
    pqu = [S(k) for k in U if k.startswith("PQ_")]
    if pqu:
        O = np.concatenate([a["O"] for a in pqu], axis=2); dO = np.concatenate([a["dO"] for a in pqu], axis=2); B = O.shape[2] // 4
        Od = O.reshape(O.shape[0], O.shape[1], 4, B).mean(2); cd = dO.reshape(dO.shape[0], dO.shape[1], 4, B).mean(2)   # per-draw orbit means
        for o, j in QIDX.items():
            for k in range(len(tk)):
                v = Od[k, j] + cd[k, j]; c2 = cd[k, j] ** 2; neff = float(c2.sum() ** 2 / max((c2 ** 2).sum(), 1e-300))
                row("PF-CCT", o, k, v.mean(), v.std(ddof=1) / np.sqrt(B), neff, None if neff >= NEFF_MIN else "X")
        if X is not None:                                                        # same PF-PBME estimator, independent draws
            res["gates"]["PF_consistency_z"] = {o: float(np.max(np.abs(Od[:, j].mean(1) - X[:, j].mean(1))
                                                                / np.sqrt(Od[:, j].var(1, ddof=1) / B + X[:, j].var(1, ddof=1) / X.shape[2]))) for o, j in QIDX.items()}
    if "PQref_b00" in U:
        r = S("PQref_b00"); a_ = (r["O_h"] + r["dO_h"]).mean(2); b_ = (r["O_h2"] + r["dO_h2"]).mean(2)
        res["gates"]["PQ_h_refine"] = {"max_abs": float(np.max(np.abs(a_ - b_)))}
    res["rows"] = rows
    for m in ("GH", "PBME", "PF-PBME", "PF-CCT"):
        for ref in ("qm", "qcle"):
            c = [r_[f"cat_{ref}"] for r_ in rows if r_["method"] == m and r_[f"cat_{ref}"] is not None]
            if c: res["decisions"][f"{'D3' if m == 'PF-CCT' else 'D2'}_{m}_vs_{ref.upper()}"] = {x: c.count(x) for x in ("A", "U", "B", "X")}
    g = res["gates"]; res["verdict_line"] = (f"missing {len(missing)}; C3a {g.get('C3a', {}).get('pass')}; t_c {tc}; C2 {g.get('C2', {}).get('pass')}; "
                                             f"D1 {res['decisions'].get('D1', {}).get('max_gap_minus_u')}")
    return res


def report(cfg, res, out):
    atomic_json(out / "results_g13ci.json", res)
    with open(out / "table_g13ci.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "obs", "t", "value", "se", "e_qm", "u_qm", "cat_qm", "in_window", "e_qcle", "u_qcle", "cat_qcle", "neff"]); w.writeheader(); w.writerows(res["rows"])
    L = [f"# G13-2D-CI {cfg['version']} summary", "", f"Registration {cfg['registration']} (sha {cfg['registration_sha256'][:16]}…).  "
         f"Units missing: {len(res['missing_units'])}.", "", "## Gates", ""]
    L += [f"- {k}: `{json.dumps(v, default=float)}`" for k, v in res["gates"].items()] + ["", "## Decisions", ""]
    L += [f"- {k}: `{json.dumps(v, default=float)}`" for k, v in res["decisions"].items()]
    L += ["", "Categories (vs QM with u_QM at all analysis times; vs the QCLE with u_Q only on the converged window [0, t_c] of Amendment A3): "
          "A equivalent within EPS = 0.005 including 1.96 se and the reference uncertainty; B deviates beyond EPS; U undetermined; "
          "X PF-CCT not certified (Kish n_eff < 20).  U is not equality.", ""]
    (out / "SUMMARY_G13CI.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
        for j, o in enumerate(EOBS):
            for m, mk in (("QM", "-"), ("QCLE", "--"), ("GH", ":"), ("PBME", "o"), ("PF-PBME", "s"), ("PF-CCT", "^")):
                r = [x for x in res["rows"] if x["method"] == m and x["obs"] == o]
                if r: ax[j].plot([x["t"] for x in r], [x["value"] for x in r], mk, label=m, ms=4)
            ax[j].set_title(o); ax[j].set_xlabel("t (a.u.)")
        ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "fig_g13ci.png", dpi=130); plt.close(fig)
    except Exception as e: (out / "fig_g13ci.err").write_text(repr(e))
