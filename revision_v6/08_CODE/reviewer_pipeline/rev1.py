"""REV1 revision inputs (02_ALGORITHMS/REV1_REGISTRATION.md).  1: G13-2D-CI Amendment A4, the PF-CCT analysis with per-batch orbit means
and the G12-F/G estimator (PF-PBME forward mean + mean orbit correction).  2: focused PBME vs the QCLE at the registered Tully cells.
3: cost table from the run records.  4: paired PBME time-step checks (Tully through the submitted script 11c, unchanged; the 2-D CI
through the submitted propagator).  Items 1-3 are deterministic analyses of verified data; item 4 propagates trajectories."""
import csv, json, os, re, subprocess, sys
from pathlib import Path
import numpy as np

EOBS = ("p2", "re", "im", "up"); QOBS = ("p2", "re", "im"); EPS, Z, NEFF_MIN = 0.005, 1.959963984540054, 20.0


def cat(e, se, u):
    """Registered categories: A within EPS including 1.96 se and the reference uncertainty; B beyond EPS; U undetermined."""
    if abs(e) + Z * se + u <= EPS: return "A"
    return "B" if abs(e) - Z * se - u > EPS else "U"


def g13_times(): return np.array(sorted({11.0 * j for j in range(1, 31)} | {110.0 * k for k in range(1, 11)}))
def _idx(t, x): t = np.asarray(t, float); return np.array([int(np.argmin(np.abs(t - v))) for v in x])
def _u(units, uid): return dict(np.load(Path(units) / f"{uid}.npz", allow_pickle=False))


def orbit_means(a, nodes=4):
    """One batch with node-major columns k*B + j -> per-draw orbit means, shape (..., B)."""
    *lead, c = a.shape; return a.reshape(*lead, nodes, c // nodes).mean(-2)


def kish(c):
    c2 = np.asarray(c) ** 2; return c2.sum(-1) ** 2 / np.maximum((c2 ** 2).sum(-1), 1e-300)


class Moments:
    """Streaming mean and variance over the last axis (Chan et al. pairwise update), so the 10^6 PF trajectories never sit in memory twice."""
    def __init__(self): self.n, self.m, self.M2 = 0, None, None
    def add(self, x):
        nb = x.shape[-1]; mb = x.mean(-1); M2b = ((x - mb[..., None]) ** 2).sum(-1)
        if self.n == 0: self.n, self.m, self.M2 = nb, mb, M2b; return
        d = mb - self.m; n = self.n + nb
        self.m = self.m + d * nb / n; self.M2 = self.M2 + M2b + d ** 2 * self.n * nb / n; self.n = n
    def var(self): return self.M2 / (self.n - 1)
    def se(self): return np.sqrt(self.var() / self.n)


def p_up0(p, n=80):
    """Exact initial upper adiabatic population (Gauss-Hermite in x and y), the PBME control variate of G13."""
    z, w = np.polynomial.hermite_e.hermegauss(n); w = w / w.sum(); X = p.x0 + p.sig_x * z[:, None]; Y = p.y0 + p.sig_y * z[None, :]
    return float(np.sum(w[:, None] * w[None, :] * 0.5 * (1 + p.bhat(X, Y)[1])))


def pb_stats(pbu, up0, tk):
    """Projected PBME as in G13 (blocks pooled over units; t = 0 control variates with the exact p2(0) = 0 and p_up(0))."""
    B = np.concatenate([a["block_rho_re"] + 1j * a["block_rho_im"] for a in pbu], 1) / len(pbu)
    A = np.concatenate([a["block_adiabatic"] for a in pbu], 1) / len(pbu); nb = B.shape[1]
    cvB = B - B[0][None] + np.diag([1.0, 0.0])[None, None] / nb; cvA = A - A[0][None] + np.array([1 - up0, up0])[None, None] / nb
    ii = _idx(pbu[0]["t"], tk); out = {}
    for o, x in (("p2", cvB[..., 1, 1].real), ("re", B[..., 0, 1].real), ("im", B[..., 0, 1].imag), ("up", cvA[..., 1])):
        e = nb * x; out[o] = (e.mean(1)[ii], (e.std(1, ddof=1) / np.sqrt(nb))[ii])
    return out


# ------------------------------------------------------------------------------------------------------------------- 1. Amendment A4
def g13_a4(units, p, tc_registered=121.0):
    units = Path(units); tk = g13_times(); res = {"t_analysis": tk.tolist()}
    qm = _u(units, "QM_base"); qv = [_u(units, u) for u in ("QM_grid2", "QM_dt2", "QM_box15")]; iq = _idx(qm["t"], tk)
    QM = {o: qm[o][iq] for o in EOBS}; uQM = {o: np.max([np.abs(v[o][iq] - qm[o][iq]) for v in qv], 0) for o in EOBS}
    b0, b2 = _u(units, "QS_base"), _u(units, "QS_dt2"); gv = [_u(units, u) for u in ("QS_gc", "QS_rx", "QS_ry")]; ts = b0["t"]
    R = {o: (4 * b2[o] - b0[o]) / 3 for o in EOBS}
    uQ = {o: np.max([np.abs(v[o] - b0[o]) for v in gv], 0) + np.abs(R[o] - b2[o]) for o in EOBS}
    sent = np.max([b0[k] for k in ("bx", "by", "bPx", "bPy")], 0)
    ok = (np.max([uQ[o] for o in EOBS], 0) <= EPS) & (sent <= 1e-4); bad = np.where(~ok)[0]
    tc = float(ts[bad[0] - 1]) if len(bad) and bad[0] > 0 else (float(ts[-1]) if not len(bad) else 0.0)
    iw = _idx(ts, tk); win = tk <= tc + 1e-9; Rk = {o: R[o][iw] for o in EOBS}; uQk = {o: uQ[o][iw] for o in EOBS}
    res.update(t_c=tc, t_c_as_registered=bool(abs(tc - tc_registered) < 1e-9))
    PB = pb_stats([_u(units, f"PB_b{i:02d}") for i in range(6)], p_up0(p), tk)
    mom = Moments()
    for i in range(10): mom.add(_u(units, f"PF_b{i:02d}")["obs"])
    PF = {o: (mom.m[:, j], mom.se()[:, j]) for j, o in enumerate(EOBS)}; NPF = mom.n
    pq = [_u(units, f"PQ_b{i:02d}") for i in range(40)]
    Og = np.concatenate([orbit_means(a["O"]) for a in pq], -1); cg = np.concatenate([orbit_means(a["dO"]) for a in pq], -1); nB = cg.shape[-1]
    Op = orbit_means(np.concatenate([a["O"] for a in pq], -1)); cp = orbit_means(np.concatenate([a["dO"] for a in pq], -1))  # as run
    V = {"A4": {}, "orbit_only_corrected": {}, "as_run": {}}
    for j, o in enumerate(QOBS):
        ne = kish(cg[:, j]); sc = cg[:, j].std(-1, ddof=1) / np.sqrt(nB)
        V["A4"][o] = (PF[o][0] + cg[:, j].mean(-1), np.sqrt(PF[o][1] ** 2 + sc ** 2), ne, sc)
        v = Og[:, j] + cg[:, j]; V["orbit_only_corrected"][o] = (v.mean(-1), v.std(-1, ddof=1) / np.sqrt(nB), ne, sc)
        vp = Op[:, j] + cp[:, j]; V["as_run"][o] = (vp.mean(-1), vp.std(-1, ddof=1) / np.sqrt(vp.shape[-1]), kish(cp[:, j]), None)
    rows, counts = [], {}
    def add(method, o, k, val, se, neff=None):
        x = neff is not None and neff < NEFF_MIN; eq = float(val - QM[o][k]); cq = "X" if x else cat(eq, se, uQM[o][k])
        ec = float(val - Rk[o][k]) if win[k] else None; cc = ("X" if x else cat(ec, se, uQk[o][k])) if win[k] else None
        rows.append({"method": method, "obs": o, "t": float(tk[k]), "value": float(val), "se": float(se), "e_qm": eq, "u_qm": float(uQM[o][k]),
                     "cat_qm": cq, "in_window": bool(win[k]), "e_qcle": ec, "u_qcle": float(uQk[o][k]) if win[k] else None, "cat_qcle": cc,
                     "neff": None if neff is None else float(neff)})
        c = counts.setdefault(method, {"vs_QM": dict.fromkeys("ABUX", 0), "vs_QCLE": dict.fromkeys("ABUX", 0)}); c["vs_QM"][cq] += 1
        if cc: c["vs_QCLE"][cc] += 1
    for o in EOBS:
        for k in range(len(tk)): add("PBME", o, k, PB[o][0][k], PB[o][1][k]); add("PF-PBME", o, k, PF[o][0][k], PF[o][1][k])
    for name, lab in (("A4", "PF-CCT"), ("orbit_only_corrected", "PF-CCT[orbit-only, corrected grouping]"), ("as_run", "PF-CCT[as run]")):
        for o in QOBS:
            m, s, ne, _ = V[name][o]
            for k in range(len(tk)): add(lab, o, k, m[k], s[k], ne[k])
    comp = {rule: {c: {r: {"better": 0, "worse": 0, "unresolved": 0, "not_assessable": 0} for r in ("vs_QM", "vs_QCLE")}
                   for c in ("vs_PBME", "vs_PF-PBME")} for rule in ("amended_A1", "original_1.7")}
    named = {"B_vs_QM": [], "B_vs_QCLE": [], "worse_than_PBME": [], "worse_than_PF-PBME": [], "worse_than_PF-PBME_original_rule": []}; first_x = {}
    for o in QOBS:
        m, s, ne, sc = V["A4"][o]; first_x[o] = float(tk[np.argmax(ne < NEFF_MIN)]) if (ne < NEFF_MIN).any() else None
        for k, t in enumerate(tk):
            if ne[k] < NEFF_MIN: continue
            for ref, rv, uref, inside in (("vs_QM", QM[o][k], uQM[o][k], True), ("vs_QCLE", Rk[o][k], uQk[o][k], bool(win[k]))):
                if not inside: continue
                eC, eB, eF = m[k] - rv, PB[o][0][k] - rv, PF[o][0][k] - rv
                for cname, ecmp, secmp, thr in (("vs_PBME", eB, PB[o][1][k], Z * np.hypot(PB[o][1][k], s[k])), ("vs_PF-PBME", eF, PF[o][1][k], Z * sc[k])):
                    d = abs(ecmp) - abs(eC); r = "better" if d > thr else ("worse" if -d > thr else "unresolved")
                    comp["original_1.7"][cname][ref][r] += 1
                    ra = r if abs(ecmp) > Z * secmp + uref else "not_assessable"; comp["amended_A1"][cname][ref][ra] += 1
                    lab = f"{o} t={t:g} ({ref[3:]}): CCT {eC:+.5f}, {cname[3:]} {ecmp:+.5f}"
                    if ra == "worse": named["worse_than_" + cname[3:]].append(lab)
                    if r == "worse" and cname == "vs_PF-PBME": named["worse_than_PF-PBME_original_rule"].append(lab)
    for r in rows:
        if r["method"] == "PF-CCT":
            if r["cat_qm"] == "B": named["B_vs_QM"].append(f"{r['obs']} t={r['t']:g}: {r['e_qm']:+.4f} +/- {r['se']:.4f}")
            if r["cat_qcle"] == "B": named["B_vs_QCLE"].append(f"{r['obs']} t={r['t']:g}: {r['e_qcle']:+.4f} +/- {r['se']:.4f}")
    z = {o: float(np.max(np.abs(Og[:, j].mean(-1) - PF[o][0]) / np.sqrt(Og[:, j].var(-1, ddof=1) / nB + PF[o][1] ** 2))) for j, o in enumerate(QOBS)}
    r = _u(units, "PQref_b00"); a_ = (r["O_h"] + r["dO_h"]).mean(-1)[:, :3]; b_ = (r["O_h2"] + r["dO_h2"]).mean(-1)[:, :3]
    cert = np.stack([V["A4"][o][2] >= NEFF_MIN for o in QOBS], 1); dh = np.abs(a_ - b_)
    res.update(counts=counts, comparisons_certified=comp, named_cells=named, first_uncertified_t=first_x, n_pf=int(NPF), n_orbits=int(nB),
               consistency_z_max=z, consistency_flag=bool(max(z.values()) > 3.5),
               h_refine={"max_certified": float(dh[cert].max()) if cert.any() else None, "max_all": float(dh.max())})
    return res, rows


# ------------------------------------------------------------------------------------------------------------------- 2. focused PBME
OB_T = ("rho22", "adiab_upper", "re_rho12", "im_rho12")


def _csv(path):
    rows = list(csv.DictReader(open(path, newline=""))); return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def focused_table(dac, n_samples):
    dac = Path(dac); cells = list(csv.DictReader(open(dac / "pf_cct_registered_gate_cells.csv", newline=""))); rows = []
    counts = {o: dict.fromkeys("ABU", 0) for o in OB_T}; tol, chk = [], []
    for c in cells:
        P0 = int(round(float(c["P0"]))); t = float(c["t"]); d = dac / f"P{P0:03d}"
        foc, pf, pb = _csv(d / "pbme_focused.csv"), _csv(d / "pf_cct.csv"), _csv(d / "pbme_projected.csv")
        kp = int(np.argmin(np.abs(pf["t"] - t))); kf, kb = (int(np.argmin(np.abs(x["t"] - t))) for x in (foc, pb))
        if abs(pf["t"][kp] - t) > 1e-6: raise RuntimeError(f"pf_cct.csv has no row at P0 = {P0}, t = {t}")
        tol.append(max(abs(foc["t"][kf] - t), abs(pb["t"][kb] - t))); se_f = 1.0 / np.sqrt(n_samples[P0])
        li = lambda x, k: float(np.interp(t, x["t"], x[k]))                  # Amendment A2: linear interpolation off the save grid
        for o in OB_T:
            q, u = pf["qcle_" + o][kp], pf["u_Q_" + o][kp]; ef = li(foc, o) - q; k_ = cat(ef, se_f, u); counts[o][k_] += 1
            rows.append({"P0": P0, "t": t, "obs": o, "qcle": q, "u_Q": u, "focused": li(foc, o), "e_focused": ef, "se_focused_bound": se_f,
                         "cat_focused": k_, "e_focused_nearest_sample": foc[o][kf] - q, "t_nearest_sample": foc["t"][kf],
                         "e_paper_pbme": li(pb, o) - q, "se_paper_pbme": li(pb, o + "_sem"),
                         "e_pf_cct": pf["pf_cct_" + o][kp] - q, "se_pf_cct": pf["pf_cct_" + o + "_se"][kp], "e_pf_pbme": pf["pf_pbme_" + o][kp] - q})
            if o == "rho22": chk.append(abs(rows[-1]["e_paper_pbme"] - float(c["paper_pbme_rho22_minus_qcle"])))
    mae = {m: {o: float(np.mean([abs(r[m]) for r in rows if r["obs"] == o])) for o in OB_T} for m in ("e_focused", "e_paper_pbme", "e_pf_cct", "e_pf_pbme")}
    return {"n_cells": len(cells), "counts_focused": counts, "mae": mae, "max_distance_to_save_grid": float(max(tol)),
            "paper_pbme_rho22_check_vs_gate_cells_file": float(max(chk))}, rows


# ------------------------------------------------------------------------------------------------------------------- 3. cost table
def cost_table(raw_dir, unit_dirs):
    raw = []
    for f in sorted(Path(raw_dir).glob("*.json")):
        try: md = json.loads(f.read_text()).get("metadata", {})
        except (ValueError, OSError) as e: raw.append({"file": f.name, "error": str(e)}); continue
        m = re.search(r"_P(\d+)", f.stem)
        raw.append({"file": f.name, "script": md.get("script"), "P0": int(m.group(1)) if m else None, "platform": md.get("platform"),
                    "wall_time_s": md.get("wall_time_s"), "timestamp_utc": md.get("timestamp_utc")})
    units = {}
    for tag, d in unit_dirs.items():
        for f in sorted(Path(d).glob("*.json")):
            try: u = json.loads(f.read_text())
            except ValueError: continue
            spec = u.get("unit", {}) if isinstance(u.get("unit"), dict) else {}
            kind = u.get("kind", spec.get("kind", f.stem.split("_")[0])); P0 = u.get("P0", spec.get("P0", ""))
            key = (tag, str(kind), str(P0))
            w = next((u[k] for k in ("wall_s", "seconds", "wall_time_s") if u.get(k) is not None), 0.0)
            g = units.setdefault(key, {"n_units": 0, "wall_s": 0.0, "peak_rss_mb": 0.0, "platforms": set()})
            g["n_units"] += 1; g["wall_s"] += float(w or 0.0); g["peak_rss_mb"] = max(g["peak_rss_mb"], float(u.get("peak_rss_mb") or 0.0))
            g["platforms"].add(str(u.get("platform")))
    urows = [{"pipeline": k[0], "kind": k[1], "P0": k[2], "n_units": v["n_units"], "wall_h": v["wall_s"] / 3600, "peak_rss_mb": v["peak_rss_mb"],
              "platforms": "+".join(sorted(v["platforms"]))} for k, v in sorted(units.items())]
    return raw, urows


# ------------------------------------------------------------------------------------------------------------------- 4. time-step checks
def dt_tully_run(paper, P0, out, n, nb, log):
    """The submitted script 11c, unchanged (registration item 4.1); its own record goes to `out`."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-B", str(Path(paper) / "scripts" / "11c_pbme_timestep_convergence.py"), "--P0", str(P0), "--dt", "0.5", "0.25",
           "--n-samples", str(n), "--n-blocks", str(nb), "--out", str(out)]
    with open(log, "a", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=str(paper), env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    return rc


def dt_tully_eval(out, pbme_csv, ratio_max):
    d = json.loads(Path(out).read_text()); reg = next(iter(d["results"]["regimes"].values()))
    pr = reg["pairs"]["0.5->0.25"]; T = float(reg["T"]); pb = _csv(pbme_csv); k = int(np.argmin(np.abs(pb["t"] - T)))
    se_prod = np.array([pb["rho11_sem"][k], pb["rho22_sem"][k]]); dd = np.array(pr["final_population_difference"]); sd = np.array(pr["sem_of_the_difference"])
    ratio = (dd + Z * sd) / se_prod
    return {"P0": reg["P0"], "T": T, "abs_diff_rho11_rho22": dd.tolist(), "sem_diff": sd.tolist(), "se_prod_at_T": se_prod.tolist(),
            "ratio_max": float(ratio.max()), "pass": bool(ratio.max() <= ratio_max), "time_series_L2": pr["time_series_L2"],
            "energy_drift": {k_: v["energy_drift"] for k_, v in reg["runs"].items()}, "reversibility": {k_: v["reversibility"] for k_, v in reg["runs"].items()},
            "wall_time_s": {k_: v["wall_time_s"] for k_, v in reg["runs"].items()}}


def dt_ci(p, n, nb, seed, T, units, ratio_max, t_end=None):
    """Paired projected-PBME runs of the 2-D CI (submitted sampler and propagator) at dt = 0.5 and 0.25 (registration item 4.2)."""
    from .g13ci_drivers import pb_ensemble
    from .g13ci_model import Src2D
    from mqcle.propagation import propagate_pbme_projected_ensemble
    from mqcle.types import Ensemble
    import time
    T = float(t_end or T); ens = pb_ensemble(p, n, np.random.default_rng(seed), seed); run = {}
    for dt in (0.5, 0.25):
        e = Ensemble(R=ens.R.copy(), P=ens.P.copy(), x=ens.x.copy(), weights=ens.weights.copy(), meta=dict(ens.meta)); t0 = time.perf_counter()
        h = propagate_pbme_projected_ensemble(e, Src2D(p), dt, int(round(T / dt)), hbar=1.0, n_save=int(round(11.0 / dt)), n_blocks=nb)
        run[dt] = {"t": np.asarray(h.times, float), "rho": np.asarray(h.arrays["block_rho"]), "ad": np.real(np.asarray(h.arrays["block_adiabatic"])),
                   "energy_drift": float(h.records[-1]["energy_drift"]), "radius_drift": float(h.records[-1]["mapping_radius_drift"]),
                   "wall_s": time.perf_counter() - t0}
    a, b = run[0.5], run[0.25]
    if not np.allclose(a["t"], b["t"], atol=1e-9): raise RuntimeError("dt_ci: save times differ between the two steps")
    tk = g13_times(); tk = tk[tk <= a["t"][-1] + 1e-9]; ii = _idx(a["t"], tk); nbk = a["rho"].shape[1]
    diff = {"p2": (a["rho"][..., 1, 1] - b["rho"][..., 1, 1]).real, "re": (a["rho"][..., 0, 1] - b["rho"][..., 0, 1]).real,
            "im": (a["rho"][..., 0, 1] - b["rho"][..., 0, 1]).imag, "up": a["ad"][..., 1] - b["ad"][..., 1]}
    out = {"n": n, "n_blocks": nb, "seed": seed, "T": T, "times": tk.tolist(), "energy_drift": {str(k): v["energy_drift"] for k, v in run.items()},
           "radius_drift": {str(k): v["radius_drift"] for k, v in run.items()}, "wall_s": {str(k): v["wall_s"] for k, v in run.items()}}
    prod = pb_stats([_u(units, f"PB_b{i:02d}") for i in range(6)], p_up0(p), tk) if units else None; worst = 0.0
    for o, x in diff.items():
        e = nbk * x; m = e.mean(1)[ii]; s = (e.std(1, ddof=1) / np.sqrt(nbk))[ii]
        out[o] = {"abs_diff": np.abs(m).tolist(), "sem_diff": s.tolist(), "max_abs_diff": float(np.abs(m).max())}
        if prod is not None:
            r = (np.abs(m) + Z * s) / prod[o][1]; out[o]["ratio_max"] = float(r.max()); worst = max(worst, float(r.max()))
    out["ratio_max"] = worst if prod is not None else None; out["pass"] = bool(worst <= ratio_max) if prod is not None else None
    return out
