"""G13-2D-CI Amendment A6 command line (02_ALGORITHMS/G13CI_AMENDMENT_A6.md, with A6.1): conditional-line PF-CCT.
  python -m reviewer_pipeline.clcct_cli run [--config configs/clcct_v1.yaml] [--stages 0,1,C,U,A]
Stage 0 verifies the A6 registration, the A6/G13/REV1 code, the submitted code and the G13 units.  Stage 1: self-tests.  Stage C: the
convergence units CL_conv60 and CL_conv120 (in parallel; CL_conv240 only if needed) and the registered choice of nv and L (G2).
Stage U: CL_b00.. (4 draws x 4 phases each), up to resources.parallel unit processes, per-line checkpoints.  Stage A: estimates,
G3/G4, categories vs QM and, if the A5 units exist, vs the extended QCLE reference (G5).  Also: unit (child), package, freeze.
Exit codes: 0 done; 2 verification or self-test failed; 3 stopped (STOP file, memory, failed unit); 1 error."""
import argparse, csv, hashlib, json, os, platform, subprocess, sys, time, traceback, zipfile
from pathlib import Path
import numpy as np
from .util import atomic_json, sha, load_unit, save_unit, environment, total_ram_gb
from .g13ci_cli import available_gb, src_hash, Log
from .g13x_cli import peak_mb, load
from . import clcct
ROOT = Path(__file__).resolve().parents[2]
CODE = ["08_CODE/reviewer_pipeline/clcct.py", "08_CODE/reviewer_pipeline/clcct_cli.py", "08_CODE/reviewer_pipeline/tests/test_clcct.py",
        "configs/clcct_v1.yaml", "configs/clcct_v1_vmtest.yaml", "run_clcct.cmd", "package_clcct.cmd", "README_CLCCT_WINDOWS.md"]
MANIFEST = "configs/clcct_code_manifest.json"
utc = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def code_key(cfg):
    h = hashlib.sha256()
    for f in CODE[:3]: h.update(f.encode()); h.update((ROOT / f).read_bytes())
    for f in (cfg["g13"]["code_manifest"], cfg["rev1"]["code_manifest"], cfg["a5"]["code_manifest"]): h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def T_of(cfg): return [float(t) for t in cfg["times"]]


RHO = {60: 2.0, 120: 4.0, 240: 8.0}                                   # A6.2: (nv, gap density) pairs


def conv_units(cfg):
    c = cfg["conv"]; return {f"CL_conv{nv}": {"uid": f"CL_conv{nv}", "kind_id": c["kind_id"], "b": 0, "n_draws": c["n_draws"], "nodes_k": [0],
                                               "nv": nv, "rho": RHO[nv]} for nv in (60, 120, 240)}


def main_units(cfg, nv):
    u = cfg["units"]; n = u["n_units_nv60"] if nv == 60 else u["n_units_else"]
    return [{"uid": f"CL_b{b:02d}", "kind_id": u["kind_id"], "b": b, "n_draws": u["draws_per_unit"], "nodes_k": [0, 1, 2, 3], "nv": nv,
             "rho": RHO[nv]} for b in range(n)]


# ------------------------------------------------------------------------------------------------------------------- stage 0, 1
def stage0(cfg, out, L, allow_unfrozen):
    bad = []
    if sha(ROOT / cfg["registration"]) != cfg["registration_sha256"]: bad.append("A6 registration hash")
    m = ROOT / MANIFEST
    if m.exists(): bad += [f"A6 code: {r}" for r, h in json.loads(m.read_text())["files"].items() if not (ROOT / r).exists() or sha(ROOT / r) != h]
    elif not allow_unfrozen: bad.append("A6 code manifest missing")
    for name in ("g13", "rev1", "a5"):
        f = ROOT / cfg[name]["code_manifest"]
        if sha(f) != cfg[name]["code_manifest_sha256"]: bad.append(f"{name} code manifest hash")
        bad += [f"{name} code: {r}" for r, h in json.loads(f.read_text())["files"].items() if not (ROOT / r).exists() or sha(ROOT / r) != h]
    if sha(ROOT / cfg["g13"]["config"]) != cfg["g13"]["config_sha256"]: bad.append("G13 configuration hash")
    if src_hash() != cfg["submitted"]["src_hash"]: bad.append("submitted src hash")
    ud = ROOT / cfg["g13"]["results_dir"] / "units"; need = [f"PF_b{i:02d}" for i in range(10)] + [f"PQ_b{i:02d}" for i in range(40)] + \
        ["QM_base", "QM_grid2", "QM_dt2", "QM_box15", "QS_base"]
    for u in need:
        j = ud / f"{u}.json"
        if not j.exists(): bad.append(f"G13 unit {u} missing"); continue
        d = json.loads(j.read_text())
        if d.get("platform") != "win32" or sha(j.with_suffix(".npz")) != d.get("npz_sha256"): bad.append(f"G13 unit {u}")
    if sha(ROOT / cfg["g13"]["results_dir"] / "results_g13ci.json") != cfg["g13"]["results_json_sha256"]: bad.append("G13 results_g13ci.json")
    gb, how = available_gb(); out.mkdir(parents=True, exist_ok=True)
    rec = {"utc": utc(), "platform": platform.platform(), "native_windows": sys.platform == "win32", "environment": environment(), "available_gb": gb,
           "ram_source": how, "total_gb": total_ram_gb(), "code_key": code_key(cfg), "allow_unfrozen": bool(allow_unfrozen), "bad": bad,
           "status": "PASS" if not bad else "FAIL"}
    atomic_json(out / "stage0_clcct.json", rec)
    L(f"stage 0 {rec['status']}: {platform.platform()}, RAM available {gb:.2f} GB ({how}), code key {rec['code_key']}" + (f"; {bad[:8]}" if bad else ""))
    return not bad


def stage1(cfg, out, L):
    key = code_key(cfg); p = out / "stage1_clcct_tests.json"
    if p.exists():
        d = json.loads(p.read_text())
        if d.get("code_key") == key and d.get("status") == "PASS" and d.get("platform") == platform.platform(): L("stage 1 cached PASS"); return True
    os.environ["CLCCT_G13_UNITS"] = str(ROOT / cfg["g13"]["results_dir"] / "units"); os.environ["CLCCT_G13_CONFIG"] = str(ROOT / cfg["g13"]["config"])
    from .tests import test_clcct as T
    res = {}
    for f in T.ALL:
        t0 = time.time()
        try: res[f.__name__] = {"status": "PASS", "result": f(), "s": time.time() - t0}
        except Exception: res[f.__name__] = {"status": "FAIL", "error": traceback.format_exc()[-3000:], "s": time.time() - t0}
        L(f"  {f.__name__}: {res[f.__name__]['status']} ({time.time() - t0:.1f} s) {json.dumps(res[f.__name__].get('result'), default=str)[:300]}")
    st = "PASS" if all(r["status"] == "PASS" for r in res.values()) else "FAIL"
    atomic_json(p, {"utc": utc(), "code_key": key, "platform": platform.platform(), "status": st, "tests": res})
    L(f"stage 1 {st}: {sum(r['status'] == 'PASS' for r in res.values())}/{len(res)} self-tests"); return st == "PASS"


# ------------------------------------------------------------------------------------------------------------------- units
def run_units(cfg, cfgpath, out, L, units):
    """Runs the given units (skipping finished ones), at most resources.parallel child processes at a time."""
    key = code_key(cfg); ud = out / "units"; ud.mkdir(parents=True, exist_ok=True); r = cfg["resources"]; par = int(r.get("parallel", 1))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = str(ROOT / "08_CODE") + os.pathsep + env.get("PYTHONPATH", ""); todo = [u for u in units if load_unit(ud, u["uid"]) is None]
    running, ok = [], True
    while todo or running:
        while todo and len(running) < par and ok:
            if (out / "STOP").exists(): L(f"STOP file found: no new units ({len(todo)} left); delete it and rerun to resume"); ok = False; break
            av, how = available_gb()
            if av < float(r["unit_gb"]) + float(r["headroom_gb"]): L(f"waiting: available {av:.2f} GB < {r['unit_gb']} + {r['headroom_gb']} GB ({how})"); time.sleep(60); continue
            u = todo.pop(0); (out / "logs").mkdir(exist_ok=True); fh = open(out / "logs" / f"{u['uid']}.out", "a", encoding="utf-8")
            cmd = [sys.executable, "-B", "-m", "reviewer_pipeline.clcct_cli", "unit", u["uid"], "--config", str(cfgpath), "--key", key, "--spec", json.dumps(u)]
            fh.write(f"\n=== {utc()} {u['uid']}\n"); fh.flush()
            running.append((u, subprocess.Popen(cmd, cwd=str(ROOT / "08_CODE"), env=env, stdout=fh, stderr=subprocess.STDOUT, text=True), fh, time.time()))
            L(f"  start {u['uid']} ({u['n_draws']} draws x {len(u['nodes_k'])} phases, nv {u['nv']}, rho {u['rho']}); running {len(running)}")
        if not todo and not running: break
        if not ok and not running: break
        time.sleep(5); still = []
        for u, pr, fh, t0 in running:
            if pr.poll() is None: still.append((u, pr, fh, t0)); continue
            fh.close(); got = load_unit(ud, u["uid"])
            if pr.returncode != 0 or got is None: L(f"FAILED {u['uid']} (exit {pr.returncode}); log logs/{u['uid']}.out; finished lines are kept; rerun to resume"); ok = False
            else: L(f"    done {u['uid']}: {time.time() - t0:.0f} s, peak {got[0].get('peak_rss_mb') or 0:.0f} MB, lines {got[0]['n_lines']}, outlier recomputes {got[0]['n_outlier']}")
        running = still
    return ok


def unit_main(argv):
    a = argparse.ArgumentParser(); a.add_argument("uid"); a.add_argument("--config", required=True); a.add_argument("--key", required=True); a.add_argument("--spec", required=True)
    a = a.parse_args(argv); cfg = load(a.config); g13cfg = load(cfg["g13"]["config"]); u = json.loads(a.spec); out = ROOT / cfg["out_dir"]; ud = out / "units"
    from .g13ci_model import params_from
    if code_key(cfg) != a.key: raise RuntimeError("code key changed since stage 0")
    t0 = time.time(); p = params_from(g13cfg["model"]); Lc = clcct.Line(p); Ys, s = clcct.draw_Y(p, g13cfg["master_seed"], u["kind_id"], u["b"], u["n_draws"])
    res = clcct.unit_lines(Lc, Ys, u["nodes_k"], u["nv"], u["rho"], ud / "lines" / u["uid"], a.key, T_of(cfg), log=lambda m: print(m, flush=True))
    nd, nk, nT = len(Ys), len(u["nodes_k"]), len(T_of(cfg)); F = np.zeros((nd, nk, nT, 3)); F0 = np.zeros_like(F); meta_lines = []
    for i in range(nd):
        for jk, k in enumerate(u["nodes_k"]):
            d = res[(i, k)]; F[i, jk] = d["F"]; F0[i, jk] = d["F0"]
            meta_lines.append({kk: d[kk] for kk in ("pcs", "s_threshold", "n_nodes", "added", "flagged_after_loop", "weight_sum", "max_abs_dO", "s", "nv", "rho", "n_scan")} | {"draw": i, "k": k, "outlier": "outlier_first_pass" in d})
    meta = {"uid": u["uid"], "spec": u, "seed": s, "Y": Ys, "times": T_of(cfg), "code_key": a.key, "wall_s": time.time() - t0, "peak_rss_mb": peak_mb(),
            "platform": sys.platform, "platform_long": platform.platform(), "n_lines": nd * nk, "n_outlier": sum(m["outlier"] for m in meta_lines), "lines": meta_lines}
    save_unit(ud, u["uid"], {"F": F, "F0": F0, "times": np.array(T_of(cfg))}, meta); print(json.dumps({"uid": u["uid"], "wall_s": meta["wall_s"]}), flush=True); return 0


def stageC(cfg, cfgpath, out, L):
    """G2: nv = 60 if |F(60) - F(120)| <= tol everywhere on CL_conv, else 120 if |F(120) - F(240)| <= tol, else 240 (reported)."""
    tol = float(cfg["conv"]["tol"]); cu = conv_units(cfg); ud = out / "units"; dec = out / "stageC_clcct.json"
    if dec.exists(): d = json.loads(dec.read_text()); L(f"stage C recorded: nv {d['nv']} ({d['reason']})"); return d
    if not run_units(cfg, cfgpath, out, L, [cu["CL_conv60"], cu["CL_conv120"]]): return None
    f = {nv: load_unit(ud, f"CL_conv{nv}")[1]["F"] for nv in (60, 120)}; d60 = float(np.max(np.abs(f[60] - f[120]))); rec = {"tol": tol, "max_diff_60_120": d60}
    if d60 <= tol: rec.update(nv=60, reason=f"max |F60 - F120| = {d60:.2e} <= {tol}")
    else:
        if not run_units(cfg, cfgpath, out, L, [cu["CL_conv240"]]): return None
        f[240] = load_unit(ud, "CL_conv240")[1]["F"]; d120 = float(np.max(np.abs(f[120] - f[240]))); rec["max_diff_120_240"] = d120
        rec.update(nv=120, reason=f"max |F120 - F240| = {d120:.2e} <= {tol}") if d120 <= tol else rec.update(nv=240, reason=f"G2 FAILED: max |F120 - F240| = {d120:.2e} > {tol}")
    rec["n_units"] = len(main_units(cfg, rec["nv"])); rec["utc"] = utc(); atomic_json(dec, rec); L(f"stage C: nv {rec['nv']} ({rec['reason']}); {rec['n_units']} units"); return rec


# ------------------------------------------------------------------------------------------------------------------- stage A
Z, EPS = 1.959963984540054, 0.005


def cat(e, se, u):
    if abs(e) + Z * se + u <= EPS: return "A"
    return "B" if abs(e) - Z * se - u > EPS else "U"


def stageA(cfg, out, L, nv):
    from . import rev1
    T = T_of(cfg); ud = out / "units"; us = main_units(cfg, nv); g13u = ROOT / cfg["g13"]["results_dir"] / "units"
    got = [load_unit(ud, u["uid"]) for u in us]
    if any(x is None for x in got): L("stage A skipped: units missing"); return False
    ld = lambda u: load_unit(g13u, u)[1]; tk = rev1.g13_times(); ik = [int(np.argmin(np.abs(tk - t))) for t in T]
    mom = rev1.Moments()
    for i in range(10): mom.add(ld(f"PF_b{i:02d}")["obs"])
    mu0, se0 = mom.m[ik][:, :3], mom.se()[ik][:, :3]
    cg = np.concatenate([rev1.orbit_means(ld(f"PQ_b{i:02d}")["dO"]) for i in range(40)], -1)[ik]       # (nT, 3, 1000)
    a4 = cg.mean(-1); a4se = cg.std(-1, ddof=1) / np.sqrt(cg.shape[-1]); a4neff = np.array([[rev1.kish(cg[j, o]) for o in range(3)] for j in range(len(T))])
    G = np.concatenate([g[1]["F"].mean(1) for g in got]); G0 = np.concatenate([g[1]["F0"].mean(1) for g in got])           # (L, nT, 3)
    folds = np.concatenate([np.full(g[1]["F"].shape[0], int(u["b"]) % 2) for g, u in zip(got, us)])
    qm = ld("QM_base"); qv = [ld(u) for u in ("QM_grid2", "QM_dt2", "QM_box15")]; ts = qm["t"]; iq = [int(np.argmin(np.abs(ts - t))) for t in T]
    names = ("p2", "re", "im"); rows = []; g3 = []; R = None
    a5 = ROOT / cfg["a5"]["out_dir"] / "units"
    if all((a5 / f"{u}.json").exists() for u in ("QX_256", "QX_256h", "QX_320", "QX_y32")):
        from .g13x import window, EOBS
        X = {u: load_unit(a5, u)[1] for u in ("QX_256", "QX_256h", "QX_320", "QX_y32")}; Sb = ld("QS_base")
        R = {o: (4 * X["QX_256h"][o] - X["QX_256"][o]) / 3 for o in EOBS}
        uQ = {o: np.abs(X["QX_320"][o] - X["QX_256"][o]) + np.abs(R[o] - X["QX_256h"][o]) + np.abs(X["QX_y32"][o] - Sb[o]) for o in EOBS}
        tce = window(ts, uQ, EOBS)                                         # the A5 rule (p2, Re, Im, p_up)
    for j, t in enumerate(T):
        for o, name in enumerate(names):
            pm, ps = clcct.plain(G[:, j, o]); cm, cs, bs = clcct.crossfit_cv(G[:, j, o], G0[:, j, o], mu0[j, o], se0[j, o], folds); b = float(np.mean(bs))
            res = G[:, j, o] - b * (G0[:, j, o] - mu0[j, o]); tot = mu0[j, o] + cm; tse = float(np.sqrt(res.var(ddof=1) / res.size + (1 + b) ** 2 * se0[j, o] ** 2))
            uqm = float(max(abs(v[name][iq[j]] - qm[name][iq[j]]) for v in qv)); eqm = tot - float(qm[name][iq[j]])
            r = {"t": t, "obs": name, "pf_pbme": float(mu0[j, o]), "pf_pbme_se": float(se0[j, o]), "corr_plain": pm, "corr_plain_se": ps, "corr_cv": cm,
                 "corr_cv_se": cs, "cv_b": bs, "pfcct_a6": tot, "pfcct_a6_se": tse, "corr_a4": float(a4[j, o]), "corr_a4_se": float(a4se[j, o]),
                 "a4_neff": float(a4neff[j, o]), "qm": float(qm[name][iq[j]]), "u_qm": uqm, "e_qm": eqm, "cat_qm": cat(eqm, tse, uqm),
                 "cat_qm_pfpbme": cat(float(mu0[j, o]) - float(qm[name][iq[j]]), float(se0[j, o]), uqm), "se_limited": bool(cs > 0.0025)}
            if R is not None:
                win = t <= tce + 1e-9; eq = tot - float(R[name][iq[j]]); r.update(qcle_ext=float(R[name][iq[j]]), u_qcle_ext=float(uQ[name][iq[j]]), in_window_ext=bool(win),
                                                                                 e_qcle=eq, cat_qcle=cat(eq, tse, float(uQ[name][iq[j]])) if win else None)
            if t <= 330 + 1e-9: g3.append(abs(cm - a4[j, o]) > Z * np.sqrt(cs ** 2 + a4se[j, o] ** 2))
            rows.append(r)
    nexc = int(sum(g3)); exc = [f"{r['obs']} t={r['t']:g}" for r in rows if r["t"] <= 330 + 1e-9 and abs(r["corr_cv"] - r["corr_a4"]) > Z * np.hypot(r["corr_cv_se"], r["corr_a4_se"])]
    res = {"utc": utc(), "code_key": code_key(cfg), "nv": nv, "L_draws": int(G.shape[0]), "times": T, "G3": {"exceedances": nexc, "of": len(g3), "pass": nexc <= 3, "cells": exc},
           "G4_se_limited": sum(r["se_limited"] for r in rows), "a5_reference": R is not None, "t_c_ext": (float(tce) if R is not None else None),
           "categories_vs_QM": {k: sum(r["cat_qm"] == k for r in rows) for k in "ABU"}, "categories_vs_QM_pfpbme": {k: sum(r["cat_qm_pfpbme"] == k for r in rows) for k in "ABU"},
           "units": {g[0]["uid"]: {k: g[0].get(k) for k in ("wall_s", "peak_rss_mb", "platform", "n_lines", "n_outlier")} for g in got}}
    if R is not None: res["categories_vs_QCLE_ext"] = {k: sum(r.get("cat_qcle") == k for r in rows) for k in "ABU"}
    res["native_windows_units"] = all(g[0].get("platform") == "win32" for g in got); atomic_json(out / "results_clcct.json", res)
    with open(out / "table_clcct.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
    s = [f"# G13-2D-CI A6: conditional-line PF-CCT (nv {nv}, {G.shape[0]} draws x 4 phases)", "",
         f"G3 (consistency with A4, t <= 330): {nexc} of {len(g3)} cells exceed 1.96 combined SE (pass if <= 3): {exc}",
         f"G4: {res['G4_se_limited']} of {len(rows)} cells SE-limited (correction SE > 0.0025).",
         f"Categories vs QM: PF-CCT(A6) {res['categories_vs_QM']}, PF-PBME {res['categories_vs_QM_pfpbme']}" + (f"; vs R^ext (t <= {tce:g}): {res['categories_vs_QCLE_ext']}" if R is not None else "; A5 reference not available yet"), "",
         "| t | obs | PF-PBME | corr A6 (CV) | SE | corr A4 (n_eff) | PF-CCT A6 | SE | QM | cat QM |" + (" R^ext | cat QCLE |" if R is not None else ""),
         "|---|---|---|---|---|---|---|---|---|---|" + ("---|---|" if R is not None else "")]
    for r in rows:
        s.append(f"| {r['t']:g} | {r['obs']} | {r['pf_pbme']:+.4f} | {r['corr_cv']:+.4f} | {r['corr_cv_se']:.4f} | {r['corr_a4']:+.3g} ({r['a4_neff']:.0f}) | {r['pfcct_a6']:+.4f} | {r['pfcct_a6_se']:.4f} | {r['qm']:+.4f} | {r['cat_qm']} |"
                 + (f" {r['qcle_ext']:+.4f} | {r['cat_qcle'] or '-'} |" if R is not None else ""))
    (out / "SUMMARY_CLCCT.md").write_text("\n".join(s) + "\n", encoding="utf-8"); L(f"stage A: G3 {nexc}/{len(g3)} exceedances (pass {nexc <= 3}); categories vs QM {res['categories_vs_QM']}"); return True


# ------------------------------------------------------------------------------------------------------------------- commands
def run(a):
    cfgpath = (ROOT / a.config) if not Path(a.config).is_absolute() else Path(a.config); cfg = load(cfgpath); out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True); (out / "logs").mkdir(exist_ok=True); L = Log(out / "logs" / f"clcct_run_{utc().replace(':', '')}.log")
    L(f"G13-2D-CI A6 (CL-CCT): config {a.config}, output {cfg['out_dir']}"); st = [x.strip() for x in a.stages.split(",")]
    if "0" in st and not stage0(cfg, out, L, a.allow_unfrozen): return 2
    if "1" in st and not stage1(cfg, out, L): return 2
    dec = stageC(cfg, cfgpath, out, L) if "C" in st or "U" in st or "A" in st else None
    if ("U" in st or "A" in st) and dec is None: return 3
    if "U" in st and not run_units(cfg, cfgpath, out, L, main_units(cfg, dec["nv"])): return 3
    if "A" in st and not stageA(cfg, out, L, dec["nv"]): return 3
    L("A6 complete" if "A" in st else "stages done"); return 0


def package(a):
    cfg = load(a.config); out = ROOT / cfg["out_dir"]; z = out / "results_clcct.zip"
    files = [f for f in sorted(out.rglob("*")) if f.is_file() and f.suffix in (".json", ".md", ".csv", ".log", ".out", ".npz") and f.name != z.name]
    files += [ROOT / cfg["registration"], ROOT / MANIFEST, ROOT / a.config]
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files: zf.write(f, str(f.relative_to(ROOT)).replace("\\", "/"))
    h = sha(z); (out / "results_clcct.zip.sha256").write_text(f"{h}  results_clcct.zip\n"); print(f"{z.relative_to(ROOT)}: {len(files)} files, sha256 {h}"); return 0


def freeze(a):
    atomic_json(ROOT / MANIFEST, {"utc": utc(), "note": "G13-2D-CI Amendment A6 code manifest (S20261124-03)", "files": {f: sha(ROOT / f) for f in CODE}})
    print(f"frozen {len(CODE)} files"); return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "unit": return unit_main(argv[1:])
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "package", "freeze")); ap.add_argument("--config", default="configs/clcct_v1.yaml")
    ap.add_argument("--stages", default="0,1,C,U,A"); ap.add_argument("--allow-unfrozen", action="store_true"); a = ap.parse_args(argv)
    try: return {"run": run, "package": package, "freeze": freeze}[a.cmd](a)
    except Exception: traceback.print_exc(); return 1


if __name__ == "__main__": sys.exit(main())
