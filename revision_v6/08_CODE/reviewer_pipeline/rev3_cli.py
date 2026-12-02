"""REV3 command line (registration 02_ALGORITHMS/REV3_REGISTRATION.md).
  python -m reviewer_pipeline.rev3_cli run [--config configs/rev3.yaml] [--stages 0,1,U,A] [--dry-run]
Stage 0: the REV3 registration hash; the REV3, G13 and REV1 code manifests and their files; the submitted src hash; the sha256 of the
submitted scripts 11, 11c, 20, configs/base.yaml, configs/tully_default.yaml and every archived input; the 27_TULLY_DAC_ALL_METHODS manifest
and its files; the 68 G13 units.  Stage 1: the REV3 self-tests.  Stage U: four slots, one child process per unit, longest estimated first;
memory gate (estimated peak + headroom available, estimates in flight <= max_ram_gb); a finished unit is never repeated; STOP file.
Stage A: section 3 (results_rev3.json, tables, series, SUMMARY_REV3.md, fig_sens_rev3.png).  Also: unit, package, freeze.
Exit codes: 0 done; 2 verification or self-test failed (nothing ran); 3 stopped (rerun to resume); 1 error."""
import argparse, csv, hashlib, json, math, os, platform, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
import numpy as np
from .util import atomic_json, sha, load_unit, save_unit, environment, total_ram_gb
from .g13ci_cli import available_gb, src_hash, Log
from .g13x_cli import peak_mb, load
from . import rev3
ROOT = Path(__file__).resolve().parents[2]; PAPER = ROOT.parent
CODE = ["08_CODE/reviewer_pipeline/rev3.py", "08_CODE/reviewer_pipeline/rev3_pbme.py", "08_CODE/reviewer_pipeline/rev3_sens.py",
        "08_CODE/reviewer_pipeline/rev3_cli.py", "08_CODE/reviewer_pipeline/tests/test_rev3.py",
        "configs/rev3.yaml", "configs/rev3_vmtest.yaml", "run_rev3.cmd", "package_rev3.cmd", "README_REV3_WINDOWS.md"]
MANIFEST = "configs/rev3_code_manifest.json"
DEPS = ("g13", "rev1")
utc = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def code_key(cfg):
    h = hashlib.sha256()
    for f in CODE[:5]: h.update(f.encode()); h.update((ROOT / f).read_bytes())
    for d in DEPS: h.update((ROOT / cfg["deps"][d]["code_manifest"]).read_bytes())
    return h.hexdigest()[:16]


def paths(cfg):
    return {"paper": str(PAPER), "dac": str(ROOT / cfg["dac"]["dir"]), "g13_units": str(ROOT / cfg["g13"]["results_dir"] / "units"),
            "arch11": str(PAPER / cfg["p10"]["archived_11"]), "arch20": str(PAPER / cfg["p10"]["archived_20"])}


def est(cfg, u):
    """(hours, GB) on native Windows (registration section 0 item 4: sample-steps at e['rate'] per process)."""
    e = cfg["estimates"]; k = u["kind"]; rate = float(e["rate_sample_steps_per_s"]); pb = cfg["p10"]; ov = pb.get("prod_overrides", {})
    T = float(pb.get("T_override") or 6000.0)
    if k == "PJ10": return int(ov.get("chunk", 200000)) * T / u["dt"] / rate / 3600, float(e["gb"]["PJ10"])
    if k == "FO10": return int(ov.get("focused_samples", 200000)) / 4 * T / u["dt"] / rate / 3600, float(e["gb"]["FO10"])
    if k == "DTC":
        Tp = {30: 2000.0, 40: 1500.0, 70: 857.5, 100: 600.0}[int(u["P0"])]; return int(cfg["dtc"]["n_samples"]) * Tp * 6 / rate / 3600, float(e["gb"]["DTC"])
    h, g = e["light"].get(u["uid"], e["light"]["default"]); return float(h), float(g)


def _manifest_ok(path, root, bad, tag):
    for r, h in json.loads(Path(path).read_text())["files"].items():
        if not (root / r).exists() or sha(root / r) != h: bad.append(f"{tag}: {r}")


# ------------------------------------------------------------------------------------------------------------------- stages 0, 1
def stage0(cfg, out, L, allow_unfrozen):
    bad = []; test = bool(cfg.get("vm_test", False))
    if sha(ROOT / cfg["registration"]) != cfg["registration_sha256"]: bad.append("REV3 registration hash")
    m = ROOT / MANIFEST
    if m.exists(): _manifest_ok(m, ROOT, bad, "REV3 code")
    elif not allow_unfrozen: bad.append("REV3 code manifest missing")
    for d in DEPS:
        f = ROOT / cfg["deps"][d]["code_manifest"]
        if not f.exists() or sha(f) != cfg["deps"][d]["code_manifest_sha256"]: bad.append(f"{d} code manifest hash"); continue
        _manifest_ok(f, ROOT, bad, f"{d} code")
    if src_hash() != cfg["submitted"]["src_hash"]: bad.append("submitted src hash")
    for rel, h in cfg["archived"].items():
        if not (PAPER / rel).exists() or sha(PAPER / rel) != h: bad.append(f"archived input {rel}")
    dm = ROOT / cfg["dac"]["dir"] / "MANIFEST.sha256"
    if not dm.exists() or sha(dm) != cfg["dac"]["manifest_sha256"]: bad.append("27_TULLY_DAC_ALL_METHODS manifest hash")
    else:
        for line in dm.read_text().splitlines():
            if not line.strip(): continue
            h, rel = line.split(None, 1); rel = rel.strip().lstrip("*")
            f = ROOT / cfg["dac"]["dir"] / rel
            if not f.exists() or sha(f) != h: bad.append(f"DAC file {rel}")
    g = cfg["g13"]
    if sha(ROOT / g["config"]) != g["config_sha256"]: bad.append("G13 configuration hash")
    ud = ROOT / g["results_dir"] / "units"; uj = sorted(ud.glob("*.json")); keys = set()
    for f in uj:
        d = json.loads(f.read_text()); keys.add(d.get("code_key"))
        if d.get("platform") != "win32" or sha(f.with_suffix(".npz")) != d.get("npz_sha256"): bad.append(f"G13 unit {f.stem}")
    if len(uj) != 68 or keys != {g["code_key"]}: bad.append(f"G13 units: {len(uj)} records, code keys {sorted(map(str, keys))}")
    if not test and [dict(u) for u in cfg["units"]] != rev3.REGISTERED_UNITS: bad.append("units differ from the registration (section 2)")
    if not test and (cfg["p10"].get("prod_overrides") or cfg["p10"].get("T_override") or int(cfg["sens"]["N"]) != 100000 or int(cfg["dtc"]["n_samples"]) != 20000):
        bad.append("production sizes differ from the registration")
    gb, how = available_gb(); out.mkdir(parents=True, exist_ok=True); free = shutil.disk_usage(out).free / 2 ** 30
    rec = {"utc": utc(), "platform": platform.platform(), "native_windows": sys.platform == "win32", "vm_test": test, "environment": environment(),
           "available_gb": gb, "ram_source": how, "total_gb": total_ram_gb(), "disk_free_gb": free, "code_key": code_key(cfg),
           "allow_unfrozen": bool(allow_unfrozen), "bad": bad, "status": "PASS" if not bad else "FAIL"}
    atomic_json(out / "stage0_rev3.json", rec)
    L(("VM TEST CONFIGURATION (not evidence). " if test else "") + f"stage 0 {rec['status']}: {platform.platform()}, RAM available {gb:.2f} GB ({how}), "
      f"disk free {free:.0f} GB, code key {rec['code_key']}" + (f"; {bad[:8]}" if bad else ""))
    return not bad


def stage1(cfg, out, L):
    key = code_key(cfg); p = out / "stage1_rev3_tests.json"
    if p.exists():
        d = json.loads(p.read_text())
        if d.get("code_key") == key and d.get("status") == "PASS" and d.get("platform") == platform.platform(): L("stage 1 cached PASS"); return True
    os.environ["REV3_ROOT"] = str(ROOT); os.environ["REV3_G13_UNITS"] = str(ROOT / cfg["g13"]["results_dir"] / "units"); os.environ["REV3_G13_CONFIG"] = str(ROOT / cfg["g13"]["config"])
    from .tests import test_rev3 as T3
    res = {}
    for f in T3.ALL:
        nm = f"{f.__module__.split('.')[-1]}.{f.__name__}"; t0 = time.time()
        try: res[nm] = {"status": "PASS", "result": f(), "s": time.time() - t0}
        except Exception: res[nm] = {"status": "FAIL", "error": traceback.format_exc()[-3000:], "s": time.time() - t0}
        L(f"  {nm}: {res[nm]['status']} ({time.time() - t0:.1f} s) {json.dumps(res[nm].get('result'), default=str)[:300]}")
    st = "PASS" if all(r["status"] == "PASS" for r in res.values()) else "FAIL"
    atomic_json(p, {"utc": utc(), "code_key": key, "platform": platform.platform(), "status": st, "tests": res})
    L(f"stage 1 {st}: {sum(r['status'] == 'PASS' for r in res.values())}/{len(res)} self-tests"); return st == "PASS"


# ------------------------------------------------------------------------------------------------------------------- stage U
def plan(cfg, L):
    units = sorted([dict(u) for u in cfg["units"]], key=lambda u: -est(cfg, u)[0]); tot = sum(est(cfg, u)[0] for u in units)
    for u in units:
        h, g = est(cfg, u); L(f"  {u['uid']:16s} {u['kind']:5s} est {h:6.2f} h, peak {g:.2f} GB")
    ns = int(cfg["resources"]["slots"]); L(f"  total {tot:.1f} CPU-h on {ns} slots: about {max(tot / ns, max(est(cfg, u)[0] for u in units)):.1f} h"); return units


def stageU(cfg, cfgpath, out, L):
    queue = plan(cfg, L); key = code_key(cfg); ud = out / "units"; ud.mkdir(parents=True, exist_ok=True); (out / "logs").mkdir(exist_ok=True)
    r = cfg["resources"]; cap, head, wait, ns = float(r["max_ram_gb"]), float(r["headroom_gb"]), float(r.get("wait_s", 600)), int(r["slots"])
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = str(ROOT / "08_CODE") + os.pathsep + env.get("PYTHONPATH", "")
    running = {}; failed = []; stopped = False; w0 = None
    while True:
        if (out / "STOP").exists() and not stopped: L(f"STOP file found ({cfg['out_dir']}/STOP): no new units start; running units finish"); stopped = True
        while queue and not stopped:
            done = load_unit(ud, queue[0]["uid"])
            if done is None: break
            L(f"  {queue[0]['uid']}: already complete" + ("" if done[0].get("code_key") == key else f" (another code key {done[0].get('code_key')}; kept, not repeated)")); queue.pop(0)
        while queue and not stopped and len(running) < ns:
            u = queue[0]; h, g = est(cfg, u)
            if load_unit(ud, u["uid"]) is not None: queue.pop(0); continue
            if g > cap: L(f"ERROR {u['uid']}: estimated peak {g:.2f} GB exceeds the budget {cap} GB"); failed.append(u["uid"]); queue.pop(0); continue
            inflight = sum(x[4] for x in running.values()); av, how = available_gb()
            if av >= g + head and inflight + g <= cap:
                cmd = [sys.executable, "-B", "-m", "reviewer_pipeline.rev3_cli", "unit", u["uid"], "--config", str(cfgpath), "--key", key]
                fh = open(out / "logs" / f"{u['uid']}.out", "a", encoding="utf-8"); fh.write(f"\n=== {utc()} {' '.join(cmd)}\n"); fh.flush()
                pr = subprocess.Popen(cmd, cwd=str(ROOT / "08_CODE"), env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
                running[u["uid"]] = (pr, u, time.time(), fh, g); queue.pop(0); w0 = None
                L(f"[slot {len(running)}/{ns}] start {u['uid']}: est {h:.2f} h, peak {g:.2f} GB; available {av:.2f} GB ({how}), in flight {inflight:.1f} GB")
            else:
                w0 = w0 or time.time()
                if time.time() - w0 > wait and not running:
                    L(f"STOP before {u['uid']}: available {av:.2f} GB < estimated peak {g:.2f} + headroom {head:.1f} GB ({how}); close other programs and rerun: finished units are kept")
                    stopped = True
                break
        for uid in list(running):
            pr, u, t0, fh, g = running[uid]
            if pr.poll() is None: continue
            fh.close(); del running[uid]; got = load_unit(ud, uid)
            if pr.returncode != 0 or got is None:
                L(f"FAILED {uid} (exit {pr.returncode}); log logs/{uid}.out; the other units continue"); failed.append(uid)
            else:
                m = got[0]; L(f"done {uid}: {time.time() - t0:.0f} s, peak {m.get('peak_rss_mb') or 0:.0f} MB (est {g * 1024:.0f} MB)")
        if not running and (stopped or not queue): break
        time.sleep(5)
    if failed or stopped: L(f"stage U stopped: failed {failed}; rerun run_rev3.cmd to resume (finished units are kept)"); return 3
    L("stage U complete"); return 0


def unit_main(argv):
    a = argparse.ArgumentParser(); a.add_argument("uid"); a.add_argument("--config", required=True); a.add_argument("--key", required=True)
    a = a.parse_args(argv); cfg = load(a.config); g13cfg = load(ROOT / cfg["g13"]["config"]); out = ROOT / cfg["out_dir"]; ud = out / "units"
    ud.mkdir(parents=True, exist_ok=True); u = next(dict(x) for x in cfg["units"] if x["uid"] == a.uid); t0 = time.time()
    if code_key(cfg) != a.key: raise RuntimeError("code key changed since stage 0")
    arrays, meta = rev3.run_unit(cfg, g13cfg, u, ud, paths(cfg), log=lambda s: print(s, flush=True))
    meta = dict(meta, uid=u["uid"], unit=u, code_key=a.key, wall_s=time.time() - t0, peak_rss_mb=peak_mb(), platform=sys.platform,
                platform_long=platform.platform(), numpy=np.__version__)
    meta["nonfinite_arrays"] = [k for k, v in arrays.items() if np.asarray(v).dtype.kind in "fc" and not np.all(np.isfinite(np.asarray(v)))]
    save_unit(ud, u["uid"], arrays, meta)
    print(json.dumps({"uid": u["uid"], "wall_s": meta["wall_s"], "peak_rss_mb": meta["peak_rss_mb"]}), flush=True); return 0


# ------------------------------------------------------------------------------------------------------------------- stage A
def _write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys or ["empty"]); w.writeheader()
        for r in rows: w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def _write_series(path, hdr, cols):
    cols = [np.asarray(c, float) for c in cols]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(hdr)
        for i in range(cols[0].size): w.writerow([repr(float(c[i])) for c in cols])


def stageA(cfg, out, L):
    U = {}
    for u in cfg["units"]:
        got = load_unit(out / "units", u["uid"])
        if got is not None: U[u["uid"]] = got
    errors = {}
    def guarded(name, fn, empty):
        try: return fn()
        except Exception: errors[name] = traceback.format_exc()[-2000:]; L(f"stage A: section {name} FAILED (recorded in results_rev3.json)"); return empty
    P = paths(cfg); reduced = bool(cfg["p10"].get("prod_overrides") or cfg["p10"].get("T_override"))
    if reduced: P = dict(P, arch11=None)                                    # reproduction is defined for the production configuration only
    p10, t10, series = guarded("A", lambda: rev3.analysis_p10(U, cfg, P), ({}, {"paired": [], "gate": []}, {}))
    if reduced and isinstance(p10, dict): p10["reproduction"] = {"skipped": "reduced configuration (VM test): the archived production is not comparable"}
    dtc = [dict(U[f"DTC_P{p}"][0]["eval"], uid=f"DTC_P{p}") for p in (30, 40, 70, 100) if f"DTC_P{p}" in U]
    qref = U["QREF"][0]["rows"] if "QREF" in U else []
    sa = guarded("D.A", lambda: rev3.analysis_sens_a(U["SENS_A"][1], U["SENS_A"][0]) if "SENS_A" in U else None, None)
    sb = {}
    for c in rev3.SENS_CASES:
        if f"SENS_B_{c}" in U: sb[c] = guarded(f"D.B.{c}", lambda c=c: rev3.analysis_sens_b(U[f"SENS_B_{c}"][1], U[f"SENS_B_{c}"][0]), None)
    hyp = guarded("D.H", lambda: rev3.hypotheses({k: v for k, v in sb.items() if v}, sa or {}), {})
    meta = {u: {k: m.get(k) for k in ("wall_s", "peak_rss_mb", "platform", "code_key", "nonfinite_arrays")} for u, (m, _) in U.items()}
    res = {"A_p10": p10, "B_dtc": dtc, "CE_qref": qref, "D_sens": {"A": sa, "B": sb, "hypotheses": hyp}, "analysis_errors": errors, "units": meta,
           "registration": cfg["registration"], "registration_sha256": cfg["registration_sha256"], "code_key": code_key(cfg), "utc": utc(),
           "vm_test": bool(cfg.get("vm_test", False)), "complete": all(u["uid"] in U for u in cfg["units"]),
           "native_windows_units": bool(meta) and all(m["platform"] == "win32" for m in meta.values()), "missing_units": [u["uid"] for u in cfg["units"] if u["uid"] not in U]}
    atomic_json(out / "results_rev3.json", res)
    try:
        if t10.get("paired"): _write_csv(out / "table_p10_paired.csv", t10["paired"])
        if t10.get("gate"): _write_csv(out / "table_p10_gate_cells.csv", t10["gate"])
        for name, (hdr, cols) in series.items(): _write_series(out / name, hdr, cols)
        if dtc: _write_csv(out / "table_dtc.csv", dtc)
        if qref: _write_csv(out / "table_qref.csv", qref)
        if sa: _write_csv(out / "table_sens_a.csv", [dict(t=r["t"], **{f"{o}_{k}": v for o in ("p2", "re", "im") for k, v in r[o].items()}) for r in sa["rows"]])
        for c, v in sb.items():
            if v: _write_csv(out / f"table_sens_b_{c}.csv", v["rows"])
        sba = {c: U[f"SENS_B_{c}"][1] for c in rev3.SENS_CASES if f"SENS_B_{c}" in U}
        if sba or "SENS_A" in U: rev3.sens_figure(out / "fig_sens_rev3.png", sba, U["SENS_A"][1] if "SENS_A" in U else None)
        summary(res, out)
    except Exception: L("stage A: tables, figure or summary FAILED:\n" + traceback.format_exc()[-2000:])
    L(f"stage A: {len(U)}/{len(cfg['units'])} units; missing {res['missing_units']}; analysis errors {sorted(errors)}"); return not errors


def summary(res, out):
    J = lambda x: json.dumps(x, default=float)
    f = lambda x: "-" if x is None else (f"{x:.3e}" if isinstance(x, float) and x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e4) else (f"{x:.4f}" if isinstance(x, float) else str(x)))
    s = ["# REV3: P10 PBME time step, PBME time-step checks, reference bounds, sensitivity analysis", "",
         ("**VM TEST CONFIGURATION - not evidence.**  " if res["vm_test"] else "") + f"Registration {res['registration']} (sha {res['registration_sha256'][:16]}...); "
         f"code key {res['code_key']}; complete: {res['complete']}; all units native Windows: {res['native_windows_units']}; missing: {res['missing_units']}; "
         f"analysis errors: {sorted(res['analysis_errors'])}.", ""]
    A = res["A_p10"] or {}
    if A:
        s += ["## A. P0 = 10 PBME at dt = 0.5, 0.25, 0.125 (production size)", "", "Reproduction of the archived dt = 0.5 production: " + J(A.get("reproduction")), "",
              "Order: " + J(A.get("order", {}).get("energy_drift_ratio_median")) + f"; resolved times {A.get('order', {}).get('n_resolved')}; median p^ {f(A.get('order', {}).get('median_phat'))}; "
              f"p = {A.get('order', {}).get('p')} ({A.get('order', {}).get('reason')})", ""]
        if "C1" in A: s += [f"C1 (REV1 criterion at production size, archived dt = 0.5): pass {A['C1']['pass']}; " + J(A["C1"]["per_obs"]), ""]
        if "C2" in A: s += [f"C2 (dt = 0.125 production, factor 1/{A['C2']['factor']}): pass {A['C2']['pass']}; " + J({o: {k: v[k] for k in ('max_ratio', 't_of_max', 'frac_t_pass', 'max_B')} for o, v in A['C2']['per_obs'].items()}), ""]
        if "C3_focused" in A: s += ["C3 (focused): " + J(A["C3_focused"]), ""]
    if res["B_dtc"]:
        s += ["## B. PBME time-step checks (REV1 item 4.1 protocol)", "", "| P0 | T | abs diff rho11, rho22 | sem | SE_prod | ratio max | pass |", "|---|---|---|---|---|---|---|"]
        s += [f"| {r['P0']:g} | {r['T']:g} | {J(r['abs_diff_rho11_rho22'])} | {J(r['sem_diff'])} | {J(r['se_prod_at_T'])} | {f(r['ratio_max'])} | {r['pass']} |" for r in res["B_dtc"]] + [""]
    if res["CE_qref"]:
        s += ["## C-E. Reference error bounds per momentum (archived records)", "", "| P0 | Strang boundary mass R, P | Strang failed gates | max \\|Strang - GH\\| rho22, p_up (n common) | u_ref | RK4 failed gates | GH failed gates |", "|---|---|---|---|---|---|---|"]
        s += [f"| {r['P0']} | {f(r['strang_boundary_mass_R'])}, {f(r['strang_boundary_mass_P'])} | {J(r['strang_checks_failed'])} | {f(r['max_abs_strang_minus_gh']['rho22'])}, "
              f"{f(r['max_abs_strang_minus_gh']['adiab_upper'])} ({r['n_common_strang_gh']}) | {f(r['u_ref'])} | {J(r['rk4_checks_failed'])} | {J(r['gh_checks_failed'])} |" for r in res["CE_qref"]] + [""]
    D = res["D_sens"]
    if D.get("hypotheses"): s += ["## D. Sensitivities (G13-2D-CI)", "", "Hypotheses: " + J(D["hypotheses"]), ""]
    for c, v in (D.get("B") or {}).items():
        if not v: continue
        r = next((x for x in v["rows"] if abs(x["t"] - 660.0) < 1e-9), None)
        if r: s.append(f"- {c}: t = 660 Hill {f(r['hill100'])}; log10 E||J||^3 {f(r['log10_EJ3'])}; top-1% growth in |x| < 0.1 {f(r['top1pct_frac_growth_bt'])} (time {f(r['top1pct_frac_time_bt'])}); "
                       f"seam {f(r['top1pct_frac_growth_seam'])}; rate of E||J||^3 on [220, 660] {f(v.get('rate_EJ3_220_660'))}")
    if (D.get("B") or {}).get("DW") and D["B"]["DW"].get("long_dwells"): s += ["", "DW long dwells: " + J(D["B"]["DW"]["long_dwells"])]
    if D.get("A"): s += ["", f"SENS_A: k_eff median 330-880 {f(D['A']['k_eff_median_330_880'])}, 990-1100 {f(D['A']['k_eff_median_990_1100'])}"]
    s += ["", "## Units", "", "| unit | wall s | peak MB | platform |", "|---|---|---|---|"]
    s += [f"| {u} | {m['wall_s']:.0f} | {m['peak_rss_mb'] or 0:.0f} | {m['platform']} |" for u, m in res["units"].items()]
    (out / "SUMMARY_REV3.md").write_text("\n".join(s) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------------------------- commands
def run(a):
    cfgpath = (ROOT / a.config) if not Path(a.config).is_absolute() else Path(a.config); cfg = load(cfgpath); out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True); (out / "logs").mkdir(exist_ok=True); L = Log(out / "logs" / f"rev3_run_{utc().replace(':', '')}.log")
    L(f"REV3: config {a.config}, output {cfg['out_dir']}"); st = [x.strip() for x in a.stages.split(",")]
    if a.dry_run: av, how = available_gb(); L(f"dry run: RAM available {av:.2f} GB ({how}), total {total_ram_gb()}"); plan(cfg, L); return 0
    if "0" in st and not stage0(cfg, out, L, a.allow_unfrozen): return 2
    if "1" in st and not stage1(cfg, out, L): return 2
    rc = stageU(cfg, cfgpath, out, L) if "U" in st else 0
    if "A" in st: stageA(cfg, out, L)
    if rc == 3: return 3
    L("REV3 complete" if "A" in st else "stages done"); return 0


def package(a):
    cfg = load(ROOT / a.config if not Path(a.config).is_absolute() else a.config); out = ROOT / cfg["out_dir"]; z = out / "results_rev3.zip"
    files = [f for f in sorted(out.rglob("*")) if f.is_file() and f.suffix in (".json", ".md", ".csv", ".log", ".out", ".npz", ".png")]
    files += [ROOT / cfg["registration"], ROOT / MANIFEST, ROOT / a.config]
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files: zf.write(f, str(f.relative_to(ROOT)).replace("\\", "/"))
    h = sha(z); (out / "results_rev3.zip.sha256").write_text(f"{h}  results_rev3.zip\n"); print(f"{z.relative_to(ROOT)}: {len(files)} files, sha256 {h}"); return 0


def freeze(a):
    atomic_json(ROOT / MANIFEST, {"utc": utc(), "note": "REV3 code manifest (S20261201-01)", "files": {f: sha(ROOT / f) for f in CODE}})
    print(f"frozen {len(CODE)} files"); return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "unit": return unit_main(argv[1:])
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "package", "freeze")); ap.add_argument("--config", default="configs/rev3.yaml")
    ap.add_argument("--stages", default="0,1,U,A"); ap.add_argument("--allow-unfrozen", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try: return {"run": run, "package": package, "freeze": freeze}[a.cmd](a)
    except Exception: traceback.print_exc(); return 1


if __name__ == "__main__": sys.exit(main())
