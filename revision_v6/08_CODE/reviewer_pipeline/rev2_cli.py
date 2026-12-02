"""REV2 command line (registration 02_ALGORITHMS/REV2_REGISTRATION.md).
  python -m reviewer_pipeline.rev2_cli run [--config configs/rev2.yaml] [--stages 0,1,U,A] [--dry-run]
Stage 0: the REV2 registration hash; the REV2, G13, A5, A5.1, REV1 and G12-G code manifests and their files; the submitted code; the G13
configuration and registration; the 68 G13 units and the A5 units QX_256, QX_320 (win32, npz hashes, one code key each); the development
outputs that the H units reproduce.  Stage 1: the REV2 self-tests (tests/test_rev2.py, the symbolic test included) and the A5 solver
self-tests (tests/test_g13x.py).  Stage U: two slots, one child process per unit: the heavy chain PQX_256 -> PQX_320 (at most one QCLE grid
at a time; sha256-verified checkpoints) and the light chain (all other units, registered order); memory gate before each unit (estimated
peak + headroom available, estimates in flight <= max_ram_gb); a finished unit is never repeated; STOP file.  Stage A: section 3
(results_rev2.json, tables, SUMMARY_REV2.md).  Also: unit (child process), package (zip with sha256), freeze (REV2 code manifest).
Exit codes: 0 done; 2 verification or self-test failed (nothing ran); 3 stopped (STOP file, memory, or a failed unit; rerun to resume);
1 error."""
import argparse, csv, hashlib, json, math, os, platform, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
import numpy as np
from .util import atomic_json, sha, load_unit, save_unit, environment, total_ram_gb
from .g13ci_cli import available_gb, src_hash, Log
from .g13x_cli import peak_mb, load
from . import rev2
ROOT = Path(__file__).resolve().parents[2]
CODE = ["08_CODE/reviewer_pipeline/rev2.py", "08_CODE/reviewer_pipeline/rev2_lean.py", "08_CODE/reviewer_pipeline/rev2_pos.py",
        "08_CODE/reviewer_pipeline/rev2_cli.py", "08_CODE/reviewer_pipeline/tests/test_rev2.py", "08_CODE/reviewer_pipeline/tests/rev2_golden.json",
        "configs/rev2.yaml", "configs/rev2_vmtest.yaml", "run_rev2.cmd", "package_rev2.cmd", "README_REV2_WINDOWS.md"]
MANIFEST = "configs/rev2_code_manifest.json"
DEPS = ("g13", "a5", "a51", "rev1", "g12g")
utc = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def code_key(cfg):
    """REV2 code files + the dependency code manifests (stage 0 verifies every file they list)."""
    h = hashlib.sha256()
    for f in CODE[:6]: h.update(f.encode()); h.update((ROOT / f).read_bytes())
    for d in DEPS: h.update((ROOT / cfg["deps"][d]["code_manifest"]).read_bytes())
    return h.hexdigest()[:16]


def est(cfg, u):
    """(hours, GB) of a unit on native Windows (section 5; QCLE grids from the A5 wall times scaled to t_end, the rest from cloud timings x 1.6)."""
    e = cfg["estimates"]; k = u["kind"]
    if k == "PQX":
        n = math.prod(u["grid"]); steps = float(u["t_end"]) / float(u["dt"])
        return e["pqx_s_per_pt_step"].get(str(u["grid"][0]), e["pqx_s_per_pt_step"]["default"]) * n * steps / 3600, e["qx_fixed_gb"] + e["qx_bytes_per_pt"] * n / 2 ** 30
    h, g = e["light"].get(u["uid"], e["light"]["default"]); return float(h), float(g)


def _deps_ok(cfg, bad):
    for d in DEPS:
        f = ROOT / cfg["deps"][d]["code_manifest"]
        if not f.exists() or sha(f) != cfg["deps"][d]["code_manifest_sha256"]: bad.append(f"{d} code manifest hash"); continue
        bad += [f"{d} code: {r}" for r, h in json.loads(f.read_text())["files"].items() if not (ROOT / r).exists() or sha(ROOT / r) != h]


# ------------------------------------------------------------------------------------------------------------------- stages 0, 1
def stage0(cfg, out, L, allow_unfrozen):
    bad = []; test = bool(cfg.get("vm_test", False))
    if sha(ROOT / cfg["registration"]) != cfg["registration_sha256"]: bad.append("REV2 registration hash")
    m = ROOT / MANIFEST
    if m.exists(): bad += [f"REV2 code: {r}" for r, h in json.loads(m.read_text())["files"].items() if not (ROOT / r).exists() or sha(ROOT / r) != h]
    elif not allow_unfrozen: bad.append("REV2 code manifest missing")
    _deps_ok(cfg, bad)
    g = cfg["g13"]
    if sha(ROOT / g["config"]) != g["config_sha256"]: bad.append("G13 configuration hash")
    if sha(ROOT / g["registration"]) != g["registration_sha256"]: bad.append("G13 registration hash")
    if src_hash() != cfg["submitted"]["src_hash"]: bad.append("submitted src hash")
    ud = ROOT / g["results_dir"] / "units"; uj = sorted(ud.glob("*.json")); keys = set()
    for f in uj:
        d = json.loads(f.read_text()); keys.add(d.get("code_key"))
        if d.get("platform") != "win32" or sha(f.with_suffix(".npz")) != d.get("npz_sha256"): bad.append(f"G13 unit {f.stem}")
    if len(uj) != 68 or keys != {g["code_key"]}: bad.append(f"G13 units: {len(uj)} records, code keys {sorted(map(str, keys))}")
    a5 = ROOT / cfg["a5"]["units_dir"]
    for u in cfg["a5"]["units"]:
        f = a5 / f"{u}.json"
        if not f.exists(): bad.append(f"A5 unit missing: {u}"); continue
        d = json.loads(f.read_text())
        if d.get("platform") != "win32" or d.get("code_key") != cfg["a5"]["code_key"] or sha(f.with_suffix(".npz")) != d.get("npz_sha256"): bad.append(f"A5 unit {u}")
    for name, (rel, h) in rev2.DEV_FILES.items():
        if not (ROOT / rel).exists() or sha(ROOT / rel) != h: bad.append(f"development file {rel}")
    if not test and [dict(u) for u in cfg["units"]] != rev2.REGISTERED_UNITS: bad.append("units differ from the registration (section 2)")
    gb, how = available_gb(); out.mkdir(parents=True, exist_ok=True); free = shutil.disk_usage(out).free / 2 ** 30
    rec = {"utc": utc(), "platform": platform.platform(), "native_windows": sys.platform == "win32", "vm_test": test, "environment": environment(),
           "available_gb": gb, "ram_source": how, "total_gb": total_ram_gb(), "disk_free_gb": free, "code_key": code_key(cfg),
           "allow_unfrozen": bool(allow_unfrozen), "bad": bad, "status": "PASS" if not bad else "FAIL"}
    atomic_json(out / "stage0_rev2.json", rec)
    L(("VM TEST CONFIGURATION (not evidence). " if test else "") + f"stage 0 {rec['status']}: {platform.platform()}, RAM available {gb:.2f} GB ({how}), "
      f"disk free {free:.0f} GB, code key {rec['code_key']}" + (f"; {bad[:8]}" if bad else ""))
    if free < 20: L(f"WARNING: {free:.0f} GB free on the output disk; the PQX_320 checkpoint needs about 11 GB while it is replaced")
    return not bad


def stage1(cfg, out, L):
    key = code_key(cfg); p = out / "stage1_rev2_tests.json"
    if p.exists():
        d = json.loads(p.read_text())
        if d.get("code_key") == key and d.get("status") == "PASS" and d.get("platform") == platform.platform(): L("stage 1 cached PASS"); return True
    os.environ["G13X_G13_UNITS"] = str(ROOT / cfg["g13"]["results_dir"] / "units"); os.environ["G13X_G13_CONFIG"] = str(ROOT / cfg["g13"]["config"])
    os.environ["REV2_A5_UNITS"] = str(ROOT / cfg["a5"]["units_dir"]); os.environ["REV2_ROOT"] = str(ROOT)
    from .tests import test_g13x as T5, test_rev2 as T2
    res = {}
    for f in list(T2.ALL) + list(T5.ALL):
        nm = f"{f.__module__.split('.')[-1]}.{f.__name__}"; t0 = time.time()
        try: res[nm] = {"status": "PASS", "result": f(), "s": time.time() - t0}
        except Exception: res[nm] = {"status": "FAIL", "error": traceback.format_exc()[-3000:], "s": time.time() - t0}
        L(f"  {nm}: {res[nm]['status']} ({time.time() - t0:.1f} s) {json.dumps(res[nm].get('result'), default=str)[:300]}")
    st = "PASS" if all(r["status"] == "PASS" for r in res.values()) else "FAIL"
    atomic_json(p, {"utc": utc(), "code_key": key, "platform": platform.platform(), "status": st, "tests": res})
    L(f"stage 1 {st}: {sum(r['status'] == 'PASS' for r in res.values())}/{len(res)} self-tests"); return st == "PASS"


# ------------------------------------------------------------------------------------------------------------------- stage U
def plan(cfg, L):
    heavy = [dict(u) for u in cfg["units"] if u["kind"] == "PQX"]; light = [dict(u) for u in cfg["units"] if u["kind"] != "PQX"]
    th = sum(est(cfg, u)[0] for u in heavy); tl = sum(est(cfg, u)[0] for u in light)
    for u in heavy + light:
        h, g = est(cfg, u); L(f"  {u['uid']:10s} {u['kind']:5s} est {h:6.2f} h, peak {g:.2f} GB")
    L(f"  heavy chain {th:.1f} h, light chain {tl:.1f} h, in parallel: about {max(th, tl):.1f} h"); return heavy, light


def stageU(cfg, cfgpath, out, L):
    heavy, light = plan(cfg, L); key = code_key(cfg); ud = out / "units"; ud.mkdir(parents=True, exist_ok=True); (out / "logs").mkdir(exist_ok=True)
    r = cfg["resources"]; cap, head, wait = float(r["max_ram_gb"]), float(r["headroom_gb"]), float(r.get("wait_s", 600))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = str(ROOT / "08_CODE") + os.pathsep + env.get("PYTHONPATH", "")
    queues = {"heavy": list(heavy), "light": list(light)}; running = {}; failed = []; stopped = False; waiting = {}
    while True:
        if (out / "STOP").exists() and not stopped: L(f"STOP file found ({cfg['out_dir']}/STOP): no new units start; running units finish"); stopped = True
        for slot in ("heavy", "light"):
            while queues[slot] and slot not in running and not stopped:
                done = load_unit(ud, queues[slot][0]["uid"])
                if done is None: break
                L(f"  {queues[slot][0]['uid']}: already complete" + ("" if done[0].get("code_key") == key else f" (another code key {done[0].get('code_key')}; kept, not repeated)"))
                queues[slot].pop(0)
            if slot in running or stopped or not queues[slot]: continue
            u = queues[slot][0]; h, g = est(cfg, u)
            if g > cap: L(f"ERROR {u['uid']}: estimated peak {g:.2f} GB exceeds the budget {cap} GB"); failed.append(u["uid"]); queues[slot].pop(0); continue
            inflight = sum(x[4] for x in running.values()); av, how = available_gb()
            if av >= g + head and inflight + g <= cap:
                cmd = [sys.executable, "-B", "-m", "reviewer_pipeline.rev2_cli", "unit", u["uid"], "--config", str(cfgpath), "--key", key]
                fh = open(out / "logs" / f"{u['uid']}.out", "a", encoding="utf-8"); fh.write(f"\n=== {utc()} {' '.join(cmd)}\n"); fh.flush()
                pr = subprocess.Popen(cmd, cwd=str(ROOT / "08_CODE"), env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
                running[slot] = (pr, u, time.time(), fh, g); queues[slot].pop(0); waiting.pop(slot, None)
                L(f"[{slot}] start {u['uid']}: est {h:.2f} h, peak {g:.2f} GB; available {av:.2f} GB ({how}), in flight {inflight:.1f} GB")
            else:
                w0 = waiting.setdefault(slot, time.time())
                if time.time() - w0 > wait and not running:
                    L(f"STOP before {u['uid']}: available {av:.2f} GB < estimated peak {g:.2f} + headroom {head:.1f} GB ({how}); close other programs and rerun: "
                      "finished units are kept and checkpoints resume"); stopped = True
        for slot in list(running):
            pr, u, t0, fh, g = running[slot]
            if pr.poll() is None: continue
            fh.close(); del running[slot]; got = load_unit(ud, u["uid"])
            if pr.returncode != 0 or got is None:
                L(f"FAILED {u['uid']} (exit {pr.returncode}); log logs/{u['uid']}.out; checkpoints (if any) are kept; the other units continue"); failed.append(u["uid"])
            else:
                m = got[0]; L(f"[{slot}] done {u['uid']}: {time.time() - t0:.0f} s, peak {m.get('peak_rss_mb') or 0:.0f} MB (est {g * 1024:.0f} MB)"
                              + (f", reproduction max |diff| {m['reproduction_max_abs_diff']:.2e}" if m.get("reproduction_max_abs_diff") is not None else ""))
        if not running and (stopped or not (queues["heavy"] or queues["light"])): break
        time.sleep(5)
    if failed or stopped: L(f"stage U stopped: failed {failed}; rerun run_rev2.cmd to resume (finished units are kept)"); return 3
    L("stage U complete"); return 0


def unit_main(argv):
    from . import g13x, rev2_pos
    a = argparse.ArgumentParser(); a.add_argument("uid"); a.add_argument("--config", required=True); a.add_argument("--key", required=True)
    a = a.parse_args(argv); cfg = load(a.config); g13cfg = load(cfg["g13"]["config"]); out = ROOT / cfg["out_dir"]; ud = out / "units"
    ud.mkdir(parents=True, exist_ok=True); u = next(dict(x) for x in cfg["units"] if x["uid"] == a.uid); t0 = time.time()
    if code_key(cfg) != a.key: raise RuntimeError("code key changed since stage 0")
    ref_dirs = {"g13_units": ROOT / cfg["g13"]["results_dir"] / "units", "a5_units": ROOT / cfg["a5"]["units_dir"]}
    arrays, meta = rev2.run_unit(cfg, g13cfg, u, ud, a.key, ref_dirs, log=lambda s: print(s, flush=True))
    meta = dict(meta, uid=u["uid"], unit=u, code_key=a.key, wall_s=time.time() - t0, peak_rss_mb=peak_mb(), platform=sys.platform,
                platform_long=platform.platform(), numpy=np.__version__)
    meta["nonfinite_arrays"] = [k for k, v in arrays.items() if np.asarray(v).dtype.kind in "fc" and not np.all(np.isfinite(np.asarray(v)))]
    save_unit(ud, u["uid"], arrays, meta)
    if u["kind"] == "PQX": g13x.finish_ckpt(ud, u["uid"], keep=bool(cfg["resources"].get("keep_checkpoints", False))); rev2_pos.finish_aux(ud, u["uid"])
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


def _dev(cfg):
    """Development outputs (hash-verified in stage 0) for section 0 item 1; None entries where unavailable."""
    d = {}
    for name, (rel, h) in rev2.DEV_FILES.items():
        f = ROOT / rel
        if not f.exists() or sha(f) != h: continue
        if name in ("LEX_a", "LEX_b", "LEX_bh", "LEX_c"): d[name] = json.loads(f.read_text())
        elif name in ("LQM", "LFE", "LLV"): d[name] = json.loads(f.read_text())
        elif name == "CIDG": d[name] = json.loads(f.read_text())
        elif name == "LMC":
            with np.load(f) as z: d[name] = {k: z[k] for k in z.files}
    return d


def stageA(cfg, out, L):
    from .g13ci_model import params_from
    g13cfg = load(cfg["g13"]["config"]); p = params_from(g13cfg["model"]); lam_b = float(np.sqrt(4 * p.beta * p.a ** 2 / p.M))
    U = {}
    for u in cfg["units"]:
        got = load_unit(out / "units", u["uid"])
        if got is not None: U[u["uid"]] = got
    errors = {}
    def guarded(name, fn, empty):
        try: return fn()
        except Exception: errors[name] = traceback.format_exc()[-2000:]; L(f"stage A: section {name} FAILED (recorded in results_rev2.json)"); return empty
    try: dev = _dev(cfg)
    except Exception: errors["dev"] = traceback.format_exc()[-2000:]; dev = None
    h, th = guarded("H", lambda: rev2.analysis_h(U, lam_b, dev), ({}, {})); l = guarded("L", lambda: rev2.analysis_l(U), {})
    pp, tp = guarded("P", lambda: rev2.analysis_p(U, cfg["units"]), ({}, []))
    meta = {u: {k: m.get(k) for k in ("wall_s", "peak_rss_mb", "platform", "code_key", "resumed_from_save", "nonfinite_arrays")} for u, (m, _) in U.items()}
    res = {"H": h, "L": l, "P": pp, "analysis_errors": errors, "units": meta, "registration": cfg["registration"], "registration_sha256": cfg["registration_sha256"], "code_key": code_key(cfg),
           "utc": utc(), "vm_test": bool(cfg.get("vm_test", False)), "complete": all(u["uid"] in U for u in cfg["units"]),
           "native_windows_units": bool(meta) and all(m["platform"] == "win32" for m in meta.values()), "missing_units": [u["uid"] for u in cfg["units"] if u["uid"] not in U]}
    atomic_json(out / "results_rev2.json", res)
    try:
        for name, rows in list(th.items()) + [("p_positivity", tp)]:
            if rows: _write_csv(out / f"table_{name}.csv", rows)
        if "CICB" in U: _write_csv(out / "table_l_closure_ci.csv", U["CICB"][0]["rows"])
        summary(res, out)
    except Exception: L("stage A: tables or summary FAILED:\n" + traceback.format_exc()[-2000:])
    L(f"stage A: {len(U)}/{len(cfg['units'])} units; missing {res['missing_units']}; analysis errors {sorted(errors)}"); return not errors


def summary(res, out):
    J = lambda x: json.dumps(x, default=float)
    f = lambda x: "-" if x is None else (f"{x:.3e}" if isinstance(x, float) and x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e4) else (f"{x:.4f}" if isinstance(x, float) else str(x)))
    s = ["# REV2: final revision computations", "", ("**VM TEST CONFIGURATION - not evidence.**  " if res["vm_test"] else "")
         + f"Registration {res['registration']} (sha {res['registration_sha256'][:16]}...); code key {res['code_key']}; complete: {res['complete']}; "
         f"all units native Windows: {res['native_windows_units']}; missing: {res['missing_units']}.", ""]
    H = res["H"]
    if "lean" in H:
        s += ["## H. First-order horizon (lean 1-D model, k = 3, deterministic quadrature; exact QM)", "",
              "| t | lambda_b t | E\\|f3\\| | first order E f3 | u_quad | QM - classical | ratio [lo, hi] | truncation error | \\|E f3\\| / E\\|f3\\| |", "|---|---|---|---|---|---|---|---|---|"]
        for r in H["lean"]["rows"]:
            rt = "-" if r["ratio"] is None else f"{r['ratio']:.3f} [{r['ratio_lo']:.3f}, {r['ratio_hi']:.3f}]"
            s.append(f"| {r['t']:g} | {r['lambda_b_t']:.2f} | {f(r['E_abs_f3'])} | {f(r['Ef3'])} | {f(r['u_quad'])} | {f(r['qm_minus_cl'])} | {rt} | "
                     f"{f(r['truncation_error'])} | {f(r['cancellation'])} |")
        s += ["", f"Growth rate of E|f3| on [330, 660]: {f(H['lean']['growth_rate_E_abs_f3_330_660'])} (2 lambda_b = {f(H['lean']['two_lambda_b'])}); per 110 a.u.: {J(H['lean']['growth_rate_per_110'])}", ""]
    if "k1_control" in H: s += [f"k = 1 control: max |relative difference| of eps E[f1] from the finite-eps response at the smallest eps: {f(H['k1_control']['max_abs_rel_diff_eps_min'])}", ""]
    if "line_validation" in H:
        s += ["Line estimator vs the exact first-order mean:", ""] + [f"- t = {r['t']:g}: pooled {r['pooled_mean']:+.5f} +- {r['pooled_se']:.5f} vs exact {f(r['exact'])} (u_quad {f(r['u_quad'])}): z = {f(r['pooled_z'])}; replicate z {J(r['replicate_z'])}" for r in H["line_validation"]["rows"]] + [""]
    if "x_proxy" in H:
        x = H["x_proxy"]; s += [f"x-proxy: lambda_b {f(x['lambda_b'])} (1/lambda_b {x['inv_lambda_b']:.1f}); passages {x['passages_rounded']}; near-separatrix {x['frac_near_separatrix_0.1Vb']:.3f}, trapped {x['frac_trapped']:.3f}; "
                                f"E||J||^3 growth rate on [330, 660] {f(x['growth_rate_EJ3_330_660'])}; Hill of ||J||^3: {J([round(r['hill_J3_top1pct'], 2) for r in x['rows']])}", ""]
    if "development_reproduction" in H: s += ["Development outputs reproduced (max differences): " + J(H["development_reproduction"]), ""]
    if "LADJ" in H: s += [f"Adjoint vs finite differences: k = 1 {f(H['LADJ'].get('k1_max_rel_diff'))}, k = 3 {f(H['LADJ'].get('k3_max_rel_diff'))}", ""]
    L_ = res["L"]
    if L_:
        s += ["## L. Closure bound on the 2-D CI (rule D.2 of G12-G)", "", "| observable | classes at A4-certified times | all 37 times | first uncertified closure t |", "|---|---|---|---|"]
        s += [f"| {o} | {J(v['classes_at_A4_certified_times'])} | {J(v['classes_all_37'])} | {f(v['first_uncertified_closure_t'])} |" for o, v in L_["per_obs"].items()] + [""]
    P = res["P"]
    if P.get("qcle") or P.get("qm"):
        s += ["## P. Positivity and nuclear distributions on the 2-D CI", "", "Reproduction: " + J(P["reproduction"]), "",
              "| quantity | max | at t | u | resolved at max | first resolved t |", "|---|---|---|---|---|---|"]
        s += [f"| QCLE {k} | {f(v['max'])} | {v['t_max']:g} | {f(v['u_at_max'])} | {v['resolved_at_max']} | {f(v['first_resolved_t'])} |" for k, v in P["qcle"].items()]
        s += [f"| QM {k} | {f(v['max'])} | {v['t_max']:g} | {f(v['u_at_max'])} | - | - |" for k, v in P["qm"].items() if isinstance(v, dict)]
        s += ["", "QM minima (non-negative by construction): " + J({k: v for k, v in P["qm"].items() if not isinstance(v, dict)}), "",
              "QCLE vs QM distribution distances (max over saves): " + J(P["distances"]), ""]
    s += ["## Units", "", "| unit | wall s | peak MB | platform |", "|---|---|---|---|"]
    s += [f"| {u} | {m['wall_s']:.0f} | {m['peak_rss_mb'] or 0:.0f} | {m['platform']} |" for u, m in res["units"].items()]
    (out / "SUMMARY_REV2.md").write_text("\n".join(s) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------------------------- commands
def run(a):
    cfgpath = (ROOT / a.config) if not Path(a.config).is_absolute() else Path(a.config); cfg = load(cfgpath); out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True); (out / "logs").mkdir(exist_ok=True); L = Log(out / "logs" / f"rev2_run_{utc().replace(':', '')}.log")
    L(f"REV2: config {a.config}, output {cfg['out_dir']}"); st = [x.strip() for x in a.stages.split(",")]
    if a.dry_run: av, how = available_gb(); L(f"dry run: RAM available {av:.2f} GB ({how}), total {total_ram_gb()}"); plan(cfg, L); return 0
    if "0" in st and not stage0(cfg, out, L, a.allow_unfrozen): return 2
    if "1" in st and not stage1(cfg, out, L): return 2
    rc = stageU(cfg, cfgpath, out, L) if "U" in st else 0
    if "A" in st: stageA(cfg, out, L)
    if rc == 3: return 3
    L("REV2 complete" if "A" in st else "stages done"); return 0


def package(a):
    cfg = load(a.config); out = ROOT / cfg["out_dir"]; z = out / "results_rev2.zip"
    files = [f for f in sorted(out.rglob("*")) if f.is_file() and "ckpt" not in f.parts and f.suffix in (".json", ".md", ".csv", ".log", ".out", ".npz")]
    files += [ROOT / cfg["registration"], ROOT / MANIFEST, ROOT / a.config]
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files: zf.write(f, str(f.relative_to(ROOT)).replace("\\", "/"))
    h = sha(z); (out / "results_rev2.zip.sha256").write_text(f"{h}  results_rev2.zip\n"); print(f"{z.relative_to(ROOT)}: {len(files)} files, sha256 {h}"); return 0


def freeze(a):
    atomic_json(ROOT / MANIFEST, {"utc": utc(), "note": "REV2 code manifest (S20261130-01)", "files": {f: sha(ROOT / f) for f in CODE}})
    print(f"frozen {len(CODE)} files"); return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "unit": return unit_main(argv[1:])
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "package", "freeze")); ap.add_argument("--config", default="configs/rev2.yaml")
    ap.add_argument("--stages", default="0,1,U,A"); ap.add_argument("--allow-unfrozen", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try: return {"run": run, "package": package, "freeze": freeze}[a.cmd](a)
    except Exception: traceback.print_exc(); return 1


if __name__ == "__main__": sys.exit(main())
