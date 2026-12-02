"""G13-2D-CI Amendment A5.1 command line (02_ALGORITHMS/G13CI_AMENDMENT_A5_1.md).
  python -m reviewer_pipeline.g13x1_cli run [--config configs/g13x1_v1.yaml] [--stages 0,1,U,A] [--dry-run]
Stage 0: the A5.1 registration hash; the A5.1, A5, G13 and REV1 code manifests and their files; the submitted code; the G13 configuration and
registration; the 68 native-Windows G13 units; the A5 units (win32, npz hashes, one code key) and results_g13x.json; the A6 table.
Stage 1: the seven A5 self-tests (solver acceptance included) and the A5.1 self-tests (tests/test_g13x1.py).
Stage U: QX_y24, then gate Y (registration item 2), then QX_448; one child process per unit (the unchanged A5 solver g13x.run_qx); memory
gate before each unit (estimated peak + headroom available, estimate <= max_ram_gb; otherwise wait, then stop); sha256-verified
checkpoints; a finished unit is never repeated.  Stage A: the A5.1 analysis (results_g13x1.json, tables, SUMMARY_G13X1.md).
Also: unit (child process), package (zip with sha256), freeze (A5.1 code manifest).
Exit codes: 0 done; 2 verification or self-test failed (nothing ran); 3 stopped (STOP file, memory, or a failed unit; rerun to resume);
4 gate Y stopped the run before QX_448 (the analysis-only results are written); 1 error."""
import argparse, csv, hashlib, json, math, os, platform, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
from .util import atomic_json, sha, load_unit, save_unit, environment, total_ram_gb
from .g13ci_cli import available_gb, src_hash, Log
from .g13x_cli import peak_mb, load, _Units
from . import g13x, g13x1
ROOT = Path(__file__).resolve().parents[2]
CODE = ["08_CODE/reviewer_pipeline/g13x1.py", "08_CODE/reviewer_pipeline/g13x1_cli.py", "08_CODE/reviewer_pipeline/tests/test_g13x1.py",
        "configs/g13x1_v1.yaml", "configs/g13x1_v1_vmtest.yaml", "run_g13x1.cmd", "package_g13x1.cmd", "README_G13X1_WINDOWS.md"]
MANIFEST = "configs/g13x1_code_manifest.json"
REGISTERED_UNITS = [{"uid": "QX_y24", "kind": "QX", "grid": [96, 24, 64, 24], "dt": 1.0}, {"uid": "QX_448", "kind": "QX", "grid": [448, 24, 336, 24], "dt": 1.0}]
A5_UNITS = ["QX_y32", "QX_256", "QX_256h", "QX_320"] + [f"PFD_b{b:02d}" for b in range(10)]
G13_NEEDED = (["QM_base", "QM_grid2", "QM_dt2", "QM_box15", "QS_base", "QS_dt2", "QS_gc", "QS_rx", "QS_ry"] + [f"PB_b{i:02d}" for i in range(6)]
              + [f"PF_b{i:02d}" for i in range(10)] + [f"PQ_b{i:02d}" for i in range(40)])
utc = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def code_key(cfg):
    """A5.1 code files + the A5, G13 and REV1 code manifests (stage 0 verifies every file they list)."""
    h = hashlib.sha256()
    for f in CODE[:3]: h.update(f.encode()); h.update((ROOT / f).read_bytes())
    for f in (cfg["a5"]["code_manifest"], cfg["g13"]["code_manifest"], cfg["rev1"]["code_manifest"]): h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def est(cfg, g13cfg, u):
    """(hours, GB) of a QX unit: measured native-Windows coefficients of A5 (S20261128-01)."""
    c = cfg["estimates"]; n = math.prod(u["grid"]); steps = float(g13cfg["T"]) / float(u["dt"])
    return c["qx_s_per_pt_step"] * n * steps / 3600, c["qx_fixed_gb"] + c["qx_bytes_per_pt"] * n / 2 ** 30


def a6_rows(cfg):
    with open(ROOT / cfg["a6"]["table"], newline="", encoding="utf-8") as f: return list(csv.DictReader(f))


# ------------------------------------------------------------------------------------------------------------------- stages 0, 1
def stage0(cfg, out, L, allow_unfrozen):
    bad = []; test = bool(cfg.get("vm_test", False))
    if sha(ROOT / cfg["registration"]) != cfg["registration_sha256"]: bad.append("A5.1 registration hash")
    m = ROOT / MANIFEST
    if m.exists(): bad += [f"A5.1 code: {r}" for r, h in json.loads(m.read_text())["files"].items() if not (ROOT / r).exists() or sha(ROOT / r) != h]
    elif not allow_unfrozen: bad.append("A5.1 code manifest missing")
    for name in ("a5", "g13", "rev1"):
        f = ROOT / cfg[name]["code_manifest"]
        if sha(f) != cfg[name]["code_manifest_sha256"]: bad.append(f"{name} code manifest hash")
        bad += [f"{name} code: {r}" for r, h in json.loads(f.read_text())["files"].items() if not (ROOT / r).exists() or sha(ROOT / r) != h]
    if sha(ROOT / cfg["a5"]["registration"]) != cfg["a5"]["registration_sha256"]: bad.append("A5 registration hash")
    if sha(ROOT / cfg["g13"]["config"]) != cfg["g13"]["config_sha256"]: bad.append("G13 configuration hash")
    if sha(ROOT / cfg["g13"]["registration"]) != cfg["g13"]["registration_sha256"]: bad.append("G13 registration hash")
    if src_hash() != cfg["submitted"]["src_hash"]: bad.append("submitted src hash")
    res = ROOT / cfg["g13"]["results_dir"]; uj = sorted((res / "units").glob("*.json")); keys = set()
    for f in uj:
        d = json.loads(f.read_text()); keys.add(d.get("code_key"))
        if d.get("platform") != "win32" or sha(f.with_suffix(".npz")) != d.get("npz_sha256"): bad.append(f"G13 unit {f.stem}")
    if len(uj) != 68 or len(keys) != 1: bad.append(f"G13 units: {len(uj)} records, code keys {sorted(map(str, keys))}")
    miss = [u for u in G13_NEEDED if not (res / "units" / f"{u}.json").exists()]
    if miss: bad.append(f"G13 units missing: {miss}")
    if sha(res / "results_g13ci.json") != cfg["g13"]["results_json_sha256"]: bad.append("G13 results_g13ci.json")
    a5 = ROOT / cfg["a5"]["out_dir"]; k5 = set()
    for u in A5_UNITS:
        f = a5 / "units" / f"{u}.json"
        if not f.exists(): bad.append(f"A5 unit missing: {u}"); continue
        d = json.loads(f.read_text()); k5.add(d.get("code_key"))
        if d.get("platform") != "win32" or sha(f.with_suffix(".npz")) != d.get("npz_sha256"): bad.append(f"A5 unit {u}")
    if k5 != {cfg["a5"]["code_key"]}: bad.append(f"A5 unit code keys {sorted(map(str, k5))}")
    if sha(a5 / "results_g13x.json") != cfg["a5"]["results_json_sha256"]: bad.append("A5 results_g13x.json")
    if sha(ROOT / cfg["a6"]["table"]) != cfg["a6"]["table_sha256"]: bad.append("A6 table_clcct.csv")
    if not test:                                                         # the production configuration must carry the registered design
        if [dict(u) for u in cfg["units"]] != REGISTERED_UNITS: bad.append("units differ from the registration (item 2)")
        if float(cfg["gate_y"]) != g13x1.Y_GATE: bad.append("gate Y differs from the registration (item 2)")
    gb, how = available_gb(); out.mkdir(parents=True, exist_ok=True); free = shutil.disk_usage(out).free / 2 ** 30
    rec = {"utc": utc(), "platform": platform.platform(), "native_windows": sys.platform == "win32", "vm_test": test, "environment": environment(),
           "available_gb": gb, "ram_source": how, "total_gb": total_ram_gb(), "disk_free_gb": free, "code_key": code_key(cfg),
           "allow_unfrozen": bool(allow_unfrozen), "bad": bad, "status": "PASS" if not bad else "FAIL"}
    atomic_json(out / "stage0_g13x1.json", rec)
    L(("VM TEST CONFIGURATION (not evidence). " if test else "") + f"stage 0 {rec['status']}: {platform.platform()}, RAM available {gb:.2f} GB ({how}), "
      f"disk free {free:.0f} GB, code key {rec['code_key']}" + (f"; {bad[:8]}" if bad else ""))
    if free < 20: L(f"WARNING: {free:.0f} GB free on the output disk; the QX_448 checkpoint needs about 12 GB while it is replaced")
    return not bad


def stage1(cfg, out, L):
    key = code_key(cfg); p = out / "stage1_g13x1_tests.json"
    if p.exists():
        d = json.loads(p.read_text())
        if d.get("code_key") == key and d.get("status") == "PASS" and d.get("platform") == platform.platform(): L("stage 1 cached PASS"); return True
    os.environ["G13X_G13_UNITS"] = str(ROOT / cfg["g13"]["results_dir"] / "units"); os.environ["G13X_G13_CONFIG"] = str(ROOT / cfg["g13"]["config"])
    os.environ["G13X1_A5_DIR"] = str(ROOT / cfg["a5"]["out_dir"]); os.environ["G13X1_A6_TABLE"] = str(ROOT / cfg["a6"]["table"])
    os.environ["G13X1_G13_RESULTS"] = str(ROOT / cfg["g13"]["results_dir"] / "results_g13ci.json"); os.environ["G13X1_CONFIG"] = str(ROOT / "configs" / "g13x1_v1.yaml")
    from .tests import test_g13x as T5, test_g13x1 as T51
    res = {}
    for f in list(T5.ALL) + list(T51.ALL):
        nm = f"{f.__module__.split('.')[-1]}.{f.__name__}"; t0 = time.time()
        try: res[nm] = {"status": "PASS", "result": f(), "s": time.time() - t0}
        except Exception: res[nm] = {"status": "FAIL", "error": traceback.format_exc()[-3000:], "s": time.time() - t0}
        L(f"  {nm}: {res[nm]['status']} ({time.time() - t0:.1f} s) {json.dumps(res[nm].get('result'), default=str)[:300]}")
    st = "PASS" if all(r["status"] == "PASS" for r in res.values()) else "FAIL"
    atomic_json(p, {"utc": utc(), "code_key": key, "platform": platform.platform(), "status": st, "tests": res})
    L(f"stage 1 {st}: {sum(r['status'] == 'PASS' for r in res.values())}/{len(res)} self-tests"); return st == "PASS"


# ------------------------------------------------------------------------------------------------------------------- stage U
def plan(cfg, g13cfg, L):
    tot = 0.0
    for u in cfg["units"]:
        h, g = est(cfg, g13cfg, u); tot += h; L(f"  {u['uid']:8s} grid {'x'.join(map(str, u['grid']))} dt {u['dt']:g}: est {h:5.1f} h, peak {g:.2f} GB")
    L(f"  total estimate {tot:.1f} h (sequential); gate Y between QX_y24 and QX_448 (limit {cfg['gate_y']:g})"); return [dict(u) for u in cfg["units"]]


def check_gate_y(cfg, out, L):
    """Item 2: g_y from the finished QX_y24 and the A5 unit QX_y32; written to gate_Y.json."""
    a = load_unit(out / "units", "QX_y24"); b = load_unit(ROOT / cfg["a5"]["out_dir"] / "units", "QX_y32")
    if a is None or b is None: raise RuntimeError("gate Y: QX_y24 or QX_y32 missing or failing its hash")
    g, per = g13x1.gate_y(a[1], b[1]); ok = g <= float(cfg["gate_y"])
    atomic_json(out / "gate_Y.json", {"utc": utc(), "g_y": g, "per_obs": per, "limit": float(cfg["gate_y"]), "pass": ok})
    L(f"gate Y: max |S_y24 - S_y32| = {g:.3e} (limit {float(cfg['gate_y']):g}) -> {'PASS' if ok else 'STOP before QX_448'}; per observable "
      + ", ".join(f"{k} {v:.1e}" for k, v in per.items())); return ok


def stageU(cfg, cfgpath, out, L):
    g13cfg = load(cfg["g13"]["config"]); us = plan(cfg, g13cfg, L); key = code_key(cfg); ud = out / "units"; ud.mkdir(parents=True, exist_ok=True)
    r = cfg["resources"]; cap, head, wait = float(r["max_ram_gb"]), float(r["headroom_gb"]), float(r.get("wait_s", 600))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = str(ROOT / "08_CODE") + os.pathsep + env.get("PYTHONPATH", "")
    for i, u in enumerate(us):
        if u["uid"] == "QX_448" and not check_gate_y(cfg, out, L): return 4
        if (out / "STOP").exists(): L(f"STOP file found ({cfg['out_dir']}/STOP): stopping before {u['uid']}; delete it and rerun to resume"); return 3
        done = load_unit(ud, u["uid"])
        if done is not None:
            if done[0].get("code_key") != key: L(f"  {u['uid']}: completed with another code key {done[0].get('code_key')} (kept, not repeated)")
            else: L(f"  {u['uid']}: already complete (not repeated)")
            continue
        h, g = est(cfg, g13cfg, u)
        if g > cap: L(f"ERROR {u['uid']}: estimated peak {g:.2f} GB exceeds the budget {cap} GB"); return 3
        t_w = time.time()
        while True:
            av, how = available_gb()
            if av >= g + head: break
            if time.time() - t_w > wait:
                L(f"STOP before {u['uid']}: available {av:.2f} GB < estimated peak {g:.2f} + headroom {head:.1f} GB ({how}); close other programs "
                  "and rerun: finished units are kept and checkpoints resume"); return 3
            time.sleep(30)
        L(f"[{i + 1}/{len(us)}] {u['uid']}: est {h:.2f} h, peak {g:.2f} GB; available {av:.2f} GB ({how})")
        cmd = [sys.executable, "-B", "-m", "reviewer_pipeline.g13x1_cli", "unit", u["uid"], "--config", str(cfgpath), "--key", key]
        t0 = time.time(); (out / "logs").mkdir(exist_ok=True); lf = out / "logs" / f"{u['uid']}.out"
        with open(lf, "a", encoding="utf-8") as fh:
            fh.write(f"\n=== {utc()} {' '.join(cmd)}\n"); fh.flush()
            pr = subprocess.run(cmd, cwd=str(ROOT / "08_CODE"), env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
        got = load_unit(ud, u["uid"])
        if pr.returncode != 0 or got is None:
            L(f"FAILED {u['uid']} (exit {pr.returncode}); log logs/{u['uid']}.out; its checkpoint (if any) is kept; rerun to resume"); return 3
        m = got[0]
        L(f"    done {u['uid']}: {time.time() - t0:.0f} s, peak {m.get('peak_rss_mb') or 0:.0f} MB (est {g * 1024:.0f} MB), "
          f"{m.get('s_per_pt_step_this_process', 0):.2e} s/pt-step")
    L("stage U complete"); return 0


def unit_main(argv):
    a = argparse.ArgumentParser(); a.add_argument("uid"); a.add_argument("--config", required=True); a.add_argument("--key", required=True)
    a = a.parse_args(argv); cfg = load(a.config); g13cfg = load(cfg["g13"]["config"]); out = ROOT / cfg["out_dir"]; ud = out / "units"
    ud.mkdir(parents=True, exist_ok=True); u = next(dict(x) for x in cfg["units"] if x["uid"] == a.uid); t0 = time.time(); r = cfg["resources"]
    if code_key(cfg) != a.key: raise RuntimeError("code key changed since stage 0")
    arrays, meta = g13x.run_qx(g13cfg, u, ud, a.key, int(r["fft_workers"]), int(cfg["qx"]["chunk_bytes"]), float(r["checkpoint_minutes"]),
                               log=lambda s: print(s, flush=True))
    meta = dict(meta, uid=u["uid"], unit=u, code_key=a.key, wall_s=time.time() - t0, peak_rss_mb=peak_mb(), platform=sys.platform,
                platform_long=platform.platform())
    save_unit(ud, u["uid"], arrays, meta); g13x.finish_ckpt(ud, u["uid"], keep=bool(r.get("keep_checkpoints", False)))
    print(json.dumps({"uid": u["uid"], "wall_s": meta["wall_s"], "peak_rss_mb": meta["peak_rss_mb"]}), flush=True); return 0


# ------------------------------------------------------------------------------------------------------------------- stage A
def _write_csv(path, rows):
    keys = list(rows[0].keys()) if rows else ["empty"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def stageA(cfg, out, L):
    from .g13ci_model import params_from
    g13cfg = load(cfg["g13"]["config"]); p = params_from(g13cfg["model"])
    if sha(ROOT / cfg["a6"]["table"]) != cfg["a6"]["table_sha256"]: L("stage A: the A6 table changed since stage 0"); return False
    G = _Units(ROOT / cfg["g13"]["results_dir"] / "units"); a5u = ROOT / cfg["a5"]["out_dir"] / "units"
    X5 = {}
    for u in ("QX_y32", "QX_256", "QX_256h", "QX_320"):
        got = load_unit(a5u, u)
        if got is None: L(f"stage A: A5 unit {u} missing or failing its hash"); return False
        X5[u] = got[1]
    X51, meta = {}, {}
    for u in cfg["units"]:
        got = load_unit(out / "units", u["uid"])
        if got is not None: X51[u["uid"]] = got[1]; meta[u["uid"]] = {k: got[0].get(k) for k in ("wall_s", "peak_rss_mb", "platform", "code_key",
                                                                                                  "s_per_pt_step_this_process", "resumed_from_save")}
    a5_res = json.loads((ROOT / cfg["a5"]["out_dir"] / "results_g13x.json").read_text())
    res, tab = g13x1.analysis(G, X5, X51, p, a6_rows(cfg), float(cfg["g13"]["t_c"]), a5_res, gate=float(cfg["gate_y"]))
    res.update(units=meta, registration=cfg["registration"], registration_sha256=cfg["registration_sha256"], code_key=code_key(cfg), utc=utc(),
               vm_test=bool(cfg.get("vm_test", False)), native_windows_units=bool(meta) and all(m["platform"] == "win32" for m in meta.values()),
               complete=all(u["uid"] in X51 for u in cfg["units"]))
    atomic_json(out / "results_g13x1.json", res); _write_csv(out / "table_qcle_vs_qm_saved_grid.csv", tab["qcle_vs_qm"])
    _write_csv(out / "table_methods_vs_qcle_a51.csv", tab["methods"]); _write_csv(out / "table_a3_pbme_vs_qm_saved_grid.csv", tab["a3_pbme"])
    summary(res, out)
    s = res["A5_rule_on_saved_grid"]["D1"]
    L(f"stage A: A5 reference on the saved grid: D1 {s['max_gap_minus_u']:.4f} at {s['argmax']} -> QCLE fails {s['qcle_fails']}"
      if s.get("max_gap_minus_u") is not None else "stage A: A5 reference window empty")
    if "A5_1" in res:
        d = res["A5_1"]["D1"]
        L(f"stage A: A5.1 t_c^448 {res['A5_1']['t_c_448']}; D1 " + (f"{d['max_gap_minus_u']:.4f} at {d['argmax']} -> QCLE fails {d['qcle_fails']}"
          if d.get("max_gap_minus_u") is not None else "window empty") + f"; categories {res['A5_1']['categories']}; methods {res['A5_1']['methods']}")
    else: L("stage A: QX_448 not available; the analysis-only corrections are written")
    return True


def summary(res, out):
    f = lambda x: "-" if x is None else (f"{x:.2e}" if isinstance(x, float) and (abs(x) < 1e-3 and x != 0) else (f"{x:.4f}" if isinstance(x, float) else str(x)))
    J = lambda x: json.dumps(x, default=float)
    ar, a5s = res["A5_as_run_recomputed"], res["A5_rule_on_saved_grid"]
    s = ["# G13-2D-CI Amendment A5.1: registered time set and the finer QCLE reference", "",
         ("**VM TEST CONFIGURATION - not evidence.**  " if res["vm_test"] else "")
         + f"Registration {res['registration']} (sha {res['registration_sha256'][:16]}...); code key {res['code_key']}; A5.1 units complete: {res['complete']}; "
         f"all A5.1 units native Windows: {res['native_windows_units']}.", "",
         "## 1. The A5 reference R^ext", "",
         "| evaluation | t_c^ext | D1 max(\\|R - QM\\| - u) | at | QCLE fails (D1) | QCLE vs QM A/B/U | PBME / PF-PBME / PF-CCT (A4) vs R^ext, A/B/U/X |", "|---|---|---|---|---|---|---|"]
    if "A5_as_run_record" in res:
        r = res["A5_as_run_record"]
        s.append(f"| A5 as run (record) | {r['t_c_ext']} | {f(r['D1_max_gap_minus_u'])} | 37 analysis times | - | {J(r['categories'])} | {J(r['methods'])} |")
    s.append(f"| A5 as run (recomputed) | {ar['t_c_ext']} | {f(ar['D1'].get('max_gap_minus_u'))} | {J(ar['D1'].get('argmax'))} | {ar['D1']['qcle_fails']} | {J(ar['categories'])} | {J(ar['methods'])} |")
    s.append(f"| registered saved grid | {a5s['t_c_ext']} | {f(a5s['D1'].get('max_gap_minus_u'))} | {J(a5s['D1'].get('argmax'))} | {a5s['D1']['qcle_fails']} | {J(a5s['categories'])} | {J(a5s['methods'])} |")
    s += ["", "Saves with D1 value >= 0.05 (saved grid, R^ext): " + J(a5s["D1"].get("saves_ge_threshold")), "",
          f"C3a: {J(res['C3a'])}", "",
          "## 2. A3 categories of PBME vs QM (u = u_QM)", f"- at the 37 analysis times (as run): {J(res['A3_PBME_vs_QM']['at_37_times'])}",
          f"- on the registered saved grid: {J(res['A3_PBME_vs_QM']['saved_grid'])}", ""]
    if "gate_Y" in res:
        g = res["gate_Y"]
        lim = f"limit {g['limit']:g}" + ("" if g["limit"] == g["registered_limit"] else f"; registered limit {g['registered_limit']:g}; this test configuration uses another limit")
        s += [f"## 3. Gate Y: max |S_y24 - S_y32| = {g['g_y']:.3e} ({lim}): {'PASS' if g['pass'] else 'STOP before QX_448'}",
              "Per observable: " + J(g["per_obs"]), ""]
    if "A5_1" in res:
        a = res["A5_1"]; d = a["D1"]
        s += ["## 4. The A5.1 reference R^448 = S_448 (primary)",
              f"t_c^448 = {a['t_c_448']}.  First save with u_448 > 0.005: {J(a['u_448_first_exceed'])}.",
              "Largest u_448 in the window: " + J(a["u_448_max_in_window"]), "Largest terms in the window (dx, dt, dy): " + J(a["u_448_terms_max_in_window"]),
              "max |S_448 - S_320|: " + J(a["diff_448_320_max"]), "max |S_448 - S_256|: " + J(a["diff_448_256_max"]),
              "Sentinels (reported, not gated), max: " + J(a["sentinels_max_all"]), "Trace drift: " + J(a["trace_drift_max"]), "",
              (f"**(a) D1**: max over saved t in (0, {a['t_c_448']}] of (|R^448 - QM| - u_448 - u_QM) = {f(d.get('max_gap_minus_u'))} at {J(d.get('argmax'))} "
               f"(threshold 0.05): **QCLE fails by the D1 rule: {d['qcle_fails']}**." if d.get("max_gap_minus_u") is not None else
               f"**(a) D1**: the window (0, {a['t_c_448']}] is empty: no D1 value; **QCLE fails by the D1 rule: False** (not testable)."),
              "Per observable: " + J(d.get("per_obs")),
              "Max |R^448 - QM|: " + J(d.get("max_abs_gap")), "Saves with a value >= 0.05: " + J(d.get("saves_ge_threshold")), "",
              f"**(b) QCLE vs QM categories** (saved grid, window; EPS 0.005, u = u_448 + u_QM): {J(a['categories'])}", "",
              f"**(c) Methods vs R^448** at their registered times in (121, {a['t_c_448']}]: {J(a['methods'])}", "",
              f"**(e) Consistency**: |R^448 - R^ext| > u_448 + u_Q^ext at {a['consistency_with_R_ext']['n_exceed']} of {a['consistency_with_R_ext']['n_compared']} "
              "comparisons; with the A3 reference on [0, 121]: " + J(a["consistency_with_A3_on_0_121"]), ""]
    else:
        s += ["## 4. The A5.1 reference", "QX_448 not available: only the analysis-only corrections (sections 1 and 2) are final.", ""]
    s += ["## Units", "", "| unit | wall s | peak MB | s/pt-step | platform |", "|---|---|---|---|---|"]
    s += [f"| {u} | {m['wall_s']:.0f} | {m['peak_rss_mb'] or 0:.0f} | {f(m.get('s_per_pt_step_this_process'))} | {m['platform']} |" for u, m in res["units"].items()]
    s += ["", "Tables: table_qcle_vs_qm_saved_grid.csv, table_methods_vs_qcle_a51.csv, table_a3_pbme_vs_qm_saved_grid.csv."]
    (out / "SUMMARY_G13X1.md").write_text("\n".join(s) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------------------------- commands
def run(a):
    cfgpath = (ROOT / a.config) if not Path(a.config).is_absolute() else Path(a.config); cfg = load(cfgpath); out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True); (out / "logs").mkdir(exist_ok=True); L = Log(out / "logs" / f"g13x1_run_{utc().replace(':', '')}.log")
    L(f"G13-2D-CI A5.1: config {a.config}, output {cfg['out_dir']}"); st = [x.strip() for x in a.stages.split(",")]
    if a.dry_run: av, how = available_gb(); L(f"dry run: RAM available {av:.2f} GB ({how}), total {total_ram_gb()}"); plan(cfg, load(cfg["g13"]["config"]), L); return 0
    if "0" in st and not stage0(cfg, out, L, a.allow_unfrozen): return 2
    if "1" in st and not stage1(cfg, out, L): return 2
    rc = 0
    if "U" in st:
        rc = stageU(cfg, cfgpath, out, L)
        if rc == 3: return 3
    if "A" in st and not stageA(cfg, out, L): return 3
    if rc == 4: L("A5.1 stopped by gate Y before QX_448 (see gate_Y.json); the analysis-only corrections are written"); return 4
    L("A5.1 complete" if "A" in st else "stages done"); return 0


def package(a):
    cfg = load(a.config); out = ROOT / cfg["out_dir"]; z = out / "results_g13x1.zip"
    files = [f for f in sorted(out.rglob("*")) if f.is_file() and "ckpt" not in f.parts and f.suffix in (".json", ".md", ".csv", ".log", ".out", ".npz")]
    files += [ROOT / cfg["registration"], ROOT / MANIFEST, ROOT / a.config]
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files: zf.write(f, str(f.relative_to(ROOT)).replace("\\", "/"))
    h = sha(z); (out / "results_g13x1.zip.sha256").write_text(f"{h}  results_g13x1.zip\n"); print(f"{z.relative_to(ROOT)}: {len(files)} files, sha256 {h}"); return 0


def freeze(a):
    atomic_json(ROOT / MANIFEST, {"utc": utc(), "note": "G13-2D-CI Amendment A5.1 code manifest (S20261128-01)", "files": {f: sha(ROOT / f) for f in CODE}})
    print(f"frozen {len(CODE)} files"); return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "unit": return unit_main(argv[1:])
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "package", "freeze")); ap.add_argument("--config", default="configs/g13x1_v1.yaml")
    ap.add_argument("--stages", default="0,1,U,A"); ap.add_argument("--allow-unfrozen", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try: return {"run": run, "package": package, "freeze": freeze}[a.cmd](a)
    except Exception: traceback.print_exc(); return 1


if __name__ == "__main__": sys.exit(main())
