"""G13-2D-CI Amendment A5 command line (02_ALGORITHMS/G13CI_AMENDMENT_A5.md).
  python -m reviewer_pipeline.g13x_cli run [--config configs/g13x_v1.yaml] [--stages 0,1,U,A]
Stage 0: the A5 registration hash; the A5, G13 and REV1 code manifests; the submitted code; the G13 configuration; the 68 native-Windows G13
units and the G13 results.  Stage 1: the self-tests (tests/test_g13x.py), among them the solver acceptance (i) and (ii) of A5 item 2.
Stage U: the units in the registered order QX_y32, PFD_b00..b09, QX_256, QX_320, QX_256h, one child process each; before each unit the
estimated peak must not exceed max_ram_gb and the available RAM must exceed it by headroom_gb (otherwise wait, then stop); grid units
checkpoint (sha256-verified) and resume; a finished unit is never repeated.  Stage A: the A5 analysis (results_g13x.json, tables,
SUMMARY_G13X.md).  Also: unit (child process), package (zip with sha256), freeze (A5 code manifest).
Exit codes: 0 done; 2 verification or self-test failed; 3 stopped (STOP file, memory, or a failed unit); 1 error."""
import argparse, csv, hashlib, json, math, os, platform, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
from .util import atomic_json, sha, load_unit, save_unit, environment, total_ram_gb, peak_rss_mb
from .g13ci_cli import available_gb, src_hash, Log
from . import g13x
ROOT = Path(__file__).resolve().parents[2]
CODE = ["08_CODE/reviewer_pipeline/g13x.py", "08_CODE/reviewer_pipeline/g13x_cli.py", "08_CODE/reviewer_pipeline/tests/test_g13x.py",
        "configs/g13x_v1.yaml", "configs/g13x_v1_vmtest.yaml", "run_g13x.cmd", "package_g13x.cmd", "README_G13X_WINDOWS.md"]
MANIFEST = "configs/g13x_code_manifest.json"
G13_NEEDED = (["QM_base", "QM_grid2", "QM_dt2", "QM_box15", "QS_base", "QS_dt2", "QS_gc", "QS_rx", "QS_ry"] + [f"PB_b{i:02d}" for i in range(6)]
              + [f"PF_b{i:02d}" for i in range(10)] + [f"PQ_b{i:02d}" for i in range(40)])
utc = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def peak_mb():
    """Peak resident memory of this process image: Linux VmHWM (ru_maxrss survives exec, so a child would report its parent's peak),
    otherwise util.peak_rss_mb (Windows PeakWorkingSetSize, per process)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"): return int(line.split()[1]) / 1024
    except OSError: pass
    return peak_rss_mb()


def load(path):
    import yaml
    p = Path(path); return yaml.safe_load((p if p.is_absolute() else ROOT / p).read_text())


def code_key(cfg):
    """A5 code files + the G13 and REV1 code manifests (stage 0 verifies every file they list)."""
    h = hashlib.sha256()
    for f in CODE[:3]: h.update(f.encode()); h.update((ROOT / f).read_bytes())
    for f in (cfg["g13"]["code_manifest"], cfg["rev1"]["code_manifest"]): h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def registry(cfg):
    us = []
    for u in cfg["units"]:
        if u["kind"] == "PFD": us += [{"uid": f"PFD_b{b:02d}", "kind": "PFD", "batch": b} for b in u["batches"]]
        else: us.append(dict(u))
    return us


def est(cfg, g13cfg, u):
    """(hours, GB): measured coefficients of the cloud pilot (S20261124-03) times resources.speed_factor."""
    c = cfg["estimates"]; f = float(cfg["resources"].get("speed_factor", 1.0))
    if u["kind"] == "PFD": return f * c["pfd_s"] / 3600, c["pfd_gb"]
    n = math.prod(u["grid"]); steps = float(g13cfg["T"]) / float(u["dt"])
    return f * c["qx_s_per_pt_step"] * n * steps / 3600, c["qx_fixed_gb"] + c["qx_bytes_per_pt"] * n / 2 ** 30


# ------------------------------------------------------------------------------------------------------------------- stages 0, 1
def stage0(cfg, out, L, allow_unfrozen):
    bad = []
    if sha(ROOT / cfg["registration"]) != cfg["registration_sha256"]: bad.append("A5 registration hash")
    m = ROOT / MANIFEST
    if m.exists(): bad += [f"A5 code: {r}" for r, h in json.loads(m.read_text())["files"].items() if not (ROOT / r).exists() or sha(ROOT / r) != h]
    elif not allow_unfrozen: bad.append("A5 code manifest missing")
    for name in ("g13", "rev1"):
        f = ROOT / cfg[name]["code_manifest"]
        if sha(f) != cfg[name]["code_manifest_sha256"]: bad.append(f"{name} code manifest hash")
        bad += [f"{name} code: {r}" for r, h in json.loads(f.read_text())["files"].items() if not (ROOT / r).exists() or sha(ROOT / r) != h]
    if sha(ROOT / cfg["g13"]["config"]) != cfg["g13"]["config_sha256"]: bad.append("G13 configuration hash")
    if sha(ROOT / cfg["g13"]["registration"]) != cfg["g13"]["registration_sha256"]: bad.append("G13 registration hash")
    if src_hash() != cfg["submitted"]["src_hash"]: bad.append("submitted src hash")
    res = ROOT / cfg["g13"]["results_dir"]; uj = sorted((res / "units").glob("*.json")); keys = set()
    for f in uj:
        d = json.loads(f.read_text()); keys.add(d.get("code_key"))
        if d.get("platform") != "win32" or sha(f.with_suffix(".npz")) != d.get("npz_sha256"): bad.append(f"G13 unit {f.stem}")
    if len(uj) != 68 or len(keys) != 1: bad.append(f"G13 units: {len(uj)} records, code keys {sorted(map(str, keys))}")
    missing = [u for u in G13_NEEDED if not (res / "units" / f"{u}.json").exists()]
    if missing: bad.append(f"G13 units missing: {missing}")
    if sha(res / "results_g13ci.json") != cfg["g13"]["results_json_sha256"]: bad.append("G13 results_g13ci.json")
    if cfg["g13"].get("zip_sha256") and sha(res / "results_g13ci_v1.zip") != cfg["g13"]["zip_sha256"]: bad.append("G13 package zip")
    gb, how = available_gb(); out.mkdir(parents=True, exist_ok=True); free = shutil.disk_usage(out).free / 2 ** 30
    rec = {"utc": utc(), "platform": platform.platform(), "native_windows": sys.platform == "win32", "environment": environment(),
           "available_gb": gb, "ram_source": how, "total_gb": total_ram_gb(), "disk_free_gb": free, "code_key": code_key(cfg),
           "allow_unfrozen": bool(allow_unfrozen), "g13_units": len(uj), "bad": bad, "status": "PASS" if not bad else "FAIL"}
    atomic_json(out / "stage0_g13x.json", rec)
    L(f"stage 0 {rec['status']}: {platform.platform()}, RAM available {gb:.2f} GB ({how}), disk free {free:.0f} GB, code key {rec['code_key']}"
      + (f"; {bad[:8]}" if bad else ""))
    if free < 15: L(f"WARNING: {free:.0f} GB free on the output disk; the 320-grid checkpoint needs about 10 GB while it is replaced")
    return not bad


def stage1(cfg, out, L):
    key = code_key(cfg); p = out / "stage1_g13x_tests.json"
    if p.exists():
        d = json.loads(p.read_text())
        if d.get("code_key") == key and d.get("status") == "PASS" and d.get("platform") == platform.platform(): L("stage 1 cached PASS"); return True
    os.environ["G13X_G13_UNITS"] = str(ROOT / cfg["g13"]["results_dir"] / "units"); os.environ["G13X_G13_CONFIG"] = str(ROOT / cfg["g13"]["config"])
    from .tests import test_g13x as T
    res = {}
    for f in T.ALL:
        t0 = time.time()
        try: res[f.__name__] = {"status": "PASS", "result": f(), "s": time.time() - t0}
        except Exception: res[f.__name__] = {"status": "FAIL", "error": traceback.format_exc()[-3000:], "s": time.time() - t0}
        L(f"  {f.__name__}: {res[f.__name__]['status']} ({time.time() - t0:.1f} s) {json.dumps(res[f.__name__].get('result'), default=str)[:300]}")
    st = "PASS" if all(r["status"] == "PASS" for r in res.values()) else "FAIL"
    atomic_json(p, {"utc": utc(), "code_key": key, "platform": platform.platform(), "status": st, "tests": res})
    L(f"stage 1 {st}: {sum(r['status'] == 'PASS' for r in res.values())}/{len(res)} self-tests"); return st == "PASS"


# ------------------------------------------------------------------------------------------------------------------- stage U
def plan(cfg, g13cfg, L):
    us = registry(cfg); tot_h = 0.0
    for u in us:
        h, g = est(cfg, g13cfg, u); tot_h += h
        if u["kind"] == "QX": L(f"  {u['uid']:8s} grid {'x'.join(map(str, u['grid']))} dt {u['dt']:g}: est {h:5.1f} h, peak {g:.2f} GB")
    h, g = est(cfg, g13cfg, {"kind": "PFD"}); n = sum(1 for u in us if u["kind"] == "PFD")
    L(f"  PFD      {n} batches: est {n * h:5.2f} h, peak {g:.2f} GB each;  total estimate {tot_h:.1f} h (sequential)"); return us


def stageU(cfg, cfgpath, out, L):
    g13cfg = load(cfg["g13"]["config"]); us = plan(cfg, g13cfg, L); key = code_key(cfg); ud = out / "units"; ud.mkdir(parents=True, exist_ok=True)
    r = cfg["resources"]; cap, head, wait = float(r["max_ram_gb"]), float(r["headroom_gb"]), float(r.get("wait_s", 600))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = str(ROOT / "08_CODE") + os.pathsep + env.get("PYTHONPATH", "")
    for i, u in enumerate(us):
        if (out / "STOP").exists(): L(f"STOP file found ({cfg['out_dir']}/STOP): stopping before {u['uid']}; delete it and rerun to resume"); return False
        done = load_unit(ud, u["uid"])
        if done is not None:
            if done[0].get("code_key") != key: L(f"  {u['uid']}: completed with another code key {done[0].get('code_key')} (kept, not repeated)")
            continue
        h, g = est(cfg, g13cfg, u)
        if g > cap: L(f"ERROR {u['uid']}: estimated peak {g:.2f} GB exceeds the budget {cap} GB"); return False
        t_w = time.time()
        while True:
            av, how = available_gb()
            if av >= g + head: break
            if time.time() - t_w > wait:
                L(f"STOP before {u['uid']}: available {av:.2f} GB < estimated peak {g:.2f} + headroom {head:.1f} GB ({how}); close other programs "
                  "and rerun: finished units are kept and checkpoints resume"); return False
            time.sleep(30)
        L(f"[{i + 1}/{len(us)}] {u['uid']}: est {h:.2f} h, peak {g:.2f} GB; available {av:.2f} GB ({how})")
        cmd = [sys.executable, "-B", "-m", "reviewer_pipeline.g13x_cli", "unit", u["uid"], "--config", str(cfgpath), "--key", key]
        t0 = time.time(); (out / "logs").mkdir(exist_ok=True); lf = out / "logs" / f"{u['uid']}.out"
        with open(lf, "a", encoding="utf-8") as fh:
            fh.write(f"\n=== {utc()} {' '.join(cmd)}\n"); fh.flush()
            pr = subprocess.run(cmd, cwd=str(ROOT / "08_CODE"), env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
        got = load_unit(ud, u["uid"])
        if pr.returncode != 0 or got is None:
            L(f"FAILED {u['uid']} (exit {pr.returncode}); log logs/{u['uid']}.out; its checkpoint (if any) is kept; rerun to resume"); return False
        m = got[0]; extra = (f", {m['s_per_pt_step_this_process']:.2e} s/pt-step" if "s_per_pt_step_this_process" in m else "") + \
                            (f", max |obs - PF| at the 37 times {m['max_abs_diff_obs_37']:.1e}" if "max_abs_diff_obs_37" in m else "")
        L(f"    done {u['uid']}: {time.time() - t0:.0f} s, peak {m.get('peak_rss_mb') or 0:.0f} MB (est {g * 1024:.0f} MB){extra}")
    L("stage U complete"); return True


def unit_main(argv):
    a = argparse.ArgumentParser(); a.add_argument("uid"); a.add_argument("--config", required=True); a.add_argument("--key", required=True)
    a = a.parse_args(argv); cfg = load(a.config); g13cfg = load(cfg["g13"]["config"]); out = ROOT / cfg["out_dir"]; ud = out / "units"
    ud.mkdir(parents=True, exist_ok=True); u = next(x for x in registry(cfg) if x["uid"] == a.uid); t0 = time.time(); r = cfg["resources"]
    if code_key(cfg) != a.key: raise RuntimeError("code key changed since stage 0")
    if u["kind"] == "QX":
        arrays, meta = g13x.run_qx(g13cfg, u, ud, a.key, int(r["fft_workers"]), int(cfg["qx"]["chunk_bytes"]), float(r["checkpoint_minutes"]), log=lambda s: print(s, flush=True))
    else:
        arrays, meta = g13x.run_pfd(g13cfg, u, ROOT / cfg["g13"]["results_dir"] / "units", int(cfg["pfd"]["n_dense"]), float(cfg["pfd"]["every"]))
    meta = dict(meta, uid=u["uid"], unit=u, code_key=a.key, wall_s=time.time() - t0, peak_rss_mb=peak_mb(), platform=sys.platform,
                platform_long=platform.platform())
    save_unit(ud, u["uid"], arrays, meta)
    if u["kind"] == "QX": g13x.finish_ckpt(ud, u["uid"], keep=bool(r.get("keep_checkpoints", False)))
    print(json.dumps({"uid": u["uid"], "wall_s": meta["wall_s"], "peak_rss_mb": meta["peak_rss_mb"]}), flush=True); return 0


# ------------------------------------------------------------------------------------------------------------------- stage A
class _Units(dict):
    """Verified unit arrays loaded on first use (PF units, 118 MB each, are not cached)."""
    def __init__(self, d): super().__init__(); self.d = Path(d)
    def __missing__(self, uid):
        got = load_unit(self.d, uid)
        if got is None: raise KeyError(f"{uid}: missing or failing its hash in {self.d}")
        if uid.startswith("PF_"): return got[1]
        self[uid] = got[1]; return got[1]


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def stageA(cfg, out, L):
    from .g13ci_model import params_from
    g13cfg = load(cfg["g13"]["config"]); p = params_from(g13cfg["model"]); ud = out / "units"; us = registry(cfg)
    miss = [u["uid"] for u in us if load_unit(ud, u["uid"]) is None]
    if miss: L(f"stage A skipped: units missing {miss}"); return False
    G = _Units(ROOT / cfg["g13"]["results_dir"] / "units"); X = {u["uid"]: load_unit(ud, u["uid"])[1] for u in us if u["kind"] == "QX"}
    pfd = [load_unit(ud, u["uid"])[1] for u in us if u["kind"] == "PFD"]
    res, qrows, rows, series = g13x.analysis(G, X, pfd, p, float(cfg["g13"]["t_c"]))
    meta = {u["uid"]: {k: load_unit(ud, u["uid"])[0].get(k) for k in ("wall_s", "peak_rss_mb", "platform", "code_key", "s_per_pt_step_this_process",
                                                                         "max_abs_diff_obs_37", "max_abs_diff_mean_37", "resumed_from_save")} for u in us}
    res.update(units=meta, registration=cfg["registration"], registration_sha256=cfg["registration_sha256"], code_key=code_key(cfg), utc=utc(),
               native_windows_units=all(m["platform"] == "win32" for m in meta.values()))
    atomic_json(out / "results_g13x.json", res); _write_csv(out / "table_qcle_vs_qm.csv", qrows); _write_csv(out / "table_methods_vs_qcle_ext.csv", rows)
    _write_csv(out / "series_attribution.csv", series); summary(res, qrows, out)
    d = res["D1_ext"]; L(f"stage A: t_c^ext {res['t_c_ext']}; D1-ext max(|R-QM| - u) {d.get('max_gap_minus_u')} -> QCLE fails {d['qcle_fails']}; "
                         f"QCLE vs QM categories {res['QCLE_vs_QM_categories']}"); return True


def summary(res, qrows, out):
    f = lambda x: "-" if x is None else (f"{x:.2e}" if isinstance(x, float) and (abs(x) < 1e-3 and x != 0) else (f"{x:.4f}" if isinstance(x, float) else str(x)))
    d = res["D1_ext"]; s = ["# G13-2D-CI Amendment A5: extended QCLE reference and dense PF-PBME", "",
         f"Registration {res['registration']} (sha {res['registration_sha256'][:16]}...); code key {res['code_key']}; all units native Windows: {res['native_windows_units']}.", "",
         "## Extended reference R^ext = (4 S_256(dt 0.5) - S_256(dt 1))/3",
         f"t_c^ext = {res['t_c_ext']} (A3 window {res['t_c_A3']}).  First save with u_Q^ext > 0.005: {res['uQ_ext_first_exceed']}.",
         "Largest terms of u_Q^ext in the window: " + json.dumps(res["uQ_ext_terms_max_in_window"]),
         "Sentinels (reported, not gated), max in the window: " + json.dumps(res["sentinels_max_in_window"]),
         "Trace drift: " + json.dumps(res["trace_drift_max"]), "",
         "## (a) D1 rule on [0, t_c^ext]",
         f"max_k (|R^ext - QM| - u_Q^ext - u_QM) = {f(d.get('max_gap_minus_u'))} (threshold 0.05; C3a {res['C3a']}): QCLE fails by the D1 rule: {d['qcle_fails']}.",
         "Per observable: " + json.dumps(d.get("per_obs")), "Max |R^ext - QM| in the window: " + json.dumps(d.get("max_abs_gap")), "",
         f"## (b) QCLE vs QM categories in the window (EPS 0.005, u = u_Q^ext + u_QM): {res['QCLE_vs_QM_categories']}"] + \
        [f"- {c}" for c in res["QCLE_vs_QM_B_cells"]] + ["",
         "## Consistency with the A3 reference on [0, 121]", json.dumps(res["consistency_with_A3_on_0_121"]), "",
         f"## Methods vs R^ext at the analysis times in (121, t_c^ext] = {res['extended_part_times']}", json.dumps(res["methods_vs_QCLE_ext_counts_in_extended_part"]), "",
         "## QCLE^ext - QM at the analysis times (descriptive outside the window)", "", "| t | obs | QCLE^ext - QM | u_QCLE^ext | u_QM | in window | category |", "|---|---|---|---|---|---|---|"]
    s += [f"| {r['t']:g} | {r['obs']} | {r['qcle_minus_qm']:+.4f} | {r['u_qcle_ext']:.4f} | {r['u_qm']:.1e} | {r['in_window_ext']} | {r['cat'] or '-'} |" for r in qrows]
    s += ["", f"Dense PF-PBME: {res['n_pf_dense']} trajectories; s0 drift max {res['pfd_s0_drift_max']:.1e}.", "", "## Units", "",
          "| unit | wall s | peak MB | s/pt-step | PFD max diff vs PF at 37 times |", "|---|---|---|---|---|"]
    s += [f"| {u} | {m['wall_s']:.0f} | {m['peak_rss_mb'] or 0:.0f} | {f(m.get('s_per_pt_step_this_process'))} | {f(m.get('max_abs_diff_obs_37'))} |" for u, m in res["units"].items()]
    (out / "SUMMARY_G13X.md").write_text("\n".join(s) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------------------------- commands
def run(a):
    cfgpath = (ROOT / a.config) if not Path(a.config).is_absolute() else Path(a.config); cfg = load(cfgpath); out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True); (out / "logs").mkdir(exist_ok=True); L = Log(out / "logs" / f"g13x_run_{utc().replace(':', '')}.log")
    L(f"G13-2D-CI A5: config {a.config}, output {cfg['out_dir']}"); st = [x.strip() for x in a.stages.split(",")]
    if a.dry_run: av, how = available_gb(); L(f"dry run: RAM available {av:.2f} GB ({how}), total {total_ram_gb()}"); plan(cfg, load(cfg["g13"]["config"]), L); return 0
    if "0" in st and not stage0(cfg, out, L, a.allow_unfrozen): return 2
    if "1" in st and not stage1(cfg, out, L): return 2
    if "U" in st and not stageU(cfg, cfgpath, out, L): return 3
    if "A" in st and not stageA(cfg, out, L): return 3
    L("A5 complete" if "A" in st else "stages done"); return 0


def package(a):
    cfg = load(a.config); out = ROOT / cfg["out_dir"]; z = out / "results_g13x.zip"
    files = [f for f in sorted(out.rglob("*")) if f.is_file() and "ckpt" not in f.parts and f.suffix in (".json", ".md", ".csv", ".log", ".out", ".npz")]
    files += [ROOT / cfg["registration"], ROOT / MANIFEST, ROOT / a.config]
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files: zf.write(f, str(f.relative_to(ROOT)).replace("\\", "/"))
    h = sha(z); (out / "results_g13x.zip.sha256").write_text(f"{h}  results_g13x.zip\n"); print(f"{z.relative_to(ROOT)}: {len(files)} files, sha256 {h}"); return 0


def freeze(a):
    atomic_json(ROOT / MANIFEST, {"utc": utc(), "note": "G13-2D-CI Amendment A5 code manifest (S20261124-03)", "files": {f: sha(ROOT / f) for f in CODE}})
    print(f"frozen {len(CODE)} files"); return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "unit": return unit_main(argv[1:])
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "package", "freeze")); ap.add_argument("--config", default="configs/g13x_v1.yaml")
    ap.add_argument("--stages", default="0,1,U,A"); ap.add_argument("--allow-unfrozen", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try: return {"run": run, "package": package, "freeze": freeze}[a.cmd](a)
    except Exception: traceback.print_exc(); return 1


if __name__ == "__main__": sys.exit(main())
