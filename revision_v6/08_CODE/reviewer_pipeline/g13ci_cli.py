"""G13-2D-CI command line (registration H).  python -m reviewer_pipeline.g13ci_cli run --config configs/g13ci_v1.yaml [--stages 0,1,U,A]
Stage 0: environment, registration hash, submitted-code hash, frozen code manifest.  Stage 1: the symbolic and numeric self-tests.
Stage U: units one at a time, each in a child process; before each unit the available RAM (psutil.virtual_memory().available, else the
identical GlobalMemoryStatusEx / MemAvailable value) must exceed the estimated peak + headroom and the estimate must not exceed max_ram_gb;
otherwise the run waits and then stops (completed units are kept; restart resumes).  Stage A: analysis and report.
Also: package (zip of the results with hashes), freeze (code manifest)."""
import argparse, hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path
from .util import atomic_json, sha, load_unit, environment, total_ram_gb
from .g13ci import load_cfg, registry, est, ORDER
from .g13ci_model import SRC
ROOT = Path(__file__).resolve().parents[2]; SCRIPTS = SRC.parent / "scripts"
CODE = ["__init__.py", "g13ci.py", "g13ci_cli.py", "g13ci_model.py", "g13ci_qm.py", "g13ci_qcle.py", "g13ci_gh.py", "g13ci_drivers.py",
        "g13ci_analysis.py", "g13ci_pilot.py", "g13ci_pilot2.py", "pf.py", "cct.py", "sensitivities.py", "trajectories.py", "mapping.py", "models.py", "util.py",
        "tests/test_g13ci.py", "tests/test_g13ci_symbolic.py"]
MANIFEST = (["08_CODE/reviewer_pipeline/" + f for f in CODE] + ["configs/g13ci_v1.yaml", "configs/g13ci_v1_smoke.yaml", "run_g13ci.cmd",
            "package_g13ci.cmd", "README_G13CI_WINDOWS.md", "02_ALGORITHMS/G13CI_REGISTRATION.md", "02_ALGORITHMS/G13CI_DERIVATION.md"])
utc = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def available_gb():
    try:
        import psutil; return psutil.virtual_memory().available / 2**30, "psutil"
    except ImportError: pass
    if sys.platform.startswith("win"):
        import ctypes
        class MS(ctypes.Structure): _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tf", "af", "tv", "av", "ae")]
        s = MS(); s.l = ctypes.sizeof(s); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)); return s.ap / 2**30, "GlobalMemoryStatusEx"
    mi = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}; return mi["MemAvailable"] / 2**20, "MemAvailable"


def src_hash():
    """Hash of the submitted solver code (../src/mqcle and scripts/07g); platform-independent order (as G13-DW)."""
    h = hashlib.sha256(); rel = lambda f: str(f.relative_to(SRC.parent)).replace("\\", "/")
    for f in sorted([*(SRC / "mqcle").rglob("*.py"), SCRIPTS / "07g_gh_coefficient_propagation.py"], key=rel):
        h.update(rel(f).encode()); h.update(f.read_bytes())
    return h.hexdigest()[:16]


def code_key():
    h = hashlib.sha256()
    for f in CODE: h.update(f.encode()); h.update((ROOT / "08_CODE/reviewer_pipeline" / f).read_bytes())
    return h.hexdigest()[:16]


class Log:
    def __init__(self, path): self.f = open(path, "a", encoding="utf-8")
    def __call__(self, *a):
        s = time.strftime("[%H:%M:%S] ") + " ".join(str(x) for x in a); print(s, flush=True); self.f.write(s + "\n"); self.f.flush()


def stage0(cfg, out, L, allow_unfrozen=False):
    reg = ROOT / cfg["registration"]; ok_reg = sha(reg) == cfg["registration_sha256"]; s = src_hash(); cm = ROOT / cfg["code_manifest"]; bad = []
    if cm.exists():
        man = json.loads(cm.read_text())["files"]; bad = [r for r, h in man.items() if not (ROOT / r).exists() or sha(ROOT / r) != h]
    else: bad = ["<code manifest missing>"]
    av, how = available_gb()
    rec = {"utc": utc(), "registration_sha256_ok": ok_reg, "src_sha": s, "src_sha_expected": cfg["src_sha"], "code_mismatch": bad,
           "allow_unfrozen": allow_unfrozen, "code_key": code_key(), "available_gb": av, "available_via": how, "total_gb": total_ram_gb(),
           "environment": environment(), "native_windows": sys.platform.startswith("win")}
    rec["status"] = "PASS" if ok_reg and s == cfg["src_sha"] and (not bad or allow_unfrozen) else "FAIL"
    atomic_json(out / "stage0_g13ci.json", rec); L(f"stage 0 {rec['status']}: registration {ok_reg}, src {s}, code mismatches {len(bad)}, "
                                                  f"RAM available {av:.2f} GB ({how}), platform {platform.platform()}")
    return rec["status"] == "PASS"


def stage1(cfg, out, L):
    key = code_key(); p = out / "stage1_g13ci_tests.json"
    if p.exists() and json.loads(p.read_text()).get("code_key") == key and json.loads(p.read_text())["status"] == "PASS":
        L("stage 1 cached PASS"); return True
    from .tests import test_g13ci as T, test_g13ci_symbolic as S
    tests = [S.test_T1_2D_model, S.test_T1_2D_harmonic_control_exact, S.test_T1_2D_converse_bilinear_h, S.test_T1_2D_general_quartic_linear_noncommuting_h] + T.ALL
    res = {}
    for f in tests:
        t0 = time.time()
        try: res[f.__name__] = {"status": "PASS", "result": f(), "s": time.time() - t0}
        except Exception as e: res[f.__name__] = {"status": "FAIL", "error": repr(e)[:2000], "s": time.time() - t0}
        L(f"  {f.__name__}: {res[f.__name__]['status']} ({time.time() - t0:.1f} s)")
    st = "PASS" if all(r["status"] == "PASS" for r in res.values()) else "FAIL"
    atomic_json(p, {"utc": utc(), "code_key": key, "status": st, "tests": res}); L(f"stage 1 {st}: {sum(r['status'] == 'PASS' for r in res.values())}/{len(res)}")
    return st == "PASS"


def plan(cfg, L):
    us = registry(cfg); tot = {}; mx = 0.0
    for u in us:
        h, g = est(cfg, u); t = tot.setdefault(u["kind"], [0, 0.0, 0.0]); t[0] += 1; t[1] += h; t[2] = max(t[2], g); mx = max(mx, g)
    L(f"plan: {len(us)} units, estimated {sum(t[1] for t in tot.values()):.1f} h wall (sequential), largest unit {mx:.2f} GB")
    for k in ORDER:
        if k in tot: L(f"  {k:6s} units {tot[k][0]:3d}   {tot[k][1]:7.2f} h   peak est {tot[k][2]:.2f} GB")
    return us


def stageU(cfg, cfgpath, out, L):
    us = plan(cfg, L); key = code_key(); ud = out / "units"; ud.mkdir(parents=True, exist_ok=True); r = cfg["resources"]
    cap, head, wait = float(r["max_ram_gb"]), float(r["headroom_gb"]), float(r.get("wait_s", 600))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for i, u in enumerate(us):
        if (out / "STOP").exists(): L(f"STOP file found ({cfg['out_dir']}/STOP): stopping before {u['uid']}; delete it and rerun to resume"); return False
        done = load_unit(ud, u["uid"])
        if done is not None:
            if done[0].get("code_key") != key: L(f"  {u['uid']}: completed with another code key {done[0].get('code_key')} (kept, not repeated)")
            continue
        h, g = est(cfg, u)
        if g > cap: L(f"ERROR {u['uid']}: estimated peak {g:.2f} GB exceeds the budget {cap} GB; reduce the configuration"); return False
        t_w = time.time()
        while True:
            av, how = available_gb()
            if av >= g + head: break
            if time.time() - t_w > wait:
                L(f"STOP before {u['uid']}: available {av:.2f} GB < estimated peak {g:.2f} + headroom {head:.1f} GB ({how}); free memory and "
                  "restart: completed units are kept and checkpoints resume"); return False
            time.sleep(30)
        L(f"[{i + 1}/{len(us)}] {u['uid']}: est {h:.2f} h, peak {g:.2f} GB; available {av:.2f} GB ({how})")
        cmd = [sys.executable, "-B", "-m", "reviewer_pipeline.g13ci", "unit", u["uid"], "--config", str(cfgpath), "--key", key]
        t0 = time.time(); pr = subprocess.run(cmd, cwd=str(ROOT / "08_CODE"), env=env, capture_output=True, text=True)
        (out / "logs").mkdir(exist_ok=True); (out / "logs" / f"{u['uid']}.out").write_text(pr.stdout + "\n--- stderr ---\n" + pr.stderr, encoding="utf-8")
        got = load_unit(ud, u["uid"])
        if pr.returncode != 0 or got is None:
            L(f"FAILED {u['uid']} (exit {pr.returncode}); log logs/{u['uid']}.out; its checkpoint (if any) is kept"); return False
        m = got[0]; L(f"    done {u['uid']}: {time.time() - t0:.0f} s, peak {m.get('peak_rss_mb') or 0:.0f} MB (est {g * 1024:.0f} MB)")
    L("stage U complete"); return True


def stageA(cfg, out, L):
    from .g13ci_analysis import analyze, report
    res = analyze(cfg, out / "units"); report(cfg, res, out); L(f"stage A: {res['verdict_line']}"); return True


def run(a):
    cfgpath = Path(a.config).resolve(); cfg = load_cfg(cfgpath); out = ROOT / cfg["out_dir"]; out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True); L = Log(out / "logs" / f"g13ci_run_{utc().replace(':', '')}.log")
    L(f"G13-2D-CI {cfg['version']}: config {cfgpath.name}, output {cfg['out_dir']}"); st = [s.strip() for s in a.stages.split(",")]
    if a.dry_run: av, how = available_gb(); L(f"dry run: RAM available {av:.2f} GB ({how}), total {total_ram_gb()}"); plan(cfg, L); return 0
    if "0" in st and not stage0(cfg, out, L, a.allow_unfrozen): return 2
    if "1" in st and not stage1(cfg, out, L): return 2
    if "U" in st and not stageU(cfg, cfgpath, out, L): return 3
    if "A" in st: stageA(cfg, out, L)
    return 0


def freeze(a):
    cfg = load_cfg(a.config); man = {r: sha(ROOT / r) for r in MANIFEST if (ROOT / r).exists()}
    atomic_json(ROOT / cfg["code_manifest"], {"note": "G13-2D-CI code manifest (stage 0 verifies every entry)", "utc": utc(), "files": man, "src_sha": src_hash()})
    print(f"{cfg['code_manifest']}: {len(man)} files; src_sha {src_hash()}"); return 0


def package(a):
    import zipfile
    cfg = load_cfg(a.config); out = ROOT / cfg["out_dir"]; z = out / f"results_g13ci_{cfg['version']}.zip"; files = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.suffix in (".json", ".md", ".csv", ".png", ".log", ".out", ".npz") and "ckpt" not in p.parts and p != z: files.append(p)
    for r in (cfg["registration"], "02_ALGORITHMS/G13CI_DERIVATION.md", cfg["code_manifest"]): files.append(ROOT / r)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in files: f.write(p, str(p.relative_to(ROOT)))
    print(f"{z.relative_to(ROOT)}: {len(files)} files, sha256 {sha(z)}"); return 0


def main(argv=None):
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    dflt = str(ROOT / "configs" / "g13ci_v1.yaml")
    r = sp.add_parser("run"); r.add_argument("--config", default=dflt); r.add_argument("--stages", default="0,1,U,A"); r.add_argument("--allow-unfrozen", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    for n in ("package", "freeze"): q = sp.add_parser(n); q.add_argument("--config", default=dflt)
    a = ap.parse_args(argv); return {"run": run, "package": package, "freeze": freeze}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
