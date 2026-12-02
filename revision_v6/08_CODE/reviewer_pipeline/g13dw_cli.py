"""G13-DW entry point (registration 02_ALGORITHMS/G13DW_REGISTRATION.md).
  python -m reviewer_pipeline.g13dw_cli run [--config configs/g13dw.yaml] [--stages 0,1,U,A] [--workers N] [--max-ram-gb X] [--reserve-ram-gb X]
         [--dry-run] [--normal-priority] [--max-seconds S (VM tests only)] [--allow-unfrozen (development)]
  python -m reviewer_pipeline.g13dw_cli package [--config configs/g13dw.yaml] [--no-units]
  python -m reviewer_pipeline.g13dw_cli freeze        (developer: code manifest + expected src hash)
Stages: 0 environment, submitted-src hash, registration hash, code manifest; 1 self-tests (symbolic Theorem T1, t = 0 generator test,
model cross-checks, short control/closure/PF checks; cached by code hash); U all units (QM, QS, GH, PB, PF, PQ); A analysis + report.
Exit codes: 0 analysis written, all units complete, infrastructure PASS (the scientific outcome does not change it); 2 infrastructure or
self-test FAILED; 3 incomplete (rerun to resume); 4 validation failure; 130 interrupted (resumable); 1 error."""
import argparse, collections, importlib, json, os, sys, time, traceback, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(k, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1"); sys.dont_write_bytecode = True
PKG = Path(__file__).parent
CODE = ["g13dw_model.py", "g13dw_drivers.py", "g13dw.py", "g13dw_analysis.py", "g13dw_report.py", "g13dw_cli.py", "g13dw_pilot.py", "tests/test_g13dw.py",
        "tests/test_g13dw_symbolic.py", "pf.py", "cct.py", "sensitivities.py", "trajectories.py", "mapping.py", "models.py", "util.py", "seeds.py", "runner.py", "resources.py"]
MANIFEST = ["08_CODE/reviewer_pipeline/" + f for f in CODE] + ["configs/g13dw.yaml", "configs/g13dw_smoke.yaml", "run_g13dw.cmd", "package_g13dw.cmd",
            "02_ALGORITHMS/G13DW_REGISTRATION.md", "02_ALGORITHMS/G13DW_DERIVATION.md", "README_G13DW_WINDOWS.md"]
def utc(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def log(msg, f=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"; print(line, flush=True)
    if f:
        with open(f, "a", encoding="utf-8") as fh: fh.write(line + "\n")
def load_cfg(p):
    import yaml
    c = yaml.safe_load((ROOT / p).read_text(encoding="utf-8")); c["_path"] = str(p); return c
def stage0(cfg, out, L, allow_unfrozen=False):
    from .util import environment, sha, atomic_json
    from .g13dw import src_hash
    reg = ROOT / cfg["registration"]; reg_ok = reg.exists() and sha(reg) == cfg.get("registration_sha256")
    sh = src_hash(); src_ok = sh == cfg.get("src_sha") or (allow_unfrozen and not cfg.get("src_sha"))
    cm = ROOT / cfg["paths"]["code_manifest"]
    if cm.exists():
        man = json.loads(cm.read_text())["files"]; bad = [r for r, h in man.items() if not (ROOT / r).exists() or sha(ROOT / r) != h]
    else: bad = [] if allow_unfrozen else [f"{cm.name} missing"]
    ok = reg_ok and src_ok and not bad
    rec = {"status": "PASS" if ok else "FAIL", "utc": utc(), "registration_sha256_ok": reg_ok, "registration_sha256": sha(reg) if reg.exists() else None, "src_sha": sh,
           "src_sha_expected": cfg.get("src_sha"), "code_manifest": str(cm.relative_to(ROOT)), "code_mismatch": bad, "allow_unfrozen": allow_unfrozen,
           "environment": environment(), "native_windows": sys.platform.startswith("win")}
    atomic_json(out / "stage0_g13dw.json", rec)
    log(f"stage 0 {rec['status']} (registration {'ok' if reg_ok else 'MISMATCH'}; submitted src {sh} {'ok' if src_ok else 'MISMATCH'}; code mismatch {len(bad)})", L)
    for x in bad[:10]: log(f"  stage 0: {x}", L)
    return rec["status"]
def _code_key():
    import hashlib
    h = hashlib.sha256()
    for f in CODE: h.update(f.encode()); h.update((PKG / f).read_bytes())
    return h.hexdigest()
def stage1(cfg, out, L):
    from .util import atomic_json
    p = out / "stage1_g13dw_tests.json"; key = _code_key()
    if p.exists():
        r = json.loads(p.read_text())
        if r.get("status") == "PASS" and r.get("code_key") == key: log("stage 1 PASS (cached: code unchanged since the recorded run)", L); return "PASS"
    res = {}
    for mod in ("reviewer_pipeline.tests.test_g13dw_symbolic", "reviewer_pipeline.tests.test_g13dw"):
        M = importlib.import_module(mod)
        for name in [n for n in dir(M) if n.startswith("test_")]:
            t0 = time.time()
            try: d = getattr(M, name)(); res[name] = {"status": "PASS", "seconds": round(time.time() - t0, 1), "details": d}
            except Exception: res[name] = {"status": "FAIL", "seconds": round(time.time() - t0, 1), "traceback": traceback.format_exc(limit=5)}
            log(f"  {res[name]['status']} {name} ({res[name]['seconds']} s)", L)
    st = "PASS" if all(v["status"] == "PASS" for v in res.values()) else "FAIL"
    atomic_json(p, {"status": st, "utc": utc(), "code_key": key, "tests": res}, ); log(f"stage 1 {st} ({sum(v['status'] == 'PASS' for v in res.values())}/{len(res)} tests)", L); return st
def run(a):
    from . import g13dw as G, seeds
    cfg = load_cfg(a.config); out = ROOT / cfg["out_dir"]; (out / "logs").mkdir(parents=True, exist_ok=True); L = out / "logs" / f"g13dw_run_{utc().replace(':', '')}.log"
    stages = [s.strip().upper() for s in a.stages.split(",") if s.strip()]
    log(f"G13-DW run: config {a.config}, mode {cfg.get('mode')}, stages {','.join(stages)}, output {out}", L)
    U = G.registry(cfg); rc = seeds.check_registry(U, int(cfg["master_seed"]))
    if rc["duplicates"]: log(f"registry duplicates {rc['duplicates'][:5]}: validation failure", L); return 4
    from .resources import plan
    pl = plan(cfg.get("resources", {}), max(G.unit_gb(u) for u in U), a.workers, a.max_ram_gb, a.reserve_ram_gb)
    by = collections.OrderedDict()
    for u in U: k = (u["kind"], u["model"]); by[k] = (by.get(k, (0, 0.0))[0] + 1, by.get(k, (0, 0.0))[1] + G.est_seconds(u))
    tot = sum(v[1] for v in by.values()) / 3600; lng = max(G.est_seconds(u) for u in U) / 3600
    log(f"plan: {len(U)} units, estimated {tot:.1f} CPU-h, about {max(tot / pl['workers'], lng):.1f} h on {pl['workers']} workers (longest unit {lng:.1f} h); "
        f"RAM budget {pl['ram_budget_gb']} GB, largest unit {max(G.unit_gb(u) for u in U):.2f} GB", L)
    for (k, m), (n, s) in by.items(): log(f"  {k:6s} {m}: units {n:3d}  {s / 3600:6.2f} CPU-h", L)
    for x in pl["notes"]: log(f"  note: {x}", L)
    if a.dry_run: return 0
    if "0" in stages and stage0(cfg, out, L, a.allow_unfrozen) != "PASS": return 4
    if "1" in stages and stage1(cfg, out, L) != "PASS": return 2
    rc_units = 0
    if "U" in stages:
        from .runner import execute, Interrupted
        try:
            r = execute(U, out / "units", "reviewer_pipeline.g13dw.run_unit", pl["workers"], lambda m: log(m, L), est=G.est_seconds, max_seconds=a.max_seconds,
                        stop_file=out / "STOP", low_priority=pl["low_priority"] and not a.normal_priority, failures=out / "logs" / "failures.jsonl",
                        mem=G.unit_gb, mem_budget=pl["ram_budget_gb"], reserve=pl["reserve_ram_gb"])
        except Interrupted: log("interrupted: rerun the same command to resume", L); return 130
        if r["failed"] or r["stopped"] or r["skipped_budget"]: rc_units = 3
        log(f"units: {len(r['done'])} done now, {len(r['failed'])} failed, stopped={r['stopped']}, skipped(budget)={len(r['skipped_budget'])}", L)
    if "A" in stages:
        from . import g13dw_analysis as A, g13dw_report as R
        res = A.analyze(cfg, out / "units", ROOT); R.write(res, out, cfg); I = res["infrastructure"]; complete = I["units_complete"] == I["units_registered"]
        D = res["decisions"]; Gt = res["gates"]
        log(f"analysis written: {out / 'SUMMARY_G13DW.md'} (units {I['units_complete']}/{I['units_registered']}; infrastructure {'PASS' if I['pass'] else 'FAIL'}; "
            f"C1 {Gt.get('C1', {}).get('pass')}; C2 {[g['pass'] for g in Gt.get('C2', {}).values()]}; C3 {Gt.get('C3', {}).get('pass')}; "
            f"D1 {D.get('D1', {}).get('established')} (max resolved gap {D.get('D1', {}).get('max', float('nan')):.3f}); D3 {D.get('D3', {}).get('wording_allowed')})", L)
        if not complete: return 3
        if not I["pass"]: return 2
        return rc_units
    pend = [u for u in U if not (out / "units" / f"{u['uid']}.json").exists()]
    return 3 if (pend or rc_units) else 0
def package(a):
    from .util import sha
    cfg = load_cfg(a.config); out = ROOT / cfg["out_dir"]
    if not out.exists(): print(f"no results directory {out}"); return 4
    z = out.parent / f"G13DW_results_{sys.platform}_{utc().replace(':', '').replace('-', '')}.zip"; n = 0
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as Z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and not (a.no_units and p.suffix == ".npz") and "_quarantine" not in p.parts and p.name != "STOP" and not p.name.startswith(".run_lock"):
                Z.write(p, p.relative_to(out.parent)); n += 1
        for r in ("02_ALGORITHMS/G13DW_REGISTRATION.md", "02_ALGORITHMS/G13DW_DERIVATION.md", "configs/g13dw_code_manifest.json", a.config):
            if (ROOT / r).exists(): Z.write(ROOT / r, f"_provenance/{r}"); n += 1
    with zipfile.ZipFile(z) as Z: bad = Z.testzip()
    print(f"[package] {z} ({z.stat().st_size / 2**20:.1f} MB, {n} files, sha256 {sha(z)[:16]}…): verification {'PASS' if bad is None else 'FAIL ' + bad}"); return 0 if bad is None else 1
def freeze(a):
    from .util import sha, atomic_json
    from .g13dw import src_hash
    cfg = load_cfg(a.config); man = {r: sha(ROOT / r) for r in MANIFEST if (ROOT / r).exists()}
    atomic_json(ROOT / cfg["paths"]["code_manifest"], {"note": "G13-DW code manifest (stage 0 verifies every entry)", "utc": utc(), "files": man, "src_sha": src_hash()})
    print(f"{cfg['paths']['code_manifest']}: {len(man)} files; src_sha {src_hash()}"); return 0
def main(argv=None):
    p = argparse.ArgumentParser(prog="g13dw_cli"); sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--config", default="configs/g13dw.yaml"); r.add_argument("--stages", default="0,1,U,A"); r.add_argument("--workers", type=int)
    r.add_argument("--max-ram-gb", type=float); r.add_argument("--reserve-ram-gb", type=float); r.add_argument("--dry-run", action="store_true")
    r.add_argument("--normal-priority", action="store_true"); r.add_argument("--max-seconds", type=float, default=0.0); r.add_argument("--allow-unfrozen", action="store_true")
    r.add_argument("--resume", action="store_true", help="accepted: every run resumes")
    k = sp.add_parser("package"); k.add_argument("--config", default="configs/g13dw.yaml"); k.add_argument("--no-units", action="store_true")
    f = sp.add_parser("freeze"); f.add_argument("--config", default="configs/g13dw.yaml")
    a = p.parse_args(argv)
    try: return {"run": run, "package": package, "freeze": freeze}[a.cmd](a)
    except KeyboardInterrupt: print("interrupted: rerun to resume"); return 130
    except Exception: traceback.print_exc(); return 1
if __name__ == "__main__": sys.exit(main())
