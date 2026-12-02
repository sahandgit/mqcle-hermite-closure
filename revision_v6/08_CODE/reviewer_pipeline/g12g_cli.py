"""G12-G entry point (registration 02_ALGORITHMS/G12G_REGISTRATION.md).
  python -m reviewer_pipeline.g12g_cli run [--config configs/g12g.yaml] [--stages 0,1,F,Q,A] [--workers N] [--max-ram-gb X]
         [--reserve-ram-gb X] [--dry-run] [--normal-priority] [--max-seconds S (VM tests only)] [--allow-unfrozen (development)]
  python -m reviewer_pipeline.g12g_cli package [--config configs/g12g.yaml] [--no-units]
  python -m reviewer_pipeline.g12g_cli freeze        (developer: write the G12-G code manifest)
Stages: 0 environment, reference and code hashes (G12-D stage-0 checks + G12-G manifest + registration hash); 1 self-tests (G12-E, G12-F,
G12-G incl. the symbolic harmonic-selection test; cached by code hash); F forward-only PF-PBME units; Q quarter-turn orbit PF-CCT units
(+ h refinement); A analysis (also on partial data: INTERIM).
Exit codes: 0 analysis written, all units complete, infrastructure PASS (the scientific outcome D1-D3 does not change it);
2 infrastructure or self-test FAILED; 3 incomplete (units pending or stopped); 4 validation failure; 130 interrupted (resumable); 1 error."""
import argparse, collections, importlib, json, os, sys, time, traceback, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(k, "1")
PKG = Path(__file__).parent
MANIFEST = ["08_CODE/reviewer_pipeline/" + f for f in ("pf.py", "g12g.py", "g12g_report.py", "g12g_cli.py", "g12f.py", "g12e.py", "tests/test_g12e.py", "tests/test_g12e_symbolic.py",
            "tests/test_g12f.py", "tests/test_g12g.py", "tests/test_g12g_symbolic.py", "cct.py", "trajectories.py", "sensitivities.py", "mapping.py", "models.py", "seeds.py",
            "tully.py", "g12a.py", "util.py", "runner.py", "resources.py", "production.py", "cli.py", "g12a_analysis.py")] + \
           ["configs/g12g.yaml", "configs/g12g_smoke.yaml", "run_g12g.cmd", "package_g12g.cmd", "02_ALGORITHMS/G12E_PF_DERIVATION.md", "02_ALGORITHMS/G12G_REGISTRATION.md"]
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
    from . import cli as g12d
    st = g12d.stage0(load_cfg(cfg["paths"]["g12d_config"]), out, L, record=False)
    reg = ROOT / cfg["registration"]; reg_ok = reg.exists() and sha(reg) == cfg.get("registration_sha256")
    cm = ROOT / cfg["paths"]["code_manifest"]
    if cm.exists():
        man = json.loads(cm.read_text())["files"]; bad = [r for r, h in man.items() if not (ROOT / r).exists() or sha(ROOT / r) != h]
    else: bad = [] if allow_unfrozen else [f"{cm.name} missing"]
    ok = st == "PASS" and reg_ok and not bad
    rec = {"status": "PASS" if ok else "FAIL", "utc": utc(), "g12d_stage0": st, "registration_sha256_ok": reg_ok, "registration_sha256": sha(reg) if reg.exists() else None,
           "code_manifest": str(cm.relative_to(ROOT)), "code_mismatch": bad, "allow_unfrozen": allow_unfrozen, "environment": environment(), "native_windows": sys.platform.startswith("win")}
    atomic_json(out / "stage0_g12g.json", rec)
    log(f"stage 0 {rec['status']} (G12-D checks {st}; registration hash {'ok' if reg_ok else 'MISMATCH'}; G12-G code mismatch {len(bad)}{'; UNFROZEN development run' if allow_unfrozen and not cm.exists() else ''})", L)
    for x in bad[:10]: log(f"  stage 0: {x}", L)
    return rec["status"]
def _code_key():
    from .util import sha
    return sha_join([PKG / f for f in ("pf.py", "g12e.py", "g12f.py", "g12g.py", "tests/test_g12e.py", "tests/test_g12e_symbolic.py", "tests/test_g12f.py", "tests/test_g12g.py",
                                       "tests/test_g12g_symbolic.py", "cct.py", "trajectories.py", "sensitivities.py", "mapping.py", "models.py", "g12a.py")])
def sha_join(paths):
    import hashlib
    h = hashlib.sha256()
    for p in paths: h.update(Path(p).name.encode()); h.update(Path(p).read_bytes())
    return h.hexdigest()
def stage1(cfg, out, L):
    from .util import atomic_json
    p = out / "stage1_g12g_tests.json"; key = _code_key()
    if p.exists():
        r = json.loads(p.read_text())
        if r.get("status") == "PASS" and r.get("code_key") == key: log("stage 1 PASS (cached: code unchanged since the recorded run)", L); return "PASS"
    res = {}
    for mod in ("reviewer_pipeline.tests.test_g12e", "reviewer_pipeline.tests.test_g12e_symbolic", "reviewer_pipeline.tests.test_g12f", "reviewer_pipeline.tests.test_g12g",
                "reviewer_pipeline.tests.test_g12g_symbolic"):
        M = importlib.import_module(mod)
        for name in sorted(n for n in dir(M) if n.startswith("test_")):
            t0 = time.time()
            try: d = getattr(M, name)(); res[name] = {"status": "PASS", "seconds": round(time.time() - t0, 1), "details": d}
            except Exception: res[name] = {"status": "FAIL", "seconds": round(time.time() - t0, 1), "traceback": traceback.format_exc(limit=5)}
            log(f"  {res[name]['status']} {name} ({res[name]['seconds']} s)", L)
    st = "PASS" if all(v["status"] == "PASS" for v in res.values()) else "FAIL"
    atomic_json(p, {"status": st, "utc": utc(), "code_key": key, "tests": res}); log(f"stage 1 {st} ({sum(v['status'] == 'PASS' for v in res.values())}/{len(res)} tests)", L); return st
def run(a):
    from . import g12g as g12e, seeds
    cfg = load_cfg(a.config); out = ROOT / cfg["out_dir"]; (out / "logs").mkdir(parents=True, exist_ok=True); L = out / "logs" / f"g12g_run_{utc().replace(':', '')}.log"
    stages = [s.strip().upper() for s in a.stages.split(",") if s.strip()]
    log(f"G12-G run: config {a.config}, mode {cfg.get('mode')}, stages {','.join(stages)}, output {out}", L)
    U = g12e.registry(cfg); rc = seeds.check_registry(U, int(cfg.get("master_seed", 20261116)))
    if rc["duplicates"]: log(f"registry duplicates {rc['duplicates'][:5]}: validation failure", L); return 4
    kinds = {"F": ("F",), "Q": ("Q", "Qref")}; sel = [u for u in U if any(u["kind"] in kinds[s] for s in stages if s in kinds)]
    from .resources import plan
    pl = plan(cfg.get("resources", {}), max([g12e.unit_gb(u) for u in U] or [0.5]), a.workers, a.max_ram_gb, a.reserve_ram_gb)
    by = collections.OrderedDict()
    for u in U: k = (u["kind"], u["P0"]); by[k] = (by.get(k, (0, 0.0))[0] + 1, by.get(k, (0, 0.0))[1] + g12e.est_seconds(u))
    tot = sum(v[1] for v in by.values()) / 3600
    log(f"plan: {len(U)} registered units, estimated {tot:.1f} CPU-h (G12-D-calibrated), about {tot / pl['workers']:.1f} h on {pl['workers']} workers; RAM budget {pl['ram_budget_gb']} GB, reserve {pl['reserve_ram_gb']} GB", L)
    for (k, P0), (n, s) in by.items(): log(f"  {k:5s} P0={P0:<4} units {n:3d}  {s / 3600:6.2f} CPU-h", L)
    for x in pl["notes"]: log(f"  note: {x}", L)
    if a.dry_run: return 0
    if "0" in stages and stage0(cfg, out, L, a.allow_unfrozen) != "PASS": return 4
    if "1" in stages and stage1(cfg, out, L) != "PASS": return 2
    rc_units = 0
    if sel:
        from .runner import execute, Interrupted
        try:
            r = execute(sel, out / "units", "reviewer_pipeline.g12g.run_unit", pl["workers"], lambda m: log(m, L), est=g12e.est_seconds, max_seconds=a.max_seconds,
                        stop_file=out / "STOP", low_priority=pl["low_priority"] and not a.normal_priority, failures=out / "logs" / "failures.jsonl",
                        mem=g12e.unit_gb, mem_budget=pl["ram_budget_gb"], reserve=pl["reserve_ram_gb"])
        except Interrupted: log("interrupted: rerun the same command to resume", L); return 130
        if r["failed"] or r["stopped"] or r["skipped_budget"]: rc_units = 3
        log(f"units: {len(r['done'])} done now, {len(r['failed'])} failed, stopped={r['stopped']}, skipped(budget)={len(r['skipped_budget'])}", L)
    if "A" in stages:
        from . import g12g_report as g12e_report
        res = g12e.analyze(cfg, out / "units", ROOT); g12e_report.write(res, out, cfg)
        I = res["infrastructure"]; complete = I["units_complete"] == I["units_registered"]
        F = res["interpretation"]
        log(f"analysis written: {out / 'SUMMARY_G12G.md'} (units {I['units_complete']}/{I['units_registered']}; infrastructure {'PASS' if I['pass'] else 'FAIL'}; "
            f"D1 orbit design {'PASS' if F['D1_orbit_design']['pass'] else 'per-cell'}; flags {F['flags']}; D3 consistent {F['D3_consistent_on_registered_cells']}; "
            f"h refinement {'PASS' if F['refine_pass'] else 'FAIL'})", L)
        S = (res.get("single_algorithm") or {}).get("summary", {}).get("p2")
        if S: log(f"D4 single algorithm (PF-CCT, p2, {S['cells']} cells): mean |error| {S['mean_abs_error_pf_cct']:.4f}, max {S['max_abs_error_pf_cct']:.4f}; categories {S['categories']}; "
                  f"better than the paper's PBME at {S['improves_on_paper_pbme']}; spread PBME {S['spread_pbme_mean']} -> CCT {S['spread_cct_mean']}", L)
        if not complete: return 3
        if not I["pass"]: return 2
        return rc_units
    pend = [u for u in U if not (out / "units" / f"{u['uid']}.json").exists()]
    return 3 if (pend or rc_units) else 0
def package(a):
    from .util import sha
    cfg = load_cfg(a.config); out = ROOT / cfg["out_dir"]
    if not out.exists(): print(f"no results directory {out}"); return 4
    z = out.parent / f"G12G_results_{sys.platform}_{utc().replace(':', '').replace('-', '')}.zip"; n = 0
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as Z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and not (a.no_units and p.suffix == ".npz") and "_quarantine" not in p.parts and p.name != "STOP" and not p.name.startswith(".run_lock"):
                Z.write(p, p.relative_to(out.parent)); n += 1
        for r in ("02_ALGORITHMS/G12G_REGISTRATION.md", "configs/g12g_code_manifest.json", a.config):
            if (ROOT / r).exists(): Z.write(ROOT / r, f"_provenance/{r}"); n += 1
    with zipfile.ZipFile(z) as Z: bad = Z.testzip()
    print(f"[package] {z} ({z.stat().st_size / 2**20:.1f} MB, {n} files, sha256 {sha(z)[:16]}…): verification {'PASS' if bad is None else 'FAIL ' + bad}"); return 0 if bad is None else 1
def freeze(a):
    from .util import sha, atomic_json
    cfg = load_cfg(a.config); man = {r: sha(ROOT / r) for r in MANIFEST if (ROOT / r).exists()}
    atomic_json(ROOT / cfg["paths"]["code_manifest"], {"note": "G12-G code manifest (stage 0 verifies every entry; regenerate only with a registered change)", "utc": utc(), "files": man})
    print(f"{cfg['paths']['code_manifest']}: {len(man)} files"); return 0
def main(argv=None):
    p = argparse.ArgumentParser(prog="g12g_cli"); sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--config", default="configs/g12g.yaml"); r.add_argument("--stages", default="0,1,F,Q,A"); r.add_argument("--workers", type=int); r.add_argument("--max-ram-gb", type=float)
    r.add_argument("--reserve-ram-gb", type=float); r.add_argument("--dry-run", action="store_true"); r.add_argument("--normal-priority", action="store_true"); r.add_argument("--max-seconds", type=float, default=0.0)
    r.add_argument("--allow-unfrozen", action="store_true"); r.add_argument("--resume", action="store_true", help="accepted: every run resumes")
    k = sp.add_parser("package"); k.add_argument("--config", default="configs/g12g.yaml"); k.add_argument("--no-units", action="store_true")
    f = sp.add_parser("freeze"); f.add_argument("--config", default="configs/g12g.yaml")
    a = p.parse_args(argv)
    try: return {"run": run, "package": package, "freeze": freeze}[a.cmd](a)
    except KeyboardInterrupt: print("interrupted: rerun to resume"); return 130
    except Exception: traceback.print_exc(); return 1
if __name__ == "__main__": sys.exit(main())
