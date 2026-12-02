"""Single entry point (G12-D, S20261116-05).
  python -m reviewer_pipeline run --config configs/reviewer_suite.yaml [--stages 0,1,3,3c] [--workers N] [--max-ram-gb X] [--dry-run]
  python -m reviewer_pipeline package --config configs/reviewer_suite.yaml [--no-units] [--reanalyze]
  python -m reviewer_pipeline freeze            (developer: write configs/code_manifest.json)
Stages: 0 environment/provenance/validation, 1 self-tests (existing + G12-D), 2 Tully pilot (G12; retained FAIL), 2a G12-A diagnostic,
3 Tully production (G12-D, registered), 3c C6 mechanism diagnostic (G12-D, optional), 4-5 anharmonic CI (not authorised).
Stages 0 and 1 always precede 2/2a/3/3c.  Every run resumes; completed units are never recomputed.  REPORT.md is written after every run.
Exit codes: 0 all executed gates PASS (diagnostics complete); 2 a gate FAILED; 3 incomplete / not authorised / stopped;
4 validation failure (usage, configuration, reference or code hashes, dependencies, concurrent run); 130 interrupted (resumable); 1 error."""
import argparse, ast, json, os, shutil, sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(k, "1")
STAGES = ("0", "1", "2", "2a", "3", "3c", "4", "5", "6")
def utc(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def log(msg, f=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"; print(line, flush=True)
    if f:
        with open(f, "a", encoding="utf-8") as fh: fh.write(line + "\n")
def preserve(p, out):
    """Copy an existing run record to logs/history before it is overwritten (existing results stay immutable)."""
    p = Path(p)
    if p.exists():
        h = out / "logs" / "history"; h.mkdir(parents=True, exist_ok=True); shutil.copy2(p, h / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{p.parent.name}_{p.name}")
def import_audit():
    """T7: the CCT path may import only numpy and its own CCT modules."""
    allowed = {"numpy", "models", "mapping", "trajectories", "sensitivities", "cct"}; bad = []
    for m in ("models", "mapping", "trajectories", "sensitivities", "cct"):
        for node in ast.walk(ast.parse((Path(__file__).parent / f"{m}.py").read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                bad += [f"{m}:{n}" for n in names if n.split(".")[0] not in allowed]
    return bad
def validate(cfg):
    from . import seeds, production
    P = []; paths = cfg.get("paths", {}); st = cfg.get("stages", {}); pr = st.get("tully_production_g12d"); cs = st.get("c6_diagnostic") or {}
    P += [f"paths.{k} missing" for k in ("results", "raw_references", "reference_manifest") if k not in paths]
    if pr is None: return P + ["stages.tully_production_g12d missing"]
    P += [f"tully_production_g12d.{k} missing" for k in ("mode", "authorized", "P0", "n_batches", "batch", "n_ref", "nboot", "master_seed", "hmax") if k not in pr]
    P += [f"c6_diagnostic.{k} missing" for k in ("authorized", "n_batches", "batch", "n_ref", "master_seed") if cs and k not in cs]
    if P: return P
    if not set(pr["P0"]) <= set(seeds.P0_LIST): P.append(f"P0 {pr['P0']} outside the registered list {list(seeds.P0_LIST)}")
    if min(int(pr["n_batches"]), int(pr["batch"]), int(pr["n_ref"])) < 2: P.append("n_batches, batch and n_ref must be >= 2")
    if pr["mode"] == "production":
        P += [f"tully_production_g12d.{k} = {pr[k]} differs from the registered {v}" for k, v in production.REGISTERED.items() if pr[k] != v]
        if paths.get("results") != "13_PIPELINE_RESULTS": P.append("production mode must write to 13_PIPELINE_RESULTS")
        if cs and (cs["n_batches"], cs["batch"], cs["n_ref"], cs["master_seed"]) != (40, 120, 40, 20261116): P.append("c6_diagnostic values differ from the registration (40, 120, 40, 20261116)")
        if cs.get("times_override"): P.append("c6_diagnostic.times_override is not allowed in production mode")
    elif pr["mode"] in ("smoke", "vmtest"):
        if paths.get("results") == "13_PIPELINE_RESULTS": P.append("smoke/vmtest modes must not write to 13_PIPELINE_RESULTS")
        if int(pr["master_seed"]) == production.REGISTERED["master_seed"] or int(cs.get("master_seed", 0)) == production.REGISTERED["master_seed"]:
            P.append("smoke/vmtest modes must use a master seed different from the production seed 20261116")
    else: P.append(f"unknown mode {pr['mode']}")
    rs = cfg.get("resources", {}); w, m = rs.get("workers", "auto"), rs.get("max_ram_gb", "auto")
    if not (w == "auto" or (isinstance(w, int) and w >= 1)): P.append("resources.workers must be 'auto' or a positive integer")
    if not (m == "auto" or (isinstance(m, (int, float)) and m > 0)): P.append("resources.max_ram_gb must be 'auto' or positive")
    return P
def stage0(cfg, out, L, record=True):
    from .util import environment, sha, atomic_json
    env = environment(); raw = (ROOT / cfg["paths"]["raw_references"]).resolve(); refbad = {}
    for mp in (cfg["paths"]["reference_manifest"], cfg["paths"].get("reference_manifest_g12d", "configs/reference_manifest_g12d.json")):
        man = json.loads((ROOT / mp).read_text()); refbad[mp] = [rel for rel, h in man["files"].items() if not (raw.parent / rel).exists() or sha(raw.parent / rel) != h]
    cm = ROOT / cfg["paths"].get("code_manifest", "configs/code_manifest.json")
    codebad = [rel for rel, h in json.loads(cm.read_text())["files"].items() if not (ROOT / rel).exists() or sha(ROOT / rel) != h] if cm.exists() else [f"{cm.name} missing"]
    cfgbad = validate(cfg); deps = [k for k, v in env["packages"].items() if "MISSING" in v]
    ok = sys.version_info >= (3, 10) and not deps and not any(refbad.values()) and not codebad and not cfgbad
    rec = {"status": "PASS" if ok else "FAIL", "utc": utc(), "environment": env, "missing_dependencies": deps, "reference_mismatch": refbad, "code_manifest": str(cm.relative_to(ROOT)),
           "code_mismatch": codebad, "config_problems": cfgbad, "code_sha256": {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
           "project_root": str(ROOT), "raw_references": str(raw), "native_windows": sys.platform.startswith("win")}
    if record: preserve(out / "stage0_environment.json", out); atomic_json(out / "stage0_environment.json", rec)
    log(f"stage 0 {rec['status']} (references {sum(len(json.loads((ROOT / m).read_text())['files']) for m in refbad)}, mismatch {sum(map(len, refbad.values()))}; "
        f"code mismatch {len(codebad)}; config problems {len(cfgbad)}; missing deps {deps or 0})", L)
    for x in codebad[:10] + cfgbad: log(f"  stage 0: {x}", L)
    return rec["status"]
def _codehash():
    from .util import sha
    d = Path(__file__).parent; return {str(p.relative_to(d)): sha(p) for p in sorted(list(d.glob("*.py")) + list((d / "tests").glob("*.py")))}
EXISTING_DEPS = ("tests/test_core.py", "models.py", "trajectories.py", "mapping.py", "cct.py", "sensitivities.py", "util.py",
                 "../hgcp/__init__.py", "../hgcp/g09p_cct.py", "../hgcp/g09o_cct.py")
def _deps(names):
    from .util import sha
    d = Path(__file__).parent; return {n: sha(d / n) for n in names}
def stage1(cfg, out, L, args=None, t0=None):
    """Part 'existing' (S20261116-02 self-tests + import audit) and part 'g12d' (G12-D self-tests).  Each part is cached
    with the SHA-256 of the files it depends on and is re-run only if one of them changed; a --max-seconds budget
    (VM tests only) defers a part instead of exceeding the budget."""
    from .util import atomic_json
    p = out / "stage1_selftests.json"; rec = json.loads(p.read_text()) if p.exists() else {}
    if "parts" not in rec: preserve(p, out); rec = {"parts": {}}
    raw = (ROOT / cfg["paths"]["raw_references"]).resolve(); full = list(_codehash()) + ["../hgcp/__init__.py", "../hgcp/g09p_cct.py", "../hgcp/g09o_cct.py"]
    def existing():
        from .tests.test_core import run
        r = run(out); r["import_audit_violations"] = import_audit(); r["PASS"] = bool(r["PASS"] and not r["import_audit_violations"]); return r
    def g12d():
        from .tests.test_g12d import run
        return run(out, raw)
    for name, est, deps, fn in (("existing", 75.0, EXISTING_DEPS, existing), ("g12d", 60.0, full, g12d)):
        cur = _deps(deps); old = rec["parts"].get(name)
        if old and old.get("deps") == cur: log(f"stage 1 part {name}: {'PASS' if old['result']['PASS'] else 'FAIL'} (cached: dependencies unchanged)", L); continue
        if args is not None and args.max_seconds and time.time() - t0 + est > args.max_seconds: rec["parts"].pop(name, None); log(f"stage 1 part {name}: deferred by the --max-seconds budget", L); continue
        if old: preserve(p, out)
        rec["parts"][name] = {"deps": cur, "utc": utc(), "platform": sys.platform, "result": fn()}; atomic_json(p, dict(rec, status="PARTIAL"))
        r = rec["parts"][name]["result"]
        log(f"stage 1 part {name}: {'PASS' if r['PASS'] else 'FAIL'}" + (" (" + ", ".join(f"{k} {'ok' if v['pass'] else 'FAIL'}" for k, v in r.items() if isinstance(v, dict)) + f"; {r['seconds']} s)" if name == "g12d" else ""), L)
    P = rec["parts"]; valid = {n for n, deps in (("existing", EXISTING_DEPS), ("g12d", full)) if n in P and P[n]["deps"] == _deps(deps)}
    st = "FAIL" if any(not P[n]["result"]["PASS"] for n in valid) else ("PASS" if valid == {"existing", "g12d"} else "INCOMPLETE")
    rec.update(status=st, utc=utc()); atomic_json(p, rec); log(f"stage 1 {st}", L); return st
def stage_tully(name, cfg, out, L, args, t_start):
    from . import tully
    from .util import atomic_json
    sc = cfg["stages"][name]; d = out / name / "units"; d.mkdir(parents=True, exist_ok=True); U = tully.units(sc)
    wi, wn = (int(x) for x in args.worker.split("/")); todo = [u for i, u in enumerate(U) if i % wn == wi and tully.load_unit(d, u["uid"]) is None]
    log(f"{name}: {len(U)} units, {len(todo)} to run (worker {args.worker})", L); est = {}
    for u in todo:
        guess = est.get(u["P0"], 0.0) * u["t"]
        if args.max_seconds and time.time() - t_start + 1.3 * guess > args.max_seconds: log(f"{name}: budget reached", L); break
        t1 = time.time(); tully.run_unit(u, d, sc.get("sampler", "signopt")); dt = time.time() - t1
        est[u["P0"]] = max(est.get(u["P0"], 0.0), dt / u["t"]); log(f"  unit {u['uid']} done in {dt:.1f} s", L)
    res, missing = tully.aggregate(sc, d, (ROOT / cfg["paths"]["raw_references"]).resolve())
    s1 = json.loads((out / "stage1_selftests.json").read_text())["status"] == "PASS"
    g = tully.gate(sc, res, missing, s1); atomic_json(out / name / "results.json", {"gate": g, "results": res}); log(f"{name}: {g['status']}", L)
    if res:
        from .figures import tully_figure
        tully_figure(sc, res, (ROOT / cfg["paths"]["raw_references"]).resolve(), out / name)
    return g["status"]
def stage_g12a(cfg, out, L, args, t_start):
    from . import g12a
    from .util import load_unit
    sc = cfg["stages"].get("g12a_diagnostic", {})
    if not sc.get("authorized"): log("2a: not authorised in the config", L); return "NOT_AUTHORIZED"
    d = out / "g12a" / "units"; d.mkdir(parents=True, exist_ok=True); wi, wn = (int(x) for x in args.worker.split("/")); U = g12a.registry()
    todo = [u for i, u in enumerate(U) if i % wn == wi and load_unit(d, u["uid"]) is None]; log(f"2a: {len(U)} units, {len(todo)} to run", L)
    for u in todo:
        if args.max_seconds and time.time() - t_start + u["est"] > args.max_seconds: log("2a: budget reached", L); break
        t1 = time.time(); r = g12a.run_unit(u, d); log(f"  unit {u['uid']}: {r} in {time.time() - t1:.1f} s", L)
    if any(load_unit(d, u["uid"]) is None for u in U): return "INCOMPLETE"
    for f in ("results.json", "g12a_gate_summary.json"): preserve(out / "g12a" / f, out)
    from .g12a_analysis import main as analyse
    res = analyse(root=str(out), raw=str((ROOT / cfg["paths"]["raw_references"]).resolve())); log(f"2a: {res['decision']} (original G12 FAIL unchanged)", L)
    return f"DIAGNOSTIC: {res['decision']}"
def pilot_status(out):
    p = out / "tully_pilot" / "results.json"; return json.loads(p.read_text())["gate"]["status"] if p.exists() else "ABSENT"
def _seed_registry(d, reg, ms):
    from . import seeds
    from .util import atomic_json
    rec = [{"uid": u["uid"], "spawn_key": u["spawn_key"], "master_seed": ms, "fingerprint": list(seeds.fingerprint(u["spawn_key"], ms))} for u in reg]; p = d / "seed_registry.json"
    if p.exists():
        old = json.loads(p.read_text())["units"]
        if old != rec: return False
    else: atomic_json(p, {"note": "G12-D registered streams (registration E); immutable for this campaign", "units": rec})
    return True
def stage_units(name, cfg, out, L, args, plan, t0):
    """Stages 3 (production) and 3c (C6): authorisation, registry checks, resumable parallel execution, single analysis."""
    from . import production, c6, runner, seeds
    raw = (ROOT / cfg["paths"]["raw_references"]).resolve(); sp = cfg["stages"]["tully_production_g12d"]
    if name == "3":
        sc, mod, d = sp, production, out / "g12d_production"
        if not sc.get("authorized"): log("3: not authorised in the config", L); return "NOT_AUTHORIZED"
        pil = pilot_status(out)
        if pil != "PASS" and not sc.get("override_pilot_gate"): log(f"3: retained pilot gate {pil} and no override: not run", L); return "NOT_AUTHORIZED"
        log(f"3: retained G12 pilot gate {pil} (unchanged); production authorised: {sc.get('authorization', '')}", L)
    else:
        sc, mod, d = dict(cfg["stages"].get("c6_diagnostic") or {}), c6, out / "g12d_c6"
        if not sc.get("authorized"): log("3c: not authorised in the config", L); return "NOT_AUTHORIZED"
    reg = mod.registry(sc); chk = seeds.check_registry(reg, int(sc["master_seed"])); d.mkdir(parents=True, exist_ok=True); (d / "logs").mkdir(exist_ok=True)
    if chk["duplicates"]: log(f"{name}: duplicate streams {chk['duplicates'][:3]}", L); return "FAIL"
    if not _seed_registry(d, reg, int(sc["master_seed"])): log(f"{name}: unit/stream registry differs from {d / 'seed_registry.json'} (design changed mid-campaign)", L); return "INVALID"
    prog = production.Progress(d, reg) if name == "3" else None
    r = runner.execute(reg, d / "units", "reviewer_pipeline.production.run_unit", plan["workers"], lambda m: log(m, L), est=production.est_seconds, max_seconds=args.max_seconds,
                       t_start=t0, stop_file=d / "STOP", low_priority=plan["low_priority"], failures=d / "logs" / "failures.jsonl", on_done=prog.update if prog else None,
                       mem=production.unit_gb, mem_budget=plan["ram_budget_gb"], reserve=plan["reserve_ram_gb"])
    for f in ("results.json", "summary.md", "c6_results.json", "c6_summary.md"): preserve(d / f, out)
    if name == "3":
        res = production.analyze(sc, d / "units", raw, mode=sc["mode"]); production.write_outputs(res, d, production.References(raw), sc); st = res["gate"]["status"]
        if st != "INCOMPLETE": log(f"3: population gate {st} (Bonferroni {res['gate']['status_bonferroni']}); resolved regressions {res['gate']['resolved_regressions']['95'] or 'none'}", L)
        if st != "INCOMPLETE" and sc["mode"] != "production":
            inf = production.infrastructure_failures(res)
            for k, v in inf.items(): log(f"3: infrastructure check failed: {k}: {v}", L)
            st = "FAIL" if inf else (f"DIAGNOSTIC: {sc['mode']} run (non-inferential): infrastructure checks PASS; the registered R2 gate at test size reads "
                                     f"{res['gate']['status']} and is not a result")
    else:
        pp = out / "g12d_production" / "results.json"; prod = json.loads(pp.read_text()) if pp.exists() else None
        res = c6.analyze(sc, d / "units", raw, w1_dir=out / "g12c" / "units", prod=prod, mode=sp["mode"]); c6.write_outputs(res, d); st = res["status"]
    if st == "INCOMPLETE": log(f"{name}: INCOMPLETE ({len(r['failed'])} failed this run, {len(r['skipped_budget'])} skipped by budget, stopped={r['stopped']}); rerun to resume", L)
    else: log(f"{name}: {st}", L)
    return st
def report(cfg, out, L, status, plan, args):
    from .util import atomic_json
    lines = ["# Reviewer pipeline report", "", f"Generated {utc()} on {sys.platform} (native Windows: {'yes' if sys.platform.startswith('win') else 'no'}); project root `{ROOT}`; config `{args.config}`.", "",
             "| Stage | Status |", "|---|---|"] + [f"| {k} | {v} |" for k, v in status.items()]
    if plan: lines += ["", f"Execution plan: {plan['workers']} worker(s) x 1 thread; RAM budget {plan['ram_budget_gb']} GB (unit <= {plan['unit_ram_gb_max']} GB); "
                           f"hardware {json.dumps(plan['hardware'])}; notes: {'; '.join(plan['notes']) or 'none'}."]
    lines += ["", "## Retained classifications (not relabelled)", "", f"- G12 Tully pilot gate (S20261116-02): **{pilot_status(out)}** (retained).",
              "- G12-C coherence audit: C0–C5 PASS, C6 UNRESOLVED, C7 no implementation defect (`14_AUDIT/G12C/G12C_AUDIT_v1.md`).",
              "- G12-D production runs under an explicit researcher authorisation that overrides, without relabelling, the retained pilot FAIL."]
    g = out / "g12a" / "g12a_gate_summary.json"
    if g.exists(): G = json.loads(g.read_text()); lines.insert(-2, f"- G12-A diagnostic (S20261116-03): **{G['decision']}**; R2 gate {G['R2_gate']}.")
    for sub, f in (("g12d_production", "summary.md"), ("g12d_c6", "c6_summary.md")):
        p = out / sub / f
        if p.exists(): lines += ["", f"<!-- included from {sub}/{f} -->", p.read_text(encoding="utf-8").replace("\n# ", "\n## ").replace("# G12-D", "## G12-D", 1)]
    for name in ("tully_pilot",):
        p = out / name / "results.json"
        if not p.exists(): continue
        R = json.loads(p.read_text()); lines += ["", f"## {name}: gate {R['gate']['status']}", "", "| P0 | t | obs | QCLE | PBME (±U) | CCT (±U) | E_PBME | E_CCT | class |", "|---|---|---|---|---|---|---|---|---|"]
        for key, row in R["results"].items():
            P0, t = key.split("|")
            for k in ("p2", "re_c12", "im_c12", "meanP"):
                v = row[k]; lines.append(f"| {P0[1:]} | {t} | {k} | {v['qcle']:.6f} | {v['pbme_ref']:.6f} ± {v['U_pbme']:.1e} | {v['cct']:.6f} ± {v['U_cct']:.1e} | {v['E_pbme']:.2e} | {v['E_cct']:.2e} | {v['class']} |")
    lines += ["", "No value in this report was entered by hand. U (unresolved) never means equality."]
    preserve(out / "REPORT.md", out); preserve(out / "gate_summary.json", out)
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8"); atomic_json(out / "gate_summary.json", status)
def freeze():
    from .util import sha, atomic_json
    d = ROOT / "08_CODE"; files = sorted(list((d / "reviewer_pipeline").rglob("*.py")) + list((d / "hgcp").glob("*.py"))) + [ROOT / n for n in ("run_reviewers.cmd", "package_results.cmd", "requirements.lock")]
    man = {p.relative_to(ROOT).as_posix(): sha(p) for p in files if "__pycache__" not in p.parts}
    atomic_json(ROOT / "configs" / "code_manifest.json", {"note": "G12-D code manifest (stage 0 verifies every entry; regenerate only with a registered code change)", "utc": utc(), "files": man})
    print(f"configs/code_manifest.json: {len(man)} files"); return 0
def cmd_package(args, cfg):
    from . import package
    from .util import sha, atomic_json
    zp = package.build(cfg, args.config, include_units=not args.no_units, out_dir=args.out_dir); v = package.verify(zp); rec = {"zip": str(zp), "sha256": sha(zp), "bytes": zp.stat().st_size, "verify": v}
    if args.reanalyze: rec["reanalysis"] = package.reanalyze(zp, cfg)
    atomic_json(zp.with_name(zp.stem + "_verification.json"), rec); ok = v["ok"] and all(x in ("identical", "absent") for x in rec.get("reanalysis", {}).values())
    print(f"[package] {zp} ({rec['bytes'] / 2 ** 20:.1f} MB, {v['members']} files, sha256 {rec['sha256'][:16]}...): verification {'PASS' if ok else 'FAIL'} {rec.get('reanalysis', '')}"); return 0 if ok else 4
def main(argv=None):
    ap = argparse.ArgumentParser(prog="reviewer_pipeline"); sp = ap.add_subparsers(dest="cmd", required=True); r = sp.add_parser("run")
    r.add_argument("--config", required=True); r.add_argument("--resume", action="store_true", help="accepted for compatibility: every run resumes")
    r.add_argument("--stages", default="0,1,3,3c"); r.add_argument("--max-seconds", type=float, default=0.0, help="VM tests only; 0 = no limit (native production)")
    r.add_argument("--worker", default="0/1", help="legacy stage 2a sharding"); r.add_argument("--workers", type=int); r.add_argument("--max-ram-gb", type=float); r.add_argument("--reserve-ram-gb", type=float)
    r.add_argument("--dry-run", action="store_true"); r.add_argument("--normal-priority", action="store_true")
    p = sp.add_parser("package"); p.add_argument("--config", required=True); p.add_argument("--no-units", action="store_true"); p.add_argument("--reanalyze", action="store_true"); p.add_argument("--out-dir")
    sp.add_parser("freeze")
    try: args = ap.parse_args(argv)
    except SystemExit as e: return 0 if not e.code else 4
    if args.cmd == "freeze": return freeze()
    try:
        import yaml
        cfg = yaml.safe_load((ROOT / args.config).read_text())
    except Exception as e: print(f"[reviewer_pipeline] cannot read config {args.config}: {e!r}"); return 4
    if args.cmd == "package":
        try: return cmd_package(args, cfg)
        except Exception: traceback.print_exc(); return 1
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if set(stages) - set(STAGES): print(f"[reviewer_pipeline] unknown stage(s) {sorted(set(stages) - set(STAGES))}; valid {STAGES}"); return 4
    if set(stages) & {"2", "2a", "3", "3c"}: stages = ["0", "1"] + [s for s in stages if s not in ("0", "1")]
    from . import runner, resources, production, c6
    out = ROOT / cfg["paths"]["results"]; out.mkdir(parents=True, exist_ok=True); L = None if args.dry_run else out / "logs" / "pipeline.log"
    if L: L.parent.mkdir(exist_ok=True)
    t0 = time.time(); status, flags, plan = {}, set(), None; log(f"run {utc()}: config {args.config}, stages {stages}, platform {sys.platform}", L)
    try:
        if "0" in stages:
            status["0 environment/provenance/validation"] = st = stage0(cfg, out, L, record=not args.dry_run)
            if st != "PASS": flags.add("invalid")
        if not flags:
            sp_ = cfg["stages"]["tully_production_g12d"]; regs = (production.registry(sp_) if "3" in stages else []) + (c6.registry(cfg["stages"]["c6_diagnostic"]) if "3c" in stages and cfg["stages"].get("c6_diagnostic") else [])
            ugb = max([production.unit_gb(u) for u in regs] or [0.5]); rcfg = dict(cfg.get("resources", {}))
            if args.normal_priority: rcfg["low_priority"] = False
            plan = resources.plan(rcfg, ugb, args.workers, args.max_ram_gb, args.reserve_ram_gb)
            log(f"plan: {plan['workers']} worker(s) x 1 thread, RAM budget {plan['ram_budget_gb']} GB, unit <= {ugb:.2f} GB; hardware {plan['hardware']}; {'; '.join(plan['notes']) or ''}", L)
            if args.dry_run:
                from .util import load_unit
                for nm, rg, sub in (("3", production.registry(sp_), "g12d_production"), ("3c", c6.registry(cfg["stages"]["c6_diagnostic"]) if cfg["stages"].get("c6_diagnostic") else [], "g12d_c6")):
                    if nm not in stages or not rg: continue
                    left = [u for u in rg if load_unit(out / sub / "units", u["uid"]) is None]; cpu = sum(map(production.est_seconds, left)) / 3600
                    log(f"dry run {nm}: {len(rg)} registered units, {len(rg) - len(left)} complete, {len(left)} pending; estimated {cpu:.2f} CPU-h, ~{cpu / plan['workers']:.2f} h wall on {plan['workers']} worker(s)", L)
                log("dry run: nothing executed or recorded", L); return 0
        for k, name, fn in (("1", "1 self-tests", lambda: stage1(cfg, out, L, args, t0)), ("2", "2 Tully pilot (G12, retained)", lambda: (preserve(out / "tully_pilot" / "results.json", out), stage_tully("tully_pilot", cfg, out, L, args, t0))[1]),
                            ("2a", "2a G12-A diagnostic", lambda: stage_g12a(cfg, out, L, args, t0)), ("3", "3 Tully production (G12-D)", lambda: stage_units("3", cfg, out, L, args, plan, t0)),
                            ("3c", "3c C6 mechanism diagnostic (G12-D)", lambda: stage_units("3c", cfg, out, L, args, plan, t0)),
                            ("4", "4 anharmonic CI feasibility", lambda: "NOT_AUTHORIZED" if not (cfg["stages"].get("anharmonic_ci") or {}).get("authorized") else "NOT_IMPLEMENTED"),
                            ("5", "5 anharmonic CI benchmark", lambda: "NOT_AUTHORIZED" if not (cfg["stages"].get("anharmonic_ci") or {}).get("authorized") else "NOT_IMPLEMENTED")):
            if k not in stages or flags: continue
            status[name] = st = fn()
            if k == "1" and st != "PASS": flags.add("fail" if st == "FAIL" else "stop"); log(f"stopping: self-tests {st}", L)
            if st == "INVALID": flags.add("invalid")
    except runner.Interrupted: flags.add("interrupted"); status["interrupted"] = "INTERRUPTED (resumable: rerun the same command)"
    except Exception: status["error"] = traceback.format_exc(limit=4); flags.add("error"); log(status["error"], L)
    try: report(cfg, out, L, status, plan, args)
    except Exception: log("report failed: " + traceback.format_exc(limit=3), L); flags.add("error")
    vals = [str(v) for k, v in status.items() if k not in ("error", "interrupted")]
    rc = (1 if "error" in flags else 130 if "interrupted" in flags else 4 if "invalid" in flags else 2 if ("fail" in flags or "FAIL" in vals) else
          3 if any(v != "PASS" and not v.startswith("DIAGNOSTIC") for v in vals) else 0)
    from .util import atomic_json
    with open(out / "logs" / "runs.jsonl", "a", encoding="utf-8") as fh: fh.write(json.dumps({"utc": utc(), "argv": sys.argv[1:] if argv is None else argv, "config": args.config, "stages": stages,
                                                                                         "status": status, "rc": rc, "platform": sys.platform, "workers": plan and plan["workers"], "seconds": round(time.time() - t0, 1)}, default=str) + "\n")
    log(f"exit code {rc} ({ {0: 'all executed gates PASS', 1: 'error', 2: 'a gate FAILED', 3: 'incomplete / not authorised', 4: 'validation failure', 130: 'interrupted (resumable)'}[rc] })", L); return rc
if __name__ == "__main__": sys.exit(main())
