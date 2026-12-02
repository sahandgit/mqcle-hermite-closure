"""REV1 command line (02_ALGORITHMS/REV1_REGISTRATION.md).  python -m reviewer_pipeline.rev1_cli run [--config configs/rev1.yaml]
Stage 0 verifies the registration, the REV1 and G13 code manifests, the submitted code, the 68 G13 units, the Tully data and
results_g12g.json; stage 1 runs the self-tests; then the tasks A4, FOC, COST, DT_CI, DT_P10, DT_P20, each once (on resume a task whose
outputs verify is skipped); then SUMMARY_REV1.md.  Exit codes: 0 done, 2 verification or self-test failed, 1 error.
Also: package (zip of the outputs with their sha256), freeze (REV1 code manifest)."""
import argparse, csv, hashlib, json, os, platform, sys, time, traceback, zipfile
from pathlib import Path
from .util import atomic_json, sha
from .g13ci_cli import available_gb, src_hash, Log
from .g13ci_model import SRC, params_from
from . import rev1
ROOT = Path(__file__).resolve().parents[2]; PAPER = SRC.parent
CODE = ["08_CODE/reviewer_pipeline/rev1.py", "08_CODE/reviewer_pipeline/rev1_cli.py", "08_CODE/reviewer_pipeline/tests/test_rev1.py",
        "configs/rev1.yaml", "configs/rev1_vmtest.yaml", "run_rev1.cmd", "package_rev1.cmd", "README_REV1_WINDOWS.md"]
MANIFEST = "configs/rev1_code_manifest.json"; TASKS = ("A4", "FOC", "COST", "DT_CI", "DT_P10", "DT_P20")
utc = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load(path):
    import yaml
    return yaml.safe_load((ROOT / path).read_text())


def stage0(cfg, out, L, allow_unfrozen):
    bad, info = [], {"utc": utc(), "platform": platform.platform(), "python": sys.version.split()[0], "native_windows": sys.platform == "win32"}
    if sha(ROOT / cfg["registration"]) != cfg["registration_sha256"]: bad.append("REV1 registration hash")
    m = ROOT / MANIFEST
    if not m.exists(): bad.append("REV1 code manifest missing") if not allow_unfrozen else None
    else:
        bad += [f"REV1 code: {r}" for r, h in json.loads(m.read_text())["files"].items() if not (ROOT / r).exists() or sha(ROOT / r) != h]
    g = json.loads((ROOT / cfg["g13"]["code_manifest"]).read_text())
    if sha(ROOT / cfg["g13"]["code_manifest"]) != cfg["g13"]["code_manifest_sha256"]: bad.append("G13 code manifest hash")
    bad += [f"G13 code: {r}" for r, h in g["files"].items() if not (ROOT / r).exists() or sha(ROOT / r) != h]
    if src_hash() != cfg["submitted"]["src_hash"]: bad.append("submitted src hash")
    if sha(PAPER / "scripts" / "11c_pbme_timestep_convergence.py") != cfg["submitted"]["script_11c_sha256"]: bad.append("submitted 11c script")
    res = ROOT / cfg["g13"]["results_dir"]; uj = sorted((res / "units").glob("*.json")); keys = set()
    for f in uj:
        d = json.loads(f.read_text()); keys.add(d["code_key"])
        if d["platform"] != "win32" or sha(f.with_suffix(".npz")) != d["npz_sha256"]: bad.append(f"G13 unit {f.stem}")
    if len(uj) != 68 or len(keys) != 1: bad.append(f"G13 units: {len(uj)} records, code keys {sorted(keys)}")
    if cfg["g13"].get("zip_sha256") and sha(res / "results_g13ci_v1.zip") != cfg["g13"]["zip_sha256"]: bad.append("G13 package zip")
    if sha(res / "results_g13ci.json") != cfg["g13"]["results_json_sha256"]: bad.append("G13 as-run results_g13ci.json")
    dac = ROOT / cfg["tully"]["dac_dir"]
    if sha(dac / "MANIFEST.sha256") != cfg["tully"]["dac_manifest_sha256"]: bad.append("27_TULLY_DAC_ALL_METHODS manifest hash")
    for line in (dac / "MANIFEST.sha256").read_text().splitlines():
        if line.strip():
            h, r = line.split(maxsplit=1); r = r.strip().lstrip("*")
            if not (dac / r).exists() or sha(dac / r) != h: bad.append(f"Tully data {r}")
    if sha(ROOT / cfg["tully"]["g12g_results"]) != cfg["tully"]["g12g_results_sha256"]: bad.append("results_g12g.json")
    gb, how = available_gb(); info.update(available_gb=round(gb, 2), ram_source=how, g13_units=len(uj), bad=bad, status="PASS" if not bad else "FAIL")
    atomic_json(out / "stage0_rev1.json", info); L(f"stage 0 {info['status']}: platform {info['platform']}, RAM available {gb:.2f} GB ({how})" + (f"; {bad[:6]}" if bad else ""))
    return not bad


def stage1(out, L):
    from .tests import test_rev1 as T
    names = [n for n in dir(T) if n.startswith("test_")]; failed = []
    for n in names:
        try: getattr(T, n)()
        except Exception: failed.append(n); L(f"self-test {n} FAILED\n{traceback.format_exc()}")
    atomic_json(out / "stage1_rev1_tests.json", {"utc": utc(), "tests": names, "failed": failed, "status": "PASS" if not failed else "FAIL"})
    L(f"stage 1 {'PASS' if not failed else 'FAIL'}: {len(names) - len(failed)}/{len(names)} self-tests"); return not failed


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def _done(out, task, files):
    atomic_json(out / f"done_{task}.json", {"utc": utc(), "platform": platform.platform(), "files": {str(f.relative_to(out)).replace("\\", "/"): sha(f) for f in files}})


def _is_done(out, task):
    f = out / f"done_{task}.json"
    if not f.exists(): return False
    d = json.loads(f.read_text()); return all((out / r).exists() and sha(out / r) == h for r, h in d["files"].items())


def task(name, cfg, out, L):
    d = out / name; d.mkdir(parents=True, exist_ok=True); g13 = ROOT / cfg["g13"]["results_dir"]; dt = cfg["dt"]
    p = params_from(load(cfg["g13"]["config"])["model"]); t0 = time.time()
    if name == "A4":
        res, rows = rev1.g13_a4(g13 / "units", p, cfg["g13"]["t_c"])
        frozen = json.loads((g13 / "results_g13ci.json").read_text())["decisions"]
        res["as_run_reproduces_frozen"] = {r: res["counts"]["PF-CCT[as run]"][f"vs_{r}"] == {k: frozen[f"D3_PF-CCT_vs_{r}"].get(k, 0) for k in "ABUX"} for r in ("QM", "QCLE")}
        files = [d / "results_g13ci_A4.json", d / "table_g13ci_A4.csv"]; atomic_json(files[0], res); _write_csv(files[1], rows)
        L(f"A4: t_c {res['t_c']}; PF-CCT vs QM {res['counts']['PF-CCT']['vs_QM']}, vs QCLE {res['counts']['PF-CCT']['vs_QCLE']}; "
          f"as run reproduced {res['as_run_reproduces_frozen']}; consistency max|z| {max(res['consistency_z_max'].values()):.2f}")
    elif name == "FOC":
        ns = {int(k): int(v) for k, v in cfg["tully"]["focused_n_samples"].items()}
        for P0, n in ns.items():
            r = json.loads((PAPER / cfg["submitted"]["raw_dir"] / f"20_focused_pbme_observables_P{P0}.json").read_text())["results"]
            if int(r["n_samples"]) != n: raise RuntimeError(f"focused n_samples P{P0}: record {r['n_samples']} != registered {n}")
        res, rows = rev1.focused_table(ROOT / cfg["tully"]["dac_dir"], ns)
        files = [d / "focused_vs_qcle.json", d / "focused_vs_qcle_gate_cells.csv"]; atomic_json(files[0], res); _write_csv(files[1], rows)
        L(f"FOC: {res['n_cells']} cells; focused categories {res['counts_focused']}; max distance to the save grid {res['max_distance_to_save_grid']:.2f} (interpolated); paper-PBME check {res['paper_pbme_rho22_check_vs_gate_cells_file']:.1e}")
    elif name == "COST":
        raw, urows = rev1.cost_table(PAPER / cfg["submitted"]["raw_dir"], {"G12G": ROOT / cfg["tully"]["g12g_units"], "G13": g13 / "units"})
        files = [d / "cost_raw_runs.csv", d / "cost_pipeline_units.csv"]; _write_csv(files[0], raw); _write_csv(files[1], urows)
        L(f"COST: {len(raw)} raw run records, {len(urows)} unit groups")
    elif name == "DT_CI":
        res = rev1.dt_ci(p, dt["ci_n"], dt["ci_n_blocks"], dt["ci_seed"], float(load(cfg["g13"]["config"])["T"]), g13 / "units", dt["ratio_max"])
        files = [d / "dt_ci.json"]; atomic_json(files[0], res)
        L(f"DT_CI: max (|d| + 1.96 se_d)/SE_prod {res['ratio_max']:.3g} (pass {res['pass']}); energy drift {res['energy_drift']}")
    elif name.startswith("DT_P"):
        P0 = int(name[4:]); f = d / f"11c_P{P0}.json"; log = d / f"11c_P{P0}.log"
        if f.exists(): f.rename(f.with_name(f.name + f".bad{int(time.time())}"))
        rc = rev1.dt_tully_run(PAPER, P0, f, dt["tully_n_samples"], dt["tully_n_blocks"], log)
        if not f.exists(): raise RuntimeError(f"11c P0={P0} wrote no record (exit {rc}); see {log}")
        ev = rev1.dt_tully_eval(f, ROOT / cfg["tully"]["dac_dir"] / f"P{P0:03d}" / "pbme_projected.csv", dt["ratio_max"]); ev["script_exit_code"] = rc
        files = [f, log, d / f"dt_tully_P{P0}.json"]; atomic_json(files[2], ev)
        L(f"{name}: |d rho(T)| {ev['abs_diff_rho11_rho22']} (sem {ev['sem_diff']}); ratio to production SE {ev['ratio_max']:.3g} (pass {ev['pass']})")
    _done(out, name, files); L(f"    {name} done in {time.time() - t0:.0f} s")


def summary(cfg, out):
    s = ["# REV1 summary", "", f"Registration {cfg['registration']} (sha {cfg['registration_sha256'][:16]}…).", ""]
    j = lambda p: json.loads((out / p).read_text()) if (out / p).exists() else None
    a = j("A4/results_g13ci_A4.json")
    if a:
        s += ["## 1. G13-2D-CI Amendment A4 (PF-CCT analysis)", f"t_c = {a['t_c']} (as registered: {a['t_c_as_registered']}); PF trajectories {a['n_pf']}, orbits {a['n_orbits']}.", ""]
        s += ["| method | vs QM A/B/U/X | vs QCLE A/B/U/X |", "|---|---|---|"]
        for m, c in a["counts"].items(): s.append(f"| {m} | {'/'.join(str(c['vs_QM'][k]) for k in 'ABUX')} | {'/'.join(str(c['vs_QCLE'][k]) for k in 'ABUX')} |")
        s += ["", f"As-run counts reproduce the frozen SUMMARY: {a['as_run_reproduces_frozen']}.  First uncertified time (Kish n_eff < 20): {a['first_uncertified_t']}.",
              f"Consistency of the zeroth-order estimates, max |z|: {a['consistency_z_max']} (flag {a['consistency_flag']}).  Step refinement: {a['h_refine']}.",
              f"Certified-cell comparisons (Amendment A1, original rule beside): {json.dumps(a['comparisons_certified'])}", "", "Named cells:"] + [f"- {k}: {v}" for k, v in a["named_cells"].items()] + [""]
    f = j("FOC/focused_vs_qcle.json")
    if f: s += ["## 2. Focused PBME vs the QCLE (24 registered Tully cells; SE bound n^-1/2)", f"Categories: {f['counts_focused']}", f"Mean |error|: {f['mae']}", ""]
    if (out / "COST/cost_pipeline_units.csv").exists(): s += ["## 3. Cost table", "COST/cost_raw_runs.csv, COST/cost_pipeline_units.csv", ""]
    s += ["## 4. PBME time-step checks (registered criterion: |d| + 1.96 se_d <= %g SE_prod)" % cfg["dt"]["ratio_max"]]
    c = j("DT_CI/dt_ci.json")
    if c: s.append(f"- 2-D CI: ratio max {c['ratio_max']:.3g}, pass {c['pass']}; per observable max |d|: " + ", ".join(f"{o} {c[o]['max_abs_diff']:.2e}" for o in rev1.EOBS))
    for P0 in (10, 20):
        e = j(f"DT_P{P0}/dt_tully_P{P0}.json")
        if e: s.append(f"- Tully P0 = {P0}: |d rho(T)| {e['abs_diff_rho11_rho22']}, ratio max {e['ratio_max']:.3g}, pass {e['pass']}; energy drift {e['energy_drift']}")
    (out / "SUMMARY_REV1.md").write_text("\n".join(s) + "\n", encoding="utf-8")


def run(a):
    cfg = load(a.config); out = ROOT / cfg["out_dir"]; out.mkdir(parents=True, exist_ok=True); (out / "logs").mkdir(exist_ok=True)
    L = Log(out / "logs" / f"rev1_run_{time.strftime('%Y-%m-%dT%H%M%SZ', time.gmtime())}.log"); L(f"REV1: config {a.config}, output {cfg['out_dir']}")
    if not stage0(cfg, out, L, a.allow_unfrozen) or not stage1(out, L): return 2
    for t in (a.only.split(",") if a.only else TASKS):
        if (out / "STOP").exists(): L("STOP file found: stopping (rerun to resume)"); return 3
        if _is_done(out, t): L(f"{t}: done earlier (outputs verified), skipped"); continue
        L(f"{t}: start"); task(t, cfg, out, L)
    summary(cfg, out); L("REV1 complete: SUMMARY_REV1.md written"); return 0


def package(a):
    cfg = load(a.config); out = ROOT / cfg["out_dir"]; z = out / "results_rev1.zip"
    files = [f for f in sorted(out.rglob("*")) if f.is_file() and f.suffix != ".zip"] + [ROOT / cfg["registration"], ROOT / MANIFEST, ROOT / a.config]
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files: zf.write(f, str(f.relative_to(ROOT)).replace("\\", "/"))
    h = sha(z); (out / "results_rev1.zip.sha256").write_text(f"{h}  results_rev1.zip\n"); print(f"{z.relative_to(ROOT)}: {len(files)} files, sha256 {h}"); return 0


def freeze(a):
    atomic_json(ROOT / MANIFEST, {"utc": utc(), "note": "REV1 code manifest (S20261124-02)", "files": {f: sha(ROOT / f) for f in CODE}}); print(f"frozen {len(CODE)} files"); return 0


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "package", "freeze")); ap.add_argument("--config", default="configs/rev1.yaml")
    ap.add_argument("--only", default=None); ap.add_argument("--allow-unfrozen", action="store_true"); a = ap.parse_args(argv)
    try: return {"run": run, "package": package, "freeze": freeze}[a.cmd](a)
    except Exception: traceback.print_exc(); return 1


if __name__ == "__main__": sys.exit(main())
