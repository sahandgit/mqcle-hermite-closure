"""package_results: one validated zip with configs, code (+ hashes), registration, results, units, uncertainties, figures,
logs and gate summaries; analysable after upload without repeating any computation (references are identified by hash)."""
import hashlib, json, os, platform, sys, tempfile, time, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
def _sha(b): return hashlib.sha256(b).hexdigest()
def collect(cfg, include_units=True):
    out = ROOT / cfg["paths"]["results"]; items = []
    add = lambda p: items.append(p) if p.is_file() else None
    for p in sorted((ROOT / "configs").glob("*")): add(p)
    for p in sorted((ROOT / "08_CODE" / "reviewer_pipeline").rglob("*.py")): add(p)
    for p in sorted((ROOT / "08_CODE" / "hgcp").glob("*.py")): add(p)
    for n in ("run_reviewers.cmd", "package_results.cmd", "run_g12a_smoke.cmd", "run_g12c_diag.cmd", "README_WINDOWS.md", "requirements.lock",
              "02_ALGORITHMS/G12D_PRODUCTION_REGISTRATION.md", "06_LOCAL_EXECUTION/session_records/S20261116-05_RUNBOOK.md"): add(ROOT / n)
    for p in sorted(out.glob("*.json")) + sorted(out.glob("*.md")): add(p)
    for p in sorted((out / "logs").rglob("*")): add(p)
    for sub in ("g12d_production", "g12d_c6"):
        for p in sorted((out / sub).rglob("*")):
            if include_units or "units" not in p.relative_to(out / sub).parts: add(p)
    for p in [out / "tully_pilot" / "results.json", out / "g12a" / "g12a_gate_summary.json", out / "g12a" / "results.json", out / "g12c" / "W1_report.json"]: add(p)
    for p in sorted((out / "g12c" / "units").glob("W1_b*")): add(p)
    return [p for p in items if "__pycache__" not in p.parts and not p.name.startswith(".run_lock")]
def build(cfg, cfg_path, include_units=True, out_dir=None):
    items = collect(cfg, include_units); out_dir = Path(out_dir or ROOT / cfg["paths"]["results"] / "packages"); out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()); zp = out_dir / f"G12D_results_{sys.platform}_{stamp}.zip"; tmp = zp.with_suffix(".zip.tmp")
    man, info = [], {"created_utc": stamp, "platform": platform.platform(), "native_windows": sys.platform.startswith("win"), "python": sys.version.split()[0],
                     "config": str(cfg_path), "results_dir": cfg["paths"]["results"], "include_units": include_units, "n_files": len(items),
                     "reference_manifests": ["configs/reference_manifest.json", "configs/reference_manifest_g12d.json"]}
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in items:
            arc = p.relative_to(ROOT).as_posix(); data = p.read_bytes(); z.writestr(arc, data); man.append(f"{_sha(data)}  {arc}")
        z.writestr("MANIFEST.sha256", "\n".join(man) + "\n"); z.writestr("package_info.json", json.dumps(info, indent=1) + "\n")
    os.replace(tmp, zp); return zp
def verify(zp):
    with zipfile.ZipFile(zp) as z:
        crc = z.testzip(); man = dict(reversed(l.split("  ", 1)) for l in z.read("MANIFEST.sha256").decode().splitlines() if l)
        bad = [a for a, h in man.items() if _sha(z.read(a)) != h]; extra = [n for n in z.namelist() if n not in man and n not in ("MANIFEST.sha256", "package_info.json")]
        return {"members": len(man), "hash_mismatch": bad, "unlisted": extra, "crc_error": crc, "ok": not bad and not extra and crc is None}
def reanalyze(zp, cfg):
    """Re-run the production and C6 analyses from the archived units only and compare with the archived results."""
    from . import production, c6
    raw = (ROOT / cfg["paths"]["raw_references"]).resolve(); res = {}
    with tempfile.TemporaryDirectory() as td, zipfile.ZipFile(zp) as z:
        z.extractall(td); base = Path(td) / cfg["paths"]["results"]
        for name, mod, sc, fn in (("g12d_production", production, cfg["stages"]["tully_production_g12d"], "results.json"), ("g12d_c6", c6, cfg["stages"].get("c6_diagnostic"), "c6_results.json")):
            arch = base / name / fn
            if sc is None or not arch.exists(): res[name] = "absent"; continue
            A = json.loads(arch.read_text())
            if name == "g12d_production": B = P = production.analyze(sc, base / name / "units", raw, mode=A.get("mode", "production"))
            else: B = c6.analyze(sc, base / name / "units", raw, w1_dir=base / "g12c" / "units", prod=res.get("_prod"), mode=A.get("mode", "production"))
            if name == "g12d_production": res["_prod"] = B
            canon = lambda x: json.dumps(json.loads(json.dumps(x, default=float)), sort_keys=True)
            res[name] = "identical" if canon(A) == canon(B) else "DIFFERENT"
        res.pop("_prod", None)
    return res
