#!/usr/bin/env python3
"""G09-P gate P0: provenance of the G09-O evidence, verified from the files themselves (not from reports or notes).
Usage: g09p_p0.py RUN_DIR"""
import glob, hashlib, json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
SR, RUNS = ROOT / "06_LOCAL_EXECUTION/session_records", ROOT / "runs"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
RB = "06_LOCAL_EXECUTION/session_records/S20261115-03_RUNBOOK.md"
ARCH = {"02_ALGORITHMS/G09O_CCT_DERIVATION.md": "12_ARCHIVE/S20261115-03_G09O_CCT_DERIVATION_v1.md",
        "08_CODE/scripts/g09o_tables.py": "12_ARCHIVE/S20261115-03_g09o_tables_v1.py"}
def man(p): return [(h, r.lstrip("*")) for h, r in (l.split(maxsplit=1) for l in Path(p).read_text().splitlines() if l.strip())]
def prefix_ok(h):
    B = (ROOT / RB).read_bytes(); cuts = [m.start() + 1 for m in re.finditer(rb"\n\n## Amendment ", B)] + [len(B)]
    return any(hashlib.sha256(B[:c]).hexdigest() == h for c in cuts)
def entry_ok(h, r):
    if (ROOT / r).is_file() and sha(ROOT / r) == h: return "match"
    if r == RB and prefix_ok(h): return "runbook-prefix"
    if r in ARCH and sha(ROOT / ARCH[r]) == h: return "archived"
    return "BAD"
def main():
    out, bad = {}, []
    stat = {}
    for m in ["open_manifest", "code_manifest", "driver_manifest", "code_manifest_amend3", "code_manifest_amend4",
              "code_manifest_amend5", "docs_manifest"]:
        for h, r in man(SR / f"S20261115-03_{m}.sha256"):
            k = entry_ok(h, r); stat[k] = stat.get(k, 0) + 1
            if k == "BAD": bad.append(f"{m}:{r}")
    out["manifest_entries"] = stat
    runs = sorted(d for d in RUNS.glob("S20261115-03_G09O_*") if d.is_dir()); nout = nin = 0
    for d in runs:
        m = json.loads((d / "manifest.json").read_text())
        if m["state"] != "DONE" or m["exit_code"] != 0 or (m.get("host") or {}).get("hostname") != "claude": bad.append(d.name)
        for f, h in m["outputs"].items():
            nout += 1; bad += [] if sha(d / f) == h else [f"{d.name}/{f}"]
        for f, h in (m.get("inputs") or {}).items():
            nin += 1; bad += [] if entry_ok(h, f) != "BAD" else [f"input {d.name}:{f}"]
    out.update(runs=len(runs), outputs=nout, inputs=nin)
    out["marker"] = (ROOT / "07_STATE/.recorded_S20261115-03").exists()
    out["vm_verify_sha"] = sha(SR / "S20261115-03_vm_verify.json")[:12]
    if not out["marker"] or out["vm_verify_sha"] != "c4f67051ac42": bad.append("marker/vm_verify")
    # independent recomputation from raw run outputs
    q = json.loads((RUNS / "S20261115-03_G09O_O1/g09o_refs.json").read_text())
    qt = np.array(q["times"]); ex = lambda k, t: q["quantum"][k][int(np.argmin(abs(qt - t)))]
    def tot(prefix, n):
        fs = [glob.glob(str(RUNS / f"S20261115-03_G09O_{prefix}{i}of{n}" / "g09o_run_*.json"))[0] for i in range(n)] if n else \
             [glob.glob(str(RUNS / f"S20261115-03_G09O_{prefix}" / "g09o_run_*.json"))[0]]
        J = [json.loads(Path(f).read_text()) for f in fs]
        return J[0]["observables"], {t: {k: np.sum([np.array(j["sums"][t][k]) for j in J], 0) for k in ("S0", "S1")} for t in J[0]["sums"]}
    names, A = tot("A_p", 7); _, B = tot("B_p", 7); _, C = tot("C_p", 7); _, LA = tot("L2A", 0); _, LB = tot("L2B", 0)
    S = json.loads((ROOT / "02_ALGORITHMS/G09O_figures/g09o_summary.json").read_text())
    F = json.loads((RUNS / "S20261115-03_G09O_floor16/g09o_floor16.json").read_text())
    rel = lambda a, b: abs(a - b) / max(abs(b), 1e-300); dev = []
    for a in S["accuracy"]:
        if a["t"] != 0.8: continue
        i = names.index(a["obs"]); e = ex(a["obs"], 0.8)
        dev += [rel(abs(e - B["0.8"]["S0"][i]), a["err_pbme"]), rel(abs(e - B["0.8"]["S1"][i]), a["err_cct"])]
    i = names.index("Sz*cosP"); r16 = next(r for r in F["rows"] if r["obs"] == "Sz*cosP"); e = ex("Sz*cosP", 1.6)
    dev += [rel(abs(e - C["1.6"]["S0"][i]), r16["err_pbme"]), rel(abs(e - C["1.6"]["S1"][i]), r16["err_cct"])]
    T = sorted(float(t) for t in list(A) + list(B)); src = {**{t: (A[t], LA[t]) for t in A}, **{t: (B[t], LB[t]) for t in B}}
    for k in ("Sz*cosP", "Sz*R", "psi4*P2"):
        i = names.index(k); row = next(r for r in S["orders"] if r["obs"] == k)
        fl = {t: max(1e-12, 10 * abs(src[str(t)][0]["S0"][i] - src[str(t)][1]["S0"][i])) for t in T}
        for key, col in (("S0", "order_pbme"), ("S1", "order_cct")):
            pts = [(t, abs(ex(k, t) - src[str(t)][0][key][i])) for t in T]
            pts = [(t, v) for t, v in pts if v >= 100 * fl[t]][:3]
            o = float(np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0]) if len(pts) >= 2 else None
            dev.append(0.0 if o is None and row[col] is None else rel(o, row[col]))
    out["recompute_max_rel_dev"] = max(dev); out["recompute_n"] = len(dev)
    if max(dev) > 1e-10: bad.append("recomputation")
    out["bad"] = bad; out["P0"] = "PASS" if not bad else "FAIL"
    Path(sys.argv[1], "g09p_p0.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("P0", "manifest_entries", "runs", "outputs", "inputs", "recompute_max_rel_dev", "recompute_n")}), bad[:5])
if __name__ == "__main__": main()
