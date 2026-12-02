"""G12-F outputs: results_g12f.json, SUMMARY_G12F.md, table_g12f.csv."""
import csv, io, json
from pathlib import Path
from .util import atomic_json, atomic_bytes
def _f(x, nd=4): return "—" if x is None else f"{x:+.{nd}f}"
def write(res, out, cfg):
    out = Path(out); atomic_json(out / "results_g12f.json", res); I = res["infrastructure"]; F = res["interpretation"]
    L = ["# G12-F summary (registration 02_ALGORITHMS/G12F_REGISTRATION.md)", ""]
    if res["non_inferential"]: L += ["**SMOKE / TEST RUN — non-inferential.**", ""]
    L += [f"Units {I['units_complete']}/{I['units_registered']}{' — INTERIM' if I['missing'] else ''}; platforms {I['platforms']}; fingerprints {I['fingerprints']}; non-finite {len(I['nonfinite'])}; "
          f"trace violations {I['trace_violations']}; infrastructure **{'PASS' if I['pass'] else 'FAIL'}**.", "",
          f"**Resolved {F['resolved']}/{F['cells']}** (I improves, E within 0.005, N correction negligible, W regression, U unresolved, X tail failed); "
          f"PBME consistency {'PASS' if F['consistency_pass'] else 'FAIL'}; h refinement {'PASS' if F['refine_pass'] else 'FAIL'}.", "",
          "| P0 | t | QCLE | PBME ref ± SE (N) | mean correction ± SE (N) | CCT − QCLE ± SE | PBME − QCLE | label 95 % / Bonf (5) | tail top-1 / n99 | consistency z | G12-E label |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in res["cells"]:
        r = c.get("pbme_ref") or {}; t = c["tail"]
        L.append(f"| {c['P0']} | {c['t']:g} | {c['qcle']:.4f} | {r.get('mean', float('nan')):.4f} ± {r.get('se', float('nan')):.4f} ({r.get('N', 0):,}) | {_f(c['delta'])} ± {c['delta_se']:.4f} ({c['N_delta']:,}) | "
                 f"{_f(c.get('eC'))} ± {c.get('cct_se', float('nan')):.4f} | {_f(c.get('eP'))} | {c.get('label95')} / {c.get('label_bonf')} | {100 * t['L1']:.1f}% / {t['n99']} | "
                 f"{c.get('consistency_z', float('nan')):+.2f} | {c['g12e'].get('label95')} |")
    L += ["", "## h refinement", ""] + [f"- P{r['P0']} t={r['t']:g} group {r['group']}: mean dO(h)-dO(h/2) {r['mean_dO_h_minus_h2']:.1e}, O {r['mean_O_h_minus_h2']:.1e}, threshold {r['threshold']:.1e}: {'PASS' if r['pass'] else 'FAIL'}" for r in res["refine"]]
    atomic_bytes(out / "SUMMARY_G12F.md", ("\n".join(L) + "\n").encode())
    b = io.StringIO(); w = csv.writer(b); cols = ["P0", "t", "group", "qcle", "N_delta", "delta", "delta_se", "eP", "eC", "cct", "cct_se", "label95", "label_bonf", "consistency_z"]; w.writerow(cols)
    for c in res["cells"]: w.writerow([c.get(k) for k in cols])
    atomic_bytes(out / "table_g12f.csv", b.getvalue().encode())
